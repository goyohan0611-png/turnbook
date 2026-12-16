//! The librarian (src/turnbook/librarian.py): a cross-encoder reads the question with each of the
//! first TOP candidates and their order becomes its scores' order.

use crate::librarian_tokenizer::CompactTokenizer;
use ort::session::Session;
use ort::value::Tensor;
use serde_json::Value;
use std::path::Path;
use tokenizers::{PaddingParams, Tokenizer, TruncationParams};

pub const TOP: usize = 10;
pub const CHARS: usize = 800;
pub const TOKENS: usize = 128;
pub const FILES: [&str; 2] = ["model.int8.onnx", "model.onnx"]; // the smaller first

pub struct Librarian {
    tokenizer: Tokens,
    session: Session,
    wanted: Vec<String>,
}
enum Tokens {
    Compact(CompactTokenizer),
    Legacy(Tokenizer),
}

impl Librarian {
    /// From ~/.turnbook/models/librarian (or another folder); None without the files.
    pub fn load(folder: &Path) -> Option<Result<Librarian, String>> {
        Self::load_threads(folder, 2)
    }
    pub fn load_threads(folder: &Path, threads: usize) -> Option<Result<Librarian, String>> {
        let model = FILES.iter().map(|f| folder.join(f)).find(|p| p.exists())?;
        let tokenizer_file = folder.join("tokenizer.json");
        let compact_file = folder.join("sentencepiece.bpe.model");
        if !tokenizer_file.exists() && !compact_file.exists() {
            return None;
        }
        Some((|| {
            let tokenizer = if compact_file.exists() {
                Tokens::Compact(CompactTokenizer::load(&compact_file)?)
            } else {
                let mut tok = Tokenizer::from_file(&tokenizer_file).map_err(|e| e.to_string())?;
                tok.with_truncation(Some(TruncationParams {
                    max_length: TOKENS,
                    ..Default::default()
                }))
                .map_err(|e| e.to_string())?;
                tok.with_padding(Some(PaddingParams::default()));
                Tokens::Legacy(tok)
            };
            let session = Session::builder()
                .map_err(|e| e.to_string())?
                .with_intra_threads(threads)
                .map_err(|e| e.to_string())?
                .with_inter_threads(1)
                .map_err(|e| e.to_string())?
                .with_memory_pattern(false)
                .map_err(|e| e.to_string())?
                .with_execution_providers([
                    ort::execution_providers::CPUExecutionProvider::default()
                        .with_arena_allocator(false)
                        .build(),
                ])
                .map_err(|e| e.to_string())?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|e| e.to_string())?
                .with_config_entry("session.inter_op.allow_spinning", "0")
                .map_err(|e| e.to_string())?
                .commit_from_file(&model)
                .map_err(|e| e.to_string())?;
            let wanted = session.inputs.iter().map(|i| i.name.clone()).collect();
            Ok(Librarian {
                tokenizer,
                session,
                wanted,
            })
        })())
    }

    pub fn scores(&mut self, question: &str, texts: &[String]) -> Result<Vec<f32>, String> {
        texts
            .iter()
            .map(|t| {
                self.logits(question, t)
                    .and_then(|r| r.first().copied().ok_or("EMPTY_LOGITS".into()))
            })
            .collect()
    }
    pub fn save_scores(&mut self, first: &str, second: &str) -> Result<Vec<f32>, String> {
        let logits = self.logits(first, second)?;
        if logits.len() != 5 {
            return Err("LIBRARIAN_SAVE_REQUIRES_ROUND3_FIVE_LOGITS".into());
        }
        Ok(logits[1..].to_vec())
    }
    pub fn logits(&mut self, first: &str, second: &str) -> Result<Vec<f32>, String> {
        let (ids, mask, types) = match &self.tokenizer {
            Tokens::Compact(tok) => {
                let (a, b) = crate::librarian_units::prepared_pair(first, second, tok, TOKENS)?;
                let ids = tok.pair(&a, &b, TOKENS)?;
                let n = ids.len();
                (
                    ids.into_iter().map(i64::from).collect::<Vec<_>>(),
                    vec![1i64; n],
                    vec![0i64; n],
                )
            }
            Tokens::Legacy(tok) => {
                let e = tok
                    .encode((first, second), true)
                    .map_err(|e| e.to_string())?;
                (
                    e.get_ids().iter().map(|&x| x as i64).collect(),
                    e.get_attention_mask().iter().map(|&x| x as i64).collect(),
                    e.get_type_ids().iter().map(|&x| x as i64).collect(),
                )
            }
        };
        let (rows, cols) = (1, ids.len());
        let mut feed = Vec::new();
        if self.wanted.iter().any(|n| n == "input_ids") {
            feed.push((
                "input_ids",
                Tensor::from_array(([rows, cols], ids))
                    .map_err(|e| e.to_string())?
                    .into_dyn(),
            ));
        }
        if self.wanted.iter().any(|n| n == "attention_mask") {
            feed.push((
                "attention_mask",
                Tensor::from_array(([rows, cols], mask))
                    .map_err(|e| e.to_string())?
                    .into_dyn(),
            ));
        }
        if self.wanted.iter().any(|n| n == "token_type_ids") {
            feed.push((
                "token_type_ids",
                Tensor::from_array(([rows, cols], types))
                    .map_err(|e| e.to_string())?
                    .into_dyn(),
            ));
        }
        let outputs = self.session.run(feed).map_err(|e| e.to_string())?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        Ok(data.to_vec())
    }
}

/// text_of: date, who, what; the excerpt search found, not the turn's start
pub fn text_of(turn: &Value) -> String {
    if let Some(text) = turn["librarian_text"].as_str() {
        return text.into();
    }
    let body = [turn.get("content"), turn.get("full")]
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .find(|s| !s.is_empty())
        .unwrap_or("");
    let date: String = turn["happened_at"]
        .as_str()
        .unwrap_or("")
        .chars()
        .take(10)
        .collect();
    let role = turn["role"].as_str().unwrap_or("user");
    format!("[{date}] {role}: {body}")
        .chars()
        .take(CHARS)
        .collect()
}

/// reorder: the first TOP in the librarian's order, the rest as they were; no scores, no change
pub fn reorder(turns: Vec<Value>, scores: Option<Vec<f32>>) -> Vec<Value> {
    let top = turns.len().min(TOP);
    match scores {
        Some(found) if top >= 2 && found.len() == top => {
            let mut order: Vec<usize> = (0..top).collect();
            order.sort_by(|&a, &b| found[b].total_cmp(&found[a])); // stable, as sorted(key=-score)
            let mut out: Vec<Value> = order.iter().map(|&i| turns[i].clone()).collect();
            out.extend(turns[top..].iter().cloned());
            out
        }
        _ => turns,
    }
}
