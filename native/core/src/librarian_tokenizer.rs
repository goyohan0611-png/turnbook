//! XLM-R IDs and special tokens, matching the original SentencePiece Python path.
use sentencepiece_rs::SentencePieceProcessor;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};

pub struct CompactTokenizer {
    sp: Arc<SentencePieceProcessor>,
    mask: u32,
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
impl CompactTokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        type Models = std::collections::HashMap<std::path::PathBuf, Weak<SentencePieceProcessor>>;
        static MODELS: OnceLock<Mutex<Models>> = OnceLock::new();
        let mut cache = MODELS
            .get_or_init(|| Mutex::new(Models::new()))
            .lock()
            .map_err(err)?;
        let key = std::fs::canonicalize(path).map_err(err)?;
        let sp = if let Some(sp) = cache.get(&key).and_then(Weak::upgrade) {
            sp
        } else {
            let sp = Arc::new(SentencePieceProcessor::open(path).map_err(err)?);
            cache.insert(key, Arc::downgrade(&sp));
            sp
        };
        let mask = sp.model().vocab_size() as u32 + 1;
        Ok(Self { sp, mask })
    }
    pub fn pieces(&self, text: &str) -> Result<Vec<u32>, String> {
        let specials = [
            ("<s>", 0),
            ("<pad>", 1),
            ("</s>", 2),
            ("<unk>", 3),
            ("<mask>", self.mask),
        ];
        let mut rest = text;
        let mut result = Vec::new();
        loop {
            let found = specials
                .iter()
                .filter_map(|(s, id)| rest.find(s).map(|at| (at, *s, *id)))
                .min_by_key(|x| x.0);
            let (at, s, id) = found.unwrap_or((rest.len(), "", 0));
            let piece = if s == "<mask>" {
                rest[..at].trim_end_matches(|c: char| {
                    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
                })
            } else {
                &rest[..at]
            };
            result.extend(
                self.sp
                    .encode_to_ids(piece)
                    .map_err(err)?
                    .into_iter()
                    .map(|i| if i == 0 { 3 } else { i as u32 + 1 }),
            );
            if s.is_empty() {
                break;
            }
            result.push(id);
            rest = &rest[at + s.len()..];
        }
        Ok(result)
    }
    pub fn pair(&self, a: &str, b: &str, maximum: usize) -> Result<Vec<u32>, String> {
        let (mut a, mut b) = (self.pieces(a)?, self.pieces(b)?);
        while a.len() + b.len() > maximum.saturating_sub(4) {
            if a.len() > b.len() {
                a.pop();
            } else {
                b.pop();
            }
        }
        let mut ids = vec![0];
        ids.extend(a);
        ids.extend([2, 2]);
        ids.extend(b);
        ids.push(2);
        Ok(ids)
    }
}
