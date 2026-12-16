use ort::execution_providers::CPUExecutionProvider;
use ort::session::Session;
use ort::value::Tensor;
use std::sync::Arc;
use tokenizers::{PaddingParams, Tokenizer, TruncationParams};

/// local_embedder.PREFIXES: (question, stored text) for the models trained with a marker
pub fn prefixes(model: &str) -> (&'static str, &'static str) {
    if model.starts_with("intfloat/multilingual-e5") {
        ("query: ", "passage: ")
    } else if model.starts_with("onnx-community/embeddinggemma") {
        ("task: search result | query: ", "title: none | text: ")
    } else if model.starts_with("Snowflake/snowflake-arctic-embed") {
        (
            "Represent this sentence for searching relevant passages: ",
            "",
        )
    } else {
        ("", "")
    }
}

/// local_embedder.CLS_POOLED: the first token's state, not the mean
fn cls_pooled(model: &str) -> bool {
    model.starts_with("Snowflake/snowflake-arctic-embed")
}

pub struct Embedder {
    tokenizer: Arc<Tokenizer>,
    session: Session,
    model: String,
    model_file: String,
}
pub struct UnitSpec {
    tokenizer: Arc<Tokenizer>,
    model: String,
    model_file: String,
}
impl UnitSpec {
    pub fn load(&self) -> Result<Embedder, String> {
        Embedder::from_tokenizer(self.tokenizer.clone(), &self.model_file, &self.model, 1)
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl Embedder {
    pub fn load(tokenizer_file: &str, model_file: &str, model: &str) -> Result<Self, String> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() / 2)
            .unwrap_or(1)
            .max(1);
        Self::load_with_threads(tokenizer_file, model_file, model, threads)
    }
    pub fn load_with_threads(
        tokenizer_file: &str,
        model_file: &str,
        model: &str,
        threads: usize,
    ) -> Result<Self, String> {
        let mut tokenizer = Tokenizer::from_file(tokenizer_file).map_err(err)?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 256,
                ..Default::default()
            }))
            .map_err(err)?;
        tokenizer.with_padding(Some(PaddingParams::default()));
        Self::from_tokenizer(Arc::new(tokenizer), model_file, model, threads)
    }
    fn from_tokenizer(
        tokenizer: Arc<Tokenizer>,
        model_file: &str,
        model: &str,
        threads: usize,
    ) -> Result<Self, String> {
        // as Python sets it up: it runs beside the user's work all day, so no arena keeping a
        // batch's peak and no spinning threads between calls
        let session = Session::builder()
            .map_err(err)?
            .with_execution_providers([CPUExecutionProvider::default()
                .with_arena_allocator(false)
                .build()])
            .map_err(err)?
            .with_memory_pattern(false)
            .map_err(err)?
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(err)?
            .with_config_entry("session.inter_op.allow_spinning", "0")
            .map_err(err)?
            .with_intra_threads(threads)
            .map_err(err)?
            .commit_from_file(model_file)
            .map_err(err)?;
        Ok(Embedder {
            tokenizer,
            session,
            model: model.to_string(),
            model_file: model_file.into(),
        })
    }
    pub fn unit_spec(&self) -> UnitSpec {
        UnitSpec {
            tokenizer: self.tokenizer.clone(),
            model: self.model.clone(),
            model_file: self.model_file.clone(),
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Unit vectors, as LocalEmbedder._encode.
    pub fn encode(&mut self, texts: &[&str], query: bool) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let (q, p) = prefixes(&self.model);
        let marked: Vec<String> = texts
            .iter()
            .map(|t| format!("{}{}", if query { q } else { p }, t))
            .collect();
        let encoded = self.tokenizer.encode_batch(marked, true).map_err(err)?;
        let (rows, cols) = (
            encoded.len(),
            encoded.first().map_or(0, |e| e.get_ids().len()),
        );
        let ids: Vec<i64> = encoded
            .iter()
            .flat_map(|e| e.get_ids().iter().map(|&x| x as i64))
            .collect();
        let mask: Vec<i64> = encoded
            .iter()
            .flat_map(|e| e.get_attention_mask().iter().map(|&x| x as i64))
            .collect();
        let names: Vec<String> = self.session.inputs.iter().map(|i| i.name.clone()).collect();
        let mut feed = vec![
            (
                "input_ids".to_string(),
                Tensor::from_array(([rows, cols], ids))
                    .map_err(err)?
                    .into_dyn(),
            ),
            (
                "attention_mask".to_string(),
                Tensor::from_array(([rows, cols], mask.clone()))
                    .map_err(err)?
                    .into_dyn(),
            ),
        ];
        if names.iter().any(|n| n == "token_type_ids") {
            feed.push((
                "token_type_ids".to_string(),
                Tensor::from_array(([rows, cols], vec![0i64; rows * cols]))
                    .map_err(err)?
                    .into_dyn(),
            ));
        }
        let cls = cls_pooled(&self.model);
        let outputs = self.session.run(feed).map_err(err)?;
        let pooled_output = outputs.get("sentence_embedding");
        let (shape, data) = match pooled_output {
            Some(v) => v.try_extract_tensor::<f32>().map_err(err)?,
            None => outputs[0].try_extract_tensor::<f32>().map_err(err)?,
        };
        let mut pooled: Vec<Vec<f32>> = if pooled_output.is_some() || shape.len() == 2 {
            // the export pools (and projects) itself
            let dim = *shape.last().ok_or("no output shape")? as usize;
            data.chunks(dim.max(1)).map(|c| c.to_vec()).collect()
        } else if shape.len() == 3 {
            let (len, dim) = (shape[1] as usize, shape[2] as usize);
            (0..rows)
                .map(|r| {
                    if cls {
                        return data[r * len * dim..r * len * dim + dim].to_vec();
                    }
                    // the mean over the real tokens
                    let mut sum = vec![0f32; dim];
                    let mut count = 0f32;
                    for t in 0..len {
                        if mask[r * cols + t] == 1 {
                            count += 1.0;
                            for d in 0..dim {
                                sum[d] += data[(r * len + t) * dim + d];
                            }
                        }
                    }
                    sum.iter().map(|x| x / count.max(1e-9)).collect()
                })
                .collect()
        } else {
            return Err(format!("unexpected output shape {shape:?}"));
        };
        for v in pooled.iter_mut() {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            v.iter_mut().for_each(|x| *x /= norm);
        }
        Ok(pooled)
    }
}
