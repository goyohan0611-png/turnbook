//! Search by meaning, as mcp_server.semantic_turns: every turn cut in 500-character pieces
//! (warmup.turn_pieces), each piece's vector from the cache Python keeps beside the store
//! (vector_cache.py: index.json + float32 rows, held as float16 in memory), one cosine per
//! piece, the best piece per turn.

use rusqlite::Connection;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const PIECE: usize = 500;

/// Python's str.strip(): whitespace as str.isspace() has it (Rust's trim lacks \x1c-\x1f)
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// (offset in characters, piece), the blank ones left out
pub fn turn_pieces(text: &str) -> Vec<(usize, String)> {
    let chars: Vec<char> = text.chars().collect();
    (0..chars.len())
        .step_by(PIECE)
        .map(|start| (start, chars[start..(start + PIECE).min(chars.len())].iter().collect::<String>()))
        .filter(|(_, piece)| !py_strip(piece).is_empty())
        .collect()
}

/// LocalEmbedder._key: sha256(model NUL text), the text stripped and cut to 2,000 characters
pub fn key(model: &str, text: &str) -> String {
    let text: String = py_strip(text).chars().take(2000).collect();
    hex::encode(Sha256::digest(format!("{model}\0{text}").as_bytes()))
}

/// default_embedder's cache folder: <store>.semantic-embed-<name>.vec beside the store
pub fn cache_dir(db: &Path, model: &str) -> PathBuf {
    let base = model.split('@').next().unwrap_or(model);
    // local_embedder.default_embedder: the multilingual preset's cache has its own short name
    let name = if model == "sentence-transformers/paraphrase-multilingual-mpnet-base-v2@onnx/model_quint8_avx2.onnx" {
        "mpnet8"
    } else {
        base.rsplit('/').next().unwrap_or(base)
    };
    let stem = db.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    db.with_file_name(format!("{stem}.semantic-embed-{name}.vec"))
}

pub struct Cache {
    pub dim: usize,
    keys: HashMap<String, usize>,
    rows: Vec<f32>,  // rounded through float16, as Python holds them
    norms: Vec<f64>, // per row, once: not per question
}

/// float32 -> float16 -> float32, as VectorCache keeps a vector
pub fn round16(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

impl Cache {
    pub fn empty() -> Cache {
        Cache { dim: 0, keys: HashMap::new(), rows: vec![], norms: vec![] }
    }

    pub fn load(dir: &Path) -> Result<Cache, String> {
        let text = std::fs::read_to_string(dir.join("index.json")).map_err(|e| e.to_string())?;
        let meta: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let dim = meta["dim"].as_u64().unwrap_or(0) as usize;
        let keys: HashMap<String, usize> = meta["keys"]
            .as_object()
            .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_u64()? as usize))).collect())
            .unwrap_or_default();
        let count = keys.values().max().map_or(0, |m| m + 1) * dim;
        let blob = dir.join(meta["blob"].as_str().unwrap_or("vectors.f32"));
        let mut file = std::fs::File::open(&blob).map_err(|e| e.to_string())?.take(count as u64 * 4);
        // a chunk at a time: never the whole blob and its copy at once
        let mut rows = Vec::with_capacity(count);
        let mut chunk = vec![0u8; 1 << 22];
        loop {
            let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            let whole = n - n % 4;
            rows.extend(chunk[..whole].chunks_exact(4)
                .map(|b| round16(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))));
            if whole < n {                               // a read ended inside a float
                let mut rest = chunk[whole..n].to_vec();
                while rest.len() < 4 {
                    let mut one = [0u8; 1];
                    if file.read(&mut one).map_err(|e| e.to_string())? == 0 {
                        break;
                    }
                    rest.push(one[0]);
                }
                if rest.len() == 4 {
                    rows.push(round16(f32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]])));
                }
            }
        }
        if rows.len() < count {
            return Err("index ahead of its blob".into()); // never pair keys with wrong rows
        }
        let norms = if dim == 0 { vec![] } else {
            rows.chunks_exact(dim).map(|r| r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt())
                .collect()
        };
        Ok(Cache { dim, keys, rows, norms })
    }

    pub fn get(&self, key: &str) -> Option<&[f32]> {
        let row = *self.keys.get(key)?;
        self.rows.get(row * self.dim..(row + 1) * self.dim)
    }

    fn norm(&self, key: &str) -> Option<f64> {
        self.norms.get(*self.keys.get(key)?).copied()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.keys.contains_key(key)
    }

    /// A vector embedded here (a turn newer than the cache Python wrote), in memory only:
    /// Python's capture service writes it to the file on its next pass.
    pub fn insert(&mut self, key: String, vector: &[f32]) {
        if self.keys.contains_key(&key) || (self.dim != 0 && vector.len() != self.dim) {
            return;
        }
        self.dim = vector.len();
        let rounded: Vec<f32> = vector.iter().map(|&x| round16(x)).collect();
        self.norms.push(rounded.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt());
        self.keys.insert(key, self.rows.len() / self.dim);
        self.rows.extend(rounded);
    }
}

pub struct Piece {
    pub revision: i64,
    pub turn_id: String,
    pub start: usize,
    pub user: bool,
    pub scope: String,
    pub time: String,
    pub key: String,
}

/// packing.unpack: zlib when content_z is set
pub fn unpack(plain: Option<String>, packed: Option<Vec<u8>>) -> String {
    match packed {
        Some(bytes) => {
            let mut out = String::new();
            let _ = flate2::read::ZlibDecoder::new(&bytes[..]).read_to_string(&mut out);
            out
        }
        None => plain.unwrap_or_default(),
    }
}

/// Every piece of every turn, in revision order (PieceIndex.sync)
pub fn pieces(db: &Connection, model: &str) -> rusqlite::Result<Vec<Piece>> {
    pieces_after(db, model, 0).map(|(p, _)| p)
}

/// The pieces of the turns after `revision`, and how many turns that was
pub fn pieces_after(db: &Connection, model: &str, revision: i64)
    -> rusqlite::Result<(Vec<Piece>, usize)> {
    let mut query = db.prepare(
        "SELECT revision,turn_id,role,scope,happened_at,content_redacted,content_z \
         FROM conversation_turns WHERE revision>?1 ORDER BY revision",
    )?;
    let mut out = Vec::new();
    let mut turns = 0;
    let mut rows = query.query([revision])?;
    while let Some(row) = rows.next()? {
        let (revision, turn_id, role, scope, time): (i64, String, String, String, String) =
            (row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?);
        let text = unpack(row.get(5)?, row.get(6)?);
        turns += 1;
        let user = role == "user" || role == "document"; // documents are searched as the user's
        for (start, piece) in turn_pieces(&text) {
            out.push(Piece {
                revision,
                turn_id: turn_id.clone(),
                start,
                user,
                scope: scope.clone(),
                time: time.clone(),
                key: key(model, &piece),
            });
        }
    }
    Ok((out, turns))
}

pub struct Filter<'a> {
    pub about_assistant: bool,
    pub scopes: &'a [String],
    pub since: Option<&'a str>,
    pub until: Option<&'a str>,
}

impl Filter<'_> {
    /// PieceIndex.wanted: whether this question searches that piece
    pub fn wants(&self, p: &Piece) -> bool {
        (self.about_assistant || p.user)
            && (self.scopes.is_empty() || self.scopes.iter().any(|s| *s == p.scope))
            && self.since.map_or(true, |s| p.time.as_str() >= s)
            && self.until.map_or(true, |u| p.time.as_str() < u)
    }
}

/// (turn id, similarity, piece start) best first, at most `limit` turns
pub fn search(pieces: &[Piece], cache: &Cache, question: &[f32], filter: &Filter, limit: usize)
    -> Vec<(String, f64, usize)> {
    let qnorm = question.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    let mut scored: Vec<(f64, i64, usize, &str)> = pieces
        .iter()
        .filter(|p| filter.wants(p))
        .filter_map(|p| {
            let v = cache.get(&p.key)?;
            let dot = v.iter().zip(question).map(|(a, b)| a * b).sum::<f32>() as f64;
            let norm = cache.norm(&p.key)? * qnorm;
            let score = if norm > 0.0 { dot / norm } else { 0.0 };
            // a damaged vector (inf, NaN) never ranks: Python's NaN fails every floor too
            score.is_finite().then_some((score, p.revision, p.start, p.turn_id.as_str()))
        })
        .collect();
    // best score first; ties: the earlier turn, then the earlier piece
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (score, _, start, turn_id) in scored {
        if seen.insert(turn_id) {
            out.push((turn_id.to_string(), score, start));
            if out.len() == limit {
                break;
            }
        }
    }
    out
}
