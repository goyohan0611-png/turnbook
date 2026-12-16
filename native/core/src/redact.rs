//! conversation_memory._redact. Patterns are a checked-in snapshot, parity-checked by
//! rust_write_check.py. Regex failure is a preflight refusal, never a partial write.
use fancy_regex::Regex;
use serde_json::Value;
use std::sync::OnceLock;

#[path = "../../src/private.rs"]
mod private;
pub use private::strip_private;

fn regex(p: &str) -> Result<Regex, String> {
    Regex::new(&crate::python_regex::pattern(p)).map_err(|e| e.to_string())
}
fn replace(
    text: &str,
    re: &Regex,
    mut f: impl FnMut(&fancy_regex::Captures) -> String,
) -> Option<String> {
    let mut out = String::new();
    let mut start = 0;
    for caps in re.captures_iter(text) {
        let caps = caps.ok()?;
        let m = caps.get(0)?;
        out.push_str(&text[start..m.start()]);
        out.push_str(&f(&caps));
        start = m.end();
    }
    out.push_str(&text[start..]);
    Some(out)
}
pub(crate) fn random(token: &str) -> bool {
    if regex(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
        .unwrap()
        .is_match(token)
        .unwrap_or(false)
    {
        return false;
    }
    let core = token.replace(['_', '-'], "");
    if core.len() < 18
        || core.chars().all(|c| c.is_ascii_hexdigit())
        || !core.chars().any(|c| c.is_ascii_uppercase())
        || !core.chars().any(|c| c.is_ascii_lowercase())
        || core.chars().filter(|c| c.is_ascii_digit()).count() < 2
    {
        return false;
    }
    let words: Vec<_> = regex(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
        .unwrap()
        .find_iter(&core)
        .filter_map(Result::ok)
        .collect();
    if !words.is_empty()
        && words.iter().map(|m| m.as_str().len()).sum::<usize>() as f64 / words.len() as f64 >= 3.0
    {
        return false;
    }
    let mut counts = std::collections::HashMap::new();
    for c in core.chars() {
        *counts.entry(c).or_insert(0usize) += 1;
    }
    -counts
        .values()
        .map(|n| {
            let p = *n as f64 / core.len() as f64;
            p * p.log2()
        })
        .sum::<f64>()
        >= 3.7
}
pub fn clean(text: &str, mask: bool) -> Option<String> {
    redact(text, mask, false).map(|(text, _)| text)
}

/// The capture reader needs both the masked text and Python's count (including a
/// single count for any private-block removal), and documents preserve whitespace.
pub fn redact(text: &str, mask: bool, preserve_source: bool) -> Option<(String, i64)> {
    if text.contains(crate::json_compat::SURROGATE){return None;}
    let public = private::strip_private(text);
    let mut count = i64::from(public != text);
    static BLOCKS: OnceLock<Regex> = OnceLock::new();
    let blocks = BLOCKS.get_or_init(||regex(r"(?s)<(environment_context|recommended_plugins|in-app-browser-context|heartbeat|external_codex_apps_[a-z_]+)\b[^>]*>.*?</\1>").unwrap());
    let mut cleaned = public;
    if !preserve_source {
        cleaned = replace(&cleaned, &blocks, |_| String::new())?;
        cleaned = replace(
            &cleaned,
            &regex(
                r"(?s)(?:#\s*AGENTS\.md instructions[^\n]*\s*)?<INSTRUCTIONS>.*?</INSTRUCTIONS>",
            )
            .ok()?,
            |_| String::new(),
        )?;
    }
    if mask {
        static PATTERNS: OnceLock<Vec<(Regex, String)>> = OnceLock::new();
        let patterns = PATTERNS.get_or_init(|| {
            let raw: Vec<(String, String)> =
                serde_json::from_str(include_str!("secret_patterns.json")).unwrap();
            raw.into_iter()
                .map(|(p, r)| (regex(&p).unwrap(), r))
                .collect()
        });
        for (pattern, replacement) in patterns {
            let before = cleaned.matches("[REDACTED").count();
            cleaned = replace(&cleaned, pattern, |c| {
                if replacement == "LUHN" {
                    let text = c.get(0).unwrap().as_str();
                    let digits: Vec<u32> = text.chars().filter_map(crate::python_regex::decimal).collect();
                    let total: u32 = digits
                        .iter()
                        .rev()
                        .enumerate()
                        .map(|(i, d)| {
                            if i % 2 == 0 {
                                *d
                            } else if *d > 4 {
                                d * 2 - 9
                            } else {
                                d * 2
                            }
                        })
                        .sum();
                    return if (13..=19).contains(&digits.len()) && total % 10 == 0 {
                        "[REDACTED_CARD]".into()
                    } else {
                        text.into()
                    };
                }
                let mut out = replacement.clone();
                for i in (1..=9).rev() {
                    out = out.replace(&format!("\\{i}"), c.get(i).map_or("", |m| m.as_str()));
                }
                out
            })?;
            count += cleaned.matches("[REDACTED").count() as i64 - before as i64;
        }
        let mut found = 0;
        cleaned = replace(
            &cleaned,
            &regex(r"(?<![A-Za-z0-9_\-])[A-Za-z0-9_\-]{20,}(?![A-Za-z0-9_\-])").ok()?,
            |c| {
                let s = c.get(0).unwrap().as_str();
                if random(s) {
                    found += 1;
                    "[REDACTED_SECRET]".into()
                } else {
                    s.into()
                }
            },
        )?;
        count += found;
    }
    Some((
        if preserve_source {
            cleaned
        } else {
            crate::meaning::py_strip(&cleaned).to_string()
        },
        count,
    ))
}
pub fn masked(value: &Value, mask: bool) -> Option<Value> {
    Some(match value {
        Value::String(s) => Value::String(clean(s, mask)?),
        Value::Array(a) => Value::Array(a.iter().map(|v| masked(v, mask)).collect::<Option<_>>()?),
        Value::Object(a) => {
            static CREDENTIAL: OnceLock<Regex> = OnceLock::new();
            let credential = CREDENTIAL.get_or_init(||regex(r"(?i)^[\w-]*(?:password|passwd|pwd|secret|token|api[_ -]?key|access[_ -]?key|private[_ -]?key|authorization)$").unwrap());
            let mut out = serde_json::Map::new();
            for (k, v) in a {
                clean(k, mask)?;
                out.insert(
                    k.clone(),
                    if v.as_str().map_or(false, |s| !s.is_empty()) && credential.is_match(k).ok()? {
                        Value::String("[REDACTED]".into())
                    } else {
                        masked(v, mask)?
                    },
                );
            }
            Value::Object(out)
        }
        _ => value.clone(),
    })
}
