//! `<private>...</private>` left out before anything is written (src/turnbook/privacy.py,
//! the same rules): nested blocks, an unclosed block's remainder; a tag written as code
//! (`<private>` or inside a ``` block) is talk about the feature, not a tag. A newline stands
//! where a block was, so removal cannot join words into a different fact.

use regex::Regex;
use std::sync::OnceLock;

fn tag() -> &'static Regex {
    static TAG: OnceLock<Regex> = OnceLock::new();
    // Python IGNORECASE also folds dotted/dotless I; its \s includes the four
    // ASCII information separators. Keep the hook and capture parser identical.
    TAG.get_or_init(|| Regex::new(r"(?i)</?pr[iİı]vate[\s\x1c-\x1f]*>").unwrap())
}

fn code() -> &'static Regex {
    static CODE: OnceLock<Regex> = OnceLock::new();
    CODE.get_or_init(|| Regex::new(r"(?s)```.*?```|`[^`\n]+`").unwrap())
}

pub fn strip_private(text: &str) -> String {
    let spans: Vec<(usize, usize)> = code().find_iter(text).map(|m| (m.start(), m.end())).collect();
    let mut parts: Vec<&str> = Vec::new();
    let (mut depth, mut start) = (0usize, 0usize);
    for found in tag().find_iter(text) {
        if spans.iter().any(|&(a, b)| a <= found.start() && found.start() < b) {
            continue;
        }
        let closing = found.as_str().starts_with("</");
        if depth == 0 {
            parts.push(&text[start..found.start()]);
        }
        if closing {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                start = found.end();
            }
        } else {
            if depth == 0 {
                if let Some(last) = parts.last() {
                    if !last.is_empty() && !last.ends_with('\n') {
                        parts.push("\n");
                    }
                }
            }
            depth += 1;
        }
    }
    if depth == 0 {
        parts.push(&text[start..]);
    }
    parts.concat()
}

#[cfg(test)]
mod tests {
    use super::strip_private;

    #[test]
    fn same_as_python() {
        assert_eq!(strip_private("a <private>secret</private> b"), "a \n b");
        assert_eq!(strip_private("keep <private>x <private>y</private> z</private> end"),
                   "keep \n end");
        assert_eq!(strip_private("before <private>never closed"), "before \n");
        assert_eq!(strip_private("use `<private>` to hide"), "use `<private>` to hide");
        assert_eq!(strip_private("```\n<private>\n```\nshown"), "```\n<private>\n```\nshown");
        assert_eq!(strip_private("<PRIVATE >all</private >"), "");
    }
}
