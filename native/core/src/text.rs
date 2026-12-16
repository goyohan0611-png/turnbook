//! Words as Python's search reads them (conversation_memory.search_terms, mcp_server.words_of).
//!

use std::collections::HashSet;

/// Korean particles, longest first (ties in code-point order, as Python's sorted() left them)
pub fn josa() -> Vec<&'static str> {
    let mut list: Vec<&str> = "은 는 을 를 에 의 도 로 와 과 랑 만 이 가 께 에서 에게 한테 까지 \
        부터 으로 이랑 처럼 보다 이나 하고 에선 에는 으로는 로는 이라도 라도"
        .split_whitespace().collect();
    list.sort();
    list.sort_by_key(|j| std::cmp::Reverse(j.chars().count()));
    list
}

pub const STOPWORDS: &[&str] = &[
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "and", "or", "but", "is", "are", "was",
    "were", "be", "been", "do", "does", "did", "what", "when", "where", "who", "whom", "which",
    "why", "how", "that", "this", "with", "from", "by", "as", "it", "its", "his", "her", "their",
    "they", "them", "he", "she", "you", "your", "i", "my", "me", "we", "our", "has", "have", "had",
    "not", "no", "yes", "would", "could", "should", "will", "can", "about", "after", "before",
    "during", "into", "than", "then", "there", "so",
];

/// str.casefold(): full Unicode case folding ("ß" -> "ss"), not to_lowercase
pub fn casefold(text: &str) -> String {
    caseless::default_case_fold_str(text)
}

/// Python's `[^\W_]`: str.isalnum(), a letter (L*) or a number (N*); not the combining marks
/// Rust's is_alphanumeric() counts as letters (Devanagari vowel signs: "किताब")
pub(crate) fn word_char(c: char) -> bool {
    use unicode_general_category::{get_general_category, GeneralCategory as G};
    c.is_ascii_alphanumeric() || (!c.is_ascii() && matches!(get_general_category(c),
        G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter
        | G::OtherLetter | G::DecimalNumber | G::LetterNumber | G::OtherNumber))
}

/// re.findall(r"[^\W_]+", text)
pub fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if word_char(c) {
            current.push(c);
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn hangul(c: char) -> bool {
    ('가'..='힣').contains(&c)
}

/// re.findall(r"[가-힣]+|[^가-힣]+", word)
fn runs(word: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut last: Option<bool> = None;
    for c in word.chars() {
        let kind = hangul(c);
        if last == Some(kind) {
            out.last_mut().unwrap().push(c);
        } else {
            out.push(c.to_string());
            last = Some(kind);
        }
    }
    out
}

/// search_terms: "Caroline은" -> "caroline", "모임에" -> "모임", "콩이" stays
pub fn search_terms(query: &str) -> Vec<String> {
    let particles = josa();
    let mut terms: Vec<String> = Vec::new();
    for word in words(&casefold(query)) {
        for mut run in runs(&word) {
            if run.chars().all(hangul) {
                if particles.contains(&run.as_str()) && run != word {
                    continue;
                }
                for j in &particles {
                    if run.ends_with(j) && run.chars().count() - j.chars().count() >= 2 {
                        run.truncate(run.len() - j.len());
                        break;
                    }
                }
            }
            if run.chars().count() >= 2 && !terms.contains(&run) {
                terms.push(run);
            }
        }
    }
    terms
}

/// words_of: the turn's words of two letters or more, stopwords left out
pub fn words_of(text: &str) -> HashSet<String> {
    words(&casefold(text))
        .into_iter()
        .filter(|w| w.chars().count() >= 2 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}
