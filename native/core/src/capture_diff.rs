//! difflib.SequenceMatcher (autojunk=True), opcodes and unified_diff for code snapshots.
use std::collections::HashMap;

pub fn lines(s: &str, keep: bool) -> Vec<String> {
    let mut out = vec![];
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if "\n\r\u{b}\u{c}\u{1c}\u{1d}\u{1e}\u{85}\u{2028}\u{2029}".contains(c) {
            let mut end = i + c.len_utf8();
            if c == '\r' && chars.peek().map(|(_, c)| *c) == Some('\n') {
                end = chars.next().unwrap().0 + 1;
            }
            out.push(s[start..if keep { end } else { i }].into());
            start = end;
        }
    }
    if start < s.len() {
        out.push(s[start..].into());
    }
    out
}

#[derive(Clone, Copy)]
pub struct Op {
    pub tag: &'static str,
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub d: usize,
}

pub fn opcodes(a: &[String], b: &[String]) -> Vec<Op> {
    let mut index: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, s) in b.iter().enumerate() {
        index.entry(s).or_default().push(i);
    }
    if b.len() >= 200 {
        index.retain(|_, v| v.len() <= b.len() / 100 + 1);
    }
    let mut todo = vec![(0, a.len(), 0, b.len())];
    let mut blocks = vec![];
    while let Some((lo, hi, blo, bhi)) = todo.pop() {
        let (mut ai, mut bj, mut size) = (lo, blo, 0);
        let mut last: HashMap<usize, usize> = HashMap::new();
        for i in lo..hi {
            let mut next = HashMap::new();
            for &j in index.get(a[i].as_str()).into_iter().flatten() {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let n = if j == 0 {
                    1
                } else {
                    last.get(&(j - 1)).copied().unwrap_or(0) + 1
                };
                next.insert(j, n);
                if n > size {
                    ai = i + 1 - n;
                    bj = j + 1 - n;
                    size = n;
                }
            }
            last = next;
        }
        while ai > lo && bj > blo && a[ai - 1] == b[bj - 1] {
            ai -= 1;
            bj -= 1;
            size += 1;
        }
        while ai + size < hi && bj + size < bhi && a[ai + size] == b[bj + size] {
            size += 1;
        }
        if size > 0 {
            blocks.push((ai, bj, size));
            if lo < ai && blo < bj {
                todo.push((lo, ai, blo, bj));
            }
            if ai + size < hi && bj + size < bhi {
                todo.push((ai + size, hi, bj + size, bhi));
            }
        }
    }
    blocks.sort();
    let mut merged: Vec<(usize, usize, usize)> = vec![];
    for (ai, bj, n) in blocks {
        if let Some((x, y, z)) = merged.last_mut() {
            if *x + *z == ai && *y + *z == bj {
                *z += n;
                continue;
            }
        }
        merged.push((ai, bj, n));
    }
    merged.push((a.len(), b.len(), 0));
    let (mut i, mut j) = (0, 0);
    let mut out = vec![];
    for (ai, bj, n) in merged {
        let tag = if i < ai && j < bj {
            "replace"
        } else if i < ai {
            "delete"
        } else {
            "insert"
        };
        if i < ai || j < bj {
            out.push(Op {
                tag,
                a: i,
                b: ai,
                c: j,
                d: bj,
            });
        }
        if n > 0 {
            out.push(Op {
                tag: "equal",
                a: ai,
                b: ai + n,
                c: bj,
                d: bj + n,
            });
        }
        i = ai + n;
        j = bj + n;
    }
    out
}

fn range(start: usize, stop: usize) -> String {
    match stop - start {
        0 => format!("{start},0"),
        1 => (start + 1).to_string(),
        n => format!("{},{n}", start + 1),
    }
}
pub fn unified(path: &str, before: &str, after: &str) -> String {
    let (a, b) = (lines(before, true), lines(after, true));
    let mut ops = opcodes(&a, &b);
    if ops.is_empty() {
        return String::new();
    }
    if ops[0].tag == "equal" {
        ops[0].a = ops[0].b.saturating_sub(3);
        ops[0].c = ops[0].d.saturating_sub(3);
    }
    let n = ops.len() - 1;
    if ops[n].tag == "equal" {
        ops[n].b = (ops[n].a + 3).min(ops[n].b);
        ops[n].d = (ops[n].c + 3).min(ops[n].d);
    }
    let mut groups = vec![];
    let mut group = vec![];
    for mut op in ops {
        if op.tag == "equal" && op.b - op.a > 6 {
            group.push(Op {
                b: op.a + 3,
                d: op.c + 3,
                ..op
            });
            groups.push(std::mem::take(&mut group));
            op.a = op.b - 3;
            op.c = op.d - 3;
        }
        group.push(op);
    }
    if !(group.is_empty() || group.len() == 1 && group[0].tag == "equal") {
        groups.push(group);
    }
    if groups.is_empty() {
        return String::new();
    }
    let mut out = format!("--- a/{path}\n+++ b/{path}\n");
    for g in groups {
        let (f, l) = (g[0], g[g.len() - 1]);
        out += &format!("@@ -{} +{} @@\n", range(f.a, l.b), range(f.c, l.d));
        for o in g {
            if o.tag == "equal" {
                for s in &a[o.a..o.b] {
                    out += " ";
                    out += s;
                }
            }
            if o.tag == "replace" || o.tag == "delete" {
                for s in &a[o.a..o.b] {
                    out += "-";
                    out += s;
                }
            }
            if o.tag == "replace" || o.tag == "insert" {
                for s in &b[o.c..o.d] {
                    out += "+";
                    out += s;
                }
            }
        }
    }
    out
}
