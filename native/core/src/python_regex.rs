//! CPython re's Unicode classes, which differ from Rust regex's UTS #18 classes.
//! In particular Python \w includes numbers but excludes combining marks/joiners.
fn class(ranges:&str)->String{
    let ranges:Vec<(u32,u32)>=serde_json::from_str(ranges).unwrap();
    ranges.into_iter().map(|(a,b)|if a==b{format!(r"\u{{{a:x}}}")}else{format!(r"\u{{{a:x}}}-\u{{{b:x}}}")}).collect()
}
pub fn pattern(pattern:&str)->String{
    static WORD:std::sync::OnceLock<String>=std::sync::OnceLock::new();
    static DIGIT:std::sync::OnceLock<String>=std::sync::OnceLock::new();
    let word=WORD.get_or_init(||class(include_str!("../assets/unicode-word-ranges.json")));
    let digit=DIGIT.get_or_init(||class(include_str!("../assets/unicode-decimal-ranges.json")));
    let boundary=format!(r"(?:(?<![{word}])(?=[{word}])|(?<=[{word}])(?![{word}]))");
    let ignore=pattern.starts_with("(?i)")||pattern.starts_with("(?is)")||pattern.starts_with("(?si)");
    let prefix=if pattern.starts_with("(?i)"){4}else if ignore{5}else{0};
    let mut out=pattern[..prefix].to_string();let mut chars=pattern[prefix..].chars();let mut class=false;
    while let Some(c)=chars.next(){
        if c=='\\'{
            match chars.next(){
                Some('b') if !class=>out.push_str(&boundary),
                Some('w')=>out.push_str(&if class{word.clone()}else{format!("[{word}]")}),
                Some('W') if !class=>out.push_str(&format!("[^{word}]")),
                Some('d')=>out.push_str(&if class{digit.clone()}else{format!("[{digit}]")}),
                Some('D') if !class=>out.push_str(&format!("[^{digit}]")),
                Some('s')=>out.push_str(if class{r"\s\x1c-\x1f"}else{r"[\s\x1c-\x1f]"}),
                Some('S') if !class=>out.push_str(r"[^\s\x1c-\x1f]"),
                Some(v)=>{out.push('\\');out.push(v);},None=>out.push('\\')
            }
        }else{
            if c=='['{class=true;}if c==']'{class=false;}
            if ignore&&!class&&matches!(c,'i'|'I'|'İ'|'ı'){out.push_str("[iİı]");}else{out.push(c);}
        }
    }
    if ignore{
        // Unicode simple folding covers long-s and Kelvin; Python additionally
        // includes both dotted/dotless I in IGNORECASE ASCII letter ranges.
        out=out.replace("a-z","a-zİı").replace("A-Z","A-Zİı");
    }
    out
}
pub fn decimal(c:char)->Option<u32>{
    static RANGES:std::sync::OnceLock<Vec<(u32,u32)>>=std::sync::OnceLock::new();
    let ranges=RANGES.get_or_init(||serde_json::from_str(include_str!("../assets/unicode-decimal-ranges.json")).unwrap());
    ranges.iter().find(|(a,b)|(*a..=*b).contains(&(c as u32))).map(|(a,_)|(c as u32-a)%10)
}
/// Python int's decimal spelling, including Unicode decimal digits and separators.
pub fn integer(text:&str)->Option<i64>{
    let text=text.trim();let mut chars=text.chars().peekable();
    let negative=match chars.peek(){Some('-')=>{chars.next();true},Some('+')=>{chars.next();false},_=>false};
    let(mut value,mut count,mut separator)=(0i128,0usize,false);
    for c in chars{
        if c=='_'{if count==0||separator{return None;}separator=true;continue;}
        value=value.checked_mul(10)?.checked_add(decimal(c)? as i128)?;
        count+=1;separator=false;
    }
    if count==0||separator{return None;}
    i64::try_from(if negative{-value}else{value}).ok()
}
