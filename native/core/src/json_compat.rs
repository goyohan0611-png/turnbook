//! CPython JSON accepts nonfinite numbers and lone UTF-16 surrogates. Preserve
//! ignored metadata without making otherwise valid transcript rows disappear.
use serde_json::Value;
pub const SURROGATE:&str="\u{e000}TURNBOOK_UNPAIRED_SURROGATE:";
pub fn replace_surrogates(text:&str)->String{
    let mut out=String::new();let mut rest=text;
    while let Some(at)=rest.find(SURROGATE){
        out.push_str(&rest[..at]);out.push('?');
        let marker=at+SURROGATE.len()+4;
        rest=rest.get(marker..).and_then(|s|s.strip_prefix('\u{e001}')).unwrap_or("");
    }
    out.push_str(rest);out
}
pub fn encoding_error(text:&str)->Option<Value>{
    let at=text.find(SURROGATE)?;
    let point=text.get(at+SURROGATE.len()..at+SURROGATE.len()+4)?;
    let position=text[..at].chars().count();
    Some(serde_json::json!({"error":"UnicodeEncodeError","detail":format!("'utf-8' codec can't encode character '\\u{point}' in position {position}: surrogates not allowed")}))
}
pub fn scalar(value:&Value)->Option<&str>{
    let a=value.as_array()?;
    (a.len()==2&&a[0]=="__turnbook_nonfinite_52d58f04__").then(||a[1].as_str()).flatten()
}
pub fn parse(text:&str)->Result<Value,serde_json::Error>{
    if let Ok(v)=serde_json::from_str(text){return Ok(v);}
    let bytes=text.as_bytes();let mut out=Vec::with_capacity(bytes.len());let(mut i,mut string)=(0,false);
    while i<bytes.len(){
        let b=bytes[i];
        if b==b'"'{string=!string;out.push(b);i+=1;continue;}
        if string&&b==b'\\'&&i+1<bytes.len(){
            if bytes[i+1]==b'u'&&i+6<=bytes.len(){
                let code=std::str::from_utf8(&bytes[i+2..i+6]).ok().and_then(|s|u16::from_str_radix(s,16).ok());
                if let Some(code)=code.filter(|v|(0xd800..=0xdfff).contains(v)){
                    if (0xd800..=0xdbff).contains(&code)&&i+12<=bytes.len()&&&bytes[i+6..i+8]==b"\\u"{
                        let low=std::str::from_utf8(&bytes[i+8..i+12]).ok().and_then(|s|u16::from_str_radix(s,16).ok());
                        if low.map_or(false,|v|(0xdc00..=0xdfff).contains(&v)){out.extend_from_slice(&bytes[i..i+12]);i+=12;continue;}
                    }
                    out.extend_from_slice(format!("{SURROGATE}{code:04x}\u{e001}").as_bytes());i+=6;continue;
                }
            }
            out.extend_from_slice(&bytes[i..i+2]);i+=2;continue;
        }
        if !string{
            let special=[("-Infinity","-inf"),("Infinity","inf"),("NaN","nan")].into_iter()
                .find(|(token,_)|bytes[i..].starts_with(token.as_bytes()));
            if let Some((token,value))=special{
                out.extend_from_slice(format!("[\"__turnbook_nonfinite_52d58f04__\",\"{value}\"]").as_bytes());i+=token.len();continue;
            }
        }
        out.push(b);i+=1;
    }
    serde_json::from_slice(&out)
}
