//! DRAFT extraction from turnbook-brain.rs: the SAME auth/framing/early dispatch for product
//! and model-free fixtures. No model imports. Normal ops are supplied as a guarded callback.
use hmac::{Hmac, Mac};
use serde_json::{json, Value};
use sha2::Sha256;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;
use crate::sharing_folder::{self, Scope};

pub const MAX_LINE: usize = 4 << 20;
pub const READ_WAIT: Duration = Duration::from_secs(10);

pub fn proof(token: &[u8], tag: &str, nonce: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(token).expect("any key length");
    mac.update(format!("{tag}{nonce}").as_bytes());
    hex::encode(mac.finalize().into_bytes())
}
pub fn random_hex(n: usize) -> String {
    let mut bytes = vec![0u8; n];
    getrandom::getrandom(&mut bytes).expect("os randomness");
    hex::encode(bytes)
}
pub fn read_frame(reader: &mut impl BufRead) -> Option<Value> {
    let mut line = Vec::new();
    let n = reader.by_ref().take(MAX_LINE as u64 + 1).read_until(b'\n', &mut line).ok()?;
    if n == 0 || n > MAX_LINE || !line.ends_with(b"\n") { return None; }
    serde_json::from_slice(&line).ok()
}
pub fn encode_frame(value: &Value) -> Vec<u8> {
    let mut bytes = value.to_string().into_bytes();
    bytes.push(b'\n');
    bytes
}
pub fn frame_fits(value: &Value) -> bool { encode_frame(value).len() <= MAX_LINE }
fn send(stream: &mut TcpStream, value: &Value) -> bool {
    // Preserve existing non-sharing ops' writer. Sharing answers have their own bounded gate.
    stream.write_all(&encode_frame(value)).is_ok()
}

/// All product and fixture requests go through THIS early branch. `normal` may hold/load models,
/// but is not called for either sharing op. It is not an imitation of a separate test router.
pub fn dispatch(scope: Option<&Scope>, request: &Value,
                normal: impl FnOnce(&Value) -> Value) -> Value {
    if matches!(request["op"].as_str(), Some("sharing_folder_support" | "sharing_folder_plan")) {
        return sharing_folder::answer(scope, request);
    }
    normal(request)
}

/// Extracted mutual HMAC + line handling, invoked by BOTH production and no-model fixture server.
pub fn serve(stream: TcpStream, token: &[u8], route: impl FnMut(&Value) -> Value) {
    serve_with_sender(stream,token,route,send)
}

/// Trusted test fault seam for torn egress. Production calls serve with the real sender above;
/// authentication, incoming frame parsing and dispatch are still the same code in this function.
#[doc(hidden)]
pub fn serve_with_sender(mut stream: TcpStream, token: &[u8],
    mut route: impl FnMut(&Value)->Value,
    mut outgoing: impl FnMut(&mut TcpStream,&Value)->bool) {
    let _ = stream.set_read_timeout(Some(READ_WAIT));
    let Ok(clone) = stream.try_clone() else { return };
    let _ = clone.set_read_timeout(Some(READ_WAIT));
    let mut reader = BufReader::new(clone);
    let mine = random_hex(16);
    if !outgoing(&mut stream, &json!({"protocol":1,"nonce":mine})) { return; }
    let Some(hello) = read_frame(&mut reader) else { return };
    let expected = proof(token,"client",&mine);
    let got = hello["auth"].as_str().unwrap_or("");
    let same = got.len() == expected.len()
        && got.bytes().zip(expected.bytes()).fold(0u8, |acc,(a,b)| acc | (a ^ b)) == 0;
    if !same { return; }
    let theirs = hello["nonce"].as_str().unwrap_or("");
    if !outgoing(&mut stream, &json!({"auth":proof(token,"server",theirs)})) { return; }
    while let Some(request) = read_frame(&mut reader) {
        let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| route(&request)))
            .unwrap_or_else(|_| json!({"id":request["id"],"ok":false,"error":"panic"}));
        if !outgoing(&mut stream,&answer) { return; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn exact_inbound_frame_lengths_include_id_escapes_and_lf() {
        for target in [MAX_LINE-1, MAX_LINE, MAX_LINE+1] {
            let mut value = json!({"id":"é\\\"\n","pad":""});
            let base = encode_frame(&value).len();
            value["pad"] = json!("x".repeat(target-base));
            let bytes = encode_frame(&value);
            assert_eq!(bytes.len(),target);
            assert_eq!(read_frame(&mut Cursor::new(bytes)).is_some(),target<=MAX_LINE);
        }
        assert!(read_frame(&mut Cursor::new(b"{\"id\":1}".to_vec())).is_none());
    }
    #[test]
    fn exact_outbound_frame_gate_is_the_shared_serializer() {
        for target in [MAX_LINE-1, MAX_LINE, MAX_LINE+1] {
            let mut value = json!({"id":"\\\n\"","ok":true,"pad":""});
            let base = encode_frame(&value).len();
            value["pad"] = json!("x".repeat(target-base));
            assert_eq!(encode_frame(&value).len(),target);
            assert_eq!(frame_fits(&value),target<=MAX_LINE);
        }
    }
}
