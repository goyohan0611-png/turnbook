//! The persisted gme1/Fernet format used by sharing.py. No Python or external crypto program.
use aes::cipher::{block_padding::Pkcs7, BlockDecryptMut, BlockEncryptMut, KeyIvInit};
use base64::{engine::general_purpose::URL_SAFE, Engine};
use hmac::{Hmac, Mac};
use sha2::Sha256;

pub const SEALED: &str = "gme1:";

/// json.dumps(sort_keys=True)'s default ensure_ascii, used in durable deletion job ids.
pub fn ascii_json(value: &serde_json::Value) -> String {
    let mut out = String::new();
    for c in line_json(value).chars() {
        if c.is_ascii() { out.push(c); }
        else {
            let mut units = [0u16;2];
            for unit in c.encode_utf16(&mut units) { out.push_str(&format!("\\u{unit:04x}")); }
        }
    }
    out
}

#[derive(Clone)]
pub struct LineKey([u8; 32]);
impl LineKey {
    pub fn from_fernet(key: &str) -> Result<Self,String> {
        let raw=URL_SAFE.decode(key).map_err(|e|e.to_string())?;
        Ok(Self(raw.as_slice().try_into().map_err(|_|"INVALID_PROJECT_KEY")?))
    }
    pub fn from_password(password: &str) -> Self {
        let mut raw = [0u8; 32];
        hkdf::Hkdf::<Sha256>::new(Some(b"graph-mind sharing"), password.as_bytes())
            .expand(b"line key v1", &mut raw)
            .expect("32 byte HKDF output");
        Self(raw)
    }
    pub fn seal(&self, plain: &[u8]) -> Result<String, String> {
        let mut iv = [0u8; 16];
        getrandom::getrandom(&mut iv).map_err(|e| e.to_string())?;
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_secs();
        Ok(self.seal_with(plain, time, &iv))
    }
    /// Deterministic format seam for comparison fixtures; product writers use seal().
    #[doc(hidden)]
    pub fn seal_with(&self, plain: &[u8], time: u64, iv: &[u8; 16]) -> String {
        let cipher = cbc::Encryptor::<aes::Aes128>::new_from_slices(&self.0[16..], iv)
            .expect("fixed AES key/IV")
            .encrypt_padded_vec_mut::<Pkcs7>(plain);
        let mut token = vec![0x80];
        token.extend_from_slice(&time.to_be_bytes());
        token.extend_from_slice(iv);
        token.extend_from_slice(&cipher);
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&self.0[..16]).unwrap();
        mac.update(&token);
        token.extend_from_slice(&mac.finalize().into_bytes());
        URL_SAFE.encode(token)
    }
    pub fn open(&self, token: &str) -> Option<Vec<u8>> {
        // Python's urlsafe_b64decode also ignores whitespace and non-alphabet characters.
        let clean: String = token
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || "-_+/=".contains(*c))
            .map(|c| match c {
                '+' => '-',
                '/' => '_',
                c => c,
            })
            .collect();
        let bytes = URL_SAFE.decode(clean).ok()?;
        if bytes.len() < 57 || bytes[0] != 0x80 {
            return None;
        }
        let end = bytes.len() - 32;
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&self.0[..16]).ok()?;
        mac.update(&bytes[..end]);
        mac.verify_slice(&bytes[end..]).ok()?;
        cbc::Decryptor::<aes::Aes128>::new_from_slices(&self.0[16..], &bytes[9..25])
            .ok()?
            .decrypt_padded_vec_mut::<Pkcs7>(&bytes[25..end])
            .ok()
    }
}

/// Folder legacy plaintext is accepted; a keyed hub refuses unauthenticated plaintext.
pub fn opened(key: Option<&LineKey>, line: &str, hub: bool) -> Option<String> {
    if let Some(token) = line.strip_prefix(SEALED) {
        String::from_utf8(key?.open(token)?).ok()
    } else if key.is_none() || !hub {
        Some(line.to_string())
    } else {
        None
    }
}

/// json.dumps(..., ensure_ascii=False, sort_keys=True), including Python number spellings.
pub fn line_json(v: &serde_json::Value) -> String {
    use serde_json::Value;
    match v {
        Value::Object(o) => {
            let mut keys: Vec<_> = o.keys().collect();
            keys.sort();
            format!(
                "{{{}}}",
                keys.iter()
                    .map(|k| format!(
                        "{}: {}",
                        serde_json::to_string(k).unwrap(),
                        line_json(&o[*k])
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(line_json).collect::<Vec<_>>().join(", ")
        ),
        _ => crate::writes::canonical(v),
    }
}
