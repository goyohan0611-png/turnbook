//! Self-signed EC hub certificates using the OpenSSL already shipped with PostgreSQL.
use base64::{
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
    Engine,
};
use std::{
    ffi::{c_char, c_int, c_long, c_void},
    path::Path,
};
type Ptr = *mut c_void;
type Run<T> = Result<T, String>;
fn pem(label: &str, der: &[u8]) -> String {
    let b = STANDARD.encode(der);
    format!(
        "-----BEGIN {label}-----\n{}\n-----END {label}-----\n",
        b.as_bytes()
            .chunks(64)
            .map(|s| std::str::from_utf8(s).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
    )
}
pub fn certificate(data: &Path) -> Run<String> {
    let crt = data.join("server.crt");
    let key_path = data.join("server.key");
    if !crt.exists() || !key_path.exists() {
        let name = if cfg!(windows) {
            "libcrypto-3-x64.dll"
        } else if cfg!(target_os = "macos") {
            "libcrypto.3.dylib"
        } else {
            "libcrypto.so.3"
        };
        let path = crate::sharing_pg::library()
            .parent()
            .unwrap_or(Path::new(""))
            .join(name);
        unsafe {
            #[cfg(windows)]
            let lib: libloading::Library = if path.is_absolute() {
                libloading::os::windows::Library::load_with_flags(&path, 0x100 | 0x1000)
                    .map_err(|e| e.to_string())?
                    .into()
            } else {
                libloading::Library::new(&path).map_err(|e| e.to_string())?
            };
            #[cfg(not(windows))]
            let lib = libloading::Library::new(&path).map_err(|e| e.to_string())?;
            macro_rules! f {
                ($name:literal,$ty:ty) => {
                    *lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| e.to_string())?
                };
            }
            let ctxnew = f!(
                "EVP_PKEY_CTX_new_id",
                unsafe extern "C" fn(c_int, Ptr) -> Ptr
            );
            let ctxfree = f!("EVP_PKEY_CTX_free", unsafe extern "C" fn(Ptr));
            let init = f!("EVP_PKEY_keygen_init", unsafe extern "C" fn(Ptr) -> c_int);
            let curve = f!(
                "EVP_PKEY_CTX_set_ec_paramgen_curve_nid",
                unsafe extern "C" fn(Ptr, c_int) -> c_int
            );
            let keygen = f!(
                "EVP_PKEY_keygen",
                unsafe extern "C" fn(Ptr, *mut Ptr) -> c_int
            );
            let name_nid = f!("OBJ_txt2nid", unsafe extern "C" fn(*const c_char) -> c_int);
            let xnew = f!("X509_new", unsafe extern "C" fn() -> Ptr);
            let xfree = f!("X509_free", unsafe extern "C" fn(Ptr));
            let kfree = f!("EVP_PKEY_free", unsafe extern "C" fn(Ptr));
            let ctx = ctxnew(name_nid(c"id-ecPublicKey".as_ptr()), std::ptr::null_mut());
            if ctx.is_null() {
                return Err("HUB_CERTIFICATE_ALLOCATION_FAILED".into());
            }
            let mut key = std::ptr::null_mut();
            let generated = init(ctx) > 0
                && curve(ctx, name_nid(c"prime256v1".as_ptr())) > 0
                && keygen(ctx, &mut key) > 0;
            ctxfree(ctx);
            if !generated {
                return Err("HUB_CERTIFICATE_KEY_GENERATION_FAILED".into());
            }
            let cert = xnew();
            if key.is_null() || cert.is_null() {
                if !key.is_null() {
                    kfree(key)
                }
                if !cert.is_null() {
                    xfree(cert)
                }
                return Err("HUB_CERTIFICATE_ALLOCATION_FAILED".into());
            }
            let result: Run<()> = (|| {
                let version = f!(
                    "X509_set_version",
                    unsafe extern "C" fn(Ptr, c_long) -> c_int
                );
                let serial = f!("X509_get_serialNumber", unsafe extern "C" fn(Ptr) -> Ptr);
                let setint = f!(
                    "ASN1_INTEGER_set",
                    unsafe extern "C" fn(Ptr, c_long) -> c_int
                );
                let before = f!("X509_getm_notBefore", unsafe extern "C" fn(Ptr) -> Ptr);
                let after = f!("X509_getm_notAfter", unsafe extern "C" fn(Ptr) -> Ptr);
                let adj = f!("X509_gmtime_adj", unsafe extern "C" fn(Ptr, c_long) -> Ptr);
                let public = f!("X509_set_pubkey", unsafe extern "C" fn(Ptr, Ptr) -> c_int);
                let subject = f!("X509_get_subject_name", unsafe extern "C" fn(Ptr) -> Ptr);
                let add = f!(
                    "X509_NAME_add_entry_by_txt",
                    unsafe extern "C" fn(
                        Ptr,
                        *const c_char,
                        c_int,
                        *const u8,
                        c_int,
                        c_int,
                        c_int,
                    ) -> c_int
                );
                let issuer = f!(
                    "X509_set_issuer_name",
                    unsafe extern "C" fn(Ptr, Ptr) -> c_int
                );
                let nid = f!("OBJ_txt2nid", unsafe extern "C" fn(*const c_char) -> c_int);
                let ext = f!(
                    "X509V3_EXT_conf_nid",
                    unsafe extern "C" fn(Ptr, Ptr, c_int, *const c_char) -> Ptr
                );
                let addext = f!(
                    "X509_add_ext",
                    unsafe extern "C" fn(Ptr, Ptr, c_int) -> c_int
                );
                let freeext = f!("X509_EXTENSION_free", unsafe extern "C" fn(Ptr));
                let sha = f!("EVP_sha256", unsafe extern "C" fn() -> Ptr);
                let sign = f!("X509_sign", unsafe extern "C" fn(Ptr, Ptr, Ptr) -> c_int);
                let mut random = [0u8; 4];
                getrandom::getrandom(&mut random).map_err(|e| e.to_string())?;
                let serial_n = (u32::from_be_bytes(random) & 0x7fff_ffff).max(1) as c_long;
                if version(cert, 2) != 1
                    || setint(serial(cert), serial_n) != 1
                    || public(cert, key) != 1
                    || adj(before(cert), -86400).is_null()
                    || adj(after(cert), 365 * 30 * 86400).is_null()
                {
                    return Err("HUB_CERTIFICATE_FIELDS_FAILED".into());
                }
                let name = subject(cert);
                if add(
                    name,
                    c"CN".as_ptr(),
                    0x1001,
                    c"Graph-MIND hub".as_ptr().cast(),
                    -1,
                    -1,
                    0,
                ) != 1
                    || issuer(cert, name) != 1
                {
                    return Err("HUB_CERTIFICATE_NAME_FAILED".into());
                }
                let extension = ext(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    nid(c"basicConstraints".as_ptr()),
                    c"critical,CA:TRUE".as_ptr(),
                );
                if extension.is_null() {
                    return Err("HUB_CERTIFICATE_CA_FAILED".into());
                }
                let added = addext(cert, extension, -1);
                freeext(extension);
                if added != 1 || sign(cert, key, sha()) <= 0 {
                    return Err("HUB_CERTIFICATE_SIGN_FAILED".into());
                }
                let xder = f!("i2d_X509", unsafe extern "C" fn(Ptr, *mut *mut u8) -> c_int);
                let kder = f!(
                    "i2d_PrivateKey",
                    unsafe extern "C" fn(Ptr, *mut *mut u8) -> c_int
                );
                let der = |object: Ptr,
                           encode: unsafe extern "C" fn(Ptr, *mut *mut u8) -> c_int|
                 -> Run<Vec<u8>> {
                    let size = encode(object, std::ptr::null_mut());
                    if size <= 0 {
                        return Err("HUB_CERTIFICATE_SERIALIZATION_FAILED".into());
                    }
                    let mut bytes = vec![0u8; size as usize];
                    let mut pointer = bytes.as_mut_ptr();
                    if encode(object, &mut pointer) != size {
                        return Err("HUB_CERTIFICATE_SERIALIZATION_FAILED".into());
                    }
                    Ok(bytes)
                };
                crate::sharing_native::atomic(
                    &key_path,
                    crate::sharing_native::text_newlines(&pem("EC PRIVATE KEY", &der(key, kder)?))
                        .as_bytes(),
                )?;
                crate::sharing_native::atomic(
                    &crt,
                    crate::sharing_native::text_newlines(&pem("CERTIFICATE", &der(cert, xder)?))
                        .as_bytes(),
                )?;
                Ok(())
            })();
            xfree(cert);
            kfree(key);
            result?;
        }
    }
    let text = std::fs::read_to_string(&crt).map_err(|e| e.to_string())?;
    let text = text
        .lines()
        .filter(|l| !l.starts_with("-----"))
        .collect::<String>();
    let der = STANDARD.decode(text).map_err(|e| e.to_string())?;
    Ok(URL_SAFE_NO_PAD.encode(der))
}
