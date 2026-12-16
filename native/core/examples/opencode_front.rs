//! Controlled native packet producer used only by the plugin comparison script.
fn main(){
    use std::io::{Read,Write};
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    let mut input=String::new();std::io::stdin().read_to_string(&mut input).unwrap();
    let trace=std::env::var_os("TURNBOOK_PLUGIN_TRACE").unwrap();
    std::fs::write(trace,serde_json::to_vec(&serde_json::json!({"args":args,"input":input})).unwrap()).unwrap();
    if args.first().map(String::as_str)==Some("-c")&&std::env::var("TURNBOOK_PLUGIN_ALLOW_FALLBACK").as_deref()!=Ok("1"){
        std::process::exit(97);
    }
    std::io::stdout().write_all(std::env::var("TURNBOOK_PLUGIN_PACKET").unwrap().as_bytes()).unwrap();
}
