//! Test-only executable copied under Python launcher names by rust_no_python_check.
fn main(){
    if let Some(path)=std::env::var_os("TURNBOOK_PYTHON_SENTINEL"){
        use std::io::Write;
        if let Ok(mut file)=std::fs::OpenOptions::new().create(true).append(true).open(path){
            let _=writeln!(file,"{:?}",std::env::args().collect::<Vec<_>>());
        }
    }
    std::process::exit(97);
}
