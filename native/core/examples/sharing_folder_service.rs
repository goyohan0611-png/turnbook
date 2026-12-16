//! DRAFT model-free test server: actual core_wire::{serve,dispatch}, actual Scope/plan.
//! No fabricated HMAC/dispatch implementation and no Brain/Embedder/model initialization.
use serde_json::json;
use std::io::{self, BufRead, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use turnbook_core::{core_wire, sharing_folder::{self,Scope}};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() == 3 || args.len() == 4,
        "sharing_folder_service FIXTURE_DB FIXTURE_ROOT [--truncate-plan-response]");
    let truncate=args.get(3).is_some_and(|s|s=="--truncate-plan-response");
    if args.len()==4 {assert!(truncate,"unknown fixture-only option");}
    let scope = Arc::new(Scope::new(Path::new(&args[1]),Path::new(&args[2])).ok());
    let normal_mutex = Arc::new(Mutex::new(()));
    let (ready_tx,ready_rx) = mpsc::channel();
    let (release_tx,release_rx) = mpsc::channel();
    let held = normal_mutex.clone();
    std::thread::spawn(move || {
        let _guard = held.lock().unwrap();
        ready_tx.send(()).unwrap();
        let _ = release_rx.recv();
    });
    ready_rx.recv().unwrap(); // barrier: normal/model gate is actually held before advertising.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let token = core_wire::random_hex(32);
    println!("{}",json!({"port":port,"token":token,"protocol":1,"model_gate_held":true,
        "native_disabled_reason":sharing_folder::native_disabled_reason()}));
    io::stdout().flush().unwrap();
    let token = Arc::new(hex::decode(token).unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (scope,token,normal_mutex) = (scope.clone(),token.clone(),normal_mutex.clone());
            std::thread::spawn(move || {
                let route=|request:&serde_json::Value| {
                    core_wire::dispatch(scope.as_ref().as_ref(),request,|normal| {
                        let _guard = normal_mutex.lock().unwrap();
                        json!({"id":normal["id"],"ok":true,"normal_gate_entered":true})
                    })
                };
                if truncate {
                    core_wire::serve_with_sender(stream,&token,route,|stream,value|{
                        let bytes=core_wire::encode_frame(value);
                        if value.get("plan").is_some() {
                            let _=stream.write_all(&bytes[..bytes.len().saturating_sub(17)]);
                            false // EOF without a complete reply; no valid-prefix success.
                        } else {stream.write_all(&bytes).is_ok()}
                    });
                } else {core_wire::serve(stream,&token,route);}
            });
        }
    });
    let mut release = Some(release_tx);
    for line in io::stdin().lock().lines().map_while(Result::ok) {
        match line.as_str() {
            "release" => { if let Some(tx)=release.take() {let _=tx.send(());} }
            "quit" => return,
            _ => panic!("fixture control command"),
        }
    }
}
