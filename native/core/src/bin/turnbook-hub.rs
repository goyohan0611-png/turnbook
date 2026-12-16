use serde_json::json;
use turnbook_core::projects;
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let option = |key: &str| {
        args.iter()
            .position(|a| a == key)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let name = args.get(1).cloned().unwrap_or_default();
    let result=match args.first().map(String::as_str).unwrap_or(""){
        "host"=>projects::host(true),
        "add-user"=>{
            if turnbook_core::sharing_native::config()["hosts_projects"]!=true {if let Err(e)=projects::host(true){eprintln!("{e}");std::process::exit(1)}}
            projects::add_account(&name,args.iter().any(|a|a=="--reset"),true)
        },
        "users"=>projects::admin_action("users",&json!({})),
        "remove-user"=>projects::admin_action("remove-user",&json!({"name":name,"transfer_to":option("--transfer-to")})),
        "delete-project"=>projects::admin_action("delete-project",&json!({"name":name,"confirm":option("--confirm")})),
        "audit"=>projects::admin_action("audit",&json!({"limit":name.parse::<u64>().unwrap_or(50)})),
        _=>Err("Usage: turnbook-hub host|add-user NAME [--reset]|users|remove-user NAME [--transfer-to NAME]|delete-project NAME --confirm NAME|audit [LIMIT]".into()),
    };
    match result {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap()),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1)
        }
    }
}
