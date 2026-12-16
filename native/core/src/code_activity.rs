//! CodingMemoryStore.query, including bounded diff excerpts and explicit unknown scope.
use rusqlite::{Connection,params_from_iter};
use serde_json::{json,Value};
fn text<'a>(args:&'a Value,key:&str)->&'a str{args[key].as_str().unwrap_or("")}
fn query_time(value:&str,end:bool)->Result<String,String>{
    let mut value=value.to_string();
    if value.len()==10&&value.as_bytes().get(4)==Some(&b'-')&&value.as_bytes().get(7)==Some(&b'-'){
        value.push_str(if end{"T23:59:59.999999"}else{"T00:00:00"});
    }
    if let Some(i)=value.char_indices().find(|(i,c)|*i>10&&(*c=='+'||*c=='-'||*c=='Z')).map(|(i,_)|i){value.truncate(i);}
    if !value.contains('T'){return Err("TIMESTAMP_REQUIRED".into());}
    crate::temporal::normalize(&value,false).ok_or("INVALID_TIMESTAMP".into())
}
pub fn call(db:&Connection,args:&Value)->Value{
    run(db,args).unwrap_or_else(|detail|json!({"status":"UNKNOWN","reason":"INVALID_CODE_ACTIVITY_QUERY","detail":detail,"scope_completeness":"UNATTESTED","changes":[]}))
}
fn run(db:&Connection,args:&Value)->Result<Value,String>{
    let limit=args["limit"].as_i64().unwrap_or(20);
    if !(1..=100).contains(&limit){return Err("INVALID_CODE_QUERY_LIMIT".into());}
    let max=args["max_diff_chars"].as_i64().unwrap_or(6000).clamp(200,20000)as usize;
    let mut clauses=vec![];let mut params:Vec<String>=vec![];
    for(key,column,error)in[("project_id","c.project_id","PROJECT_ID_REQUIRED"),("change_kind","c.change_kind","CHANGE_KIND_REQUIRED")]{
        let raw=text(args,key);if !raw.is_empty(){let t=crate::meaning::py_strip(raw);if t.is_empty(){return Err(error.into());}
            clauses.push(format!("{column}=?"));params.push(if key=="change_kind"{t.to_uppercase()}else{t.into()});}
    }
    for(key,operator,end)in[("happened_from",">=",false),("happened_to","<=",true)]{
        let raw=text(args,key);if !raw.is_empty(){clauses.push(format!("c.happened_at{operator}?"));params.push(query_time(raw,end)?);}
    }
    let file=text(args,"file_path");if !file.is_empty(){let file=crate::meaning::py_strip(file).replace('\\',"/");if file.is_empty(){return Err("FILE_PATH_REQUIRED".into());}
        clauses.push("(c.file_path=? OR c.file_path LIKE ?)".into());params.extend([file.clone(),format!("%/{file}")]);}
    let symbol=text(args,"symbol");if !symbol.is_empty(){let symbol=crate::meaning::py_strip(symbol);if symbol.is_empty(){return Err("SYMBOL_REQUIRED".into());}
        clauses.push("EXISTS(SELECT 1 FROM coding_change_symbols s WHERE s.change_id=c.change_id AND s.symbol_name LIKE ?)".into());params.push(format!("%{symbol}%"));}
    let clause=if clauses.is_empty(){String::new()}else{format!(" WHERE {}",clauses.join(" AND "))};params.push(limit.to_string());
    let mut q=db.prepare(&format!("SELECT c.* FROM coding_changes c{clause} ORDER BY c.happened_at DESC,c.revision DESC LIMIT ?")).map_err(|e|e.to_string())?;
    let rows=q.query_map(params_from_iter(params),|r|{
        let get=|k:&str|r.get::<_,Option<String>>(k);
        Ok(json!({"change_id":get("change_id")?,"revision":r.get::<_,i64>("revision")?,
            "project_id":get("project_id")?,"session_id":get("session_id")?,"happened_at":get("happened_at")?,
            "change_kind":get("change_kind")?,"file_path":get("file_path")?,"language":get("language")?,"reason":get("reason")?,
            "related_tests":serde_json::from_str::<Value>(&r.get::<_,String>("related_tests_json")?).unwrap_or(Value::Null),
            "diff_ref":get("diff_ref")?,"before_ref":get("before_ref")?,"after_ref":get("after_ref")?,
            "provenance":serde_json::from_str::<Value>(&r.get::<_,String>("provenance_json")?).unwrap_or(Value::Null)}))
    }).map_err(|e|e.to_string())?.collect::<Result<Vec<_>,_>>().map_err(|e|e.to_string())?;
    let mut changes=vec![];
    for mut row in rows{
        let mut q=db.prepare("SELECT symbol_name,symbol_kind,side,start_line,end_line FROM coding_change_symbols WHERE change_id=? ORDER BY symbol_name,side").map_err(|e|e.to_string())?;
        row["symbols"]=json!(q.query_map([row["change_id"].as_str().unwrap()],|r|Ok(json!({"symbol_name":r.get::<_,String>(0)?,"symbol_kind":r.get::<_,String>(1)?,"side":r.get::<_,String>(2)?,"start_line":r.get::<_,i64>(3)?,"end_line":r.get::<_,i64>(4)?}))).map_err(|e|e.to_string())?.collect::<Result<Vec<_>,_>>().map_err(|e|e.to_string())?);
        let diff=std::fs::read_to_string(row["diff_ref"].as_str().unwrap_or("")).ok().map(|s|s.replace("\r\n","\n").replace('\r',"\n"));
        row["diff_excerpt"]=diff.as_ref().map(|s|json!(s.chars().take(max).collect::<String>())).unwrap_or(Value::Null);
        row["diff_truncated"]=json!(diff.as_ref().map_or(false,|s|s.chars().count()>max));
        let mut ordered=serde_json::Map::new();
        for key in ["change_id","revision","project_id","session_id","happened_at","change_kind","file_path","language","reason","related_tests","symbols","diff_ref","diff_excerpt","diff_truncated","before_ref","after_ref","provenance"]{
            ordered.insert(key.into(),row[key].clone());
        }
        changes.push(Value::Object(ordered));
    }
    Ok(json!({"status":if changes.is_empty(){"UNKNOWN"}else{"KNOWN"},"reason":if changes.is_empty(){"NO_MATCHING_CODE_CHANGE"}else{"CODE_CHANGES_FOUND"},"scope_completeness":"UNATTESTED","changes":changes}))
}
