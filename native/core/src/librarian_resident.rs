//! A first request never waits for model loading; idle residents are dropped automatically.
use crate::librarian::Librarian;
use serde_json::{json,Value};
use std::path::PathBuf;
use std::sync::{Arc,Mutex};
use std::time::{Duration,Instant};

pub fn idle_minutes() -> f64 {
    crate::writes::config()["librarian_idle_minutes"].as_f64()
        .filter(|v|v.is_finite() && *v>0.).unwrap_or(10.)
}
struct State {
    model: Option<Librarian>,
    loading: bool,
    failed: Option<Instant>,
    used: Instant,
}
pub struct Resident {
    state: Arc<Mutex<State>>,
    folder: PathBuf,
    threads: usize,
}
impl Resident {
    pub fn new(folder: PathBuf, threads: usize) -> Self { Self::with_loaded(folder,threads,None) }
    pub fn with_loaded(folder:PathBuf, threads:usize, model:Option<Librarian>) -> Self {
        let state=Arc::new(Mutex::new(State{model,loading:false,failed:None,used:Instant::now()}));
        let weak=Arc::downgrade(&state);
        std::thread::Builder::new().name("librarian-idle".into()).spawn(move || {
            crate::librarian_units::lower_priority();
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let Some(shared)=weak.upgrade() else {break;};
                if let Ok(mut s)=shared.try_lock() {
                    if !s.loading && s.used.elapsed().as_secs_f64()>=idle_minutes()*60. {
                        s.model=None;
                    }
                };
            }
        }).ok();
        Self{state,folder,threads}
    }
    fn with_model<T>(&self, work:impl FnOnce(&mut Librarian)->Result<T,String>) -> Result<T,String> {
        let mut s=self.state.try_lock().map_err(|_|"librarian_busy")?;
        if let Some(model)=s.model.as_mut() {
            let result=work(model);
            s.used=Instant::now(); // eviction cannot run while inference holds this lock
            return result;
        }
        if !s.loading && s.failed.map_or(true,|at|at.elapsed()>=Duration::from_secs(60)) {
            s.loading=true;
            let (state,folder,threads)=(self.state.clone(),self.folder.clone(),self.threads);
            std::thread::Builder::new().name("librarian-load".into()).spawn(move || {
                crate::librarian_units::lower_priority();
                let valid=folder!=crate::librarian_assets::folder() || crate::librarian_assets::prepare().is_ok();
                let model=valid.then(||Librarian::load_threads(&folder,threads)).flatten().and_then(Result::ok);
                let mut s=state.lock().unwrap_or_else(|p|p.into_inner());
                s.loading=false;
                s.failed=model.is_none().then(Instant::now);
                s.model=model;
                s.used=Instant::now();
            }).map_err(|e|{s.loading=false;e.to_string()})?;
        }
        Err("no_librarian".into())
    }
    pub fn scores(&self, question:&str, texts:&[String]) -> Result<Vec<f32>,String> {
        if texts.is_empty() || !crate::packet::librarian_enabled() {return Err("no_librarian".into());}
        self.with_model(|model|model.scores(question,texts))
    }
    pub fn save_scores(&self, first:&str, second:&str) -> Result<Vec<f32>,String> {
        if !crate::librarian_shelving::enabled() {return Err("no_librarian".into());}
        self.with_model(|model|model.save_scores(first,second))
    }
    pub fn status(&self) -> Value {
        let s=self.state.lock().unwrap_or_else(|p|p.into_inner());
        json!({"ready":s.model.is_some(),"loading":s.loading,"idle_minutes":idle_minutes()})
    }
}
