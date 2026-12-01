//! The HTTP API end to end: a real daemon on a temp store, real runner processes, real sockets.
//!
//! The runner is this test binary itself: the scheduler spawns `<test exe> runner ...`, and `main`
//! answers the runner protocol (`crates/ollaya-runner/src/server.rs`) with deterministic logits
//! instead of a network. Everything else (routing, scheduling, validation, errors, streaming) is
//! the production code. Hence `harness = false`: this file brings its own `main`.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

use ollaya_api::{
    Client, ClientError, DecideRequest, ErrorCode, KeepAlive, PullRequest, Questions,
};
use ollaya_registry::manifest::{
    ANNOTATION_GRAPH, ANNOTATION_PRECISION, Descriptor, MANIFEST_V2, Manifest, media,
};
use ollaya_registry::store::sha256_hex;
use ollaya_registry::{ModelName, Store};
use ollaya_server::config::ServerConfig;
use ollaya_server::http::{RunnerLaunch, build, serve_on};
use serde_json::{Value, json};
use tracing_subscriber::EnvFilter;

// ------------------------------------------------------------------------------------------------
// The fake runner

mod fake_runner {
    use std::sync::Arc;

    use axum::Json;
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use axum::routing::{get, post};
    use serde_json::{Value, json};

    /// `runner --decision <file> ... --device <device>`: behaviour comes from the decision
    /// layer's `fake` object.
    pub fn main(args: &[String]) {
        let arg = |name: &str| {
            args.iter()
                .position(|a| a == name)
                .and_then(|i| args.get(i + 1))
                .cloned()
        };
        let decision: Value =
            serde_json::from_str(&std::fs::read_to_string(arg("--decision").unwrap()).unwrap())
                .unwrap();
        let device = arg("--device").unwrap_or_else(|| "cpu".into());
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(serve(Arc::new(decision), device));
    }

    async fn serve(decision: Arc<Value>, device: String) {
        let fake = &decision["fake"];
        if fake["fail_load"].as_bool() == Some(true) {
            eprintln!("fake runner: cannot load this model");
            std::process::exit(1);
        }
        // A GPU backend that takes the process down while it loads (a driver fault, an abort in
        // ggml), before the runner can fall back to the CPU itself.
        if fake["abort_unless_cpu"].as_bool() == Some(true) && device != "cpu" {
            eprintln!("fake runner: the GPU backend aborted");
            std::process::exit(134);
        }
        // Log more than any pipe buffer holds before announcing, as a verbose runner does.
        for i in 0..fake["stderr_lines"].as_u64().unwrap_or(0) {
            eprintln!("fake runner: loading, log line {i} {}", "x".repeat(100));
        }
        tokio::time::sleep(std::time::Duration::from_millis(
            fake["load_ms"].as_u64().unwrap_or(0),
        ))
        .await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let device = if device == "auto" {
            "cpu".into()
        } else {
            device
        };
        println!(
            "{}",
            json!({"port": port, "device": device, "precision": "fp32"})
        );
        let d = decision.clone();
        let app = axum::Router::new()
            .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
            .route(
                "/decide",
                post(move |Json(req): Json<Value>| async move { decide(&d, &req) }),
            );
        axum::serve(listener, app).await.unwrap();
    }

    fn error(status: StatusCode, err: Value) -> Response {
        (status, Json(json!({"error": err}))).into_response()
    }

    /// Option 0 always wins, with a margin that makes confidences non-trivial.
    fn decide(decision: &Value, req: &Value) -> Response {
        let max_options = decision["fake"]["max_options"].as_u64().unwrap_or(255) as usize;
        let questions = match ollaya_decision::parse_questions(&req["questions"]) {
            Ok(q) => q,
            Err(e) => {
                return error(
                    StatusCode::BAD_REQUEST,
                    json!({"code": "INVALID_REQUEST", "message": e.to_string()}),
                );
            }
        };
        let state = match &req["state"] {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        if state.contains("CRASH") {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"code": "RUNNER_ERROR", "message": "fake runner crashed"}),
            );
        }
        let act = decision["outputs"]
            .as_array()
            .is_some_and(|o| o.iter().any(|x| x == "act_logits"));
        let mut rows = Vec::new();
        let mut input_tokens = 0;
        for (qid, q) in &questions {
            let n = q.num_options();
            if n > max_options {
                return error(
                    StatusCode::BAD_REQUEST,
                    json!({"code": "TOO_MANY_OPTIONS", "message": "too many", "question": qid,
                           "options": n, "head_max_len": 192}),
                );
            }
            input_tokens += 10 + n;
            let logits: Vec<f32> = (0..n)
                .map(|i| if i == 0 { 2.0 } else { -(i as f32) / 4.0 })
                .collect();
            let mut row = json!({"logits": logits});
            if act {
                row["act_logits"] = json!([1.0, 0.0]);
            }
            rows.push(row);
        }
        let state_tokens = state.split_whitespace().count();
        Json(json!({
            "questions": rows,
            "input_tokens": input_tokens + state_tokens.min(100) * questions.len(),
            "state_tokens": state_tokens,
            "state_truncated": state_tokens > 100,
        }))
        .into_response()
    }
}

// ------------------------------------------------------------------------------------------------
// Fixtures

fn blob(store: &Store, media_type: &str, bytes: &[u8], precision: Option<&str>) -> Descriptor {
    Descriptor {
        media_type: media_type.into(),
        digest: store.write_blob(bytes).unwrap(),
        size: bytes.len() as u64,
        urls: vec![],
        annotations: precision
            .map(|p| [(ANNOTATION_PRECISION.to_owned(), p.to_owned())].into())
            .unwrap_or_default(),
    }
}

fn decision_json(fake: Value) -> Value {
    json!({"engine": "onnx", "family": "laya", "layout": "laya-markers-v1",
           "encoder": "answerdotai/ModernBERT-large", "max_len": 512, "head_max_len": 192,
           "outputs": ["logits", "act_logits"], "fake": fake})
}

/// A runnable model: fp32 + fp16 graphs, tokenizer, decision layer, license.
fn add_model(store: &Store, name: &str, languages: &[&str], fake: Value) {
    let config = json!({"model_format": "onnx", "family": "laya", "parameter_size": "421M",
        "context_length": 512, "languages": languages, "description": format!("{name} for tests"),
        "release_date": "2026-09-20", "source": "huggingface.co/test/laya@abc", "license": "Apache-2.0"});
    let manifest = Manifest {
        schema_version: 2,
        media_type: MANIFEST_V2.into(),
        config: blob(store, media::CONFIG, config.to_string().as_bytes(), None),
        layers: vec![
            blob(
                store,
                media::GRAPH_ONNX,
                format!("{name} fp32").as_bytes(),
                Some("fp32"),
            ),
            blob(
                store,
                media::GRAPH_ONNX,
                format!("{name} fp16").as_bytes(),
                Some("fp16"),
            ),
            blob(store, media::TOKENIZER, b"{}", None),
            blob(
                store,
                media::DECISION,
                decision_json(fake).to_string().as_bytes(),
                None,
            ),
            blob(
                store,
                media::LICENSE,
                b"Apache License\nVersion 2.0\n",
                None,
            ),
        ],
    };
    let name = ModelName::parse(name).unwrap();
    store
        .write_manifest(&name, &serde_json::to_vec(&manifest).unwrap())
        .unwrap();
}

/// A GGUF model, which runs on llama.cpp: the GGUF file and its decision layer.
fn add_gguf_model(store: &Store, name: &str, fake: Value) {
    add_gguf_media_model(store, name, fake, false, false);
}

/// A GGUF model with a projector (`vision`), and audio opted in (`audio`).
fn add_gguf_media_model(store: &Store, name: &str, fake: Value, vision: bool, audio: bool) {
    let config = json!({"model_format": "gguf", "family": "winnow", "layout": "winnow-v1",
        "parameter_size": "4B", "description": format!("{name} for tests"), "license": "Apache-2.0"});
    let decision = json!({"engine": "llama", "family": "winnow", "layout": "winnow-v1",
        "llama": {"audio": audio}, "fake": fake});
    let mut layers = vec![
        blob(store, media::GGUF, format!("{name} gguf").as_bytes(), None),
        blob(
            store,
            media::DECISION,
            decision.to_string().as_bytes(),
            None,
        ),
    ];
    if vision {
        layers.push(blob(store, media::MMPROJ, b"projector", None));
    }
    let manifest = Manifest {
        schema_version: 2,
        media_type: MANIFEST_V2.into(),
        config: blob(store, media::CONFIG, config.to_string().as_bytes(), None),
        layers,
    };
    let name = ModelName::parse(name).unwrap();
    store
        .write_manifest(&name, &serde_json::to_vec(&manifest).unwrap())
        .unwrap();
}

fn add_router(store: &Store) {
    let config = json!({"model_format": "router", "family": "laya", "languages": ["en", "multilingual"],
        "description": "laya router"});
    let router = json!({"strategy": "script", "default": "english",
        "routes": {"english": "laya:en", "multilingual": "laya:multilingual"}});
    let manifest = Manifest {
        schema_version: 2,
        media_type: MANIFEST_V2.into(),
        config: blob(store, media::CONFIG, config.to_string().as_bytes(), None),
        layers: vec![blob(
            store,
            media::ROUTER,
            router.to_string().as_bytes(),
            None,
        )],
    };
    let name = ModelName::parse("laya").unwrap();
    store
        .write_manifest(&name, &serde_json::to_vec(&manifest).unwrap())
        .unwrap();
}

/// laya (router), laya:en, laya:multilingual.
fn laya_store(dir: &Path) {
    let store = Store::open(dir).unwrap();
    add_model(&store, "laya:en", &["en"], json!({}));
    add_model(&store, "laya:multilingual", &["multilingual"], json!({}));
    add_router(&store);
}

struct Daemon {
    base: String,
    client: Client,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    handle: tokio::task::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

impl Daemon {
    async fn start(setup: impl FnOnce(&Path), tweak: impl FnOnce(&mut ServerConfig)) -> Daemon {
        let dir = tempfile::tempdir().unwrap();
        setup(dir.path());
        let models = dir.path().display().to_string();
        let mut config =
            ServerConfig::from_lookup(|k| (k == "OLLAYA_MODELS").then(|| models.clone())).unwrap();
        config.device = "cpu".into();
        tweak(&mut config);
        let runner = RunnerLaunch {
            exe: std::env::current_exe().unwrap(),
            arg0: None,
            env: vec![],
            // The fake runner needs no llama.cpp; GGUF models need the directory to be set.
            llama_dir: Some(dir.path().join("llama")),
            cpu_exe: None,
        };
        let state = build(config.clone(), runner).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            serve_on(listener, state, async {
                let _ = rx.await;
            })
            .await
            .unwrap();
        });
        let mut client = Client::new(&base).unwrap();
        if let Some(key) = &config.api_key {
            client = client.with_api_key(key);
        }
        Daemon {
            base,
            client,
            stop: Some(tx),
            handle,
            _dir: dir,
        }
    }

    async fn laya() -> Daemon {
        Daemon::start(laya_store, |_| {}).await
    }

    async fn stop(mut self) {
        let _ = self.stop.take().unwrap().send(());
        let _ = (&mut self.handle).await;
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }
}

fn http() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

async fn post_raw(
    url: &str,
    body: impl Into<reqwest::Body>,
) -> (u16, reqwest::header::HeaderMap, Value) {
    let r = http().post(url).body(body).send().await.unwrap();
    let (status, headers) = (r.status().as_u16(), r.headers().clone());
    let text = r.text().await.unwrap();
    (
        status,
        headers,
        serde_json::from_str(&text).unwrap_or(Value::String(text)),
    )
}

fn api_err(e: ClientError) -> (u16, ollaya_api::ErrorBody) {
    match e {
        ClientError::Api { status, body } => (status, body),
        other => panic!("expected an API error, got {other:?}"),
    }
}

fn triage() -> Value {
    json!({
        "department": {"type": "choice", "instructions": "Which team?",
                       "criteria": {"billing": "Payments", "technical": "Bugs", "account": "Login"}},
        "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "normal", "high"]},
        "refund": {"type": "noul", "instructions": "Asks for a refund."}
    })
}

// ------------------------------------------------------------------------------------------------
// Tests

async fn liveness_version_and_request_ids() {
    let d = Daemon::laya().await;
    let r = http().get(d.url("/")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(
        r.headers()["x-request-id"]
            .to_str()
            .unwrap()
            .starts_with("req_")
    );
    assert_eq!(r.text().await.unwrap(), "Ollaya is running");
    let r = http().head(d.url("/")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    d.client.heartbeat().await.unwrap();
    assert_eq!(
        d.client.version().await.unwrap().version,
        ollaya_server::config::VERSION
    );
    let r = http()
        .get(d.url("/v1/models"))
        .header("x-request-id", "trace-42")
        .send()
        .await
        .unwrap();
    assert_eq!(r.headers()["x-request-id"], "trace-42");
    assert_eq!(r.headers()["x-typesafe-request-id"], "trace-42");
    d.stop().await;
}

async fn unknown_paths_methods_and_reserved() {
    let d = Daemon::laya().await;
    let r = http().get(d.url("/api/nope")).send().await.unwrap();
    assert_eq!(r.status(), 404);
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["code"], "NOT_FOUND");
    let (status, _, body) = post_raw(&d.url("/api/generate"), "{}").await;
    assert_eq!(status, 404);
    assert!(
        body["error"].as_str().unwrap().contains("/api/decide"),
        "{body}"
    );
    let r = http().get(d.url("/api/decide")).send().await.unwrap();
    assert_eq!(r.status(), 405);
    assert!(r.headers().contains_key("allow"), "{:?}", r.headers());
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["code"], "METHOD_NOT_ALLOWED");
    let (status, _, body) = post_raw(&d.url("/api/push"), "{}").await;
    assert_eq!(
        (status, body["code"].as_str()),
        (501, Some("NOT_IMPLEMENTED"))
    );
    d.stop().await;
}

async fn bodies_are_json_whatever_the_content_type() {
    let d = Daemon::laya().await;
    // curl -d sends application/x-www-form-urlencoded: still parsed as JSON.
    let r = http()
        .post(d.url("/api/show"))
        .header("content-type", "application/x-www-form-urlencoded")
        .body(r#"{"model": "laya:en"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let (status, _, body) = post_raw(&d.url("/api/decide"), "{not json").await;
    assert_eq!((status, body["code"].as_str()), (400, Some("INVALID_JSON")));
    let (status, _, body) = post_raw(&d.url("/api/decide"), "").await;
    assert_eq!(
        (status, body["error"].as_str()),
        (400, Some("missing request body"))
    );
    let big = vec![b' '; ollaya_api::MAX_BODY_BYTES + 1];
    let (status, _, body) = post_raw(&d.url("/api/decide"), big).await;
    assert_eq!(
        (status, body["code"].as_str()),
        (413, Some("REQUEST_TOO_LARGE"))
    );
    // TypeSafe-shaped 422 with every issue.
    let (status, headers, body) = post_raw(
        &d.url("/v1/systemone"),
        r#"{"model": "laya", "questions": {"urgency": {"type": "score", "criteria": ["only"]}}}"#,
    )
    .await;
    assert_eq!(status, 422);
    assert!(headers.contains_key("x-typesafe-request-id"));
    assert_eq!(
        body,
        json!({
            "error": "state: Field required; questions.urgency.score.criteria: List should have at least 2 items after validation, not 1",
            "code": "INVALID_REQUEST",
            "detail": [
                {"loc": ["body", "state"], "msg": "Field required", "type": "missing"},
                {"loc": ["body", "questions", "urgency", "score", "criteria"],
                 "msg": "List should have at least 2 items after validation, not 1", "type": "too_short",
                 "ctx": {"field_type": "List", "min_length": 2, "actual_length": 1}}
            ]
        })
    );
    let (status, _, body) = post_raw(&d.url("/api/show"), r#"{"model": "a/b/c/d"}"#).await;
    assert_eq!(status, 422);
    assert_eq!(body["detail"][0]["type"], "model_name");
    d.stop().await;
}

async fn unknown_models_are_404_with_ollama_text() {
    let d = Daemon::laya().await;
    let (status, body) = api_err(d.client.show("nope").await.unwrap_err());
    assert_eq!((status, &body.code), (404, &ErrorCode::ModelNotFound));
    assert_eq!(
        body.error,
        "model \"nope:latest\" not found, try pulling it first"
    );
    let (status, _, body) = post_raw(
        &d.url("/v1/systemone"),
        json!({"model": "jev-latest", "state": "x", "questions": triage()}).to_string(),
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(
        body["error"],
        "model \"jev-latest:latest\" not found, try pulling it first"
    );
    // A router whose target is missing names the target.
    d.client.delete("laya:en").await.unwrap();
    let english = DecideRequest::new(
        "laya",
        json!("Hello there, my friend."),
        serde_json::from_value(triage()).ok(),
    );
    let (status, body) = api_err(d.client.decide(&english).await.unwrap_err());
    assert_eq!(status, 404);
    assert_eq!(
        body.error,
        "model \"laya:en\" not found, try pulling it first (routed from \"laya:latest\")"
    );
    let (status, body) = api_err(d.client.delete("laya:en").await.unwrap_err());
    assert_eq!((status, body.code), (404, ErrorCode::ModelNotFound));
    d.stop().await;
}

async fn tags_show_ps_and_v1_models() {
    let d = Daemon::laya().await;
    let tags = d.client.tags().await.unwrap();
    let names: Vec<&str> = tags.models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names.len(), 3);
    assert!(
        tags.models
            .windows(2)
            .all(|w| w[0].modified_at >= w[1].modified_at)
    );
    let en = tags.models.iter().find(|m| m.name == "laya:en").unwrap();
    assert_eq!(en.details.quantization_level, "F16/F32");
    assert_eq!(en.digest.len(), 64);
    let router = tags
        .models
        .iter()
        .find(|m| m.name == "laya:latest")
        .unwrap();
    assert_eq!(
        (
            router.details.format.as_str(),
            router.details.quantization_level.as_str()
        ),
        ("router", "")
    );

    let show = d.client.show("laya:en").await.unwrap();
    assert_eq!(show.capabilities, ["choice", "score", "noul", "act"]);
    assert_eq!(show.model_info["laya.context_length"], 512);
    assert_eq!(show.model_info["general.languages"], json!(["en"]));
    assert!(show.license.starts_with("Apache License"));
    assert!(show.modelfile.contains("FROM laya:en"));
    let show = d.client.show("laya").await.unwrap();
    let r = show.router.unwrap();
    assert_eq!(
        (r.strategy.as_str(), r.default.as_str()),
        ("script", "english")
    );
    assert_eq!(r.routes["multilingual"], "laya:multilingual");

    let models = d.client.models().await.unwrap();
    let names: Vec<&str> = models.models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["laya:en", "laya:latest", "laya:multilingual"]);
    assert_eq!(models.models[0].release_date, "2026-09-20");
    assert_eq!(
        models.models[1].release_date.len(),
        10,
        "falls back to the pull date"
    );
    assert!(d.client.ps().await.unwrap().models.is_empty());
    d.stop().await;
}

async fn decide_routes_answers_and_unloads() {
    let d = Daemon::laya().await;
    let questions = serde_json::from_value(triage()).unwrap();
    let en = d
        .client
        .decide(&DecideRequest::new(
            "laya",
            json!(
                "Hi, how much would we save by switching to the annual plan? No rush, just curious."
            ),
            Some(questions),
        ))
        .await
        .unwrap();
    assert_eq!(en.model, "laya:en");
    let routing = en.routing.as_ref().unwrap();
    assert_eq!(
        (
            routing.router.as_str(),
            routing.model.as_str(),
            routing.route.as_str(),
            routing.reason.as_str()
        ),
        ("laya:latest", "laya:en", "english", "English Latin text")
    );
    assert!(en.load_duration > 0 && en.total_duration >= en.eval_duration);
    let a = serde_json::to_value(&en.answers).unwrap();
    assert_eq!(a["department"]["choice"], "billing");
    assert_eq!(
        a["department"]["probabilities"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        ["billing", "technical", "account"]
    );
    assert_eq!(a["urgency"]["legend"]["2"], "high");
    assert!(a["refund"].get("confidence").is_none());
    assert!(a["refund"].get("laya").is_none());

    let mut req = DecideRequest::new(
        "laya",
        json!(
            "Mart faturasında iki kez ücret alınmış. Bugün iade edilmezse aboneliğimizi iptal edeceğiz!"
        ),
        serde_json::from_value(triage()).ok(),
    );
    req.extras = vec![ollaya_api::Extra::Laya, ollaya_api::Extra::Logits];
    req.keep_alive = Some(KeepAlive::Forever);
    let tr = d.client.decide(&req).await.unwrap();
    assert_eq!(tr.model, "laya:multilingual");
    assert_eq!(tr.routing.as_ref().unwrap().route, "multilingual");
    let laya = tr.answers["department"].laya.as_ref().unwrap();
    assert_eq!(laya.act_probability.map(|p| p > 0.5), Some(true));
    // The option logits before the temperature, one per option.
    for (qid, a) in &tr.answers {
        let logits = a.logits.as_ref().unwrap();
        let options = req.questions.as_ref().unwrap()[qid].num_options();
        assert_eq!(logits.len(), options, "{qid}");
    }

    let ps = d.client.ps().await.unwrap();
    let names: Vec<&str> = ps.models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["laya:en", "laya:multilingual"]);
    let ml = &ps.models[1];
    assert_eq!(
        (
            ml.device.as_str(),
            ml.details.quantization_level.as_str(),
            ml.size_vram
        ),
        ("cpu", "F32", 0)
    );
    assert_eq!(ml.expires_at, None, "keep_alive -1 keeps it forever");
    assert!(ps.models[0].expires_at.is_some());

    // Unload the router: both targets go.
    let r = d.client.unload("laya").await.unwrap();
    assert_eq!(
        (r.model.as_str(), r.done_reason),
        ("laya:latest", ollaya_api::DoneReason::Unload)
    );
    assert!(d.client.ps().await.unwrap().models.is_empty());
    // Load without deciding.
    let r = d.client.load("laya:en", None).await.unwrap();
    assert_eq!(r.done_reason, ollaya_api::DoneReason::Load);
    assert!(r.load_duration > 0 && r.answers.is_empty());
    d.stop().await;
}

async fn metrics_show_queue_depth_decisions_and_timings() {
    let d = Daemon::start(
        |dir| {
            laya_store(dir);
            let store = Store::open(dir).unwrap();
            add_model(&store, "slow:latest", &["en"], json!({"load_ms": 600}));
        },
        |_| {},
    )
    .await;
    let metrics = || {
        let url = d.url("/metrics");
        async move { http().get(url).send().await.unwrap().text().await.unwrap() }
    };
    let questions: Questions = serde_json::from_value(triage()).unwrap();
    let slow = {
        let (client, questions) = (d.client.clone(), questions.clone());
        tokio::spawn(async move {
            client
                .decide(&DecideRequest::new(
                    "slow",
                    json!("Refund me."),
                    Some(questions),
                ))
                .await
        })
    };
    let mut seen = String::new();
    for _ in 0..40 {
        seen = metrics().await;
        if seen.contains("ollaya_requests_queued{model=\"slow:latest\"} 1") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        seen.contains("ollaya_requests_queued{model=\"slow:latest\"} 1"),
        "waiting for its load counts as queued:\n{seen}"
    );
    slow.await.unwrap().unwrap();
    d.client
        .decide(&DecideRequest::new(
            "laya:en",
            json!("Refund me."),
            Some(questions),
        ))
        .await
        .unwrap();
    for unknown in ["nope", "nope-too"] {
        let _ = d
            .client
            .decide(&DecideRequest::new(unknown, json!("hi"), None))
            .await;
    }
    let text = metrics().await;
    assert!(
        !text.contains("nope"),
        "a made-up name became a series:\n{text}"
    );
    for line in [
        "ollaya_decisions_total{model=\"laya:en\",code=\"OK\"} 1",
        "ollaya_decisions_total{model=\"\",code=\"MODEL_NOT_FOUND\"} 2",
        "ollaya_eval_duration_seconds_count{model=\"laya:en\"} 1",
        "ollaya_model_loaded{model=\"laya:en\",device=\"cpu\"} 1",
        "ollaya_requests_queued{model=\"slow:latest\"} 0",
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing {line:?} in\n{text}"
        );
    }
    d.stop().await;
}

async fn preload_loads_models_before_ready() {
    let ready = |d: &Daemon| {
        let url = d.url("/api/ready");
        async move { http().get(url).send().await.unwrap().status().as_u16() }
    };
    let plain = Daemon::laya().await;
    assert_eq!(
        ready(&plain).await,
        200,
        "nothing to preload: ready at once"
    );
    plain.stop().await;

    let d = Daemon::start(
        |dir| {
            let store = Store::open(dir).unwrap();
            add_model(&store, "slow:latest", &["en"], json!({"load_ms": 500}));
        },
        |c| c.preload = vec!["slow".into(), "nope:missing".into()],
    )
    .await;
    let mut statuses = vec![ready(&d).await];
    while statuses.last() != Some(&200) && statuses.len() < 300 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        statuses.push(ready(&d).await);
    }
    assert_eq!(statuses.first(), Some(&503), "{statuses:?}");
    assert_eq!(
        statuses.last(),
        Some(&200),
        "a failed preload does not block readiness"
    );
    let loaded = d.client.ps().await.unwrap();
    assert_eq!(loaded.models.len(), 1, "{loaded:?}");
    let r = d
        .client
        .decide(&DecideRequest::new(
            "slow",
            json!("Refund me, please."),
            Some(serde_json::from_value(triage()).unwrap()),
        ))
        .await
        .unwrap();
    assert_eq!(r.load_duration, 0, "warm right after ready");
    let kept = d.client.ps().await.unwrap();
    assert_eq!(
        kept.models[0].expires_at, None,
        "a request without keep_alive leaves a preloaded model loaded: {kept:?}"
    );
    d.stop().await;
}

async fn a_passed_deadline_skips_the_decision() {
    let d = Daemon::start(
        |dir| {
            let store = Store::open(dir).unwrap();
            add_model(&store, "slow:latest", &["en"], json!({"load_ms": 400}));
        },
        |_| {},
    )
    .await;
    let body = json!({"model": "slow", "state": "Refund me.",
                      "questions": {"refund": {"type": "noul", "instructions": "Refund?"}}})
    .to_string();
    let send = |timeout: &str| {
        http()
            .post(d.url("/v1/systemone"))
            .header("x-ollaya-timeout-ms", timeout)
            .body(body.clone())
            .send()
    };
    let late = send("100").await.unwrap();
    assert_eq!(late.status().as_u16(), 504);
    let late: Value = late.json().await.unwrap();
    assert_eq!(late["code"], "DEADLINE_EXCEEDED", "{late}");
    let bad = send("soon").await.unwrap();
    assert_eq!(bad.status().as_u16(), 422);
    let ok = send("10000").await.unwrap();
    assert_eq!(
        ok.status().as_u16(),
        200,
        "loaded now, well within the deadline"
    );
    d.stop().await;
}

async fn systemone_is_typesafe_shaped() {
    let d = Daemon::laya().await;
    let (status, headers, body) = post_raw(
        &d.url("/v1/decisions"),
        json!({"model": "laya:en", "state": {"subject": "Invoice", "message": "Need an invoice"},
               "questions": {"tone": {"type": "choice", "criteria": {"calm": null, "angry": "Upset"}}},
               "keep_alive": "bogus-ignored-on-v1"})
        .to_string(),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert!(headers.contains_key("x-typesafe-request-id"));
    let nanos = |name: &str| -> u64 { headers[name].to_str().unwrap().parse().unwrap() };
    let (eval, load, total) = (
        nanos("x-ollaya-eval-duration"),
        nanos("x-ollaya-load-duration"),
        nanos("x-ollaya-total-duration"),
    );
    assert!(eval > 0 && total >= eval + load, "{eval} {load} {total}");
    let keys: Vec<&String> = body.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["model", "answers", "usage"]);
    assert_eq!(body["model"], "laya:en");
    assert_eq!(body["answers"]["tone"]["choice"], "calm");
    let answer_keys: Vec<&String> = body["answers"]["tone"]
        .as_object()
        .unwrap()
        .keys()
        .collect();
    assert_eq!(
        answer_keys,
        ["type", "choice", "confidence", "probabilities"]
    );
    assert_eq!(body["usage"]["output_tokens"], 0);

    // The request shows in the activity log, newest first, and so does a failed one.
    let _ = d
        .client
        .decide(&DecideRequest::new("nope", json!("hi"), None))
        .await;
    let log = d.client.activity().await.unwrap();
    assert_eq!(log.total, 2);
    let [failed, answered] = &log.requests[..] else {
        panic!("{log:?}")
    };
    assert_eq!(failed.error, Some(ErrorCode::ModelNotFound));
    assert_eq!(
        (answered.endpoint.as_str(), answered.model.as_str()),
        ("/v1/decisions", "laya:en")
    );
    assert_eq!((answered.questions, answered.error.clone()), (1, None));
    d.stop().await;
}

async fn systemone_rejects_truncated_state() {
    let d = Daemon::laya().await;
    let request = |state: String| {
        json!({"model": "laya:en", "state": state, "questions": triage()}).to_string()
    };
    for path in ["/v1/systemone", "/v1/decisions"] {
        let (status, _, body) = post_raw(&d.url(path), request("word ".repeat(100))).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(body["model"], "laya:en");
        assert!(body.get("state_truncated").is_none());

        let (status, headers, body) = post_raw(
            &d.url(path),
            request(format!("{}refund", "word ".repeat(100))),
        )
        .await;
        assert_eq!(status, 422, "{path}: {body}");
        assert_eq!(headers["x-typesafe-request-id"], headers["x-request-id"]);
        assert_eq!(
            body,
            json!({
                "error": "state: part of state was dropped to fit the context of laya:en",
                "code": "STATE_TRUNCATED",
                "detail": [{
                    "loc": ["body", "state"],
                    "msg": "part of state was dropped to fit the context of laya:en",
                    "type": "state_truncated",
                    "ctx": {"model": "laya:en"}
                }]
            }),
            "{path}"
        );
    }

    let (status, _, body) = post_raw(
        &d.url("/api/decide"),
        request(format!("{}refund", "word ".repeat(100))),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["state_truncated"], true);
    d.stop().await;
}

async fn model_specific_errors() {
    let d = Daemon::start(
        |dir| {
            let store = Store::open(dir).unwrap();
            add_model(&store, "small:latest", &["en"], json!({"max_options": 100}));
            add_model(&store, "broken:latest", &["en"], json!({"fail_load": true}));
            add_model(
                &store,
                "chatty:latest",
                &["en"],
                json!({"stderr_lines": 10_000}),
            );
        },
        |c| c.load_timeout = Duration::from_secs(30),
    )
    .await;
    // Media the model cannot read are refused before it loads: `broken` would fail to load.
    for (field, what) in [("images", "images"), ("audio", "audio")] {
        let (status, _, body) = post_raw(
            &d.url("/api/decide"),
            json!({"model": "broken", "state": "x", "questions": triage(), field: ["AAAA"]})
                .to_string(),
        )
        .await;
        assert_eq!(status, 422, "{body}");
        assert_eq!(
            body["detail"][0]["msg"],
            format!("broken:latest does not read {what}")
        );
    }
    // About 1 MB of stderr before the runner announces itself: the load must not stall on a
    // full pipe.
    d.client.load("chatty", None).await.unwrap();
    let options: serde_json::Map<String, Value> =
        (0..120).map(|i| (format!("o{i}"), Value::Null)).collect();
    let (status, _, body) = post_raw(
        &d.url("/api/decide"),
        json!({"model": "small", "state": "x", "questions": {"intent": {"type": "choice", "criteria": options}}}).to_string(),
    )
    .await;
    assert_eq!(status, 422, "{body}");
    assert_eq!(body["code"], "TOO_MANY_OPTIONS");
    assert_eq!(
        body["detail"][0]["loc"],
        json!(["body", "questions", "intent", "choice", "criteria"])
    );
    assert_eq!(
        body["detail"][0]["ctx"],
        json!({"options": 120, "model": "small:latest"})
    );

    let long = "word ".repeat(ollaya_api::MAX_STATE_TOKENS + 1);
    let (status, _, body) = post_raw(
        &d.url("/v1/systemone"),
        json!({"model": "small", "state": long, "questions": triage()}).to_string(),
    )
    .await;
    assert_eq!(
        (status, body["code"].as_str()),
        (422, Some("INPUT_TOO_LONG"))
    );

    let (status, _, body) = post_raw(
        &d.url("/v1/systemone"),
        json!({"model": "small", "state": "x"}).to_string(),
    )
    .await;
    assert_eq!(status, 422);
    assert_eq!(
        body["detail"],
        json!([{"loc": ["body", "questions"], "msg": "Field required", "type": "missing"}])
    );

    let (status, _, body) = post_raw(
        &d.url("/api/decide"),
        json!({"model": "small", "state": "CRASH", "questions": triage()}).to_string(),
    )
    .await;
    assert_eq!(
        (status, body["code"].as_str()),
        (500, Some("INFERENCE_FAILED"))
    );

    let r = d
        .client
        .decide(&DecideRequest::new(
            "small",
            json!("fine"),
            serde_json::from_value(triage()).ok(),
        ))
        .await
        .unwrap();
    assert!(!r.state_truncated);
    let r = d
        .client
        .decide(&DecideRequest::new(
            "small",
            json!("w ".repeat(150)),
            serde_json::from_value(triage()).ok(),
        ))
        .await
        .unwrap();
    assert!(r.state_truncated);

    let (status, body) = api_err(d.client.load("broken", None).await.unwrap_err());
    assert_eq!((status, body.code), (500, ErrorCode::ModelLoadFailed));
    assert!(
        body.error.contains("cannot load this model"),
        "{}",
        body.error
    );
    d.stop().await;
}

async fn auth_origin_and_host() {
    let d = Daemon::start(laya_store, |c| {
        c.api_key = Some("s3cret".into());
        c.origins = vec!["https://*.example.com".into()];
    })
    .await;
    // Liveness needs no key.
    assert_eq!(http().get(d.url("/")).send().await.unwrap().status(), 200);
    assert_eq!(
        http()
            .get(d.url("/api/ready"))
            .send()
            .await
            .unwrap()
            .status(),
        200,
        "a health check reads readiness without the key"
    );
    let r = http().get(d.url("/api/tags")).send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert_eq!(r.headers()["www-authenticate"], "Bearer");
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["code"], "UNAUTHORIZED");
    d.client.tags().await.unwrap(); // the client sends the key
    let bearer = |r: reqwest::RequestBuilder| r.header("authorization", "Bearer s3cret");

    let r = bearer(
        http()
            .get(d.url("/api/tags"))
            .header("origin", "http://localhost:5173"),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(
        r.headers()["access-control-allow-origin"],
        "http://localhost:5173"
    );
    let r = bearer(
        http()
            .get(d.url("/api/tags"))
            .header("origin", "https://app.example.com"),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(r.status(), 200);
    let r = bearer(
        http()
            .get(d.url("/api/tags"))
            .header("origin", "https://evil.com"),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(r.status(), 403);
    let r = http()
        .request(reqwest::Method::OPTIONS, d.url("/api/decide"))
        .header("origin", "http://127.0.0.1:3000")
        .header("access-control-request-method", "POST")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 204, "preflight needs no key");
    assert!(
        r.headers()["access-control-allow-headers"]
            .to_str()
            .unwrap()
            .contains("Authorization")
    );

    // DNS rebinding: a foreign Host on a loopback-bound server.
    let addr = d.base.trim_start_matches("http://").to_owned();
    let mut sock = tokio::net::TcpStream::connect(&addr).await.unwrap();
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    sock.write_all(b"GET /api/version HTTP/1.1\r\nHost: attacker.example:11435\r\nAuthorization: Bearer s3cret\r\nConnection: close\r\n\r\n").await.unwrap();
    let mut resp = String::new();
    sock.read_to_string(&mut resp).await.unwrap();
    assert!(resp.starts_with("HTTP/1.1 403"), "{resp}");
    d.stop().await;
}

async fn queue_bound_and_cancellation() {
    let d = Daemon::start(
        |dir| {
            let store = Store::open(dir).unwrap();
            add_model(&store, "slow:latest", &["en"], json!({"load_ms": 1500}));
        },
        |c| c.max_queue = 1,
    )
    .await;
    // A client that gives up while the model loads.
    let impatient = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_millis(300))
        .build()
        .unwrap();
    let body = json!({"model": "slow", "state": "x", "questions": triage()}).to_string();
    let url = d.url("/api/decide");
    let first = tokio::spawn({
        let (impatient, url, body) = (impatient.clone(), url.clone(), body.clone());
        async move { impatient.post(url).body(body).send().await }
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    // The single slot is taken: the next request is refused at once.
    let (status, headers, body_json) = post_raw(&url, body.clone()).await;
    assert_eq!(status, 503, "{body_json}");
    assert_eq!(body_json["code"], "QUEUE_FULL");
    assert_eq!(headers["retry-after"], "1");
    assert!(
        first.await.unwrap().is_err(),
        "the impatient client timed out"
    );
    // The load went on without the client: the model ends up loaded.
    let mut loaded = false;
    for _ in 0..40 {
        if !d.client.ps().await.unwrap().models.is_empty() {
            loaded = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(loaded, "the load continued after the client left");
    let r = d
        .client
        .decide(&DecideRequest::new(
            "slow",
            json!("x"),
            serde_json::from_value(triage()).ok(),
        ))
        .await
        .unwrap();
    assert_eq!(r.load_duration, 0, "warm");
    d.stop().await;
}

/// A static registry (the website's `/v2/...` files) on a random port, with the website's
/// rewrite for manifests by digest (`site/public/_redirects`): `.../manifests/sha256:<hex>` is the
/// file `sha256-<hex>`. Missing files are an HTML 404 page, as there.
async fn registry(dir: PathBuf) -> String {
    let app = axum::Router::new().route(
        "/{*path}",
        axum::routing::get(
            move |axum::extract::Path(path): axum::extract::Path<String>| {
                let file = dir.join(path.replacen("/manifests/sha256:", "/manifests/sha256-", 1));
                async move {
                    match std::fs::read(&file) {
                        Ok(b) => (axum::http::StatusCode::OK, b),
                        Err(_) => (
                            axum::http::StatusCode::NOT_FOUND,
                            b"<!DOCTYPE html><title>Page not found</title>".to_vec(),
                        ),
                    }
                }
            },
        ),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

fn publish(root: &Path, base: &str, name: &str) {
    publish_tag(root, base, name, "latest", 7);
}

/// Publish `name:tag`, whose graph is 4 KiB of `graph`, and keep its manifest by digest as
/// `package.py` does (`manifests/sha256-<hex>`). Returns the digest.
fn publish_tag(root: &Path, base: &str, name: &str, tag: &str, graph: u8) -> String {
    let blobs = root.join("blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    let put = |media_type: &str, bytes: &[u8], precision: Option<&str>| {
        let hex = sha256_hex(bytes);
        std::fs::write(blobs.join(format!("sha256-{hex}")), bytes).unwrap();
        Descriptor {
            media_type: media_type.into(),
            digest: format!("sha256:{hex}"),
            size: bytes.len() as u64,
            urls: vec![format!("{base}/blobs/sha256-{hex}")],
            annotations: precision
                .map(|p| [(ANNOTATION_PRECISION.to_owned(), p.to_owned())].into())
                .unwrap_or_default(),
        }
    };
    let manifest = Manifest {
        schema_version: 2,
        media_type: MANIFEST_V2.into(),
        config: put(
            media::CONFIG,
            br#"{"model_format":"onnx","family":"tiny","parameter_size":"1M"}"#,
            None,
        ),
        layers: vec![
            put(media::GRAPH_ONNX, &[graph; 4096], Some("fp32")),
            put(media::TOKENIZER, b"{}", None),
            put(
                media::DECISION,
                decision_json(json!({})).to_string().as_bytes(),
                None,
            ),
        ],
    };
    let dir = root.join(format!("v2/library/{name}/manifests"));
    std::fs::create_dir_all(&dir).unwrap();
    let bytes = serde_json::to_vec(&manifest).unwrap();
    std::fs::write(dir.join(tag), &bytes).unwrap();
    let hex = sha256_hex(&bytes);
    std::fs::write(dir.join(format!("sha256-{hex}")), &bytes).unwrap();
    format!("sha256:{hex}")
}

async fn pull_streams_ndjson() {
    let remote = tempfile::tempdir().unwrap();
    let base = registry(remote.path().to_owned()).await;
    publish(remote.path(), &base, "tiny");
    let d = Daemon::start(|_| {}, |_| {}).await;
    let name = format!("{base}/library/tiny");

    // Before the stream starts: an unknown model is a real 404.
    let (status, _, body) = post_raw(
        &d.url("/api/pull"),
        json!({"model": format!("{base}/library/nope")}).to_string(),
    )
    .await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["code"], "MODEL_NOT_FOUND");
    assert!(
        body["error"]
            .as_str()
            .unwrap()
            .contains("not found in registry"),
        "{body}"
    );

    let r = http()
        .post(d.url("/api/pull"))
        .body(json!({"model": name}).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["content-type"], "application/x-ndjson");
    let text = r.text().await.unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let statuses: Vec<&str> = lines
        .iter()
        .map(|l| l["status"].as_str().unwrap())
        .collect();
    assert_eq!(statuses.first(), Some(&"pulling manifest"));
    assert_eq!(statuses.last(), Some(&"success"));
    assert_eq!(statuses.iter().filter(|s| **s == "success").count(), 1);
    assert!(
        statuses.contains(&"verifying sha256 digest") && statuses.contains(&"writing manifest")
    );
    let layer = lines.iter().find(|l| l["digest"].is_string()).unwrap();
    assert!(layer["status"].as_str().unwrap().starts_with("pulling ") && layer["total"].is_u64());

    // Present now; a second pull is idempotent, here through the client and `stream: false`.
    let tags = d.client.tags().await.unwrap();
    assert!(
        tags.models
            .iter()
            .any(|m| m.name.ends_with("/library/tiny:latest")),
        "{tags:?}"
    );
    let r = http()
        .post(d.url("/api/pull"))
        .body(json!({"model": name, "stream": false}).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(
        r.json::<Value>().await.unwrap(),
        json!({"status": "success"})
    );
    let mut seen = Vec::new();
    d.client
        .pull(&PullRequest::new(&name), |p| seen.push(p.status.clone()))
        .await
        .unwrap();
    assert_eq!(seen.last().map(String::as_str), Some("success"));

    // The pulled model answers.
    let r = d
        .client
        .decide(&DecideRequest::new(
            &name,
            json!("hello"),
            serde_json::from_value(triage()).ok(),
        ))
        .await
        .unwrap();
    assert!(r.model.ends_with("/library/tiny:latest"));
    d.stop().await;
}

async fn pull_by_digest() {
    let remote = tempfile::tempdir().unwrap();
    let base = registry(remote.path().to_owned()).await;
    let d1 = publish_tag(remote.path(), &base, "tiny", "latest", 7);
    let d2 = publish_tag(remote.path(), &base, "tiny", "latest", 8); // the tag moves
    let d = Daemon::start(|_| {}, |_| {}).await;
    let name = format!("{base}/library/tiny");
    let latest = |m: &str| format!("{name}:latest@{m}");
    let local_digest = |tags: &ollaya_api::TagsResponse, suffix: &str| {
        tags.models
            .iter()
            .find(|m| m.name.ends_with(suffix))
            .map(|m| format!("sha256:{}", m.digest))
    };

    // A digest the registry doesn't have: 404 before the stream starts, saying so.
    let unknown = format!("sha256:{}", "0".repeat(64));
    let (status, _, body) = post_raw(
        &d.url("/api/pull"),
        json!({"model": latest(&unknown)}).to_string(),
    )
    .await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["code"], "MODEL_NOT_FOUND");
    let error = body["error"].as_str().unwrap();
    assert!(
        error.contains(&format!("/library/tiny:latest@{unknown}\""))
            && error.ends_with("it has no manifest with that digest"),
        "{body}"
    );

    // The old version, by digest, under the tag that has moved on since.
    let mut seen = Vec::new();
    d.client
        .pull(&PullRequest::new(latest(&d1)), |p| {
            seen.push(p.status.clone())
        })
        .await
        .unwrap();
    assert_eq!(seen.first().map(String::as_str), Some("pulling manifest"));
    assert_eq!(seen.last().map(String::as_str), Some("success"));
    let tags = d.client.tags().await.unwrap();
    assert_eq!(
        local_digest(&tags, "/library/tiny:latest"),
        Some(d1.clone())
    );

    // A pinned name answers only while the tag holds that manifest.
    let r = d
        .client
        .decide(&DecideRequest::new(
            latest(&d1),
            json!("hello"),
            serde_json::from_value(triage()).ok(),
        ))
        .await
        .unwrap();
    assert!(
        r.model.ends_with(&format!("/library/tiny:latest@{d1}")),
        "{}",
        r.model
    );
    let (status, body) = api_err(
        d.client
            .decide(&DecideRequest::new(
                latest(&d2),
                json!("hello"),
                serde_json::from_value(triage()).ok(),
            ))
            .await
            .unwrap_err(),
    );
    assert_eq!((status, body.code), (404, ErrorCode::ModelNotFound));

    // By digest alone: its own name, next to the tag.
    let r = http()
        .post(d.url("/api/pull"))
        .body(json!({"model": format!("{name}@{d2}"), "stream": false}).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(
        r.json::<Value>().await.unwrap(),
        json!({"status": "success"})
    );
    let tags = d.client.tags().await.unwrap();
    assert_eq!(
        local_digest(&tags, &format!("/library/tiny@{d2}")),
        Some(d2.clone())
    );
    assert_eq!(
        local_digest(&tags, "/library/tiny:latest"),
        Some(d1.clone())
    );

    // A digest can't name a model being written.
    for (path, body, field) in [
        (
            "/api/copy",
            json!({"source": latest(&d1), "destination": format!("{name}:copy@{d1}")}),
            "destination",
        ),
        (
            "/api/create",
            json!({"model": format!("{name}:mine@{d1}"), "from": latest(&d1)}),
            "model",
        ),
    ] {
        let (status, _, body) = post_raw(&d.url(path), body.to_string()).await;
        assert_eq!(status, 422, "{path}: {body}");
        assert_eq!(body["detail"][0]["loc"], json!(["body", field]), "{body}");
        assert_eq!(body["detail"][0]["type"], "model_name", "{body}");
    }

    // A registry that serves another manifest under d1's digest: 502, and nothing changes.
    let dir = remote.path().join("v2/library/tiny/manifests");
    std::fs::copy(
        dir.join(format!("sha256-{}", &d2[7..])),
        dir.join(format!("sha256-{}", &d1[7..])),
    )
    .unwrap();
    let (status, _, body) = post_raw(
        &d.url("/api/pull"),
        json!({"model": latest(&d1)}).to_string(),
    )
    .await;
    assert_eq!(status, 502, "{body}");
    assert_eq!(body["code"], "DIGEST_MISMATCH");
    assert!(
        body["error"]
            .as_str()
            .unwrap()
            .contains("nothing was stored"),
        "{body}"
    );
    let tags = d.client.tags().await.unwrap();
    assert_eq!(local_digest(&tags, "/library/tiny:latest"), Some(d1));
    d.stop().await;
}

async fn create_copy_delete() {
    let d = Daemon::start(
        |dir| {
            laya_store(dir);
            let store = Store::open(dir).unwrap();
            let name = ModelName::parse("laya:en").unwrap();
            let mut entry = store.read_manifest(&name).unwrap().unwrap();
            let calibration = json!({
                "temperature": [6.08, 3.0, 40.0],
                "temperature_map": {"kind": "von-entropy-length-v1", "bias": 0.2056},
                "temperature_range": [0.5, 50.0]
            });
            entry.manifest.layers.push(blob(
                &store,
                media::CALIBRATION,
                calibration.to_string().as_bytes(),
                None,
            ));
            store
                .write_manifest(&name, &serde_json::to_vec(&entry.manifest).unwrap())
                .unwrap();
        },
        |_| {},
    )
    .await;
    d.client
        .create(
            &serde_json::from_value(json!({"model": "inherited", "from": "laya:en"})).unwrap(),
            |_| {},
        )
        .await
        .unwrap();
    let inherited = d.client.show("inherited").await.unwrap();
    assert!(inherited.modelfile.contains("FROM laya:en"));
    assert!(
        !inherited.modelfile.contains("CALIBRATION"),
        "calibration outside the create API must stay inherited"
    );
    let calibration = json!({
        "temperature": [1.6, 1.25, 1.98],
        "temperature_by_options": {"choice:2": 1.9, "score:3-5": 1.25}
    });
    let r = http()
        .post(d.url("/api/create"))
        .body(
            json!({"model": "triage", "from": "laya:en",
                   "questions": {"department": {"type": "choice", "criteria": ["billing", "technical"]}},
                   "calibration": calibration,
                   "parameters": {"precision": "fp32"}, "license": ["MIT", "Apache-2.0"],
                   "description": "Ticket triage"})
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let text = r.text().await.unwrap();
    let statuses: Vec<String> = text
        .lines()
        .map(|l| {
            serde_json::from_str::<Value>(l).unwrap()["status"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert!(
        statuses
            .iter()
            .any(|s| s.starts_with("using existing layer sha256:")),
        "{statuses:?}"
    );
    assert!(
        statuses
            .iter()
            .any(|s| s.starts_with("creating new layer sha256:")),
        "{statuses:?}"
    );
    assert_eq!(
        &statuses[statuses.len() - 2..],
        ["writing manifest", "success"]
    );

    let show = d.client.show("triage").await.unwrap();
    assert_eq!(show.details.parent_model, "laya:en");
    assert_eq!(show.parameters, "precision fp32");
    assert_eq!(show.details.quantization_level, "F32");
    assert_eq!(show.license, "MIT\n\nApache-2.0");
    assert!(show.questions.as_ref().unwrap().contains_key("department"));
    assert!(show.modelfile.contains("FROM laya:en") && show.modelfile.contains("QUESTIONS"));
    let exported_calibration = show
        .modelfile
        .split_once("CALIBRATION \"\"\"\n")
        .expect("the Modelfile must preserve custom calibration")
        .1
        .split_once("\n\"\"\"")
        .unwrap()
        .0;
    assert_eq!(
        serde_json::from_str::<Value>(exported_calibration).unwrap(),
        calibration
    );
    // A model derived from triage without its own calibration shares triage's layer: FROM brings
    // it back, so the Modelfile leaves it out, even though it would round-trip.
    d.client
        .create(
            &serde_json::from_value(json!({"model": "triage-child", "from": "triage"})).unwrap(),
            |_| {},
        )
        .await
        .unwrap();
    let child = d.client.show("triage-child").await.unwrap();
    assert!(child.modelfile.contains("FROM triage"));
    assert!(
        !child.modelfile.contains("CALIBRATION"),
        "an inherited calibration stays inherited: {}",
        child.modelfile
    );
    let models = d.client.models().await.unwrap();
    assert_eq!(
        models
            .models
            .iter()
            .find(|m| m.name == "triage:latest")
            .unwrap()
            .description,
        "Ticket triage"
    );

    // Baked questions answer when the request brings none; the id stands in for instructions.
    let r = d
        .client
        .decide(&DecideRequest::new(
            "triage",
            json!("I was charged twice"),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(r.answers.keys().collect::<Vec<_>>(), ["department"]);

    let (status, body) = api_err(
        d.client
            .create(
                &serde_json::from_value(json!({"model": "x", "from": "missing:tag"})).unwrap(),
                |_| {},
            )
            .await
            .unwrap_err(),
    );
    assert_eq!((status, body.code), (404, ErrorCode::ModelNotFound));

    d.client.copy("triage", "triage-copy").await.unwrap();
    d.client.copy("triage", "triage-copy").await.unwrap(); // overwrite: idempotent
    assert!(d.client.show("triage-copy").await.is_ok());
    d.client.delete("triage-copy").await.unwrap();
    let (status, body) = api_err(d.client.delete("triage-copy").await.unwrap_err());
    assert_eq!((status, body.code), (404, ErrorCode::ModelNotFound));
    let (status, _, body) = post_raw(
        &d.url("/api/copy"),
        json!({"source": "nope", "destination": "x"}).to_string(),
    )
    .await;
    assert_eq!(
        (status, body["code"].as_str()),
        (404, Some("MODEL_NOT_FOUND"))
    );
    d.stop().await;
}

async fn show_modelfile_keeps_a_custom_license() {
    let d = Daemon::laya().await;
    for (model, license) in [("short", "MIT"), ("long", "MIT\n\nApache-2.0")] {
        d.client
            .create(
                &serde_json::from_value(
                    json!({"model": model, "from": "laya:en", "license": license}),
                )
                .unwrap(),
                |_| {},
            )
            .await
            .unwrap();
        let show = d.client.show(model).await.unwrap();
        // Even a one-line license goes in a `"""` block: a bare LICENSE value is read as a path.
        assert!(
            show.modelfile
                .contains(&format!("\nLICENSE \"\"\"\n{license}\n\"\"\"\n")),
            "{}",
            show.modelfile
        );
    }

    // A license the model shares with its parent is inherited: FROM brings it back.
    d.client
        .create(
            &serde_json::from_value(json!({"model": "child", "from": "long"})).unwrap(),
            |_| {},
        )
        .await
        .unwrap();
    let show = d.client.show("child").await.unwrap();
    assert_eq!(show.license, "MIT\n\nApache-2.0");
    assert!(!show.modelfile.contains("LICENSE"), "{}", show.modelfile);
    d.stop().await;
}

async fn create_rejects_an_unavailable_precision() {
    // Most of the library is fp32-only. `solo` is such a base; `solo:vision` adds an fp16 image
    // graph, which is not a main graph and so cannot be pinned.
    let d = Daemon::start(
        |dir| {
            laya_store(dir);
            let store = Store::open(dir).unwrap();
            let laya = ModelName::parse("laya:en").unwrap();
            let mut manifest = store.read_manifest(&laya).unwrap().unwrap().manifest;
            manifest.layers.retain(|l| {
                l.annotations.get(ANNOTATION_PRECISION).map(String::as_str) != Some("fp16")
            });
            let write = |name: &str, manifest: &Manifest| {
                let name = ModelName::parse(name).unwrap();
                let bytes = serde_json::to_vec(manifest).unwrap();
                store.write_manifest(&name, &bytes).unwrap();
            };
            write("solo", &manifest);
            let mut vision = blob(&store, media::GRAPH_ONNX, b"image graph", Some("fp16"));
            vision
                .annotations
                .insert(ANNOTATION_GRAPH.into(), "vision".into());
            manifest.layers.push(vision);
            write("solo:vision", &manifest);
        },
        |_| {},
    )
    .await;
    let create = |model: &str, from: &str, precision: &str| {
        let req = json!({"model": model, "from": from, "parameters": {"precision": precision}});
        let client = &d.client;
        async move {
            client
                .create(&serde_json::from_value(req).unwrap(), |_| {})
                .await
        }
    };
    let digest = async |model: &str| {
        let tags = d.client.tags().await.unwrap();
        tags.models
            .into_iter()
            .find(|m| m.name == model)
            .map(|m| m.digest)
    };

    // A precision the base carries pins as before, on either kind of base.
    create("pinned", "solo", "fp32").await.unwrap();
    create("laya-fp16", "laya:en", "fp16").await.unwrap();
    assert_eq!(
        d.client.show("laya-fp16").await.unwrap().parameters,
        "precision fp16"
    );
    let before = digest("pinned:latest").await.unwrap();

    for (model, from) in [
        ("unpinned", "solo"),
        ("pinned", "solo"),
        ("unpinned", "solo:vision"),
    ] {
        let (status, body) = api_err(create(model, from, "fp16").await.unwrap_err());
        assert_eq!(
            (status, &body.code),
            (422, &ErrorCode::InvalidRequest),
            "{model} from {from}"
        );
        assert!(
            body.error.contains("has no fp16 graph"),
            "{model} from {from}: {}",
            body.error
        );
    }
    // Nothing was written: no new model, and the existing one is untouched.
    let (status, _) = api_err(d.client.show("unpinned").await.unwrap_err());
    assert_eq!(status, 404);
    assert_eq!(digest("pinned:latest").await.unwrap(), before);
    d.client.show("pinned").await.unwrap();
    d.stop().await;
}

async fn show_modelfile_keeps_a_multi_line_description() {
    let d = Daemon::laya().await;
    let description = "Ticket triage\nRoutes billing and technical tickets.";
    d.client
        .create(
            &serde_json::from_value(
                json!({"model": "triage", "from": "laya:en", "description": description}),
            )
            .unwrap(),
            |_| {},
        )
        .await
        .unwrap();
    let show = d.client.show("triage").await.unwrap();
    // A Modelfile reads a multi-line value only from a `"""` block; on one line, the second
    // line would be parsed as a directive.
    assert!(
        show.modelfile
            .contains(&format!("\nDESCRIPTION \"\"\"\n{description}\n\"\"\"\n")),
        "{}",
        show.modelfile
    );

    d.client
        .create(
            &serde_json::from_value(
                json!({"model": "short", "from": "laya:en", "description": "Ticket triage"}),
            )
            .unwrap(),
            |_| {},
        )
        .await
        .unwrap();
    let show = d.client.show("short").await.unwrap();
    assert!(
        show.modelfile.contains("\nDESCRIPTION Ticket triage\n"),
        "{}",
        show.modelfile
    );
    d.stop().await;
}

// ------------------------------------------------------------------------------------------------
// Harness

type Test = fn() -> Pin<Box<dyn Future<Output = ()>>>;

macro_rules! tests {
    ($($name:ident),* $(,)?) => {
        vec![$((stringify!($name), (|| Box::pin($name()) as Pin<Box<dyn Future<Output = ()>>>) as Test)),*]
    };
}

async fn presets_create_show_decide_delete() {
    let d = Daemon::laya().await;
    let builtin = d.client.presets().await.unwrap().presets;
    assert_eq!(builtin.len(), ollaya_api::presets::NAMES.len());
    assert!(builtin.iter().all(|p| p.builtin));

    let create = |name: &str| ollaya_api::CreatePresetRequest {
        name: name.into(),
        questions: serde_json::from_value(triage()).unwrap(),
        description: Some("Ticket routing".into()),
        state: None,
    };
    d.client.create_preset(&create("my-triage")).await.unwrap();
    // A built-in name, or one that is not a file name, is a 422 on `name`.
    for bad in ["triage", "../x", "Mine"] {
        let (status, body) = api_err(d.client.create_preset(&create(bad)).await.unwrap_err());
        assert_eq!(
            (status, body.detail.unwrap()[0].path()),
            (422, "name".into()),
            "{bad}"
        );
    }
    let list = d.client.presets().await.unwrap().presets;
    let mine = list.last().unwrap();
    assert_eq!((mine.name.as_str(), mine.builtin), ("my-triage", false));
    assert_eq!(mine.questions, ["department", "urgency", "refund"]);
    assert!(mine.modified_at.is_some());
    let shown = d.client.show_preset("my-triage").await.unwrap();
    assert_eq!(shown.description.as_deref(), Some("Ticket routing"));
    assert!(d.client.show_preset("triage").await.unwrap().builtin);

    // A preset stands in for `questions`, and answers the same.
    let state = json!("Hi, how much would we save by switching to the annual plan?");
    let mut req = DecideRequest::new("laya", state.clone(), None);
    req.preset = Some("my-triage".into());
    let by_preset = d.client.decide(&req).await.unwrap();
    let by_questions = d
        .client
        .decide(&DecideRequest::new(
            "laya",
            state.clone(),
            serde_json::from_value(triage()).ok(),
        ))
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(&by_preset.answers).unwrap(),
        serde_json::to_value(&by_questions.answers).unwrap()
    );
    let mut both = DecideRequest::new("laya", state.clone(), serde_json::from_value(triage()).ok());
    both.preset = Some("my-triage".into());
    assert_eq!(api_err(d.client.decide(&both).await.unwrap_err()).0, 422);

    // A state template takes plain text; `requires` picks the questions a state can answer.
    d.client
        .create_preset(&ollaya_api::CreatePresetRequest {
            name: "shaped".into(),
            questions: serde_json::from_value(json!({
                "refund": {"type": "noul", "instructions": "Asks for a refund.", "requires": ["ticket"]},
                "urgency": {"type": "score", "criteria": ["low", "high"], "requires": ["ticket", "plan"]},
            }))
            .unwrap(),
            description: None,
            state: Some(json!({"ticket": "{text}"})),
        })
        .await
        .unwrap();
    assert_eq!(
        d.client.show_preset("shaped").await.unwrap().state,
        Some(json!({"ticket": "{text}"}))
    );
    let mut shaped = DecideRequest::new("laya", json!("I want my money back"), None);
    shaped.preset = Some("shaped".into());
    let r = d.client.decide(&shaped).await.unwrap();
    assert_eq!(r.answers.keys().collect::<Vec<_>>(), ["refund"]);
    shaped.state = Some(json!({"ticket": "refund please", "plan": "pro"}));
    assert_eq!(d.client.decide(&shaped).await.unwrap().answers.len(), 2);
    shaped.state = Some(json!({"other": 1}));
    let (status, body) = api_err(d.client.decide(&shaped).await.unwrap_err());
    assert_eq!(
        (status, body.detail.unwrap()[0].path()),
        (422, "state".into())
    );
    d.client.delete_preset("shaped").await.unwrap();

    req.preset = Some("nope".into());
    let (status, body) = api_err(d.client.decide(&req).await.unwrap_err());
    assert_eq!((status, body.code), (404, ollaya_api::ErrorCode::NotFound));

    let (status, _) = api_err(d.client.delete_preset("triage").await.unwrap_err());
    assert_eq!(status, 403);
    d.client.delete_preset("my-triage").await.unwrap();
    assert_eq!(
        api_err(d.client.delete_preset("my-triage").await.unwrap_err()).0,
        404
    );
    assert_eq!(
        d.client.presets().await.unwrap().presets.len(),
        ollaya_api::presets::NAMES.len()
    );
    d.stop().await;
}

async fn gguf_runner_that_dies_on_the_gpu_restarts_on_the_cpu() {
    let d = Daemon::start(
        |dir| {
            let store = Store::open(dir).unwrap();
            add_gguf_model(&store, "fragile:latest", json!({"abort_unless_cpu": true}));
            add_gguf_model(&store, "broken:latest", json!({"fail_load": true}));
            add_gguf_media_model(&store, "sees:latest", json!({}), true, false);
            add_gguf_media_model(&store, "hears:latest", json!({}), true, true);
        },
        |c| {
            c.device = "auto".into();
            c.load_timeout = Duration::from_secs(30);
        },
    )
    .await;
    d.client.load("fragile", None).await.unwrap();
    let ps = d.client.ps().await.unwrap();
    let devices: Vec<(&str, &str)> = ps
        .models
        .iter()
        .map(|m| (m.name.as_str(), m.device.as_str()))
        .collect();
    assert_eq!(devices, [("fragile:latest", "cpu")]);
    // A model that fails everywhere still reports its error.
    let (status, body) = api_err(d.client.load("broken", None).await.unwrap_err());
    assert_eq!(status, 500, "{body:?}");
    assert!(body.error.contains("cannot load this model"), "{body:?}");
    // The media a model reads, as clients discover them.
    for (name, caps) in [
        ("broken", &["choice", "score", "noul"][..]),
        ("sees", &["choice", "score", "noul", "vision"]),
        ("hears", &["choice", "score", "noul", "vision", "audio"]),
    ] {
        assert_eq!(d.client.show(name).await.unwrap().capabilities, caps);
    }
    d.stop().await;
}

async fn read_only_refuses_store_changes() {
    let d = Daemon::start(laya_store, |c| c.read_only = true).await;
    let read_only = |e: ClientError, what: &str| {
        let (status, body) = api_err(e);
        assert_eq!((status, &body.code), (403, &ErrorCode::ReadOnly), "{what}");
        assert!(body.error.contains("read-only"), "{what}: {}", body.error);
    };
    read_only(
        d.client
            .pull(&PullRequest::new("laya:multilingual"), |_| {})
            .await
            .unwrap_err(),
        "pull",
    );
    let create = serde_json::from_value(json!({"model": "mine", "from": "laya:en"})).unwrap();
    read_only(
        d.client.create(&create, |_| {}).await.unwrap_err(),
        "create",
    );
    read_only(d.client.copy("laya:en", "mine").await.unwrap_err(), "copy");
    read_only(d.client.delete("laya:en").await.unwrap_err(), "delete");
    let preset = ollaya_api::CreatePresetRequest {
        name: "my-triage".into(),
        questions: serde_json::from_value(triage()).unwrap(),
        description: None,
        state: None,
    };
    read_only(
        d.client.create_preset(&preset).await.unwrap_err(),
        "create preset",
    );
    read_only(
        d.client.delete_preset("my-triage").await.unwrap_err(),
        "delete preset",
    );
    for path in ["/api/push", "/api/blobs/sha256:00"] {
        let (status, _, body) = post_raw(&d.url(path), "{}").await;
        assert_eq!(
            (status, body["code"].as_str()),
            (403, Some("READ_ONLY")),
            "{path}"
        );
    }

    // Nothing changed, and everything that only reads or decides still works.
    let tags = d.client.tags().await.unwrap();
    let mut names: Vec<_> = tags.models.iter().map(|m| m.name.as_str()).collect();
    names.sort_unstable();
    assert!(
        names.contains(&"laya:en") && !names.contains(&"mine:latest"),
        "{names:?}"
    );
    d.client.show("laya:en").await.unwrap();
    d.client.presets().await.unwrap();
    d.client.version().await.unwrap();
    let answer = d
        .client
        .decide(&DecideRequest::new(
            "laya:en",
            json!("Hi, how much would we save by switching to the annual plan?"),
            serde_json::from_value(triage()).ok(),
        ))
        .await
        .unwrap();
    assert_eq!(answer.model, "laya:en");
    assert!(!d.client.ps().await.unwrap().models.is_empty());
    d.stop().await;
}

// ------------------------------------------------------------------------------------------------
// The log guard: the daemon never logs request content

/// The content fields of a request. Each one gets its own marker.
const CONTENT: [&str; 14] = [
    "state",
    "state key",
    "state value",
    "question id",
    "instructions",
    "choice option",
    "choice description",
    "score label",
    "noul when_true",
    "noul when_false",
    "type tag",
    "image",
    "preset description",
    "model description",
];

/// The marker of a content field: an unusual word with a non-ASCII letter and a quote, so that
/// its escaped forms differ from the plain one.
fn marker(field: &str) -> String {
    let i = CONTENT.iter().position(|f| *f == field).unwrap();
    format!("Kq{i:02}zx{i:02}é\"j{i:02}W")
}

/// What a log line must not hold for `marker`: the marker and each 6-character part of it, plain
/// and escaped as Rust's `{:?}`, Rust's `escape_default` and ASCII-only JSON write them.
fn needles(marker: &str) -> Vec<String> {
    let chars: Vec<char> = marker.chars().collect();
    let parts = std::iter::once(marker.to_owned()).chain(chars.windows(6).map(String::from_iter));
    parts
        .flat_map(|p| {
            let debug = format!("{p:?}");
            let ascii_json: String = p
                .chars()
                .map(|c| match c {
                    '"' => "\\\"".to_owned(),
                    c if c.is_ascii() => c.to_string(),
                    c => format!("\\u{:04x}", c as u32),
                })
                .collect();
            [
                debug[1..debug.len() - 1].to_owned(),
                p.escape_default().to_string(),
                ascii_json,
                p,
            ]
        })
        .collect()
}

/// The lines of `log` that hold a marker in any letter case, with each marker shown as the name
/// of its field.
fn leaks(log: &str) -> Vec<String> {
    let needles: Vec<(&str, Vec<String>)> = CONTENT
        .iter()
        .map(|field| (*field, needles(&marker(field))))
        .collect();
    let lower: Vec<(&str, Vec<String>)> = needles
        .iter()
        .map(|(field, ns)| (*field, ns.iter().map(|n| n.to_lowercase()).collect()))
        .collect();
    log.lines()
        .filter(|line| {
            let line = line.to_lowercase();
            lower
                .iter()
                .flat_map(|(_, ns)| ns)
                .any(|n| line.contains(n))
        })
        .map(|line| {
            let mut shown = line.to_owned();
            for (field, ns) in &needles {
                for n in ns {
                    for form in [n.clone(), n.to_lowercase(), n.to_uppercase()] {
                        shown = shown.replace(&form, &format!("<{field}>"));
                    }
                }
            }
            shown
        })
        .collect()
}

/// What the daemon logs while a capture runs: its events and `log` records, its runners'
/// standard error (which it logs), and panic messages.
static CAPTURED: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn capture(text: &str) {
    if let Some(log) = CAPTURED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        log.push_str(text);
    }
}

struct CaptureWriter;

impl std::io::Write for CaptureWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        capture(&String::from_utf8_lossy(buf));
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Each route that takes content, with a marker in each content field, in requests that succeed,
/// fail validation, are not JSON, name an unknown model, or make a runner fail.
async fn send_content() {
    let m = marker;
    let d = Daemon::start(
        |dir| {
            laya_store(dir);
            let store = Store::open(dir).unwrap();
            add_model(&store, "broken:latest", &["en"], json!({"fail_load": true}));
            // A preset file that no longer parses: from another version, or edited by hand.
            let file = json!({"description": m("preset description"), "questions": {
                m("question id"): {"type": "score", "instructions": m("instructions"),
                                   "criteria": m("score label")}}});
            std::fs::create_dir_all(dir.join("presets")).unwrap();
            std::fs::write(dir.join("presets/broken.json"), file.to_string()).unwrap();
        },
        |_| {},
    )
    .await;
    let questions = json!({
        m("question id"): {"type": "choice", "instructions": m("instructions"),
                           "criteria": {m("choice option"): m("choice description"), "other": "Else"}},
        "urgency": {"type": "score", "instructions": m("instructions"),
                    "criteria": [m("score label"), "high"]},
        "refund": {"type": "noul", "instructions": m("instructions"),
                   "criteria": {"when_true": m("noul when_true"), "when_false": m("noul when_false")}},
    });
    let invalid = json!({
        m("question id"): {"type": m("type tag"), "instructions": m("instructions")},
        "urgency": {"type": "score", "criteria": m("score label")},
    });
    let object_state = json!({m("state key"): m("state value")});
    let not_json = |body: Value| {
        let text = body.to_string();
        text[..text.len() - 1].to_owned() + ", "
    };
    let mut cases: Vec<(&str, String, u16)> = Vec::new();
    for route in ["/api/decide", "/v1/systemone", "/v1/decisions"] {
        let ok = json!({"model": "laya", "state": m("state"), "questions": questions});
        cases.extend([
            (route, ok.to_string(), 200),
            (route, not_json(ok), 400),
            (
                route,
                json!({"model": "laya:en", "state": object_state, "questions": questions})
                    .to_string(),
                200,
            ),
            (
                route,
                json!({"model": "laya", "state": m("state"), "questions": invalid,
                       "images": [m("image")]})
                .to_string(),
                422,
            ),
            (
                route,
                json!({"model": "nope", "state": m("state"), "questions": questions}).to_string(),
                404,
            ),
            // The fake runner fails a state with CRASH in it.
            (
                route,
                json!({"model": "laya:en", "state": format!("CRASH {}", m("state")),
                       "questions": questions})
                .to_string(),
                500,
            ),
            (
                route,
                json!({"model": "broken", "state": m("state"), "questions": questions}).to_string(),
                500,
            ),
        ]);
    }
    let preset = json!({"name": "mine", "description": m("preset description"),
                        "questions": questions});
    let create = json!({"model": "mine", "from": "laya:en", "questions": questions,
                        "description": m("model description"), "stream": false});
    cases.extend([
        ("/api/presets/create", preset.to_string(), 200),
        ("/api/presets/create", not_json(preset), 400),
        (
            "/api/presets/create",
            json!({"name": "mine", "description": m("preset description"), "questions": invalid})
                .to_string(),
            422,
        ),
        (
            "/api/decide",
            json!({"model": "laya", "state": m("state"), "preset": "mine"}).to_string(),
            200,
        ),
        (
            "/api/decide",
            json!({"model": "laya", "state": m("state"), "preset": "broken"}).to_string(),
            500,
        ),
        (
            "/api/presets/show",
            json!({"name": "broken"}).to_string(),
            500,
        ),
        ("/api/create", create.to_string(), 200),
        ("/api/create", not_json(create), 400),
        (
            "/api/create",
            json!({"model": "mine2", "from": "laya:en", "questions": invalid,
                   "description": m("model description")})
            .to_string(),
            422,
        ),
    ]);
    for (route, body, want) in cases {
        let (status, _, _) = post_raw(&d.url(route), body).await;
        // The body is left out: it can quote the markers.
        assert_eq!(status, want, "{route}");
    }
    // Listing the presets reads the file that no longer parses.
    let r = http().get(d.url("/api/presets")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    d.stop().await;
}

/// The daemon's log holds no request content, at the default level (`info`) and at the most
/// verbose one (`trace`).
async fn logs_hold_no_request_content() {
    // The check itself: a short part of a marker, in any letter case or escaped form, is a leak.
    let m = marker("instructions");
    let part: String = m.chars().skip(2).take(6).collect();
    for line in [
        format!("x {part} y"),
        m.to_uppercase(),
        format!("{m:?}"),
        m.escape_default().to_string(),
        m.replace('é', "\\u00E9").replace('"', "\\\""),
    ] {
        assert_eq!(leaks(&line).len(), 1, "{line}");
    }
    assert!(leaks("Kq04 zx04").is_empty());

    let builder = tracing_subscriber::fmt()
        .with_env_filter("trace")
        .with_ansi(false)
        .with_writer(|| CaptureWriter)
        .with_filter_reloading();
    let level = builder.reload_handle();
    // Also sends `log` records to the capture, at every level.
    builder.init();
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        capture(&format!("{info}\n"));
        previous(info);
    }));
    let mut leaked = Vec::new();
    for filter in ["info", "trace"] {
        level.reload(EnvFilter::new(filter)).unwrap();
        *CAPTURED.lock().unwrap() = Some(String::new());
        send_content().await;
        let log = CAPTURED.lock().unwrap().take().unwrap();
        assert!(!log.is_empty(), "nothing captured at {filter}");
        leaked.extend(leaks(&log).into_iter().map(|l| format!("at {filter}: {l}")));
    }
    level.reload(EnvFilter::new("off")).unwrap();
    assert!(
        leaked.is_empty(),
        "request content in the log:\n{}",
        leaked.join("\n")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("runner") {
        fake_runner::main(&args[2..]);
        return;
    }
    let filter = args.iter().skip(1).find(|a| !a.starts_with('-')).cloned();
    let all: Vec<(&str, Test)> = tests![
        liveness_version_and_request_ids,
        unknown_paths_methods_and_reserved,
        bodies_are_json_whatever_the_content_type,
        unknown_models_are_404_with_ollama_text,
        tags_show_ps_and_v1_models,
        decide_routes_answers_and_unloads,
        metrics_show_queue_depth_decisions_and_timings,
        preload_loads_models_before_ready,
        a_passed_deadline_skips_the_decision,
        systemone_is_typesafe_shaped,
        systemone_rejects_truncated_state,
        model_specific_errors,
        auth_origin_and_host,
        queue_bound_and_cancellation,
        pull_streams_ndjson,
        pull_by_digest,
        create_copy_delete,
        show_modelfile_keeps_a_custom_license,
        create_rejects_an_unavailable_precision,
        show_modelfile_keeps_a_multi_line_description,
        gguf_runner_that_dies_on_the_gpu_restarts_on_the_cpu,
        presets_create_show_decide_delete,
        read_only_refuses_store_changes,
        logs_hold_no_request_content,
    ];
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (mut passed, mut failed) = (0, Vec::new());
    for (name, test) in all {
        if filter.as_deref().is_some_and(|f| !name.contains(f)) {
            continue;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.block_on(test())));
        match result {
            Ok(()) => {
                println!("test {name} ... ok");
                passed += 1;
            }
            Err(_) => {
                println!("test {name} ... FAILED");
                failed.push(name);
            }
        }
    }
    let verdict = if failed.is_empty() { "ok" } else { "FAILED" };
    println!(
        "\ntest result: {verdict}. {passed} passed; {} failed",
        failed.len()
    );
    if !failed.is_empty() {
        println!("failures: {failed:?}");
        std::process::exit(1);
    }
}
