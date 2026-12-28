//! Browser port: exposes every backend command, plus filesystem, dialog,
//! path and HTTP-proxy helpers, over a local HTTP + WebSocket server so the
//! React frontend can run in a normal browser instead of a Tauri webview.
//!
//! Endpoints (all under /api):
//!   POST /invoke/:cmd      JSON args (camelCase, like Tauri) -> JSON result, 400 + JSON error
//!   GET  /ws               backend events as {"event": name, "payload": ...}
//!   GET  /env              base directories, platform, version
//!   POST /fs/:op           filesystem helpers used by the @tauri-apps/plugin-fs shim
//!   GET  /fs/raw?path=     raw file bytes (convertFileSrc / readFile)
//!   POST /fs/write?path=   raw body written to file (writeFile)
//!   POST /dialog/:kind     native macOS file dialogs via osascript (open/save)
//!   POST /open             open a path or URL with the OS default handler
//!   ANY  /proxy            CORS-free HTTP proxy for @tauri-apps/plugin-http fetch

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::{
    body::{Bytes, StreamBody},
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path, Query,
    },
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{any, get, post},
    Extension, Json, Router,
};
use futures_util::StreamExt;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{AppHandle, Listener, Manager};
use tokio::sync::broadcast;


/// Every event name the backend emits (tauri-specta events + raw `app.emit` calls).
const EVENT_NAMES: &[&str] = &[
    "best-moves-payload",
    "clock-update-event",
    "database-progress",
    "game-move-event",
    "game-over-event",
    "progress-event",
    "access_token",
    "convert_progress",
    "search_progress",
];

#[derive(Clone)]
struct Ctx {
    app: AppHandle,
    events: broadcast::Sender<String>,
    /// Connected browser tabs. When the last one goes away we stop all engines,
    /// mirroring the desktop app killing them on exit.
    clients: Arc<AtomicUsize>,
}

pub fn spawn(app: AppHandle) {
    let (tx, _) = broadcast::channel::<String>(4096);
    for name in EVENT_NAMES {
        let tx = tx.clone();
        let name_json = serde_json::to_string(name).unwrap();
        app.listen_any(*name, move |event| {
            let payload = event.payload();
            let payload = if payload.is_empty() { "null" } else { payload };
            let _ = tx.send(format!(
                r#"{{"type":"event","event":{},"payload":{}}}"#,
                name_json, payload
            ));
        });
    }

    // Engines paused in tabs you've left keep their network loaded (several GB
    // for Lc0 BT4). Quit any that have been idle for a minute; they restart on demand.
    let reaper_app = app.clone();
    tauri::async_runtime::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(15));
        loop {
            tick.tick().await;
            let state = reaper_app.state::<crate::AppState>();
            crate::chess::reap_idle_engines(&state, std::time::Duration::from_secs(60), None).await;
        }
    });

    let ctx = Ctx {
        app,
        events: tx,
        clients: Arc::new(AtomicUsize::new(0)),
    };
    tauri::async_runtime::spawn(async move {
        let addr = SocketAddr::from(([127, 0, 0, 1], backend_port()));
        let router = Router::new()
            .route("/api/invoke/:cmd", post(invoke))
            .route("/api/ws", get(ws))
            .route("/api/env", get(env))
            .route("/api/fs/raw", get(fs_raw))
            .route("/api/fs/write", post(fs_write))
            .route("/api/fs/:op", post(fs_op))
            .route("/api/dialog/:kind", post(dialog))
            .route("/api/open", post(open_external))
            .route("/api/proxy", any(proxy))
            .layer(middleware::from_fn(guard))
            .layer(Extension(ctx));
        log::info!("KydnoChess web backend listening on http://{addr}");
        if let Err(e) = axum::Server::bind(&addr)
            .serve(router.into_make_service())
            .await
        {
            log::error!("web backend stopped: {e}");
        }
    });
}

fn port_from_env(name: &str, default: u16) -> u16 {
    std::env::var(name)
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(default)
}

/// Port of this server.
fn backend_port() -> u16 {
    port_from_env("EN_CROISSANT_WEB_PORT", 1422)
}

/// Port Vite serves the app on.
fn frontend_port() -> u16 {
    port_from_env("EN_CROISSANT_FRONTEND_PORT", 1420)
}

/// Whether a page's origin is the app itself, not something else on this machine.
fn is_app_origin(origin: &str, ports: [u16; 2]) -> bool {
    ["http://localhost:", "http://127.0.0.1:"]
        .iter()
        .find_map(|prefix| origin.strip_prefix(prefix))
        .and_then(|port| port.parse::<u16>().ok())
        .is_some_and(|port| ports.contains(&port))
}

/// Only accept requests addressed to localhost (blocks DNS rebinding) and, where the
/// browser names an Origin, from the app's own pages. Refuse requests browsers mark as
/// cross-site or as opening a page: nothing here is a page, and one would run with the
/// app's rights. Require a custom header on everything but plain reads (it forces a CORS
/// preflight, which we never answer, so other websites can't drive this server) and on
/// the proxy, which hands back what other websites send.
async fn guard<B>(req: Request<B>, next: Next<B>) -> Response {
    let headers = req.headers();
    let host = headers
        .get("host")
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");
    let host_name = host.rsplit_once(':').map(|(h, _)| h).unwrap_or(host);
    if !matches!(host_name, "localhost" | "127.0.0.1" | "[::1]") {
        return (StatusCode::FORBIDDEN, "bad host").into_response();
    }
    if let Some(origin) = headers.get("origin").and_then(|o| o.to_str().ok()) {
        if !is_app_origin(origin, [frontend_port(), backend_port()]) {
            return (StatusCode::FORBIDDEN, "bad origin").into_response();
        }
    }
    // Browsers mark requests made by other websites (images, scripts, forms
    // pointing here) as cross-site, even plain GETs that carry no Origin.
    if headers
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("cross-site"))
    {
        return (StatusCode::FORBIDDEN, "cross-site request").into_response();
    }
    if headers
        .get("sec-fetch-mode")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("navigate"))
    {
        return (StatusCode::FORBIDDEN, "not a page").into_response();
    }
    let path = req.uri().path();
    let is_plain_read = req.method() == Method::GET && path != "/api/proxy";
    if !is_plain_read && path != "/api/ws" && headers.get("x-kydnochess").is_none() {
        return (StatusCode::FORBIDDEN, "missing x-kydnochess header").into_response();
    }
    let mut response = next.run(req).await;
    // For browsers that don't say they are opening a page: it can't run scripts as the app.
    let headers = response.headers_mut();
    headers.insert(
        "content-security-policy",
        HeaderValue::from_static("sandbox"),
    );
    headers.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    response
}

// ---------------------------------------------------------------------------
// Command dispatch
// ---------------------------------------------------------------------------

struct CmdError(StatusCode, Value);

impl IntoResponse for CmdError {
    fn into_response(self) -> Response {
        (self.0, Json(self.1)).into_response()
    }
}

fn arg<T: DeserializeOwned>(args: &Value, key: &str) -> Result<T, CmdError> {
    let v = args.get(key).cloned().unwrap_or(Value::Null);
    serde_json::from_value(v).map_err(|e| {
        CmdError(
            StatusCode::BAD_REQUEST,
            Value::String(format!("invalid argument `{key}`: {e}")),
        )
    })
}

fn ok<T: Serialize>(v: T) -> Result<Json<Value>, CmdError> {
    serde_json::to_value(v)
        .map(Json)
        .map_err(|e| CmdError(StatusCode::INTERNAL_SERVER_ERROR, Value::String(e.to_string())))
}

fn res<T: Serialize, E: Serialize>(r: Result<T, E>) -> Result<Json<Value>, CmdError> {
    match r {
        Ok(v) => ok(v),
        Err(e) => Err(CmdError(
            StatusCode::BAD_REQUEST,
            serde_json::to_value(e).unwrap_or(Value::Null),
        )),
    }
}

async fn invoke(
    Extension(ctx): Extension<Ctx>,
    Path(cmd): Path<String>,
    body: Bytes,
) -> Result<Json<Value>, CmdError> {
    let a: Value = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body)
            .map_err(|e| CmdError(StatusCode::BAD_REQUEST, Value::String(e.to_string())))?
    };
    dispatch(ctx.app.clone(), cmd, a).await
}

/// Runs one backend command. Shared by the HTTP endpoint and the WebSocket
/// invoke channel (used by the browser, since some commands — e.g. an engine
/// search — stay pending for as long as the engine runs, exactly like Tauri,
/// and would otherwise exhaust the browser's per-host HTTP connection limit).
async fn dispatch(app: AppHandle, cmd: String, a: Value) -> Result<Json<Value>, CmdError> {
    let a = &a;
    let st = || app.state::<crate::AppState>();

    use crate::*;
    match cmd.as_str() {
        "close_splashscreen" => ok(()),
        "recognize_chess_image" => res(vision::recognize_chess_image(app.clone(), arg(a, "path")?).await),
        "get_best_moves" => res(chess::get_best_moves(
            arg(a, "id")?, arg(a, "engine")?, arg(a, "tab")?, arg(a, "goMode")?, arg(a, "options")?,
            app.clone(), st(),
        ).await),
        "analyze_game" => res(chess::analyze_game(
            arg(a, "id")?, arg(a, "engine")?, arg(a, "goMode")?, arg(a, "options")?, arg(a, "uciOptions")?,
            st(), app.clone(),
        ).await),
        "cancel_analysis" => res(chess::cancel_analysis(arg(a, "id")?, st()).await),
        "stop_engine" => res(chess::stop_engine(arg(a, "engine")?, arg(a, "tab")?, st()).await),
        "kill_engine" => res(chess::kill_engine(arg(a, "engine")?, arg(a, "tab")?, st()).await),
        "kill_engines" => res(chess::kill_engines(arg(a, "tab")?, st()).await),
        "get_engine_logs" => res(chess::get_engine_logs(arg(a, "engine")?, arg(a, "tab")?, st()).await),
        "memory_size" => ok(memory_size()),
        "get_puzzle" => res(puzzle::get_puzzle(
            arg(a, "file")?, arg(a, "minRating")?, arg(a, "maxRating")?, arg(a, "theme")?,
            arg::<Option<_>>(a, "exclude")?.unwrap_or_default(),
        )),
        "search_opening_name" => res(opening::search_opening_name(arg(a, "query")?).await),
        "get_opening_from_fen" => res(opening::get_opening_from_fen(&arg::<String>(a, "fen")?)),
        "get_opening_from_fens" => res(opening::get_opening_from_fens(arg(a, "fens")?)),
        "get_opening_from_name" => res(opening::get_opening_from_name(&arg::<String>(a, "name")?)),
        "get_players_game_info" => res(db::get_players_game_info(
            arg(a, "file")?, arg(a, "player")?, st(), app.clone(),
        ).await),
        "get_engine_config" => res(chess::get_engine_config(arg(a, "path")?).await),
        "file_exists" => res(fs::file_exists(arg(a, "path")?).await),
        "get_file_metadata" => res(fs::get_file_metadata(arg(a, "path")?).await),
        "merge_players" => res(db::merge_players(
            arg(a, "file")?, arg(a, "player1Name")?, arg(a, "player2Name")?, st(),
        ).await),
        "convert_pgn" => res(db::convert_pgn(
            arg(a, "files")?, arg(a, "dbPath")?, arg(a, "timestamp")?, app.clone(),
            arg(a, "title")?, arg(a, "description")?, st(),
        ).await),
        "convert_legacy_database" => res(db::convert_legacy_database(
            arg(a, "file")?, arg(a, "destFile")?, app.clone(),
        ).await),
        "get_player" => res(db::get_player(arg(a, "file")?, arg(a, "id")?, st()).await),
        "count_pgn_games" => res(pgn::count_pgn_games(arg(a, "file")?, st()).await),
        "read_games" => res(pgn::read_games(arg(a, "file")?, arg(a, "start")?, arg(a, "end")?, st()).await),
        "lex_pgn" => res(lexer::lex_pgn(arg(a, "pgn")?).await),
        "is_bmi2_compatible" => ok(is_bmi2_compatible()),
        "delete_game" => res(pgn::delete_game(arg(a, "file")?, arg(a, "n")?, st()).await),
        "delete_duplicated_games" => res(db::delete_duplicated_games(arg(a, "file")?, st()).await),
        "delete_empty_games" => res(db::delete_empty_games(arg(a, "file")?, st()).await),
        "compact_database" => res(db::compact_database(arg(a, "file")?, st()).await),
        "set_file_as_executable" => res(fs::set_file_as_executable(arg(a, "path")?).await),
        "edit_db_info" => res(db::edit_db_info(
            arg(a, "file")?, arg(a, "title")?, arg(a, "description")?, st(),
        ).await),
        "delete_db_game" => res(db::delete_db_game(arg(a, "file")?, arg(a, "gameId")?, st()).await),
        "add_db_game" => res(db::add_db_game(
            arg(a, "file")?, arg(a, "title")?, arg(a, "description")?, arg(a, "pgn")?, st(),
        ).await),
        "write_db_game" => res(db::write_db_game(
            arg(a, "file")?, arg(a, "gameId")?, arg(a, "pgn")?, st(),
        ).await),
        "delete_database" => res(db::delete_database(arg(a, "file")?, st()).await),
        "export_to_pgn" => res(db::export_to_pgn(arg(a, "file")?, arg(a, "destFile")?, st()).await),
        "collection_ids" => res(db::collection::collection_ids(arg(a, "file")?, arg(a, "query")?, st()).await),
        "export_collection" => res(db::collection::export_collection(
            arg(a, "file")?, arg(a, "ids")?, arg(a, "destination")?, st(),
        ).await),
        "copy_collection" => res(db::collection::copy_collection(
            arg(a, "file")?, arg(a, "ids")?, arg(a, "destination")?, arg(a, "create")?, st(),
        ).await),
        "delete_collection" => res(db::collection::delete_collection(arg(a, "file")?, arg(a, "ids")?, st()).await),
        "authenticate" => res(oauth::authenticate(arg(a, "username")?, st(), app.clone()).await),
        "write_game" => res(pgn::write_game(
            arg(a, "filePath")?, arg(a, "n")?, arg(a, "pgn")?, st(),
        ).await),
        "download_file" => res(fs::download_file(
            arg(a, "id")?, arg(a, "url")?, arg(a, "path")?, app.clone(), st(),
            arg(a, "token")?, arg(a, "finalize")?, arg(a, "totalSize")?,
        ).await),
        "get_tournaments" => res(db::get_tournaments(arg(a, "file")?, arg(a, "query")?, st()).await),
        "get_db_info" => res(db::get_db_info(arg(a, "file")?, st()).await),
        "get_games" => res(db::get_games(arg(a, "file")?, arg(a, "query")?, st()).await),
        "get_games_multi" => res(db::multi::get_games_multi(arg(a, "files")?, arg(a, "query")?, st()).await),
        "search_position" => res(db::search_position(
            arg(a, "file")?, arg(a, "query")?, app.clone(), arg(a, "tabId")?, st(),
        ).await),
        "get_players" => res(db::get_players(arg(a, "file")?, arg(a, "query")?, st()).await),
        "get_puzzle_db_info" => res(puzzle::get_puzzle_db_info(arg(a, "file")?).await),
        "get_puzzle_themes" => res(puzzle::get_puzzle_themes(arg(a, "file")?)),
        "get_themes_for_puzzle" => res(puzzle::get_themes_for_puzzle(arg(a, "file")?, arg(a, "puzzleId")?)),
        "delete_puzzle_database" => res(puzzle::delete_puzzle_database(arg(a, "file")?)),
        "estimate_puzzle_generation" => res(puzzle_generate::estimate_puzzle_generation(
            arg(a, "options")?, app.clone(),
        ).await),
        "generate_puzzles" => res(puzzle_generate::generate_puzzles(
            arg(a, "id")?, arg(a, "options")?, app.clone(),
        ).await),
        "find_puzzle_game" => res(puzzle_generate::find_puzzle_game(
            arg(a, "file")?, arg(a, "puzzleId")?, arg(a, "databases")?, arg(a, "searched")?, app.clone(),
        ).await),
        "quick_evals" => res(crate::quick_evals::quick_evals(
            arg(a, "engine")?, arg(a, "fen")?, arg(a, "moves")?, app.clone(),
        ).await),
        "get_puzzle_generation" => ok(puzzle_generate::get_puzzle_generation(arg(a, "id")?)),
        "start_game" => res(game::start_game(arg(a, "gameId")?, arg(a, "config")?, app.clone(), st()).await),
        "get_game_state" => res(game::get_game_state(arg(a, "gameId")?, st()).await),
        "make_game_move" => res(game::make_game_move(arg(a, "gameId")?, arg(a, "uci")?, app.clone(), st()).await),
        "take_back_game_move" => res(game::take_back_game_move(arg(a, "gameId")?, arg(a, "ply")?, app.clone(), st()).await),
        "resign_game" => res(game::resign_game(arg(a, "gameId")?, arg(a, "color")?, app.clone(), st()).await),
        "abort_game" => res(game::abort_game(arg(a, "gameId")?, st()).await),
        "get_game_engine_logs" => res(game::get_game_engine_logs(arg(a, "gameId")?, arg(a, "color")?, st()).await),
        "get_progress" => ok(progress::get_progress(arg(a, "id")?, st())),
        "clear_progress" => ok(progress::clear_progress(arg(a, "id")?, st())),
        "get_sound_server_port" => res(sound::get_sound_server_port(app.state::<sound::SoundServerPort>())),
        other => Err(CmdError(
            StatusCode::NOT_FOUND,
            Value::String(format!("unknown command `{other}`")),
        )),
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

async fn ws(Extension(ctx): Extension<Ctx>, upgrade: WebSocketUpgrade) -> Response {
    let rx = ctx.events.subscribe();
    upgrade.on_upgrade(move |socket| async move {
        ctx.clients.fetch_add(1, Ordering::SeqCst);
        pump(socket, rx, ctx.app.clone()).await;
        if ctx.clients.fetch_sub(1, Ordering::SeqCst) == 1 {
            // Give a reloading page a moment to reconnect before tearing down.
            tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
            if ctx.clients.load(Ordering::SeqCst) == 0 {
                stop_all_engines(&ctx.app).await;
            }
        }
    })
}

async fn stop_all_engines(app: &AppHandle) {
    let state = app.state::<crate::AppState>();
    for flag in state.analysis_cancel_flags.iter() {
        // Making puzzles can take hours, so it carries on without a tab.
        if crate::puzzle_generate::is_generating(flag.key()) {
            continue;
        }
        flag.value().store(true, Ordering::SeqCst);
    }
    let running = state.engine_processes.len();
    if let Err(e) = crate::chess::kill_engines(String::new(), state).await {
        log::warn!("failed to stop engines after last client left: {e}");
    } else if running > 0 {
        log::info!("last browser client disconnected; stopped {running} engine(s)");
    }
}

#[derive(Deserialize)]
struct WsInvoke {
    id: u64,
    cmd: String,
    #[serde(default)]
    args: Value,
}

async fn pump(mut socket: WebSocket, mut rx: broadcast::Receiver<String>, app: AppHandle) {
    let (out_tx, mut out_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    loop {
        tokio::select! {
            msg = rx.recv() => match msg {
                Ok(text) => {
                    if socket.send(Message::Text(text)).await.is_err() { break; }
                }
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    log::warn!("websocket client lagged, dropped {n} events");
                }
                Err(_) => break,
            },
            Some(text) = out_rx.recv() => {
                if socket.send(Message::Text(text)).await.is_err() { break; }
            },
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Text(text))) => {
                    let req: WsInvoke = match serde_json::from_str(&text) {
                        Ok(r) => r,
                        Err(e) => {
                            log::warn!("bad websocket invoke: {e}");
                            continue;
                        }
                    };
                    let app = app.clone();
                    let out = out_tx.clone();
                    tauri::async_runtime::spawn(async move {
                        let args = if req.args.is_null() { json!({}) } else { req.args };
                        let msg = match dispatch(app, req.cmd, args).await {
                            Ok(Json(data)) => json!({"type": "result", "id": req.id, "ok": true, "data": data}),
                            Err(CmdError(_, error)) => json!({"type": "result", "id": req.id, "ok": false, "error": error}),
                        };
                        let _ = out.send(msg.to_string());
                    });
                }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                _ => {}
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Environment / paths
// ---------------------------------------------------------------------------

async fn env(Extension(ctx): Extension<Ctx>) -> Json<Value> {
    let p = ctx.app.path();
    let s = |r: tauri::Result<PathBuf>| r.ok().map(|p| p.to_string_lossy().into_owned());
    let os = match std::env::consts::OS {
        "macos" => "macos",
        "windows" => "windows",
        other => other,
    };
    Json(json!({
        "appData": s(p.app_data_dir()),
        "appLocalData": s(p.app_local_data_dir()),
        "appConfig": s(p.app_config_dir()),
        "appCache": s(p.app_cache_dir()),
        "appLog": s(p.app_log_dir()),
        "document": s(p.document_dir()),
        "download": s(p.download_dir()),
        "home": s(p.home_dir()),
        "temp": s(p.temp_dir()),
        "resource": s(p.resource_dir()),
        "platform": os,
        "arch": std::env::consts::ARCH,
        "family": std::env::consts::FAMILY,
        "sep": std::path::MAIN_SEPARATOR.to_string(),
        "version": ctx.app.package_info().version.to_string(),
        "tauriVersion": tauri::VERSION,
    }))
}

// ---------------------------------------------------------------------------
// Filesystem
// ---------------------------------------------------------------------------

fn io_err(e: impl std::fmt::Display) -> CmdError {
    CmdError(StatusCode::BAD_REQUEST, Value::String(e.to_string()))
}

#[derive(Deserialize)]
struct FsArgs {
    path: Option<PathBuf>,
    from: Option<PathBuf>,
    to: Option<PathBuf>,
    contents: Option<String>,
    recursive: Option<bool>,
    append: Option<bool>,
}

fn need(p: Option<PathBuf>) -> Result<PathBuf, CmdError> {
    p.ok_or_else(|| io_err("missing path"))
}

async fn fs_op(
    Path(op): Path<String>,
    Json(a): Json<FsArgs>,
) -> Result<Json<Value>, CmdError> {
    use tokio::fs as tfs;
    match op.as_str() {
        "exists" => ok(tfs::try_exists(need(a.path)?).await.unwrap_or(false)),
        "mkdir" => {
            let p = need(a.path)?;
            if a.recursive.unwrap_or(false) {
                tfs::create_dir_all(p).await.map_err(io_err)?;
            } else {
                tfs::create_dir(p).await.map_err(io_err)?;
            }
            ok(())
        }
        "readDir" => {
            let mut rd = tfs::read_dir(need(a.path)?).await.map_err(io_err)?;
            let mut out = Vec::new();
            while let Some(entry) = rd.next_entry().await.map_err(io_err)? {
                let ft = entry.file_type().await.map_err(io_err)?;
                let (is_dir, is_file) = if ft.is_symlink() {
                    match tfs::metadata(entry.path()).await {
                        Ok(m) => (m.is_dir(), m.is_file()),
                        Err(_) => (false, false),
                    }
                } else {
                    (ft.is_dir(), ft.is_file())
                };
                out.push(json!({
                    "name": entry.file_name().to_string_lossy(),
                    "isDirectory": is_dir,
                    "isFile": is_file,
                    "isSymlink": ft.is_symlink(),
                }));
            }
            ok(out)
        }
        "readTextFile" => ok(tfs::read_to_string(need(a.path)?).await.map_err(io_err)?),
        "writeTextFile" => {
            let p = need(a.path)?;
            let contents = a.contents.unwrap_or_default();
            if a.append.unwrap_or(false) {
                use tokio::io::AsyncWriteExt;
                let mut f = tfs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .await
                    .map_err(io_err)?;
                f.write_all(contents.as_bytes()).await.map_err(io_err)?;
            } else {
                tfs::write(p, contents).await.map_err(io_err)?;
            }
            ok(())
        }
        "rename" => {
            tfs::rename(need(a.from)?, need(a.to)?).await.map_err(io_err)?;
            ok(())
        }
        "copyFile" => {
            tfs::copy(need(a.from)?, need(a.to)?).await.map_err(io_err)?;
            ok(())
        }
        "remove" => {
            let p = need(a.path)?;
            let meta = tfs::symlink_metadata(&p).await.map_err(io_err)?;
            if meta.is_dir() {
                if a.recursive.unwrap_or(false) {
                    tfs::remove_dir_all(p).await.map_err(io_err)?;
                } else {
                    tfs::remove_dir(p).await.map_err(io_err)?;
                }
            } else {
                tfs::remove_file(p).await.map_err(io_err)?;
            }
            ok(())
        }
        "stat" => {
            let m = tfs::metadata(need(a.path)?).await.map_err(io_err)?;
            let ms = |t: std::io::Result<std::time::SystemTime>| {
                t.ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_millis() as u64)
            };
            ok(json!({
                "isFile": m.is_file(),
                "isDirectory": m.is_dir(),
                "isSymlink": m.file_type().is_symlink(),
                "size": m.len(),
                "mtime": ms(m.modified()),
                "atime": ms(m.accessed()),
                "birthtime": ms(m.created()),
                "readonly": m.permissions().readonly(),
            }))
        }
        other => Err(CmdError(
            StatusCode::NOT_FOUND,
            Value::String(format!("unknown fs op `{other}`")),
        )),
    }
}

#[derive(Deserialize)]
struct PathQuery {
    path: PathBuf,
    append: Option<bool>,
}

fn mime_for(path: &std::path::Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp3") => "audio/mpeg",
        Some("ogg") => "audio/ogg",
        Some("wav") => "audio/wav",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("svg") => "image/svg+xml",
        Some("bmp") => "image/bmp",
        Some("json") => "application/json",
        Some("pgn") | Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

async fn fs_raw(Query(q): Query<PathQuery>) -> Response {
    match tokio::fs::read(&q.path).await {
        Ok(bytes) => ([("content-type", mime_for(&q.path))], bytes).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, e.to_string()).into_response(),
    }
}

async fn fs_write(Query(q): Query<PathQuery>, body: Bytes) -> Result<Json<Value>, CmdError> {
    if q.append.unwrap_or(false) {
        use tokio::io::AsyncWriteExt;
        let mut f = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&q.path)
            .await
            .map_err(io_err)?;
        f.write_all(&body).await.map_err(io_err)?;
    } else {
        tokio::fs::write(&q.path, &body).await.map_err(io_err)?;
    }
    ok(())
}

// ---------------------------------------------------------------------------
// Dialogs (macOS native via osascript)
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct DialogFilter {
    #[serde(default)]
    extensions: Vec<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct DialogArgs {
    title: Option<String>,
    default_path: Option<String>,
    #[serde(default)]
    multiple: bool,
    #[serde(default)]
    directory: bool,
    #[serde(default)]
    filters: Vec<DialogFilter>,
}

fn applescript_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

async fn dialog(
    Path(kind): Path<String>,
    Json(a): Json<DialogArgs>,
) -> Result<Json<Value>, CmdError> {
    if !cfg!(target_os = "macos") {
        return Err(io_err("native dialogs are only implemented on macOS"));
    }
    let prompt = a
        .title
        .as_deref()
        .map(|t| format!(" with prompt {}", applescript_str(t)))
        .unwrap_or_default();

    let (default_dir, default_name) = match a.default_path.as_deref() {
        Some(p) => {
            let pb = PathBuf::from(p);
            if pb.is_dir() {
                (Some(pb), None)
            } else {
                (
                    pb.parent().filter(|d| d.is_dir()).map(|d| d.to_path_buf()),
                    pb.file_name().map(|n| n.to_string_lossy().into_owned()),
                )
            }
        }
        None => (None, None),
    };
    let location = default_dir
        .map(|d| format!(" default location (POSIX file {})", applescript_str(&d.to_string_lossy())))
        .unwrap_or_default();

    let script = match kind.as_str() {
        "open" => {
            let exts: Vec<String> = a
                .filters
                .iter()
                .flat_map(|f| f.extensions.iter())
                .filter(|e| !e.is_empty() && e.as_str() != "*")
                .flat_map(|e| [e.to_lowercase(), e.to_uppercase()])
                .map(|e| applescript_str(&e))
                .collect();
            let of_type = if exts.is_empty() || a.directory {
                String::new()
            } else {
                format!(" of type {{{}}}", exts.join(", "))
            };
            let chooser = if a.directory { "choose folder" } else { "choose file" };
            let multi = if a.multiple { " with multiple selections allowed" } else { "" };
            format!(
                "activate\nset picked to ({chooser}{prompt}{of_type}{location}{multi})\n\
                 if class of picked is list then\n\
                   set out to \"\"\n\
                   repeat with f in picked\n\
                     set out to out & POSIX path of f & linefeed\n\
                   end repeat\n\
                   return out\n\
                 else\n\
                   return POSIX path of picked\n\
                 end if"
            )
        }
        "save" => {
            let name = default_name
                .map(|n| format!(" default name {}", applescript_str(&n)))
                .unwrap_or_default();
            format!("activate\nreturn POSIX path of (choose file name{prompt}{name}{location})")
        }
        other => return Err(io_err(format!("unknown dialog `{other}`"))),
    };

    let out = tokio::process::Command::new("osascript")
        .arg("-e")
        .arg(&script)
        .output()
        .await
        .map_err(io_err)?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        if stderr.contains("-128") {
            return ok(Value::Null); // user cancelled
        }
        return Err(io_err(stderr.trim()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let paths: Vec<String> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .map(|l| {
            // choose folder returns a trailing slash
            if l.len() > 1 && l.ends_with('/') {
                l.trim_end_matches('/').to_string()
            } else {
                l.to_string()
            }
        })
        .collect();
    if a.multiple && kind == "open" {
        ok(paths)
    } else {
        ok(paths.into_iter().next())
    }
}

#[derive(Deserialize)]
struct OpenArgs {
    target: String,
}

async fn open_external(Json(a): Json<OpenArgs>) -> Result<Json<Value>, CmdError> {
    let cmd = if cfg!(target_os = "macos") {
        "open"
    } else if cfg!(windows) {
        "explorer"
    } else {
        "xdg-open"
    };
    tokio::process::Command::new(cmd)
        .arg(&a.target)
        .spawn()
        .map_err(io_err)?;
    ok(())
}

// ---------------------------------------------------------------------------
// HTTP proxy for plugin-http fetch (avoids browser CORS)
// ---------------------------------------------------------------------------

const HOP_HEADERS: &[&str] = &[
    "host",
    "origin",
    "referer",
    "cookie",
    "connection",
    "content-length",
    "accept-encoding",
    "transfer-encoding",
    "x-proxy-url",
    "x-proxy-user-agent",
    "x-kydnochess",
    // Browser-identity headers: the desktop app (Tauri's native HTTP client)
    // never sends these, and forwarding them makes servers like chess.com's
    // Cloudflare see a "browser" with a non-browser TLS fingerprint and
    // answer with a 403 challenge page.
    "user-agent",
    "accept-language",
    "dnt",
    "pragma",
    "cache-control",
    "priority",
    "sec-fetch-user",
    "sec-gpc",
    "sec-fetch-mode",
    "sec-fetch-site",
    "sec-fetch-dest",
    "sec-ch-ua",
    "sec-ch-ua-mobile",
    "sec-ch-ua-platform",
];

#[derive(Deserialize)]
struct ProxyQuery {
    url: Option<String>,
}

async fn proxy(
    method: Method,
    Query(q): Query<ProxyQuery>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // The target is in the query string (so every target has its own browser
    // cache key); the x-proxy-url header is still accepted as a fallback.
    let header_url = headers.get("x-proxy-url").and_then(|v| v.to_str().ok());
    let Some(url) = q.url.as_deref().or(header_url) else {
        return (StatusCode::BAD_REQUEST, "missing x-proxy-url").into_response();
    };
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return (StatusCode::BAD_REQUEST, "only http(s) urls").into_response();
    }
    let Ok(m) = reqwest::Method::from_bytes(method.as_str().as_bytes()) else {
        return (StatusCode::BAD_REQUEST, "bad method").into_response();
    };
    let client = reqwest::Client::new();
    let mut req = client.request(m, url);
    for (k, v) in headers.iter() {
        let name = k.as_str().to_ascii_lowercase();
        if HOP_HEADERS.contains(&name.as_str()) {
            continue;
        }
        if let Ok(v) = v.to_str() {
            req = req.header(name, v);
        }
    }
    // Browsers can't set User-Agent from fetch(), so the shim passes the
    // app's intended one (e.g. "KydnoChess/1.0.0 (...)") separately.
    let user_agent = headers
        .get("x-proxy-user-agent")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            "KydnoChess".to_owned()
        });
    req = req.header("user-agent", user_agent);
    if !body.is_empty() {
        req = req.body(body.to_vec());
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_GATEWAY, e.to_string()).into_response(),
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    // Tauri's native fetch has no HTTP cache, so neither should the browser.
    let mut builder = Response::builder()
        .status(status)
        .header("cache-control", "no-store");
    for (k, v) in resp.headers().iter() {
        let name = k.as_str();
        if matches!(
            name,
            "content-length"
                | "transfer-encoding"
                | "connection"
                | "set-cookie"
                | "cache-control"
                | "expires"
                | "etag"
                | "last-modified"
                | "age"
                | "vary"
        ) || name.starts_with("access-control-")
        {
            continue;
        }
        builder = builder.header(name, v.as_bytes());
    }
    let stream = resp
        .bytes_stream()
        .map(|r| r.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e)));
    builder
        .body(axum::body::boxed(StreamBody::new(stream)))
        .unwrap_or_else(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_app_is_a_trusted_origin() {
        let trusted = |origin| is_app_origin(origin, [1420, 1422]);
        assert!(trusted("http://localhost:1420"));
        assert!(trusted("http://127.0.0.1:1422"));
        for origin in [
            "http://localhost:3000",
            "http://localhost",
            "http://localhost:1420.evil.example",
            "https://evil.example",
            "null",
        ] {
            assert!(!trusted(origin), "{origin}");
        }
    }

    #[tokio::test]
    async fn guard_refuses_pages_and_bare_proxy_calls() {
        let app = Router::new()
            .route("/api/proxy", any(|| async { "remote" }))
            .route("/api/env", get(|| async { "env" }))
            .layer(middleware::from_fn(guard));
        let server =
            axum::Server::bind(&([127, 0, 0, 1], 0).into()).serve(app.into_make_service());
        let address = server.local_addr();
        tokio::spawn(server);
        let status = |path: &'static str, extra: &'static [(&'static str, &'static str)]| async move {
            let mut request = reqwest::Client::new().get(format!("http://{address}{path}"));
            for (name, value) in extra {
                request = request.header(*name, *value);
            }
            request.send().await.unwrap().status().as_u16()
        };
        assert_eq!(status("/api/env", &[]).await, 200);
        assert_eq!(status("/api/proxy", &[("x-kydnochess", "1")]).await, 200);
        // A link to the proxy in somebody's PGN, or in a mail.
        assert_eq!(status("/api/proxy", &[]).await, 403);
        assert_eq!(status("/api/env", &[("sec-fetch-mode", "navigate")]).await, 403);
        assert_eq!(status("/api/env", &[("sec-fetch-site", "cross-site")]).await, 403);
        let other_app = &[("origin", "http://localhost:3000")];
        assert_eq!(status("/api/env", other_app).await, 403);
    }
}
