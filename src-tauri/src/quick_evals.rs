//! A quick, fixed analysis of one game for the "Played like" rating estimate. That
//! model was made from exactly these evals, so they don't follow the user's settings.

use std::path::Path;
use std::time::Duration;

use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, Position};
use vampirc_uci::uci::{Score, ScoreValue};

use crate::error::Error;
use crate::puzzle_generate::{
    engines_json, parse_info, rating_engine, Process, Score as LineScore,
};

/// Same as `PLAYED_ELO_ANALYSIS` in playedElo.ts; `Process` sets 1 thread and 64 MB.
const NODES: u32 = 30_000;
/// Far more than a search this small needs; only an engine that hangs gets here.
const SEARCH_LIMIT: Duration = Duration::from_secs(20);

/// White's eval of the start position and of the position after each move, from
/// Stockfish; `null` where the game is over. `engine` is only used when the installed
/// Stockfish can't be found, and only if it is one.
#[tauri::command]
#[specta::specta]
pub async fn quick_evals(
    engine: String,
    fen: String,
    moves: Vec<String>,
    app: tauri::AppHandle,
) -> Result<Vec<Option<Score>>, Error> {
    let path = rating_engine(&engines_json(&app)?, Path::new(&engine)).await?;
    evaluate(&path, &fen, &moves).await
}

async fn evaluate(path: &Path, fen: &str, moves: &[String]) -> Result<Vec<Option<Score>>, Error> {
    let mut position: Chess =
        Fen::from_ascii(fen.as_bytes())?.into_position(CastlingMode::Standard)?;
    let mut engine = Process::start(path).await?;
    // Only here: what the engine remembers from earlier moves is part of the recipe.
    engine.send("ucinewgame\nisready").await?;
    engine.wait_for("readyok").await?;

    let mut played = String::new();
    let mut evals = Vec::with_capacity(moves.len() + 1);
    for next in 0..=moves.len() {
        evals.push(if position.is_game_over() {
            None
        } else {
            let search = search(&mut engine, fen, &played, position.turn());
            tokio::time::timeout(SEARCH_LIMIT, search)
                .await
                .map_err(|_| Error::EngineDisconnected)??
        });
        if let Some(uci) = moves.get(next) {
            let m = UciMove::from_ascii(uci.as_bytes())?.to_move(&position)?;
            played.push(' ');
            played.push_str(&UciMove::from_move(m, CastlingMode::Standard).to_string());
            position.play_unchecked(m);
        }
    }
    engine.quit().await;
    Ok(evals)
}

async fn search(
    engine: &mut Process,
    fen: &str,
    played: &str,
    turn: Color,
) -> Result<Option<Score>, Error> {
    let moves = if played.is_empty() { "" } else { " moves" };
    engine
        .send(&format!(
            "position fen {fen}{moves}{played}\ngo nodes {NODES}"
        ))
        .await?;
    let mut last = None;
    loop {
        let text = engine.read().await?;
        if text.starts_with("bestmove") {
            break;
        }
        if let Some((0, false, line)) = parse_info(&text) {
            last = Some(line.score);
        }
    }
    let sign = turn.fold_wb(1, -1);
    Ok(last.map(|score| Score {
        value: match score {
            LineScore::Cp(cp) => ScoreValue::Cp(sign * cp),
            LineScore::Mate(mate) => ScoreValue::Mate(sign * mate),
        },
        wdl: None,
        lower_bound: None,
        upper_bound: None,
    }))
}
