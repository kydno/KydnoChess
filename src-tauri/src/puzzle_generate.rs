//! Makes puzzle sets out of the user's own games.
//!
//! A pool of single-threaded engine processes looks for moves that handed the
//! other side something decisive, then checks that every move of the
//! punishment is the only good one. The result has the same tables as the
//! Lichess puzzle database (see `puzzle.rs`).
//!
//! # Work per game
//!
//! 1. **Scan**: every position of the main line gets one cheap search
//!    (`scan_nodes`). A move after which the opponent's winning chances jump is
//!    a candidate. The limits are loose here, so a shallow search doesn't lose
//!    puzzles; it only costs a check that comes back negative.
//! 2. **Sift**: a MultiPV 2 search of the same size drops candidates where many
//!    moves win, which is most of them.
//! 3. **Solve**: from what is left, a MultiPV 2 search per solver move
//!    (`verify_nodes`, deeper than the scan) follows the best line for as long
//!    as the best move is clearly the only good one.
//! 4. **Confirm**: one more deep search checks the move really was a mistake
//!    and the solver wasn't winning already.
//!
//! Every search size is a constant plus a multiple of the chosen `nodes`, so
//! the time a run takes is a straight line in `nodes`. That is what
//! [`PuzzleGenerationEstimate`] describes.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    ops::ControlFlow,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use dashmap::DashMap;
use duckdb::{params, Connection};
use futures_util::future::BoxFuture;
use once_cell::sync::Lazy;
use pgn_reader::{Reader, SanPlus, Skip, Visitor};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use shakmaty::{
    attacks, fen::Fen, uci::UciMove, Bitboard, Board, CastlingMode, Chess, Color, EnPassantMode,
    Move, Position, Rank, Role, Square,
};
use specta::Type;
use tauri::Manager;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines},
    process::{Child, ChildStdin, ChildStdout, Command},
};

use crate::{
    db::{self, GameQuery, GameSort, NormalizedGame, QueryOptions, SortDirection},
    engine::parse_fen_to_position,
    error::Error,
    progress::update_progress,
    puzzle_rating::{PuzzleRater, PuzzleRating},
    AppState,
};

#[derive(Debug, Clone, Deserialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct GeneratePuzzlesOptions {
    pub database: PathBuf,
    /// Whose games to use; empty for everyone's.
    pub players: Vec<String>,
    pub engine: PathBuf,
    pub nodes: u32,
    /// None to go through every game, however many puzzles that gives.
    pub max_puzzles: Option<u32>,
    pub output: PathBuf,
}

/// What making a set would take. For any `nodes` from 10k to 5M:
///
/// ```text
/// positions needed = min(positions, puzzles * 1000 / puzzlesPerThousandPositions)
/// seconds          = positions needed * (nodes / nodesPerSecond + overheadMs / 1000)
/// ```
///
/// `nodesPerSecond` is therefore not the engine's raw speed: it is the speed of
/// all workers together divided by the searches of `nodes` nodes an average
/// position ends up costing (a tenth for the scan, plus its share of checking
/// candidates). Everything that doesn't grow with `nodes` is in `overheadMs`:
/// the fixed part of each search, talking to the engine, and rating puzzles.
#[derive(Debug, Clone, Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct PuzzleGenerationEstimate {
    pub games: u32,
    pub positions: u32,
    pub workers: u32,
    pub nodes_per_second: f64,
    pub overhead_ms: f64,
    pub puzzles_per_thousand_positions: f64,
}

#[derive(Debug, Clone, Default, Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct PuzzleGenerationStatus {
    pub positions_done: u32,
    pub positions_total: u32,
    pub puzzles_found: u32,
    pub seconds_left: Option<f64>,
    pub finished: bool,
    pub cancelled: bool,
}

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/// Puzzles taken from one game before the other games have had their turn.
const PUZZLES_PER_GAME: usize = 2;
/// Longest solution, in solver moves.
const MAX_SOLVER_MOVES: usize = 8;

// Winning chances run from -1 (lost) to 1 (won), see `Score::chance`.

/// The solver must be at least this well off (about +2)...
const MIN_WIN: f64 = 0.35;
/// ...with every other move this much worse...
const ONLY_MOVE_GAP: f64 = 0.5;
/// ...and, when there is a mate in one, nothing else better than this.
const MATE_ALTERNATIVE: f64 = 0.5;
/// Before the mistake the solver may be this well off (about +2.3), no more.
const MAX_BEFORE: f64 = 0.4;
/// How much the mistake must have changed.
const MISTAKE_JUMP: f64 = 0.45;

/// How much looser the limits are when sifting candidates with a cheap search.
const SIFT_SLACK: f64 = 0.2;

// The scan's versions of the same limits.
const SCAN_MIN_WIN: f64 = 0.25;
const SCAN_MAX_BEFORE: f64 = 0.55;
const SCAN_JUMP: f64 = 0.3;
/// A mate this short is worth finding even for a solver who was winning before,
/// as long as nothing else wins. (Lichess has many of those too.)
const SCAN_MATE: i32 = 3;

/// Averages used for estimates, from 302 games of a 450-rated player: 232 puzzles
/// from 16,448 positions.
const TYPICAL_YIELD: f64 = 0.014;
/// Cheap and full-size searches spent on candidates, per position.
const TYPICAL_SIFTS: f64 = 0.13;
const TYPICAL_CHECKS: f64 = 0.08;
const TYPICAL_RATING_SECONDS: f64 = 0.06;

/// How long an estimate tries out the games themselves...
const PROBE_TIME: Duration = Duration::from_secs(5);
/// ...and how many standard deviations below the likeliest number it then stays, so
/// that about nine runs in ten find at least as many puzzles as it said.
const CAUTION: f64 = 1.2;

const SCAN_BASE_NODES: u64 = 8_000;
const SCAN_SHARE: f64 = 0.1;
const VERIFY_BASE_NODES: u64 = 50_000;

fn scan_nodes(nodes: u32) -> u64 {
    SCAN_BASE_NODES + (f64::from(nodes) * SCAN_SHARE) as u64
}

fn verify_nodes(nodes: u32) -> u64 {
    VERIFY_BASE_NODES + u64::from(nodes)
}

/// One worker per performance core, which leaves the efficiency cores (or,
/// where cores are all alike, half of them) to the rest of the machine.
/// `KYDNO_PUZZLE_WORKERS` overrides it.
fn worker_count() -> usize {
    if let Some(n) = std::env::var("KYDNO_PUZZLE_WORKERS")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
    {
        return n;
    }
    #[cfg(target_os = "macos")]
    if let Some(n) = std::process::Command::new("sysctl")
        .args(["-n", "hw.perflevel0.physicalcpu"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok()?.trim().parse().ok())
        .filter(|n| *n > 0)
    {
        return n;
    }
    use sysinfo::SystemExt;
    let cores = sysinfo::System::new().physical_core_count().unwrap_or(2);
    cores.div_ceil(2)
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Score {
    Cp(i32),
    Mate(i32),
}

impl Score {
    /// Winning chances from -1 to 1 (Lichess' curve).
    fn chance(self) -> f64 {
        match self {
            Score::Mate(n) if n > 0 => 1.0,
            Score::Mate(_) => -1.0,
            Score::Cp(cp) => 2.0 / (1.0 + (-0.003_682_08 * f64::from(cp)).exp()) - 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Line {
    pub(crate) score: Score,
    pv: Vec<String>,
}

/// Reads an `info` line: (MultiPV index from 0, is only a bound, line).
pub(crate) fn parse_info(text: &str) -> Option<(usize, bool, Line)> {
    let mut words = text.split_whitespace();
    if words.next()? != "info" {
        return None;
    }
    let (mut index, mut bound, mut score) = (0, false, None);
    while let Some(word) = words.next() {
        match word {
            "string" => return None,
            "multipv" => index = words.next()?.parse::<usize>().ok()?.checked_sub(1)?,
            "cp" => score = Some(Score::Cp(words.next()?.parse().ok()?)),
            "mate" => score = Some(Score::Mate(words.next()?.parse().ok()?)),
            "lowerbound" | "upperbound" => bound = true,
            "pv" => {
                let pv = words.map(str::to_owned).collect();
                return Some((index, bound, Line { score: score?, pv }));
            }
            _ => {}
        }
    }
    None
}

#[derive(Debug)]
enum SearchError {
    /// The run was cancelled or has enough puzzles.
    Stopped,
    Engine(Error),
}

impl From<Error> for SearchError {
    fn from(error: Error) -> Self {
        Self::Engine(error)
    }
}

/// An engine process that stays out of the way: it runs at the lowest priority,
/// so playing or analysing meanwhile keeps its speed. (`BaseEngine` can't do
/// that, and keeps a log of everything sent, which adds up over a long run.)
pub(crate) struct Process {
    /// Dropping it kills the engine.
    _child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
}

impl Process {
    pub(crate) async fn start(path: &Path) -> Result<Self, Error> {
        let mut command = Command::new(path);
        command
            .current_dir(path.parent().unwrap_or(path))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        {
            extern "C" {
                fn nice(increment: i32) -> i32;
            }
            // SAFETY: only makes a system call, which is allowed between fork
            // and exec. If it fails the engine just runs at normal priority.
            unsafe {
                command.pre_exec(|| {
                    nice(19);
                    Ok(())
                });
            }
        }
        #[cfg(target_os = "windows")]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const IDLE_PRIORITY_CLASS: u32 = 0x40;
            command.creation_flags(CREATE_NO_WINDOW | IDLE_PRIORITY_CLASS);
        }
        let mut child = command.spawn()?;
        let stdin = child.stdin.take().ok_or(Error::NoStdin)?;
        let stdout = child.stdout.take().ok_or(Error::NoStdout)?;
        let mut process = Self {
            _child: child,
            stdin,
            lines: BufReader::new(stdout).lines(),
        };
        let greet = async {
            process.send("uci").await?;
            process.wait_for("uciok").await?;
            process
                .send("setoption name Threads value 1\nsetoption name Hash value 64\nisready")
                .await?;
            process.wait_for("readyok").await
        };
        tokio::time::timeout(Duration::from_secs(30), greet)
            .await
            .map_err(|_| Error::EngineDisconnected)??;
        Ok(process)
    }

    pub(crate) async fn send(&mut self, text: &str) -> Result<(), Error> {
        self.stdin.write_all(format!("{text}\n").as_bytes()).await?;
        Ok(())
    }

    pub(crate) async fn read(&mut self) -> Result<String, Error> {
        self.lines
            .next_line()
            .await?
            .ok_or(Error::EngineDisconnected)
    }

    pub(crate) async fn wait_for(&mut self, answer: &str) -> Result<(), Error> {
        while !self.read().await?.starts_with(answer) {}
        Ok(())
    }

    /// What the engine calls itself, e.g. "Stockfish 19".
    async fn name(&mut self) -> Result<String, Error> {
        self.send("uci").await?;
        let mut name = String::new();
        loop {
            let line = self.read().await?;
            if let Some(found) = line.strip_prefix("id name ") {
                name = found.trim().to_owned();
            } else if line.starts_with("uciok") {
                return Ok(name);
            }
        }
    }

    /// Asks the engine to exit and gives it a moment to do so.
    pub(crate) async fn quit(mut self) {
        if self.send("quit").await.is_ok() {
            let exit = async { while self.read().await.is_ok() {} };
            let _ = tokio::time::timeout(Duration::from_secs(1), exit).await;
        }
    }
}

/// The engine that rates puzzles, whichever one makes them: the rating model
/// only knows what Stockfish 19 sees, and would quietly give wrong ratings with
/// another. The installed engine called "stockfish" comes first, then the
/// chosen one if it turns out to be Stockfish.
pub(crate) async fn rating_engine(engines_json: &Path, chosen: &Path) -> Result<PathBuf, Error> {
    #[derive(Deserialize)]
    struct Installed {
        id: Option<String>,
        path: Option<PathBuf>,
    }
    let installed = std::fs::read_to_string(engines_json)
        .ok()
        .and_then(|text| serde_json::from_str::<Vec<Installed>>(&text).ok())
        .unwrap_or_default()
        .into_iter()
        .filter(|engine| engine.id.as_deref() == Some("stockfish"))
        .filter_map(|engine| engine.path);
    for path in installed.chain([chosen.to_owned()]) {
        let Ok(mut process) = Process::start(&path).await else {
            continue;
        };
        let name = tokio::time::timeout(Duration::from_secs(5), process.name()).await;
        process.quit().await;
        if let Ok(Ok(name)) = name {
            if name.starts_with("Stockfish") {
                if !name.starts_with("Stockfish 19") {
                    log::warn!("Puzzle ratings were made for Stockfish 19, not {name}");
                }
                return Ok(path);
            }
        }
    }
    Err(std::io::Error::other(
        "This needs Stockfish. Install it under Files → Engines and try again.",
    )
    .into())
}

pub(crate) fn engines_json(app: &tauri::AppHandle) -> Result<PathBuf, Error> {
    Ok(app.path().app_data_dir()?.join("engines/engines.json"))
}

/// How often a running search looks whether it should stop.
const STOP_POLL: Duration = Duration::from_millis(100);

struct Engine {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    process: Process,
    multipv: usize,
    searches: usize,
}

impl Engine {
    async fn new(path: &Path, stop: Arc<AtomicBool>) -> Result<Self, Error> {
        Ok(Self {
            path: path.to_owned(),
            stop,
            process: Process::start(path).await?,
            multipv: 1,
            searches: 0,
        })
    }

    /// Searches a position; best line first. `only` limits the moves looked at.
    /// An engine that died is replaced once.
    async fn search(
        &mut self,
        position: &Chess,
        multipv: usize,
        nodes: u64,
        only: &[Move],
    ) -> Result<Vec<Line>, SearchError> {
        self.searches += 1;
        match self.try_search(position, multipv, nodes, only).await {
            Err(SearchError::Engine(error)) => {
                log::warn!("Puzzle engine failed ({error}), restarting it");
                self.process = Process::start(&self.path).await?;
                self.multipv = 1;
                self.try_search(position, multipv, nodes, only).await
            }
            result => result,
        }
    }

    async fn try_search(
        &mut self,
        position: &Chess,
        multipv: usize,
        nodes: u64,
        only: &[Move],
    ) -> Result<Vec<Line>, SearchError> {
        if self.multipv != multipv {
            let option = format!("setoption name MultiPV value {multipv}");
            self.process.send(&option).await?;
            self.multipv = multipv;
        }
        let mut go = format!("position fen {}\ngo nodes {nodes}", fen_of(position));
        if !only.is_empty() {
            go.push_str(" searchmoves");
            for m in only {
                go.push(' ');
                go.push_str(&uci_of(*m));
            }
        }
        self.process.send(&go).await?;

        // Far more than any engine needs; only an engine that hangs gets here.
        let deadline = Instant::now() + Duration::from_secs(60 + nodes / 10_000);
        let mut lines: Vec<Option<(bool, Line)>> = vec![None; multipv];
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return Err(SearchError::Stopped);
            }
            if Instant::now() > deadline {
                return Err(Error::EngineDisconnected.into());
            }
            let Ok(text) = tokio::time::timeout(STOP_POLL, self.process.read()).await else {
                continue;
            };
            let text = text?;
            if text.starts_with("bestmove") {
                break;
            }
            if let Some((index, bound, line)) = parse_info(&text) {
                if let Some(slot) = lines.get_mut(index) {
                    // An exact score is worth more than a later bound.
                    if !bound || slot.as_ref().is_none_or(|(old_bound, _)| *old_bound) {
                        *slot = Some((bound, line));
                    }
                }
            }
        }
        Ok(lines
            .into_iter()
            .map_while(|line| line.map(|(_, line)| line))
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Chess helpers
// ---------------------------------------------------------------------------

fn fen_of(position: &Chess) -> String {
    Fen::from_position(position, EnPassantMode::Legal).to_string()
}

/// The position without its move counters: the same for every way to reach it.
fn position_key(position: &Chess) -> String {
    let mut fen = fen_of(position);
    for _ in 0..2 {
        fen.truncate(fen.rfind(' ').unwrap_or(fen.len()));
    }
    fen
}

fn uci_of(m: Move) -> String {
    UciMove::from_move(m, CastlingMode::Standard).to_string()
}

fn parse_move(position: &Chess, uci: &str) -> Option<Move> {
    UciMove::from_ascii(uci.as_bytes())
        .ok()?
        .to_move(position)
        .ok()
}

fn after(position: &Chess, m: Move) -> Chess {
    let mut next = position.clone();
    next.play_unchecked(m);
    next
}

fn value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 99,
    }
}

/// Material balance in pawns, from `color`'s side.
fn balance(board: &Board, color: Color) -> i32 {
    board
        .iter()
        .filter(|(_, piece)| piece.role != Role::King)
        .map(|(_, piece)| {
            if piece.color == color {
                value(piece.role)
            } else {
                -value(piece.role)
            }
        })
        .sum()
}

/// A game's main line: the start position and its moves.
#[derive(Debug, Clone)]
struct Game {
    /// Its id in the database.
    id: i32,
    start: Chess,
    moves: Vec<Move>,
}

/// Collects the main line, skipping variations, comments and symbols. Stops at
/// the first move that isn't legal.
struct MainLine {
    start: Chess,
}

impl Visitor for MainLine {
    type Tags = ();
    type Movetext = (Chess, Vec<Move>);
    type Output = Vec<Move>;

    fn begin_tags(&mut self) -> ControlFlow<Self::Output, Self::Tags> {
        ControlFlow::Continue(())
    }

    fn begin_movetext(&mut self, _: Self::Tags) -> ControlFlow<Self::Output, Self::Movetext> {
        ControlFlow::Continue((self.start.clone(), Vec::new()))
    }

    fn san(
        &mut self,
        (position, moves): &mut Self::Movetext,
        san: SanPlus,
    ) -> ControlFlow<Self::Output> {
        match san.san.to_move(position) {
            Ok(m) => {
                position.play_unchecked(m);
                moves.push(m);
                ControlFlow::Continue(())
            }
            Err(_) => ControlFlow::Break(std::mem::take(moves)),
        }
    }

    fn begin_variation(&mut self, _: &mut Self::Movetext) -> ControlFlow<Self::Output, Skip> {
        ControlFlow::Continue(Skip(true))
    }

    fn end_game(&mut self, (_, moves): Self::Movetext) -> Self::Output {
        moves
    }
}

/// `None` for games puzzles can't be made from: Chess960 (the board plays
/// standard castling) and broken start positions.
fn parse_game(game: &NormalizedGame) -> Option<Game> {
    main_line(&game.fen, &game.moves).map(|(start, moves)| Game {
        id: game.id,
        start,
        moves,
    })
}

fn main_line(fen: &str, movetext: &str) -> Option<(Chess, Vec<Move>)> {
    let setup = fen.parse::<Fen>().ok()?;
    if CastlingMode::detect(setup.as_setup()) != CastlingMode::Standard {
        return None;
    }
    let start = parse_fen_to_position(fen).ok()?;
    let moves = Reader::new(movetext.as_bytes())
        .read_game(&mut MainLine {
            start: start.clone(),
        })
        .ok()?
        .unwrap_or_default();
    Some((start, moves))
}

// ---------------------------------------------------------------------------
// Finding puzzles
// ---------------------------------------------------------------------------

type FromTo = (Option<Square>, Square);

fn from_to(m: Move) -> FromTo {
    (m.from(), m.to())
}

/// A move that looked like a mistake in the scan.
#[derive(Debug, Clone)]
struct Candidate {
    game: i32,
    before: Chess,
    mistake: Move,
    /// First moves of puzzles already taken from this game. A chance that is
    /// still there two plies later would otherwise make the same puzzle twice.
    taken: Vec<FromTo>,
}

#[derive(Debug, Clone)]
struct Solution {
    /// Solver and opponent alternate, starting and ending with the solver.
    moves: Vec<Move>,
    /// The solver's score with the first move.
    score: Score,
    /// Balance won, counting the opponent's best reply to the last move.
    gain: i32,
    mate: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Rejected {
    NotWinning,
    /// Another move is good too.
    NotUnique,
    /// The line stops being unique before it has achieved anything.
    Unfinished,
    /// Taking back a piece that was just traded off.
    Recapture,
    /// The solver was winning anyway, or little changed.
    NotAMistake,
    Duplicate,
}

/// Whether the engine's best move is clearly the only good one. `runner_up` is
/// the best of the other moves, leaving out other mates in one (the board
/// accepts any of those).
fn is_only_move(best: Score, runner_up: Score, mates_now: bool, slack: f64) -> bool {
    if mates_now {
        return runner_up.chance() <= MATE_ALTERNATIVE + slack;
    }
    best.chance() - runner_up.chance() >= ONLY_MOVE_GAP - slack
}

/// The one good move in a position.
struct OnlyMove {
    chosen: Move,
    score: Score,
    /// There was no other legal move, so nothing had to be found.
    forced: bool,
    /// The opponent's best answer, if the search went that far.
    reply: Option<Move>,
}

/// Looks for the one good move, if there is one and it wins. `slack` loosens
/// the limits, for searches that are only a first look.
async fn only_move(
    engine: &mut Engine,
    position: &Chess,
    nodes: u64,
    slack: f64,
) -> Result<Result<OnlyMove, Rejected>, SearchError> {
    let lines = engine.search(position, 2, nodes, &[]).await?;
    let first_of = |line: &Line| parse_move(position, line.pv.first()?);
    let Some((best, mut chosen)) = lines.first().and_then(|line| Some((line, first_of(line)?)))
    else {
        return Ok(Err(Rejected::NotWinning));
    };
    if best.score.chance() < MIN_WIN - slack {
        return Ok(Err(Rejected::NotWinning));
    }
    let legal = position.legal_moves();
    let (mates, others): (Vec<Move>, Vec<Move>) = legal
        .iter()
        .partition(|m| after(position, **m).is_checkmate());
    if !mates.is_empty() && !mates.contains(&chosen) {
        chosen = mates[0];
    }
    let others: Vec<Move> = others.into_iter().filter(|m| *m != chosen).collect();
    if !others.is_empty() {
        let second = lines
            .get(1)
            .filter(|line| first_of(line).is_some_and(|m| others.contains(&m)));
        let runner_up = match second {
            Some(line) => Some(line.score),
            // Both lines are mates in one: ask about the rest.
            None if !mates.is_empty() => engine
                .search(position, 1, nodes, &others)
                .await?
                .first()
                .map(|line| line.score),
            // An engine that doesn't know MultiPV: can't tell.
            None => None,
        };
        let mates_now = !mates.is_empty();
        if !runner_up.is_some_and(|other| is_only_move(best.score, other, mates_now, slack)) {
            return Ok(Err(Rejected::NotUnique));
        }
    }
    let reply = best
        .pv
        .get(1)
        .and_then(|uci| parse_move(&after(position, chosen), uci));
    Ok(Ok(OnlyMove {
        chosen,
        score: best.score,
        forced: legal.len() == 1,
        reply,
    }))
}

/// Follows the only moves from a position where the side to move should win.
async fn solve(
    engine: &mut Engine,
    start: &Chess,
    nodes: u64,
) -> Result<Result<Solution, Rejected>, SearchError> {
    let solver = start.turn();
    let mut position = start.clone();
    let mut moves = Vec::new();
    let mut score = None;
    // Up to the last move the solver had to find (not just the only legal one).
    let mut kept = 0;
    let mut mate = false;

    while moves.len() < 2 * MAX_SOLVER_MOVES {
        let found = match only_move(engine, &position, nodes, 0.0).await? {
            Ok(found) => found,
            Err(rejected) if moves.is_empty() => return Ok(Err(rejected)),
            Err(_) => break,
        };
        score.get_or_insert(found.score);
        moves.push(found.chosen);
        position.play_unchecked(found.chosen);
        mate = position.is_checkmate();
        if mate || !found.forced {
            kept = moves.len();
        }
        if position.is_game_over() {
            break;
        }
        let reply = match found.reply {
            Some(reply) => Some(reply),
            None => engine
                .search(&position, 1, nodes, &[])
                .await?
                .first()
                .and_then(|line| parse_move(&position, line.pv.first()?)),
        };
        let Some(reply) = reply else { break };
        moves.push(reply);
        position.play_unchecked(reply);
        if position.is_game_over() {
            break;
        }
    }

    let Some(score) = score else {
        return Ok(Err(Rejected::NotWinning));
    };
    if kept == 0 {
        return Ok(Err(Rejected::NotUnique));
    }
    let mut end = start.clone();
    for m in moves.iter().take(kept + 1) {
        end.play_unchecked(*m);
    }
    let gain = balance(end.board(), solver) - balance(start.board(), solver);
    moves.truncate(kept);
    let solution = Solution {
        moves,
        score,
        gain,
        mate,
    };
    Ok(if !solution.is_complete() {
        Err(Rejected::Unfinished)
    } else {
        Ok(solution)
    })
}

impl Solution {
    /// Whether the solver has something to show for it at the end.
    fn is_complete(&self) -> bool {
        self.mate
            || match (self.score, self.moves.len()) {
                // A mate that can be reached in several ways from here on, or a
                // single move, needs to have won something.
                (Score::Mate(_), _) | (_, 1) => self.gain >= 2,
                _ => self.gain >= 1 || self.score.chance() >= 0.75,
            }
    }
}

/// Taking back on the square the mistake just captured on, and nothing more.
fn is_recapture(mistake: Move, solution: &Solution) -> bool {
    solution.moves.len() == 1
        && !solution.mate
        && mistake.is_capture()
        && solution.moves[0].to() == mistake.to()
}

/// A checked puzzle, ready to be rated and stored.
#[derive(Debug, Clone)]
struct Puzzle {
    fen: String,
    moves: Vec<String>,
    themes: Vec<&'static str>,
}

/// Turns a candidate into a puzzle, or says why not. `nodes` is the setting.
async fn check(
    engine: &mut Engine,
    candidate: &Candidate,
    nodes: u32,
) -> Result<Result<(Puzzle, FromTo), Rejected>, SearchError> {
    let start = after(&candidate.before, candidate.mistake);
    if let Err(rejected) = only_move(engine, &start, scan_nodes(nodes), SIFT_SLACK).await? {
        return Ok(Err(rejected));
    }
    let nodes = verify_nodes(nodes);
    let solution = match solve(engine, &start, nodes).await? {
        Ok(solution) => solution,
        Err(rejected) => return Ok(Err(rejected)),
    };
    let first_move = from_to(solution.moves[0]);
    if candidate.taken.contains(&first_move) {
        return Ok(Err(Rejected::Duplicate));
    }
    if is_recapture(candidate.mistake, &solution) {
        return Ok(Err(Rejected::Recapture));
    }
    if !solution.mate {
        let before = engine.search(&candidate.before, 1, nodes, &[]).await?;
        let Some(before) = before.first().map(|line| -line.score.chance()) else {
            return Ok(Err(Rejected::NotAMistake));
        };
        if before > MAX_BEFORE || solution.score.chance() - before < MISTAKE_JUMP {
            return Ok(Err(Rejected::NotAMistake));
        }
    }
    let moves = std::iter::once(candidate.mistake)
        .chain(solution.moves.iter().copied())
        .collect::<Vec<_>>();
    Ok(Ok((
        Puzzle {
            fen: fen_of(&candidate.before),
            moves: moves.iter().map(|m| uci_of(*m)).collect(),
            themes: themes(&candidate.before, &moves, solution.score),
        },
        first_move,
    )))
}

/// Cheaply looks through a game for mistakes. `on_position` runs per ply.
async fn scan(
    engine: &mut Engine,
    game: &Game,
    nodes: u64,
    mut on_position: impl FnMut(),
) -> Result<Vec<Candidate>, SearchError> {
    let mut found = Vec::new();
    let mut position = game.start.clone();
    // Score of the side to move. White is slightly better at the start.
    let mut before = if position == Chess::default() {
        Score::Cp(20)
    } else if game.moves.is_empty() {
        return Ok(found);
    } else {
        score_of(engine, &position, nodes).await?
    };
    for &played in &game.moves {
        let next = after(&position, played);
        let score = score_of(engine, &next, nodes).await?;
        on_position();
        if looks_like_mistake(before, score) {
            found.push(Candidate {
                game: game.id,
                before: position,
                mistake: played,
                taken: Vec::new(),
            });
        }
        position = next;
        before = score;
    }
    Ok(found)
}

/// `before` is the score of the player who then moved, `now` the opponent's.
fn looks_like_mistake(before: Score, now: Score) -> bool {
    let was = -before.chance();
    matches!(now, Score::Mate(1..=SCAN_MATE))
        || (now.chance() >= SCAN_MIN_WIN
            && was <= SCAN_MAX_BEFORE
            && now.chance() - was >= SCAN_JUMP)
}

async fn score_of(engine: &mut Engine, position: &Chess, nodes: u64) -> Result<Score, SearchError> {
    if position.is_checkmate() {
        return Ok(Score::Mate(-1));
    }
    if position.is_game_over() {
        return Ok(Score::Cp(0));
    }
    let lines = engine.search(position, 1, nodes, &[]).await?;
    let line = lines.first().ok_or(Error::NoMovesFound)?;
    Ok(line.score)
}

// ---------------------------------------------------------------------------
// Themes
// ---------------------------------------------------------------------------

/// Lichess' names for what a puzzle shows, limited to those that can be told
/// reliably from the moves. `moves` starts with the mistake; `score` is the
/// solver's score with the first move.
fn themes(before: &Chess, moves: &[Move], score: Score) -> Vec<&'static str> {
    // positions[i] is the position in which moves[i] is played.
    let mut positions = vec![before.clone()];
    for m in moves {
        positions.push(after(positions.last().expect("not empty"), *m));
    }
    let start = &positions[1];
    let end = positions.last().expect("not empty");
    let solver = start.turn();
    let solver_plies = || (1..moves.len()).step_by(2);
    let mut themes = vec![phase(start.board())];
    themes.extend(endgame_kind(start.board()).filter(|k| endgame_kind(before.board()) == Some(k)));

    themes.push(match moves.len() / 2 {
        1 => "oneMove",
        2 => "short",
        3 => "long",
        _ => "veryLong",
    });
    if end.is_checkmate() {
        themes.push("mate");
        themes.extend(match moves.len() / 2 {
            1 => Some("mateIn1"),
            2 => Some("mateIn2"),
            3 => Some("mateIn3"),
            4 => Some("mateIn4"),
            5 => Some("mateIn5"),
            _ => None,
        });
        themes.extend(mate_pattern(end));
    } else {
        themes.push(match score {
            Score::Cp(cp) if cp < CRUSHING_CP => "advantage",
            _ => "crushing",
        });
    }

    // A check from another piece than the one that moved.
    let uncovers_check = |i: usize| {
        !moves[i].is_castle()
            && positions[i + 1]
                .checkers()
                .into_iter()
                .any(|square| square != moves[i].to())
    };
    let mut add = |name, found: bool| {
        if found {
            themes.push(name);
        }
    };
    add("hangingPiece", takes_hanging_piece(&positions, moves));
    add(
        "fork",
        solver_plies().any(|i| is_fork(&positions, moves, i)),
    );
    add(
        "skewer",
        solver_plies()
            .skip(1)
            .any(|i| is_skewer(&positions, moves, i)),
    );
    add(
        "discoveredAttack",
        solver_plies()
            .skip(1)
            .any(|i| is_discovered_attack(moves, i))
            || solver_plies().any(uncovers_check),
    );
    add(
        "doubleCheck",
        solver_plies().any(|i| positions[i + 1].checkers().count() > 1),
    );
    add("discoveredCheck", solver_plies().any(uncovers_check));
    add("promotion", solver_plies().any(|i| moves[i].is_promotion()));
    add(
        "underPromotion",
        solver_plies().any(|i| moves[i].promotion().is_some_and(|role| role != Role::Queen)),
    );
    add(
        "advancedPawn",
        solver_plies().any(|i| {
            moves[i].role() == Role::Pawn
                && moves[i].to().rank() >= solver.fold_wb(Rank::Seventh, Rank::First)
                && moves[i].to().rank() <= solver.fold_wb(Rank::Eighth, Rank::Second)
        }),
    );
    add(
        "enPassant",
        solver_plies().any(|i| moves[i].is_en_passant()),
    );
    add("castling", solver_plies().any(|i| moves[i].is_castle()));
    // Still behind, compared to the start, after the solver's next move.
    let start_balance = balance(start.board(), solver);
    add(
        "sacrifice",
        (4..positions.len())
            .step_by(2)
            .any(|i| balance(positions[i].board(), solver) - start_balance <= -2)
            && !solver_plies().any(|i| moves[i].is_promotion()),
    );
    themes
}

/// Where Lichess draws the line between "advantage" and "crushing", on the
/// scale of current Stockfish versions.
const CRUSHING_CP: i32 = 400;

fn phase(board: &Board) -> &'static str {
    let pieces = board.occupied() & !board.pawns() & !board.kings();
    if pieces.count() <= 6 {
        return "endgame";
    }
    // Out of the opening once pieces are traded or have left the back rank.
    let developed = [(Color::White, Rank::First), (Color::Black, Rank::Eighth)]
        .into_iter()
        .any(|(color, rank)| (board.by_color(color) & Bitboard::from(rank)).count() < 4);
    if pieces.count() <= 10 || developed {
        "middlegame"
    } else {
        "opening"
    }
}

fn endgame_kind(board: &Board) -> Option<&'static str> {
    let has = |role| board.by_role(role).any();
    match (
        has(Role::Knight),
        has(Role::Bishop),
        has(Role::Rook),
        has(Role::Queen),
    ) {
        (false, false, false, false) => Some("pawnEndgame"),
        (true, false, false, false) => Some("knightEndgame"),
        (false, true, false, false) => Some("bishopEndgame"),
        (false, false, true, false) => Some("rookEndgame"),
        (false, false, false, true) => Some("queenEndgame"),
        (false, false, true, true) if board.queens().count() == 1 => Some("queenRookEndgame"),
        _ => None,
    }
}

fn mate_pattern(end: &Chess) -> Option<&'static str> {
    let board = end.board();
    let loser = end.turn();
    let king = board.king_of(loser)?;
    let around = attacks::king_attacks(king);
    let own = board.by_color(loser);
    let checkers = end.checkers();
    if (checkers & board.knights()).any() && (around & !own).is_empty() {
        return Some("smotheredMate");
    }
    let back_rank = loser.fold_wb(Rank::First, Rank::Eighth);
    let in_front = around & Bitboard::from(loser.fold_wb(Rank::Second, Rank::Seventh));
    let shut_in = in_front.into_iter().all(|square| {
        own.contains(square)
            && board
                .attacks_to(square, !loser, board.occupied())
                .is_empty()
    });
    (king.rank() == back_rank
        && shut_in
        && (checkers & board.rooks_and_queens() & Bitboard::from(back_rank)).any())
    .then_some("backRankMate")
}

/// The first move takes a piece (not a pawn) nothing protects.
fn takes_hanging_piece(positions: &[Chess], moves: &[Move]) -> bool {
    let first = moves[1];
    let Some(taken) = first.capture().filter(|role| *role != Role::Pawn) else {
        return false;
    };
    // Taking back what was just traded isn't a hanging piece.
    if moves[0].to() == first.to() && moves[0].capture().is_some_and(|r| value(r) >= value(taken)) {
        return false;
    }
    let solver = positions[1].turn();
    if is_defended(positions[1].board(), first.to(), !solver, first.from()) {
        return false;
    }
    // Still ahead after the opponent's reply and the next move.
    match positions.get(4) {
        Some(later) => balance(later.board(), solver) >= balance(positions[2].board(), solver),
        None => true,
    }
}

/// Whether `color` protects `square`, also through the piece on `without`.
fn is_defended(board: &Board, square: Square, color: Color, without: Option<Square>) -> bool {
    let mut occupied = board.occupied();
    if let Some(square) = without {
        occupied.discard(square);
    }
    board.attacks_to(square, color, occupied).any()
}

/// The piece that moves attacks two targets and takes one of them next.
fn is_fork(positions: &[Chess], moves: &[Move], i: usize) -> bool {
    let (Some(&next), after) = (moves.get(i + 2), &positions[i + 1]) else {
        return false;
    };
    let board = after.board();
    let square = moves[i].to();
    let Some(piece) = board.piece_at(square).filter(|p| p.role != Role::King) else {
        return false;
    };
    let is_target = |target: Square| {
        board.piece_at(target).is_some_and(|other| {
            value(other.role) > value(piece.role)
                || (other.role != Role::Pawn
                    && !is_defended(board, target, other.color, Some(square)))
        })
    };
    let targets = board.attacks_from(square) & board.by_color(after.turn());
    targets.into_iter().filter(|t| is_target(*t)).count() >= 2
        && next.from() == Some(square)
        && next.is_capture()
}

/// A line piece takes what stood behind a more valuable piece that had to move.
fn is_skewer(positions: &[Chess], moves: &[Move], i: usize) -> bool {
    let (Some(from), Some(taken)) = (moves[i].from(), moves[i].capture()) else {
        return false;
    };
    let moved = moves[i - 1];
    let board = positions[i].board();
    let taker = moves[i].role();
    matches!(taker, Role::Bishop | Role::Rook | Role::Queen)
        && !positions[i + 1].is_checkmate()
        && (value(taken) > value(taker)
            || !is_defended(board, moves[i].to(), !positions[i].turn(), Some(from)))
        && moved.to() != moves[i].to()
        && moved
            .from()
            .is_some_and(|square| attacks::between(from, moves[i].to()).contains(square))
        && value(moved.role()) > value(taken)
        && positions[i - 1]
            .board()
            .attacks_from(from)
            .contains(moved.from().unwrap_or(from))
}

/// A line piece takes something through the square its own piece just left.
fn is_discovered_attack(moves: &[Move], i: usize) -> bool {
    let (Some(from), Some(left)) = (moves[i].from(), moves[i - 2].from()) else {
        return false;
    };
    moves[i].is_capture()
        && matches!(moves[i].role(), Role::Bishop | Role::Rook | Role::Queen)
        && !moves[i - 2].is_castle()
        && moves[i - 1].to() != moves[i].to()
        && moves[i - 2].to() != moves[i].to()
        && attacks::between(from, moves[i].to()).contains(left)
}

// ---------------------------------------------------------------------------
// Where the games come from
// ---------------------------------------------------------------------------

struct Page {
    games: Vec<NormalizedGame>,
    /// Games in the database, not only on this page.
    total: usize,
}

/// Reads a page of games (from 1), most recent first.
type FetchPage = Box<dyn Fn(i32) -> BoxFuture<'static, Result<Page, Error>> + Send + Sync>;

const PAGE_SIZE: i32 = 200;
/// Games looked at to tell how many positions a database holds.
const SURVEY_PAGES: i32 = 5;
const SAMPLE_PLIES: usize = 12;

fn database_pages(app: tauri::AppHandle, options: &GeneratePuzzlesOptions) -> FetchPage {
    let database = options.database.clone();
    let players = options.players.clone();
    Box::new(move |page| {
        let query = |page, page_size| GameQuery {
            options: Some(QueryOptions {
                skip_count: false,
                page: Some(page),
                page_size: Some(page_size),
                sort: GameSort::Date,
                direction: SortDirection::Desc,
            }),
            players: Some(players.clone()),
            ..GameQuery::default()
        };
        let whole = query(page, PAGE_SIZE);
        // One unreadable game fails its whole page, so then read them singly.
        let singles: Vec<_> = (0..PAGE_SIZE)
            .map(|i| query((page - 1) * PAGE_SIZE + i + 1, 1))
            .collect();
        let (app, database) = (app.clone(), database.clone());
        Box::pin(async move {
            let error = match db::get_games(database.clone(), whole, app.state()).await {
                Ok(page) => {
                    return Ok(Page {
                        games: page.data,
                        total: page.count.unwrap_or(0).max(0) as usize,
                    })
                }
                Err(error) => error,
            };
            let mut games = Vec::new();
            let mut total = None;
            for query in singles {
                if let Ok(one) = db::get_games(database.clone(), query, app.state()).await {
                    total = one.count.or(total);
                    if one.data.is_empty() {
                        break;
                    }
                    games.extend(one.data);
                }
            }
            match total {
                Some(total) => Ok(Page {
                    games,
                    total: total.max(0) as usize,
                }),
                None => Err(error),
            }
        })
    })
}

struct Survey {
    games: usize,
    positions: usize,
    /// The games looked at, in random order.
    sample: Vec<Game>,
    /// Stretches of `SAMPLE_PLIES` positions from the middle of games, for timing
    /// the engine. (It is faster on a position that follows from the last one.)
    samples: Vec<Vec<Chess>>,
    average_rating: Option<f64>,
}

async fn survey(fetch: &FetchPage) -> Result<Survey, Error> {
    let (mut total, mut seen, mut plies) = (0, 0, 0);
    let mut samples = Vec::new();
    let mut sample = Vec::new();
    let mut ratings = Vec::new();
    for page in 1..=SURVEY_PAGES {
        let Page {
            games,
            total: count,
        } = fetch(page).await?;
        total = count;
        seen += games.len();
        for game in &games {
            plies += game.ply_count.unwrap_or(0).max(0) as usize;
            ratings.extend([game.white_elo, game.black_elo].into_iter().flatten());
            let Some(game) = parse_game(game) else {
                continue;
            };
            if samples.len() < 64 {
                let mut position = game.start.clone();
                let middle = game.moves.len() / 2;
                let mut stretch = Vec::new();
                for (i, m) in game.moves.iter().enumerate().take(middle + SAMPLE_PLIES) {
                    if i >= middle {
                        stretch.push(position.clone());
                    }
                    position.play_unchecked(*m);
                }
                if stretch.len() == SAMPLE_PLIES {
                    samples.push(stretch);
                }
            }
            sample.push(game);
        }
        if games.is_empty() || page as usize * PAGE_SIZE as usize >= total {
            break;
        }
    }
    ratings.retain(|rating| *rating > 0);
    // Always the same order, so the same games give the same estimate.
    sample.shuffle(&mut StdRng::seed_from_u64(1));
    Ok(Survey {
        games: total,
        positions: if seen == 0 { 0 } else { plies * total / seen },
        sample,
        samples,
        average_rating: (!ratings.is_empty())
            .then(|| ratings.iter().map(|r| f64::from(*r)).sum::<f64>() / ratings.len() as f64),
    })
}

enum Work {
    Game(Game),
    Candidate(Candidate),
}

/// Hands out work in order: every game once, most recent first; then games
/// an earlier run has been through, when adding to a set; then what games had
/// left over beyond `PUZZLES_PER_GAME`.
struct Queue {
    fetch: FetchPage,
    page: i32,
    games: VecDeque<Game>,
    /// Whether a game the set has a puzzle from has come up.
    reached_known: bool,
    done_before: VecDeque<Game>,
    left_over: VecDeque<Candidate>,
}

impl Queue {
    async fn next(&mut self, known: &Mutex<HashSet<String>>) -> Result<Option<Work>, Error> {
        loop {
            if let Some(game) = self.games.pop_front() {
                return Ok(Some(Work::Game(game)));
            }
            if self.page == 0 {
                break;
            }
            let page = (self.fetch)(self.page).await?;
            let read = self.page as usize * PAGE_SIZE as usize;
            self.page = if read >= page.total { 0 } else { self.page + 1 };
            let games: Vec<Game> = page.games.iter().filter_map(parse_game).collect();
            // Earlier runs went through the games in this same order, so they
            // have seen everything between two games they made puzzles from.
            let known = known.lock().unwrap();
            let mut is_known = games.iter().map(|game| has_known_position(game, &known));
            let first = if self.reached_known {
                Some(0)
            } else {
                is_known.position(|known| known)
            };
            let last = games
                .iter()
                .rposition(|game| has_known_position(game, &known));
            for (i, game) in games.into_iter().enumerate() {
                if first.is_some_and(|first| i >= first) && last.is_some_and(|last| i <= last) {
                    self.done_before.push_back(game);
                } else {
                    self.games.push_back(game);
                }
            }
            self.reached_known |= last.is_some();
        }
        Ok(self
            .done_before
            .pop_front()
            .map(Work::Game)
            .or_else(|| self.left_over.pop_front().map(Work::Candidate)))
    }
}

fn has_known_position(game: &Game, known: &HashSet<String>) -> bool {
    if known.is_empty() {
        return false;
    }
    let mut position = game.start.clone();
    game.moves.iter().any(|m| {
        position.play_unchecked(*m);
        known.contains(&position_key(&position))
    })
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

struct RatedPuzzle {
    /// Id of the game it is from.
    game: i32,
    puzzle: Puzzle,
    rating: i32,
    deviation: i32,
}

struct Run {
    engine: PathBuf,
    nodes: u32,
    max_puzzles: usize,
    workers: usize,
    positions: usize,
    /// Expected puzzles per position, until the run has its own numbers.
    expected_yield: f64,
}

struct Shared {
    run: Run,
    queue: tokio::sync::Mutex<Queue>,
    /// Positions that have a puzzle (keys of the position to solve).
    known: Mutex<HashSet<String>>,
    /// One for all workers: rating is quick next to finding.
    rater: tokio::sync::Mutex<PuzzleRater>,
    found: Mutex<Vec<RatedPuzzle>>,
    positions_done: AtomicU32,
    stop: Arc<AtomicBool>,
    counts: Mutex<Counts>,
}

/// What happened to the candidates, for the log and the estimates.
#[derive(Debug, Default)]
struct Counts {
    games: usize,
    failed_games: usize,
    candidates: usize,
    rejected: HashMap<Rejected, usize>,
    scan_seconds: f64,
    check_seconds: f64,
    /// Full-size searches made while checking.
    checks: usize,
    rating_seconds: f64,
    rated: usize,
    /// Good puzzles dropped because rating them failed.
    unrated: usize,
}

impl Shared {
    fn has_enough(&self) -> bool {
        self.found.lock().unwrap().len() >= self.run.max_puzzles
    }
}

/// Games in a row that may fail before a worker gives up on the engine.
const MAX_FAILURES: usize = 3;

async fn work(shared: Arc<Shared>) -> Result<(), Error> {
    let mut engine = Engine::new(&shared.run.engine, shared.stop.clone()).await?;
    let mut failures = 0;
    let mut last_error = None;
    let result = loop {
        if shared.stop.load(Ordering::Relaxed) {
            break Ok(());
        }
        let work = match shared.queue.lock().await.next(&shared.known).await {
            Ok(Some(work)) => work,
            // Out of games. If the engine couldn't handle a single one, say so.
            Ok(None) => {
                let nothing_worked = shared.counts.lock().unwrap().games == 0;
                break last_error.filter(|_| nothing_worked).map_or(Ok(()), Err);
            }
            Err(error) => break Err(error),
        };
        match process(&shared, &mut engine, work).await {
            Ok(()) => failures = 0,
            Err(SearchError::Stopped) => break Ok(()),
            // The engine died twice on this game: go on with the next one.
            Err(SearchError::Engine(error)) => {
                log::warn!("Skipping a game, the engine failed on it: {error}");
                shared.counts.lock().unwrap().failed_games += 1;
                failures += 1;
                if failures >= MAX_FAILURES {
                    break Err(error);
                }
                engine.process = match Process::start(&shared.run.engine).await {
                    Ok(process) => process,
                    Err(error) => break Err(error),
                };
                engine.multipv = 1;
                last_error = Some(error);
            }
        }
    };
    engine.process.quit().await;
    result
}

async fn process(shared: &Shared, engine: &mut Engine, work: Work) -> Result<(), SearchError> {
    let nodes = shared.run.nodes;
    let mut candidates = match work {
        Work::Candidate(candidate) => VecDeque::from([candidate]),
        Work::Game(game) => {
            let started = Instant::now();
            let found = scan(engine, &game, scan_nodes(nodes), || {
                shared.positions_done.fetch_add(1, Ordering::Relaxed);
            })
            .await?;
            let mut counts = shared.counts.lock().unwrap();
            counts.scan_seconds += started.elapsed().as_secs_f64();
            counts.games += 1;
            counts.candidates += found.len();
            found.into()
        }
    };

    let mut taken: Vec<FromTo> = Vec::new();
    while let Some(mut candidate) = candidates.pop_front() {
        candidate.taken.extend(&taken);
        if taken.len() >= PUZZLES_PER_GAME {
            candidates.push_front(candidate);
            for candidate in &mut candidates {
                candidate.taken.clone_from(&taken);
            }
            shared.queue.lock().await.left_over.extend(candidates);
            break;
        }
        let key = position_key(&after(&candidate.before, candidate.mistake));
        let (started, searches) = (Instant::now(), engine.searches);
        let checked = if shared.known.lock().unwrap().contains(&key) {
            Err(Rejected::Duplicate)
        } else {
            check(engine, &candidate, nodes).await?
        };
        {
            let mut counts = shared.counts.lock().unwrap();
            counts.check_seconds += started.elapsed().as_secs_f64();
            // Apart from the first, which is the cheap one.
            counts.checks += (engine.searches - searches).saturating_sub(1);
        }
        match checked {
            Err(rejected) => {
                let mut counts = shared.counts.lock().unwrap();
                *counts.rejected.entry(rejected).or_default() += 1;
            }
            Ok((puzzle, first_move)) => {
                // Another worker may have got there in the meantime.
                if !shared.known.lock().unwrap().insert(key) {
                    continue;
                }
                let started = Instant::now();
                let rated = tokio::select! {
                    rated = async {
                        shared.rater.lock().await.rate(&puzzle.fen, &puzzle.moves).await
                    } => rated,
                    () = stopped(&shared.stop) => return Err(SearchError::Stopped),
                };
                let PuzzleRating { rating, deviation } = {
                    let mut counts = shared.counts.lock().unwrap();
                    counts.rating_seconds += started.elapsed().as_secs_f64();
                    match rated {
                        Ok(rating) => {
                            counts.rated += 1;
                            rating
                        }
                        Err(error) => {
                            log::warn!("Dropping puzzle {}, no rating: {error}", puzzle.fen);
                            counts.unrated += 1;
                            continue;
                        }
                    }
                };
                taken.push(first_move);
                shared.found.lock().unwrap().push(RatedPuzzle {
                    game: candidate.game,
                    puzzle,
                    rating,
                    deviation,
                });
                if shared.has_enough() {
                    return Err(SearchError::Stopped);
                }
            }
        }
    }
    Ok(())
}

async fn stopped(stop: &AtomicBool) {
    while !stop.load(Ordering::Relaxed) {
        tokio::time::sleep(STOP_POLL).await;
    }
}

/// Seconds left at the pace so far.
fn seconds_left(run: &Run, done: usize, found: usize, elapsed: f64) -> Option<f64> {
    if done == 0 || elapsed < 2.0 {
        return None;
    }
    // The expected yield counts as much as the first couple of puzzles found.
    const WEIGHT: f64 = 2.0;
    let weight_positions = WEIGHT / run.expected_yield.max(1e-6);
    let per_position = (found as f64 + WEIGHT) / (done as f64 + weight_positions);
    let to_find = run.max_puzzles.saturating_sub(found) as f64 / per_position;
    let to_read = run.positions.saturating_sub(done) as f64;
    Some(to_find.min(to_read) * elapsed / done as f64)
}

/// Runs until there are enough puzzles, no games are left, or `cancel` is set.
/// The puzzles found so far come back in every case but an error without any.
async fn run(
    run: Run,
    fetch: FetchPage,
    known: HashSet<String>,
    rater: PuzzleRater,
    cancel: &AtomicBool,
    mut report: impl FnMut(PuzzleGenerationStatus),
) -> Result<(Vec<RatedPuzzle>, Counts, PuzzleGenerationStatus), Error> {
    let workers = run.workers;
    let shared = Arc::new(Shared {
        run,
        queue: tokio::sync::Mutex::new(Queue {
            fetch,
            page: 1,
            games: VecDeque::new(),
            reached_known: false,
            done_before: VecDeque::new(),
            left_over: VecDeque::new(),
        }),
        known: Mutex::new(known),
        rater: tokio::sync::Mutex::new(rater),
        found: Mutex::new(Vec::new()),
        positions_done: AtomicU32::new(0),
        stop: Arc::new(AtomicBool::new(false)),
        counts: Mutex::new(Counts::default()),
    });
    let started = Instant::now();
    let status = |finished: bool| {
        let done = shared.positions_done.load(Ordering::Relaxed);
        let found = shared
            .found
            .lock()
            .unwrap()
            .len()
            .min(shared.run.max_puzzles);
        PuzzleGenerationStatus {
            positions_done: done,
            positions_total: (shared.run.positions as u32).max(done),
            puzzles_found: found as u32,
            seconds_left: if finished {
                None
            } else {
                seconds_left(
                    &shared.run,
                    done as usize,
                    found,
                    started.elapsed().as_secs_f64(),
                )
            },
            finished,
            cancelled: false,
        }
    };

    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..workers {
        tasks.spawn(work(shared.clone()));
    }
    let mut error = None;
    let mut cancelled = false;
    let mut tick = tokio::time::interval(STOP_POLL);
    let mut ticks = 0;
    loop {
        tokio::select! {
            finished = tasks.join_next() => match finished {
                None => break,
                Some(Ok(Ok(()))) => {}
                // One broken worker means a broken engine: stop them all.
                Some(Ok(Err(failure))) => {
                    error.get_or_insert(failure);
                    shared.stop.store(true, Ordering::Relaxed);
                }
                Some(Err(panic)) => {
                    error.get_or_insert(std::io::Error::other(panic.to_string()).into());
                    shared.stop.store(true, Ordering::Relaxed);
                }
            },
            _ = tick.tick() => {
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    shared.stop.store(true, Ordering::Relaxed);
                } else if shared.has_enough() {
                    shared.stop.store(true, Ordering::Relaxed);
                }
                if ticks % 5 == 0 {
                    report(status(false));
                }
                ticks += 1;
            }
        }
    }
    let mut last = status(true);
    last.cancelled = cancelled && last.puzzles_found < shared.run.max_puzzles as u32;
    if !cancelled && last.puzzles_found < shared.run.max_puzzles as u32 {
        // Every game was read; the total was only an estimate.
        last.positions_total = last.positions_done;
    }
    let mut found = std::mem::take(&mut *shared.found.lock().unwrap());
    found.truncate(shared.run.max_puzzles);
    match error {
        Some(error) if found.is_empty() => return Err(error),
        Some(error) => log::error!("Puzzle generation ended early: {error}"),
        None => {}
    }
    let counts = std::mem::take(&mut *shared.counts.lock().unwrap());
    Ok((found, counts, last))
}

// ---------------------------------------------------------------------------
// Storing
// ---------------------------------------------------------------------------

const SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS puzzles (
        id INTEGER PRIMARY KEY, fen VARCHAR NOT NULL, moves VARCHAR NOT NULL,
        rating INTEGER NOT NULL, rating_deviation INTEGER NOT NULL,
        popularity INTEGER NOT NULL, nb_plays INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS themes (id INTEGER PRIMARY KEY, name VARCHAR NOT NULL);
    CREATE TABLE IF NOT EXISTS puzzle_themes (
        puzzle_id INTEGER NOT NULL, theme_id INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS puzzle_games (
        puzzle_id INTEGER PRIMARY KEY,
        game_id INTEGER NOT NULL
    );";

/// Key of the position a stored puzzle asks to solve.
fn puzzle_key(fen: &str, moves: &str) -> Option<String> {
    let before = parse_fen_to_position(fen).ok()?;
    let mistake = parse_move(&before, moves.split_whitespace().next()?)?;
    Some(position_key(&after(&before, mistake)))
}

fn known_positions(db: &Connection) -> Result<HashSet<String>, Error> {
    let mut statement = db.prepare("SELECT fen, moves FROM puzzles")?;
    let rows = statement.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut known = HashSet::new();
    for row in rows {
        let (fen, moves) = row?;
        known.extend(puzzle_key(&fen, &moves));
    }
    Ok(known)
}

/// Positions the set already has puzzles for; none if it doesn't exist yet.
fn known_in(output: &Path) -> Result<HashSet<String>, Error> {
    if !output.exists() {
        return Ok(HashSet::new());
    }
    known_positions(&crate::puzzle::open_database(output)?)
}

fn wal_of(path: &Path) -> PathBuf {
    let mut wal = path.as_os_str().to_owned();
    wal.push(".wal");
    wal.into()
}

/// Adds the puzzles to the set, creating it if needed. Works on a copy that
/// replaces the set once it is complete, so a half-written one is never seen.
fn save(output: &Path, puzzles: &[RatedPuzzle]) -> Result<(), Error> {
    static SAVING: Mutex<()> = Mutex::new(());
    let _one_at_a_time = SAVING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let name = output
        .file_name()
        .ok_or_else(|| std::io::Error::other("The puzzle set needs a file name"))?;
    if let Some(folder) = output.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let copy = output.with_file_name(format!(".{}.partial", name.to_string_lossy()));
    let clean_up = || {
        let _ = std::fs::remove_file(&copy);
        let _ = std::fs::remove_file(wal_of(&copy));
    };
    clean_up();
    let result = (|| {
        if output.exists() {
            std::fs::copy(output, &copy)?;
            if wal_of(output).exists() {
                std::fs::copy(wal_of(output), wal_of(&copy))?;
            }
        }
        insert(&copy, puzzles)?;
        std::fs::rename(&copy, output)?;
        let _ = std::fs::remove_file(wal_of(output));
        Ok(())
    })();
    clean_up();
    result
}

fn insert(file: &Path, puzzles: &[RatedPuzzle]) -> Result<(), Error> {
    let mut db = Connection::open(file)?;
    db.execute_batch(SCHEMA)?;
    let mut known = known_positions(&db)?;
    let mut next_id: i32 =
        db.query_row("SELECT coalesce(max(id), 0) + 1 FROM puzzles", [], |r| {
            r.get(0)
        })?;
    let mut themes = db
        .prepare("SELECT name, id FROM themes")?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<Result<HashMap<String, i32>, _>>()?;
    let mut next_theme = themes.values().max().map_or(1, |id| id + 1);

    let transaction = db.transaction()?;
    for rated in puzzles {
        let moves = rated.puzzle.moves.join(" ");
        if !puzzle_key(&rated.puzzle.fen, &moves).is_some_and(|key| known.insert(key)) {
            continue;
        }
        transaction.execute(
            "INSERT INTO puzzles VALUES (?, ?, ?, ?, ?, 0, 0)",
            params![
                next_id,
                rated.puzzle.fen,
                moves,
                rated.rating,
                rated.deviation
            ],
        )?;
        transaction.execute(
            "INSERT INTO puzzle_games VALUES (?, ?)",
            params![next_id, rated.game],
        )?;
        for name in &rated.puzzle.themes {
            let theme = match themes.get(*name) {
                Some(id) => *id,
                None => {
                    transaction.execute(
                        "INSERT INTO themes VALUES (?, ?)",
                        params![next_theme, name],
                    )?;
                    themes.insert((*name).to_owned(), next_theme);
                    next_theme += 1;
                    next_theme - 1
                }
            };
            transaction.execute(
                "INSERT INTO puzzle_themes VALUES (?, ?)",
                params![next_id, theme],
            )?;
        }
        next_id += 1;
    }
    transaction.commit()?;
    db.execute_batch("CHECKPOINT")?;
    db.close().map_err(|(_, error)| error)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Back to the game a puzzle is from
// ---------------------------------------------------------------------------

/// The game a puzzle was made from, and where in it.
#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct PuzzleGame {
    pub database: PathBuf,
    pub game: NormalizedGame,
    /// Moves played by either side before the mistake the puzzle starts with.
    pub ply: u32,
}

/// What a stored puzzle says about where it is from.
struct Origin {
    before: Chess,
    mistake: Move,
    /// Id of the game in its database, which isn't named: a set you share would give away
    /// your folders and username. Missing in sets from before this was stored.
    game: Option<i32>,
}

/// `None` for puzzles that weren't made here, such as those from Lichess.
fn origin_of(set: &Connection, puzzle_id: i32) -> Result<Option<Origin>, Error> {
    let (fen, moves, plays): (String, String, i32) = set.query_row(
        "SELECT fen, moves, nb_plays FROM puzzles WHERE id = ?",
        [puzzle_id],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    if plays != 0 {
        return Ok(None);
    }
    let stored: bool = set.query_row(
        "SELECT count(*) > 0 FROM information_schema.tables WHERE table_name = 'puzzle_games'",
        [],
        |row| row.get(0),
    )?;
    let game = if stored {
        set.prepare("SELECT game_id FROM puzzle_games WHERE puzzle_id = ?")?
            .query_map([puzzle_id], |row| row.get(0))?
            .next()
            .transpose()?
    } else {
        None
    };
    let before = parse_fen_to_position(&fen)?;
    let mistake = moves
        .split_whitespace()
        .next()
        .and_then(|uci| parse_move(&before, uci));
    Ok(mistake.map(|mistake| Origin {
        before,
        mistake,
        game,
    }))
}

/// How far into the game the mistake was made in this position, if it was.
fn ply_of(game: &NormalizedGame, origin: &Origin) -> Option<u32> {
    let (mut position, moves) = main_line(&game.fen, &game.moves)?;
    let key = position_key(&origin.before);
    for (ply, m) in moves.into_iter().enumerate() {
        if m == origin.mistake && position_key(&position) == key {
            return Some(ply as u32);
        }
        position.play_unchecked(m);
    }
    None
}

/// Finds the game a puzzle made from your games is from: the one of `databases` whose game
/// with the stored id has the puzzle in it. Where the id isn't stored, or the game has gone,
/// it looks for the position in `searched`, which takes longer.
#[tauri::command]
#[specta::specta]
pub async fn find_puzzle_game(
    file: PathBuf,
    puzzle_id: i32,
    databases: Vec<PathBuf>,
    searched: Vec<PathBuf>,
    app: tauri::AppHandle,
) -> Result<Option<PuzzleGame>, Error> {
    let origin = origin_of(&crate::puzzle::open_database(&file)?, puzzle_id)?;
    let Some(origin) = origin else {
        return Ok(None);
    };
    if let Some(id) = origin.game {
        for database in databases {
            // Importing a database again can give its games other ids.
            let Ok(Some(game)) = db::game_by_id(&database, id, app.state()) else {
                continue;
            };
            if let Some(ply) = ply_of(&game, &origin) {
                return Ok(Some(PuzzleGame {
                    database,
                    game,
                    ply,
                }));
            }
        }
    }
    let fen = fen_of(&origin.before);
    for database in searched {
        let query = GameQuery {
            options: Some(QueryOptions {
                skip_count: true,
                page: Some(1),
                page_size: Some(PAGE_SIZE),
                sort: GameSort::Date,
                direction: SortDirection::Desc,
            }),
            position: Some(db::PositionQueryJs {
                fen: fen.clone(),
                type_: "exact".to_owned(),
            }),
            ..GameQuery::default()
        };
        let games = match db::get_games(database.clone(), query, app.state()).await {
            Ok(response) => response.data,
            Err(error) => {
                log::warn!("Could not look for a puzzle in {database:?}: {error}");
                continue;
            }
        };
        // Openings repeat between games; the same move number is the better match.
        let mut matches: Vec<_> = games
            .into_iter()
            .filter_map(|game| ply_of(&game, &origin).map(|ply| (ply, game)))
            .collect();
        let expected =
            (origin.before.fullmoves().get() - 1) * 2 + u32::from(origin.before.turn().is_black());
        let best = matches
            .iter()
            .position(|(ply, _)| *ply == expected)
            .unwrap_or(0);
        if !matches.is_empty() {
            let (ply, game) = matches.swap_remove(best);
            return Ok(Some(PuzzleGame {
                database,
                game,
                ply,
            }));
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Estimating
// ---------------------------------------------------------------------------

/// Speed of the pool: nodes per second over all workers, and the seconds a
/// single search costs on top of its nodes.
async fn benchmark(
    engine: &Path,
    workers: usize,
    samples: &[Vec<Chess>],
) -> Result<(f64, f64), Error> {
    const SMALL: u64 = 5_000;
    const LARGE: u64 = 100_000;
    let mut tasks = tokio::task::JoinSet::new();
    for worker in 0..workers {
        let engine = engine.to_owned();
        let positions: Vec<Chess> = samples.iter().skip(worker).flatten().cloned().collect();
        tasks.spawn(async move {
            let mut engine = Engine::new(&engine, Arc::new(AtomicBool::new(false))).await?;
            let start = [Chess::default()];
            let mut positions = positions.iter().chain(&start).cycle();
            let mut seconds = [0.0; 2];
            // The engine loads its network with the first search.
            let warm_up = positions.next().expect("endless");
            let mut result = engine.search(warm_up, 1, SMALL, &[]).await;
            for (i, (nodes, budget)) in [(SMALL, 0.3), (LARGE, 1.0)].into_iter().enumerate() {
                let started = Instant::now();
                let mut searches = 0;
                while result.is_ok() && started.elapsed().as_secs_f64() < budget {
                    let position = positions.next().expect("endless");
                    result = engine.search(position, 1, nodes, &[]).await;
                    searches += 1;
                }
                seconds[i] = started.elapsed().as_secs_f64() / f64::from(searches.max(1));
            }
            engine.process.quit().await;
            match result {
                Err(SearchError::Engine(error)) => Err(error),
                _ => Ok(seconds),
            }
        });
    }
    let (mut speed, mut latency) = (0.0, 0.0);
    while let Some(seconds) = tasks.join_next().await {
        let [small, large] = seconds.map_err(|e| std::io::Error::other(e.to_string()))??;
        let own_speed = (LARGE - SMALL) as f64 / (large - small).max(1e-6);
        speed += own_speed;
        latency += (small - SMALL as f64 / own_speed).max(0.0) / workers as f64;
    }
    Ok((speed, latency))
}

/// What a quick try on some of the games gave.
#[derive(Debug, Default, Clone, Copy)]
struct Probe {
    positions: usize,
    candidates: usize,
    /// Full-size searches spent on the candidates.
    checks: usize,
    puzzles: usize,
}

/// Makes puzzles from the games in the order given, with the smallest searches,
/// for about as long as `budget`. A small set gets done completely, so its
/// estimate is a count and not a guess.
async fn probe(
    engine: &Path,
    workers: usize,
    games: Vec<Game>,
    budget: Duration,
) -> Result<Probe, Error> {
    let games = Arc::new(Mutex::new(VecDeque::from(games)));
    let deadline = Instant::now() + budget;
    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..workers {
        let (engine, games) = (engine.to_owned(), games.clone());
        tasks.spawn(async move {
            let mut engine = Engine::new(&engine, Arc::new(AtomicBool::new(false))).await?;
            let mut total = Probe::default();
            // A game that was started is finished: stopping halfway would count
            // too few of the long ones.
            while Instant::now() < deadline {
                let Some(game) = games.lock().unwrap().pop_front() else {
                    break;
                };
                match probe_game(&mut engine, &game).await {
                    Ok(one) => {
                        total.positions += one.positions;
                        total.candidates += one.candidates;
                        total.checks += one.checks;
                        total.puzzles += one.puzzles;
                    }
                    Err(SearchError::Stopped) => break,
                    Err(SearchError::Engine(error)) => return Err(error),
                }
            }
            engine.process.quit().await;
            Ok::<_, Error>(total)
        });
    }
    let mut total = Probe::default();
    while let Some(done) = tasks.join_next().await {
        let done = done.map_err(|e| std::io::Error::other(e.to_string()))??;
        total.positions += done.positions;
        total.candidates += done.candidates;
        total.checks += done.checks;
        total.puzzles += done.puzzles;
    }
    Ok(total)
}

async fn probe_game(engine: &mut Engine, game: &Game) -> Result<Probe, SearchError> {
    let candidates = scan(engine, game, scan_nodes(0), || ()).await?;
    let mut probe = Probe {
        positions: game.moves.len(),
        candidates: candidates.len(),
        ..Probe::default()
    };
    let mut taken = Vec::new();
    for mut candidate in candidates {
        candidate.taken.clone_from(&taken);
        let searches = engine.searches;
        if let Ok((_, first_move)) = check(engine, &candidate, 0).await? {
            taken.push(first_move);
            probe.puzzles += 1;
        }
        probe.checks += (engine.searches - searches).saturating_sub(1);
    }
    Ok(probe)
}

/// Stronger players hand out fewer puzzles: about 16 per thousand positions below 700,
/// 11 up to 1300 and 7 above that, in 80 games each.
fn expected_yield(average_rating: Option<f64>) -> f64 {
    let rating = average_rating.unwrap_or(1500.0);
    TYPICAL_YIELD * (1.0 - (rating - 450.0) / 3_000.0).clamp(0.3, 1.0)
}

/// Counts what `probe` found and expects the same of the games it didn't get to.
/// With little to go on, the usual yield weighs as much as `PRIOR` puzzles. The number
/// of puzzles is on the low side on purpose (see `CAUTION`).
fn estimate(
    survey: &Survey,
    probe: &Probe,
    workers: usize,
    speed: f64,
    latency: f64,
) -> PuzzleGenerationEstimate {
    const PRIOR: f64 = 2.0;
    // Longer searches drop some of the puzzles found this quickly, and find others.
    const RECHECKED: f64 = 0.2;
    let usual = expected_yield(survey.average_rating);
    let mistakes = usual / TYPICAL_YIELD;
    let (probed, prior_positions) = (probe.positions as f64, PRIOR / usual);
    let per_position =
        |found: f64, usual: f64| (found + usual * prior_positions) / (probed + prior_positions);
    let positions = survey.positions as f64;
    let found = probe.puzzles as f64;
    let rest = per_position(found, usual) * (positions - probed).max(0.0);
    let variance = rest + rest * rest / (found + PRIOR) + RECHECKED * found;
    // Even if nothing turned up: longer searches may still find one.
    let expected = (found + rest - CAUTION * variance.sqrt()).max(0.5);
    let puzzles = expected / positions.max(1.0);
    let sifts = per_position(probe.candidates as f64, TYPICAL_SIFTS * mistakes);
    let checks = per_position(probe.checks as f64, TYPICAL_CHECKS * mistakes);

    let fixed_nodes = (1.0 + sifts) * SCAN_BASE_NODES as f64 + checks * VERIFY_BASE_NODES as f64;
    let workers_f = workers as f64;
    let overhead = fixed_nodes / speed
        + latency * (1.0 + sifts + checks) / workers_f
        + puzzles * TYPICAL_RATING_SECONDS / workers_f;
    PuzzleGenerationEstimate {
        games: survey.games as u32,
        positions: survey.positions as u32,
        workers: workers as u32,
        nodes_per_second: speed / (SCAN_SHARE * (1.0 + sifts) + checks),
        overhead_ms: overhead * 1000.0,
        puzzles_per_thousand_positions: puzzles * 1000.0,
    }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

#[tauri::command]
#[specta::specta]
pub async fn estimate_puzzle_generation(
    options: GeneratePuzzlesOptions,
    app: tauri::AppHandle,
) -> Result<PuzzleGenerationEstimate, Error> {
    // Better to hear about it now than after choosing everything.
    rating_engine(&engines_json(&app)?, &options.engine).await?;
    let mut survey = survey(&database_pages(app, &options)).await?;
    let workers = worker_count();
    let (speed, latency) = benchmark(&options.engine, workers, &survey.samples).await?;
    let games = std::mem::take(&mut survey.sample);
    let probe = probe(&options.engine, workers, games, PROBE_TIME).await?;
    Ok(estimate(&survey, &probe, workers, speed, latency))
}

/// Runs by id, including the last state of finished ones.
static RUNS: Lazy<DashMap<String, PuzzleGenerationStatus>> = Lazy::new(DashMap::new);

/// Whether this id is a generation still at work. Unlike analysis, those go on
/// after the last browser tab is closed.
pub fn is_generating(id: &str) -> bool {
    RUNS.get(id).is_some_and(|status| !status.finished)
}

#[tauri::command]
#[specta::specta]
pub fn get_puzzle_generation(id: String) -> Option<PuzzleGenerationStatus> {
    RUNS.get(&id).map(|status| status.clone())
}

/// Makes the set; stop it with `cancel_analysis(id)`, which keeps the puzzles
/// found so far. Without a single puzzle no file is written.
#[tauri::command]
#[specta::specta]
pub async fn generate_puzzles(
    id: String,
    options: GeneratePuzzlesOptions,
    app: tauri::AppHandle,
) -> Result<PuzzleGenerationStatus, Error> {
    {
        let mut status = RUNS.entry(id.clone()).or_insert(PuzzleGenerationStatus {
            finished: true,
            ..Default::default()
        });
        if !status.finished {
            return Err(std::io::Error::other("These puzzles are already being made").into());
        }
        *status = PuzzleGenerationStatus::default();
    }
    let cancel = Arc::new(AtomicBool::new(false));
    app.state::<AppState>()
        .analysis_cancel_flags
        .insert(id.clone(), cancel.clone());

    // A task of its own: it must outlive the request that asked for it.
    let task = tauri::async_runtime::spawn({
        let (id, app) = (id.clone(), app.clone());
        async move { generate(&id, &options, &cancel, &app).await }
    });
    let result = task
        .await
        .unwrap_or_else(|error| Err(std::io::Error::other(error.to_string()).into()));

    let state = app.state::<AppState>();
    state.analysis_cancel_flags.remove(&id);
    if let Some(mut status) = RUNS.get_mut(&id) {
        if let Ok(last) = &result {
            *status = last.clone();
        }
        status.finished = true;
        status.seconds_left = None;
    }
    update_progress(&state.progress_state, &app, id, 100.0, true)?;
    result
}

async fn generate(
    id: &str,
    options: &GeneratePuzzlesOptions,
    cancel: &AtomicBool,
    app: &tauri::AppHandle,
) -> Result<PuzzleGenerationStatus, Error> {
    let known = known_in(&options.output)?;
    let survey = survey(&database_pages(app.clone(), options)).await?;
    if survey.games == 0 {
        let whose = options.players.join(", ");
        return Err(std::io::Error::other(if whose.is_empty() {
            "This database has no games".to_owned()
        } else {
            format!("No games by {whose} in this database")
        })
        .into());
    }
    let rater = PuzzleRater::new(&rating_engine(&engines_json(app)?, &options.engine).await?)
        .await
        .map_err(std::io::Error::other)?;
    let max_puzzles = options.max_puzzles.map_or(u32::MAX, |max| max.max(1));
    let settings = Run {
        engine: options.engine.clone(),
        nodes: options.nodes.clamp(1_000, 100_000_000),
        max_puzzles: max_puzzles as usize,
        workers: worker_count(),
        positions: survey.positions,
        expected_yield: expected_yield(survey.average_rating),
    };
    let started = Instant::now();
    let state = app.state::<AppState>();
    let report = |status: PuzzleGenerationStatus| {
        let read = f64::from(status.positions_done) / f64::from(status.positions_total.max(1));
        let found = f64::from(status.puzzles_found) / f64::from(max_puzzles);
        let progress = (read.max(found) * 100.0).min(99.0) as f32;
        RUNS.insert(id.to_owned(), status);
        if let Err(error) =
            update_progress(&state.progress_state, app, id.to_owned(), progress, false)
        {
            log::warn!("Could not report puzzle progress: {error}");
        }
    };
    let pages = database_pages(app.clone(), options);
    let (puzzles, counts, status) = run(settings, pages, known, rater, cancel, report).await?;
    log::info!(
        "Made {} puzzles from {} positions in {:.1?}: {counts:?}",
        puzzles.len(),
        status.positions_done,
        started.elapsed(),
    );
    if !puzzles.is_empty() {
        save(&options.output, &puzzles)?;
        crate::puzzle::forget(&options.output.to_string_lossy());
    }
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_engine_lines() {
        let line = "info depth 20 seldepth 31 multipv 2 score cp -35 nodes 9000 nps 1 pv e2e4 e7e5";
        assert_eq!(
            parse_info(line),
            Some((
                1,
                false,
                Line {
                    score: Score::Cp(-35),
                    pv: vec!["e2e4".into(), "e7e5".into()],
                }
            ))
        );
        let (_, bound, line) =
            parse_info("info depth 9 multipv 1 score mate -3 upperbound nodes 5 pv a2a3").unwrap();
        assert!(bound);
        assert_eq!(line.score, Score::Mate(-3));
        assert_eq!(parse_info("info string score cp 3 pv e2e4"), None);
        assert_eq!(
            parse_info("info depth 3 currmove e2e4 currmovenumber 1"),
            None
        );
        assert_eq!(parse_info("bestmove e2e4"), None);
    }

    #[test]
    fn main_line_ignores_everything_else() {
        let start = Fen::default().to_string();
        let count = |fen: &str, text: &str| main_line(fen, text).map(|(_, moves)| moves.len());
        let text = "{ [%clk 0:01] } 1. e4 $1 {best (by test)} (1. d4 d5 (1... Nf6 2. c4)) \
                    1... e5 2. Nf3 (2. f4) Nc6 3. Bc4 Bc5 4. O-O Nf6 *";
        let (_, moves) = main_line(&start, text).unwrap();
        assert_eq!(moves.len(), 8);
        assert_eq!(uci_of(moves[6]), "e1g1");
        assert_eq!(count(&start, ""), Some(0));
        assert_eq!(count(&start, "*"), Some(0));
        assert_eq!(count(&start, "1. f3 e5 2. g4 Qh4# 0-1"), Some(4));
        // The rest of a game with an impossible move can't be trusted.
        assert_eq!(count(&start, "1. e4 e5 2. Ke3 Nc6 3. Nf3"), Some(2));
        // From a set-up position with Black to move, promoting.
        let fen = "8/8/8/8/8/k7/1p6/7K b - - 0 50";
        let (_, moves) = main_line(fen, "50... b1=R+ 51. Kg2").unwrap();
        assert_eq!(uci_of(moves[0]), "b2b1r");
        // Chess960, and nonsense.
        assert_eq!(
            count(
                "bnrkrqnb/pppppppp/8/8/8/8/PPPPPPPP/BNRKRQNB w ECec - 0 1",
                "1. e4"
            ),
            None
        );
        assert_eq!(count("not a position", "1. e4"), None);
    }

    #[test]
    fn mistakes_are_sudden_and_decisive() {
        use Score::{Cp, Mate};
        // An equal game, then the opponent is up a piece.
        assert!(looks_like_mistake(Cp(0), Cp(350)));
        assert!(looks_like_mistake(Cp(500), Cp(200)));
        // It was lost already, or it still isn't.
        assert!(!looks_like_mistake(Cp(-600), Cp(900)));
        assert!(!looks_like_mistake(Cp(800), Cp(0)));
        assert!(!looks_like_mistake(Cp(0), Cp(40)));
        // Short mates are always worth a look.
        assert!(looks_like_mistake(Cp(-600), Mate(1)));
        assert!(!looks_like_mistake(Cp(-600), Mate(9)));
    }

    #[test]
    fn only_moves_leave_no_good_alternative() {
        use Score::{Cp, Mate};
        assert!(is_only_move(Cp(500), Cp(0), false, 0.0));
        assert!(!is_only_move(Cp(900), Cp(500), false, 0.0));
        assert!(!is_only_move(Mate(2), Mate(5), false, 0.0));
        assert!(!is_only_move(Mate(2), Cp(700), false, 0.0));
        assert!(is_only_move(Mate(1), Cp(100), true, 0.0));
        assert!(!is_only_move(Mate(1), Cp(700), true, 0.0));
    }

    fn line(fen: &str, uci: &str) -> (Chess, Vec<Move>) {
        let before = parse_fen_to_position(fen).unwrap();
        let mut position = before.clone();
        let mut moves = Vec::new();
        for m in uci.split(' ') {
            moves.push(parse_move(&position, m).unwrap());
            position.play_unchecked(moves[moves.len() - 1]);
        }
        (before, moves)
    }

    #[test]
    fn taking_back_is_no_puzzle() {
        let recapture = |fen, uci| {
            let (_, moves) = line(fen, uci);
            let solution = Solution {
                moves: moves[1..].to_vec(),
                score: Score::Cp(900),
                gain: 9,
                mate: false,
            };
            is_recapture(moves[0], &solution)
        };
        // Queen takes a protected knight, and is taken.
        let fen = "r1bqkbnr/pppp1ppp/2n5/8/3QP3/8/PPP2PPP/RNB1KBNR w KQkq - 0 1";
        assert!(recapture(fen, "d4d7 c8d7"));
        assert!(!recapture(fen, "d4d5 c6b4"));
        assert!(!recapture(fen, "d4d7 c8d7 e4e5 f8b4"));
    }

    #[test]
    fn themes_use_lichess_names() {
        let named = |fen, uci, score| {
            let (before, moves) = line(fen, uci);
            themes(&before, &moves, score)
        };
        let mate = named(
            "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3",
            "g8f6 h5f7",
            Score::Mate(1),
        );
        assert_eq!(mate, ["opening", "oneMove", "mate", "mateIn1"]);
        let fork = named(
            "rnb1k2r/1p2bppp/3p1q2/p1p1p3/2P1P3/P1NP1N2/1P3PPP/R2QKB1R b KQkq - 2 9",
            "b8c6 c3d5 f6g6 d5c7 e8f8 c7a8",
            Score::Cp(600),
        );
        assert_eq!(fork, ["opening", "long", "crushing", "fork"]);
        let hanging = named(
            "2r5/3R4/ppB1kp1p/2p1p3/1P6/2P5/PK3PPP/8 w - - 10 28",
            "c6d5 e6d7",
            Score::Cp(300),
        );
        assert_eq!(hanging, ["endgame", "oneMove", "advantage", "hangingPiece"]);
    }

    fn settings(max_puzzles: usize, positions: usize) -> Run {
        Run {
            engine: PathBuf::new(),
            nodes: 10_000,
            max_puzzles,
            workers: 1,
            positions,
            expected_yield: 0.01,
        }
    }

    #[test]
    fn time_left_follows_the_pace() {
        // Too early to tell.
        assert_eq!(seconds_left(&settings(100, 1_000), 0, 0, 5.0), None);
        // 10 positions a second and few games: read them all.
        let left = seconds_left(&settings(1_000, 1_000), 500, 5, 50.0).unwrap();
        assert!((left - 50.0).abs() < 1e-6);
        // Plenty of games: done when there are enough puzzles, one per 100 positions.
        let left = seconds_left(&settings(20, 1_000_000), 1_000, 10, 100.0).unwrap();
        assert!((left - 100.0).abs() < 1e-6);
    }

    #[test]
    fn estimates_are_linear_in_nodes() {
        let survey = Survey {
            games: 100,
            positions: 6_000,
            sample: Vec::new(),
            samples: Vec::new(),
            average_rating: Some(450.0),
        };
        let speed = 2_000_000.0;
        let estimate = estimate(&survey, &Probe::default(), 4, speed, 0.001);
        for nodes in [10_000_u32, 250_000, 5_000_000] {
            let formula =
                f64::from(nodes) / estimate.nodes_per_second + estimate.overhead_ms / 1000.0;
            let searched = scan_nodes(nodes) as f64 * (1.0 + TYPICAL_SIFTS)
                + verify_nodes(nodes) as f64 * TYPICAL_CHECKS;
            let other = 0.001 * (1.0 + TYPICAL_SIFTS + TYPICAL_CHECKS) / 4.0
                + estimate.puzzles_per_thousand_positions / 1000.0 * TYPICAL_RATING_SECONDS / 4.0;
            assert!((formula - (searched / speed + other)).abs() < 1e-9);
        }
        assert!(expected_yield(Some(2_800.0)) < expected_yield(Some(450.0)));
    }

    #[test]
    fn estimates_follow_what_was_found_and_stay_low() {
        let puzzles = |positions: usize, probed: usize, puzzles: usize| {
            let survey = Survey {
                games: positions / 60,
                positions,
                sample: Vec::new(),
                samples: Vec::new(),
                average_rating: Some(450.0),
            };
            let probe = Probe {
                positions: probed,
                candidates: probed / 10,
                checks: probed / 15,
                puzzles,
            };
            let estimate = estimate(&survey, &probe, 4, 2_000_000.0, 0.001);
            estimate.puzzles_per_thousand_positions * positions as f64 / 1000.0
        };
        // Everything was tried: nearly the count itself.
        let all = puzzles(950, 950, 11);
        assert!((8.0..11.0).contains(&all), "{all}");
        // The more was tried, the closer to the 100 that this rate gives.
        let (some, most) = (puzzles(10_000, 1_000, 10), puzzles(10_000, 5_000, 50));
        assert!(some < most && most < 100.0, "{some} {most}");
        assert!(some > 50.0, "{some}");
        assert!(puzzles(10_000, 1_000, 2) < some);
        assert!((puzzles(60, 60, 0) - 0.5).abs() < 1e-9);
    }

    fn rated(fen: &str, moves: &str, themes: &[&'static str]) -> RatedPuzzle {
        RatedPuzzle {
            game: 7,
            puzzle: Puzzle {
                fen: fen.to_owned(),
                moves: moves.split(' ').map(str::to_owned).collect(),
                themes: themes.to_vec(),
            },
            rating: 700,
            deviation: 200,
        }
    }

    const SCHOLAR: &str = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3";
    const FOOL: &str = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2";

    #[test]
    fn sets_grow_without_duplicates() {
        let folder = tempfile::tempdir().unwrap();
        let set = folder.path().join("new folder/Mine.duckdb");
        let scholar = rated(SCHOLAR, "g8f6 h5f7", &["mate", "mateIn1"]);
        save(&set, &[scholar]).unwrap();
        assert_eq!(known_in(&set).unwrap().len(), 1);
        // The same position with other move counters, and a new one.
        let again = rated(&SCHOLAR.replace("3 3", "5 9"), "g8f6 h5f7", &["mate"]);
        let fool = rated(FOOL, "g2g4 d8h4", &["mate", "opening"]);
        save(&set, &[again, fool]).unwrap();

        let db = crate::puzzle::open_database(&set).unwrap();
        let ids: Vec<(i32, i32)> = db
            .prepare("SELECT id, rating FROM puzzles ORDER BY id")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(ids, [(1, 700), (2, 700)]);
        let path = set.to_string_lossy().into_owned();
        assert_eq!(
            crate::puzzle::get_puzzle_themes(path.clone()).unwrap(),
            ["mate", "mateIn1", "opening"]
        );
        assert_eq!(
            crate::puzzle::get_themes_for_puzzle(path, 2).unwrap(),
            ["mate", "opening"]
        );
        // It knows the game, and where in it the mistake was made.
        let origin = origin_of(&db, 2).unwrap().unwrap();
        assert_eq!(origin.game, Some(7));
        let game = |moves: &str| NormalizedGame {
            moves: moves.to_owned(),
            ..a_game()
        };
        assert_eq!(ply_of(&game("1. f3 e5 2. g4 Qh4#"), &origin), Some(2));
        assert_eq!(ply_of(&game("1. f3 e5 2. e4 Qh4+"), &origin), None);
        // Sets from before games were stored, and puzzles from Lichess.
        drop(db);
        Connection::open(&set)
            .unwrap()
            .execute_batch("DROP TABLE puzzle_games; UPDATE puzzles SET nb_plays = 5 WHERE id = 1")
            .unwrap();
        let db = crate::puzzle::open_database(&set).unwrap();
        assert!(origin_of(&db, 1).unwrap().is_none());
        assert_eq!(origin_of(&db, 2).unwrap().unwrap().game, None);
        // Nothing but the set itself is left behind.
        assert_eq!(std::fs::read_dir(set.parent().unwrap()).unwrap().count(), 1);
    }

    fn a_game() -> NormalizedGame {
        NormalizedGame {
            id: 0,
            fen: Fen::default().to_string(),
            event: String::new(),
            site: String::new(),
            date: None,
            time: None,
            round: None,
            white: String::new(),
            white_elo: None,
            black: String::new(),
            black_elo: None,
            result: Default::default(),
            ply_count: Some(4),
            moves: String::new(),
            time_control: None,
            other: None,
        }
    }

    fn pages(games: &'static [&'static str]) -> FetchPage {
        Box::new(move |_| {
            Box::pin(async move {
                Ok(Page {
                    games: games
                        .iter()
                        .map(|moves| NormalizedGame {
                            moves: (*moves).to_owned(),
                            ..a_game()
                        })
                        .collect(),
                    total: games.len(),
                })
            })
        })
    }

    #[tokio::test]
    async fn games_seen_before_come_last() {
        let mut queue = Queue {
            fetch: pages(&[
                "1. e4 e5 2. Nf3 Nc6 3. Bb5",
                "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#",
                "1. d4",
                "1. f3 e5 2. g4 Qh4#",
                "1. d4 d5",
            ]),
            page: 1,
            games: VecDeque::new(),
            reached_known: false,
            done_before: VecDeque::new(),
            left_over: VecDeque::new(),
        };
        let known = Mutex::new(HashSet::from([
            puzzle_key(FOOL, "g2g4 d8h4").unwrap(),
            puzzle_key(SCHOLAR, "g8f6 h5f7").unwrap(),
        ]));
        let mut lengths = Vec::new();
        while let Some(Work::Game(game)) = queue.next(&known).await.unwrap() {
            lengths.push(game.moves.len());
        }
        assert_eq!(lengths, [5, 2, 7, 1, 4]);
    }

    /// An engine that greets properly, then does what `on_go` says.
    #[cfg(unix)]
    fn fake_engine(folder: &Path, on_go: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = folder.join("engine.sh");
        let script = format!(
            "#!/bin/sh\nwhile read -r line; do case \"$line\" in\n\
             uci) echo uciok;; isready) echo readyok;; quit) exit;; go*) {on_go};; esac; done\n"
        );
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn only_stockfish_rates() {
        let folder = tempfile::tempdir().unwrap();
        let named = |file: &str, name: &str| {
            let path = fake_engine(folder.path(), "exit");
            let script = std::fs::read_to_string(&path).unwrap();
            let script = script.replace("uci)", &format!("uci) echo id name {name};"));
            std::fs::write(&path, script).unwrap();
            let to = folder.path().join(file);
            std::fs::rename(path, &to).unwrap();
            to
        };
        let stockfish = named("a", "Stockfish 19");
        let other = named("b", "Lc0 v0.32");
        let list = folder.path().join("engines.json");
        // Nothing installed: only the chosen engine is left.
        assert!(rating_engine(&list, &other).await.is_err());
        assert_eq!(rating_engine(&list, &stockfish).await.unwrap(), stockfish);
        let write = |path: &Path| {
            let engines = serde_json::json!([
                {"type": "chessdb", "id": null},
                {"type": "local", "id": "stockfish", "path": path},
            ]);
            std::fs::write(&list, engines.to_string()).unwrap();
        };
        write(&stockfish);
        assert_eq!(rating_engine(&list, &other).await.unwrap(), stockfish);
        write(&folder.path().join("gone"));
        assert!(rating_engine(&list, &other).await.is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_dying_engine_ends_the_run_with_an_error() {
        let folder = tempfile::tempdir().unwrap();
        let settings = Run {
            engine: fake_engine(folder.path(), "exit"),
            ..settings(5, 12)
        };
        let games = pages(&["1. e4 e5", "1. d4 d5"]);
        let rater = PuzzleRater::new(&settings.engine).await.unwrap();
        let cancel = AtomicBool::new(false);
        assert!(run(settings, games, HashSet::new(), rater, &cancel, |_| ())
            .await
            .is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancelling_interrupts_a_search() {
        let folder = tempfile::tempdir().unwrap();
        let settings = Run {
            engine: fake_engine(folder.path(), "true"), // never answers
            ..settings(5, 2)
        };
        let rater = PuzzleRater::new(&settings.engine).await.unwrap();
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        let running = run(
            settings,
            pages(&["1. e4 e5"]),
            HashSet::new(),
            rater,
            &cancel,
            |_| (),
        );
        let (result, ()) = tokio::join!(running, async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            cancel.store(true, Ordering::Relaxed);
        });
        let (puzzles, _, status) = result.unwrap();
        assert!(puzzles.is_empty() && status.finished && status.cancelled);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// Compares the estimate with a real run, for sets of `CHUNK` games from
    /// `GAMES`: a file with a start position, a tab and the moves on every line.
    /// Needs `ENGINE`; `NODES` and `KYDNO_PUZZLE_WORKERS` are optional.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an engine and a file of games"]
    async fn estimates_match_runs() {
        let engine = PathBuf::from(env("ENGINE"));
        let nodes = std::env::var("NODES").map_or(250_000, |n| n.parse().unwrap());
        let size: usize = env("CHUNK").parse().unwrap();
        let games: Vec<NormalizedGame> = std::fs::read_to_string(env("GAMES"))
            .unwrap()
            .lines()
            .filter_map(|line| {
                let (fen, moves) = line.split_once('\t').unwrap();
                let ply_count = main_line(fen, moves)?.1.len() as i32;
                Some(NormalizedGame {
                    fen: fen.to_owned(),
                    ply_count: Some(ply_count),
                    moves: moves.to_owned(),
                    ..a_game()
                })
            })
            .collect();
        for chunk in games.chunks(size) {
            let fetch = |games: Vec<NormalizedGame>| -> FetchPage {
                Box::new(move |page| {
                    let total = games.len();
                    let from = ((page - 1) as usize * PAGE_SIZE as usize).min(total);
                    let games = games[from..total.min(from + PAGE_SIZE as usize)].to_vec();
                    Box::pin(async move { Ok(Page { games, total }) })
                })
            };
            let workers = worker_count();
            let mut survey = survey(&fetch(chunk.to_vec())).await.unwrap();
            let (speed, latency) = benchmark(&engine, workers, &survey.samples).await.unwrap();
            let sample = std::mem::take(&mut survey.sample);
            let probe = probe(&engine, workers, sample, PROBE_TIME).await.unwrap();
            let guess = estimate(&survey, &probe, workers, speed, latency);
            let settings = Run {
                engine: engine.clone(),
                nodes,
                max_puzzles: usize::MAX,
                workers,
                positions: survey.positions,
                expected_yield: 0.003,
            };
            let rater = PuzzleRater::new(&engine).await.unwrap();
            let cancel = AtomicBool::new(false);
            let started = Instant::now();
            let games = fetch(chunk.to_vec());
            let (found, counts, status) =
                run(settings, games, HashSet::new(), rater, &cancel, |_| ())
                    .await
                    .unwrap();
            let one_move = found.iter().filter(|p| p.puzzle.moves.len() == 2);
            let per_position =
                f64::from(nodes) / guess.nodes_per_second + guess.overhead_ms / 1000.0;
            println!(
                "ROW\t{}\t{}\t{:.1}\t{}\t{}\t{:.1}\t{:.1}\t{probe:?}\t{:?}\t{}",
                chunk.len(),
                status.positions_done,
                guess.puzzles_per_thousand_positions * f64::from(guess.positions) / 1000.0,
                found.len(),
                one_move
                    .filter(|p| !p.puzzle.themes.contains(&"mate"))
                    .count(),
                per_position * f64::from(guess.positions),
                started.elapsed().as_secs_f64(),
                counts.rejected,
                counts.checks,
            );
        }
    }

    /// Puzzles per game: what the estimate's quick try finds and what a run finds.
    /// One line per game of `GAMES` (see `estimates_match_runs`), to try out many
    /// combinations of games without running each. `NODES` is a list.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an engine and a file of games"]
    async fn puzzles_per_game() {
        let games: Vec<Game> = std::fs::read_to_string(env("GAMES"))
            .unwrap()
            .lines()
            .enumerate()
            .filter_map(|(id, line)| {
                let (fen, moves) = line.split_once('\t').unwrap();
                let (start, moves) = main_line(fen, moves)?;
                let id = id as i32;
                Some(Game { id, start, moves })
            })
            .collect();
        let (games, next) = (Arc::new(games), Arc::new(AtomicU32::new(0)));
        let mut tasks = tokio::task::JoinSet::new();
        for _ in 0..worker_count() {
            let (games, next) = (games.clone(), next.clone());
            tasks.spawn(async move {
                let mut engine = Engine::new(Path::new(&env("ENGINE")), Arc::default())
                    .await
                    .unwrap();
                while let Some(game) = games.get(next.fetch_add(1, Ordering::Relaxed) as usize) {
                    let started = Instant::now();
                    let quick = probe_game(&mut engine, game).await.unwrap();
                    let mut line = format!(
                        "GAME\t{}\t{}\t{}\t{}\t{}\t{:.3}",
                        game.id,
                        quick.positions,
                        quick.candidates,
                        quick.checks,
                        quick.puzzles,
                        started.elapsed().as_secs_f64(),
                    );
                    for nodes in env("NODES").split(',') {
                        let nodes: u32 = nodes.parse().unwrap();
                        let started = Instant::now();
                        let candidates = scan(&mut engine, game, scan_nodes(nodes), || ())
                            .await
                            .unwrap();
                        let mut taken = Vec::new();
                        for mut candidate in candidates {
                            candidate.taken.clone_from(&taken);
                            if let Ok((_, first)) =
                                check(&mut engine, &candidate, nodes).await.unwrap()
                            {
                                taken.push(first);
                            }
                        }
                        line +=
                            &format!("\t{}\t{:.3}", taken.len(), started.elapsed().as_secs_f64());
                    }
                    println!("{line}");
                }
            });
        }
        tasks.join_all().await;
    }

    fn env(name: &str) -> String {
        std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))
    }

    fn lichess_sample(per_band: usize) -> Vec<crate::db::Puzzle> {
        let bands = [
            (400, 800),
            (800, 1200),
            (1200, 1600),
            (1600, 2000),
            (2000, 2800),
        ];
        let mut puzzles = Vec::new();
        for (min, max) in bands {
            let mut seen = Vec::new();
            for _ in 0..per_band {
                let puzzle =
                    crate::puzzle::get_puzzle(env("PUZZLES"), min, max, None, seen.clone())
                        .unwrap();
                seen.push(puzzle.id);
                puzzles.push(puzzle);
            }
        }
        puzzles
    }

    /// Runs the solution finder on real Lichess puzzles. Needs `ENGINE` and
    /// `PUZZLES` (paths); `NODES`, `COUNT` (per rating band) and
    /// `KYDNO_PUZZLE_WORKERS` are optional.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an engine and the Lichess puzzle database"]
    async fn finds_lichess_solutions() {
        let nodes = std::env::var("NODES").map_or(250_000, |n| n.parse().unwrap());
        let count = std::env::var("COUNT").map_or(60, |n| n.parse().unwrap());
        let puzzles = Arc::new(lichess_sample(count));
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut tasks = tokio::task::JoinSet::new();
        for _ in 0..worker_count() {
            let (puzzles, next) = (puzzles.clone(), next.clone());
            tasks.spawn(async move {
                let mut engine = Engine::new(Path::new(&env("ENGINE")), Arc::default())
                    .await
                    .unwrap();
                let mut results = Vec::new();
                while let Some(puzzle) = puzzles.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let before = parse_fen_to_position(&puzzle.fen).unwrap();
                    let mut moves = puzzle.moves.split(' ');
                    let mistake = parse_move(&before, moves.next().unwrap()).unwrap();
                    let start = after(&before, mistake);
                    let expected: Vec<&str> = moves.collect();
                    let lines = engine
                        .search(&start, 2, verify_nodes(nodes), &[])
                        .await
                        .unwrap();
                    let same_move = lines[0].pv[0] == expected[0];
                    let solution = solve(&mut engine, &start, verify_nodes(nodes))
                        .await
                        .unwrap();
                    let candidate = Candidate {
                        game: 0,
                        before,
                        mistake,
                        taken: Vec::new(),
                    };
                    let checked = check(&mut engine, &candidate, nodes).await.unwrap();
                    let found = solution
                        .as_ref()
                        .map(|s| s.moves.iter().map(|m| uci_of(*m)).collect::<Vec<_>>())
                        .unwrap_or_default();
                    println!(
                        "ROW\t{}\t{}\t{}\t{:?}\t{:?}\t{}\t{}\t{:?}\t{:?}\t{}",
                        puzzle.id,
                        puzzle.rating,
                        same_move,
                        lines[0].score,
                        lines.get(1).map(|l| l.score),
                        expected.join(" "),
                        found.join(" "),
                        solution.as_ref().err(),
                        checked.as_ref().err(),
                        solution.as_ref().map_or(0, |s| s.gain),
                    );
                    results.push((same_move, solution.is_ok(), checked.is_ok()));
                }
                engine.process.quit().await;
                results
            });
        }
        let results = tasks.join_all().await.concat();
        let share = |f: fn(&(bool, bool, bool)) -> bool| {
            results.iter().filter(|r| f(r)).count() as f64 / results.len() as f64
        };
        println!(
            "{} puzzles: same first move {:.3}, accepted {:.3}, as a mistake too {:.3}",
            results.len(),
            share(|r| r.0),
            share(|r| r.1),
            share(|r| r.2),
        );
        assert!(share(|r| r.0) > 0.9);
    }

    /// Compares the themes given here with Lichess' own. Needs `PUZZLES`.
    #[test]
    #[ignore = "needs the Lichess puzzle database"]
    fn agrees_on_themes() {
        let db = crate::puzzle::open_database(Path::new(&env("PUZZLES"))).unwrap();
        let mut statement = db
            .prepare(
                "SELECT p.fen, p.moves, string_agg(t.name, ' ') FROM
                 (SELECT * FROM puzzles USING SAMPLE 20000) p
                 JOIN puzzle_themes pt ON pt.puzzle_id = p.id JOIN themes t ON t.id = pt.theme_id
                 GROUP BY p.fen, p.moves",
            )
            .unwrap();
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })
            .unwrap();
        let mut tally: HashMap<String, [usize; 3]> = HashMap::new();
        for row in rows {
            let (fen, uci, theirs) = row.unwrap();
            let before = parse_fen_to_position(&fen).unwrap();
            let mut position = before.clone();
            let mut moves = Vec::new();
            for m in uci.split(' ') {
                moves.push(parse_move(&position, m).unwrap());
                position.play_unchecked(moves[moves.len() - 1]);
            }
            let ours = themes(&before, &moves, Score::Cp(1000));
            let theirs: Vec<&str> = theirs.split(' ').collect();
            for name in ours
                .iter()
                .chain(theirs.iter().filter(|t| !ours.contains(t)))
            {
                let entry = tally.entry((*name).to_owned()).or_default();
                match (ours.contains(name), theirs.contains(name)) {
                    (true, true) => entry[0] += 1,
                    (true, false) => entry[1] += 1,
                    _ => entry[2] += 1,
                }
            }
        }
        let mut tally: Vec<_> = tally.into_iter().collect();
        tally.sort_by_key(|(_, [both, ..])| std::cmp::Reverse(*both));
        for (name, [both, ours, theirs]) in tally {
            println!(
                "{name:20} precision {:.3} recall {:.3} ({both} both, {ours} only ours, {theirs} only theirs)",
                both as f64 / (both + ours).max(1) as f64,
                both as f64 / (both + theirs).max(1) as f64,
            );
        }
    }
}
