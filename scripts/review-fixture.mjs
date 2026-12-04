// Regenerates an engine fixture for the Game Review regression test: replays a
// game and, for every mainline position, asks a UCI engine for what the app's
// background analysis (GamePreAnalysis) stores — top-line score from White's
// view, the top move, and the second line's score (MultiPV 2).
//
// Usage: node scripts/review-fixture.mjs <engine> <nodes> "<space separated SANs>" > out.json
// Threads=1 keeps the search deterministic for a given engine build.
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { makeUci } from "chessops";
import { Chess, normalizeMove } from "chessops/chess";
import { makeFen } from "chessops/fen";
import { parseSan } from "chessops/san";

const [enginePath, nodesArg, sansArg] = process.argv.slice(2);
if (!enginePath || !nodesArg || !sansArg) {
  console.error('usage: node scripts/review-fixture.mjs <engine> <nodes> "<SANs>"');
  process.exit(1);
}
const nodes = Number(nodesArg);
const sans = sansArg.trim().split(/\s+/);

const engine = spawn(enginePath, [], { stdio: ["pipe", "pipe", "inherit"] });
const lines = createInterface({ input: engine.stdout });
const waiters = [];
const buffer = [];
lines.on("line", (l) => {
  buffer.push(l);
  for (const w of [...waiters]) {
    if (w.test(l)) {
      waiters.splice(waiters.indexOf(w), 1);
      w.resolve(buffer.splice(0));
    }
  }
});
const send = (cmd) => engine.stdin.write(`${cmd}\n`);
const until = (re) => new Promise((resolve) => waiters.push({ test: (l) => re.test(l), resolve }));

let engineName = "";
send("uci");
for (const l of await until(/^uciok/)) if (l.startsWith("id name ")) engineName = l.slice(8);
send("setoption name Threads value 1");
send("setoption name Hash value 128");
send("setoption name MultiPV value 2");
send("isready");
await until(/^readyok/);

const pos = Chess.default();
const startFen = makeFen(pos.toSetup());
const moves = [];
const positions = [];
for (let ply = 0; ply <= sans.length; ply++) {
  if (ply > 0) {
    const move = parseSan(pos, sans[ply - 1]);
    if (!move) throw new Error(`illegal ${sans[ply - 1]}`);
    // Standard UCI castling (e1g1), as the backend sends it, not chessops' e1h1.
    const { from, to } = normalizeMove(pos, move);
    moves.push(
      pos.board.get(from)?.role === "king" && Math.abs((from & 7) - (to & 7)) > 1
        ? makeUci({ from, to: (to & ~7) | ((to & 7) > (from & 7) ? 6 : 2) })
        : makeUci(move),
    );
    pos.play(move);
  }
  const fen = makeFen(pos.toSetup());
  if (pos.isEnd()) {
    positions.push({ ply, fen, score: null, best: null, second: null });
    continue;
  }
  // Like the app: the game's start position plus the moves played, so the
  // engine sees the history (repetitions).
  send(`position fen ${startFen}${moves.length ? ` moves ${moves.join(" ")}` : ""}`);
  send(`go nodes ${nodes}`);
  const out = await until(/^bestmove/);
  // The last complete info line for each multipv.
  const pv = {};
  for (const l of out) {
    const m = l.match(/ multipv (\d+) score (cp|mate) (-?\d+).* pv (\S+)/);
    if (m && !/ (lowerbound|upperbound)/.test(l)) {
      pv[m[1]] = { type: m[2], value: Number(m[3]), move: m[4] };
    }
  }
  // Scores are from the side to move; the app stores them from White's view.
  const sign = pos.turn === "white" ? 1 : -1;
  const white = (s) => (s ? { type: s.type, value: s.value * sign } : null);
  positions.push({
    ply,
    fen,
    score: white(pv[1]),
    best: pv[1]?.move ?? null,
    second: white(pv[2]),
  });
  console.error(`ply ${ply}: ${JSON.stringify(positions.at(-1).score)} ${pv[1]?.move}`);
}
send("quit");
console.log(
  JSON.stringify({ engine: engineName, nodes, threads: 1, multipv: 2, positions }, null, 1),
);
