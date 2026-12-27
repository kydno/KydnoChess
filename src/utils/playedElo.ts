import type { Chess, Color, Move } from "chessops";
import type { Score } from "@/bindings";
import { positionFromFen } from "./chessops";
import model from "./playedEloModel.json";
import type { EngineBest } from "./review";
import type { TreeNode } from "./treeReducer";

/** Which site's rating scale an estimate is on. */
export type RatingScaleName = "chess.com" | "lichess";

export type PlayedElo = {
    /** Rating the player performed like in this game, rounded for display. */
    elo: number;
    /** Range that holds the true rating about two times in three. */
    low: number;
    high: number;
    scale: RatingScaleName;
};

export type PlayedEloContext = {
    /** Engine top move and runner-up per position FEN. Not used by the current model. */
    engineBest?: Record<string, EngineBest>;
    /** Not used by the current model: it knows the move number instead. */
    bookPlies?: number;
    /** PGN TimeControl header, e.g. "600", "180+2", "1/86400". */
    timeControl?: string | null;
    /** The rating scale to answer on. */
    scale?: RatingScaleName;
};

/** What the model sees of one move. Everything is from the mover's side. */
type MoveFacts = {
    /** Win chance (0..100) before and after the move. */
    before: number;
    after: number;
    /** Centipawn eval before and after, capped at ±1000. */
    cpBefore: number;
    cpAfter: number;
    legal: number;
    legalCaptures: number;
    /** Knights, bishops, rooks and queens left, in pawns: 62 at the start. */
    pieces: number;
    /** Material of the mover minus the opponent's, in pawns. */
    balance: number;
    ply: number;
    check: boolean;
    capture: boolean;
    /** Takes back on the square the opponent just captured on. */
    recapture: boolean;
};

const VALUE = { pawn: 1, knight: 3, bishop: 3, rook: 5, queen: 9 } as const;
const ROLES = ["pawn", "knight", "bishop", "rook", "queen"] as const;

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
/** Lichess win-chance curve, the same as in score.ts. */
const winChance = (cp: number) => 100 / (1 + Math.exp(-0.00368208 * cp));

/** White's eval of a position in centipawns, or `null` if it has none. */
function whiteCp(pos: Chess, node: TreeNode): number | null {
    if (pos.isCheckmate()) return pos.turn === "white" ? -1000 : 1000;
    if (pos.isStalemate() || pos.isInsufficientMaterial()) return 0;
    if (!node.score) return null;
    const { type, value } = node.score.value as Score["value"];
    // A forced mate counts as +10: when a win turns into "mate in N" depends
    // on the search depth, and that must not look like a better or worse move.
    return type === "mate" ? Math.sign(value) * 1000 : clamp(value, -1000, 1000);
}

function moveFacts(
    pos: Chess,
    move: Move,
    lastCapture: number | null,
    whiteBefore: number,
    whiteAfter: number,
    ply: number,
): MoveFacts {
    const mover = pos.turn;
    const sign = mover === "white" ? 1 : -1;
    const enemy = pos.board[mover === "white" ? "black" : "white"];
    let legal = 0;
    let legalCaptures = 0;
    for (const dests of pos.allDests().values()) {
        legal += dests.size();
        legalCaptures += dests.intersect(enemy).size();
    }
    let pieces = 0;
    let balance = 0;
    for (const role of ROLES) {
        const all = pos.board[role];
        const own = all.intersect(pos.board[mover]).size();
        balance += VALUE[role] * (2 * own - all.size());
        if (role !== "pawn") pieces += VALUE[role] * all.size();
    }
    return {
        before: winChance(sign * whiteBefore),
        after: winChance(sign * whiteAfter),
        cpBefore: sign * whiteBefore,
        cpAfter: sign * whiteAfter,
        legal,
        legalCaptures,
        pieces,
        balance,
        ply,
        check: pos.isCheck(),
        capture: enemy.has(move.to),
        recapture: move.to === lastCapture,
    };
}

/** The mainline moves of one player that have an eval before and after them. */
function playerMoves(root: TreeNode, color: Color): MoveFacts[] {
    const out: MoveFacts[] = [];
    let node = root;
    let [pos] = positionFromFen(root.fen);
    let cp = pos && whiteCp(pos, root);
    let lastCapture: number | null = null;
    for (let ply = 1; pos && node.children.length > 0; ply++) {
        const next = node.children[0];
        const [nextPos] = positionFromFen(next.fen);
        const nextCp = nextPos && whiteCp(nextPos, next);
        const move = next.move;
        // The side to move comes from the position, not from the ply number:
        // a game can start from a position with Black to move.
        if (move && pos.turn === color && cp !== null && nextCp !== null) {
            out.push(moveFacts(pos, move, lastCapture, cp, nextCp, ply));
        }
        const captured: boolean =
            !!move && pos.board[pos.turn === "white" ? "black" : "white"].has(move.to);
        lastCapture = captured ? move!.to : null;
        node = next;
        pos = nextPos;
        cp = nextCp;
    }
    return out;
}

/** Log of the thinking time per game, centred on 3 minutes. */
const paceOf = (seconds: number) => (Math.log(clamp(seconds, 15, 7200)) - 5.2) / 1.5;

function moveInputs(m: MoveFacts, pace: number): number[] {
    const loss = Math.max(0, m.before - m.after);
    const cpLoss = Math.max(0, m.cpBefore - m.cpAfter);
    return [
        m.before / 50 - 1,
        1 - Math.abs(m.before - 50) / 50,
        Math.min(loss, 30) / 15,
        Math.log1p(cpLoss / 15) / 2,
        Math.exp(-loss / 1.5),
        loss >= 10 ? 1 : 0,
        m.cpBefore / 1000,
        m.cpAfter / 1000,
        Math.log(Math.max(1, m.legal)) / 2 - 1.5,
        Math.min(m.legalCaptures, 8) / 4 - 0.5,
        m.pieces / 31 - 1,
        clamp(m.balance, -12, 12) / 8,
        Math.min(m.ply, 100) / 50 - 1,
        Math.exp(-m.ply / 10),
        m.check ? 1 : 0,
        m.capture ? 1 : 0,
        m.recapture ? 1 : 0,
        pace,
    ];
}

const gameInputs = (moves: number, pace: number) => [
    Math.log(moves) - 3.3,
    3 / Math.sqrt(moves) - 0.6,
    pace,
    pace * pace - 0.5,
];

/*
 * The model (playedEloModel.json) has two parts.
 *
 * 1. A small neural network looks at every move of the player on its own,
 *    averages what it saw over the game and turns that into a raw reading.
 *    Trained on 107,000 rated Lichess games with server evals (November 2026),
 *    weighted so that ratings from 500 to 2500 count about equally, and games
 *    between players of different strength count more: otherwise it would guess
 *    a player's level from how well the opponent played. It was also trained
 *    never to rate the same game lower when some of the player's errors are
 *    taken out.
 * 2. That reading is noisy and pulled towards the middle, so `ratingPosterior`
 *    asks the reverse question: which ratings usually give this reading, in a
 *    game this long and this fast? `expected` and `logVariance` describe the
 *    readings per rating, fitted on Lichess games the network never saw.
 *
 * It uses only evals before and after each move, so it doesn't depend on
 * MultiPV data or book lookups, and barely on the number of nodes.
 */
type Dense = { inputs: number; outputs: number; start: number };

const [MOVE_INPUTS, H1, H2, H3, GAME_INPUTS] = model.sizes;
const LAYERS: Dense[] = [];
{
    let start = 0;
    for (const [inputs, outputs] of [
        [MOVE_INPUTS, H1],
        [H1, H2],
        [H2 + GAME_INPUTS, H3],
        [H3, 2],
    ]) {
        LAYERS.push({ inputs, outputs, start });
        start += (inputs + 1) * outputs;
    }
}

function dense({ inputs, outputs, start }: Dense, x: number[], activate: boolean): number[] {
    const w = model.weights;
    const out: number[] = [];
    for (let o = 0; o < outputs; o++) {
        let sum = w[start + inputs * outputs + o];
        for (let i = 0; i < inputs; i++) sum += w[start + o * inputs + i] * x[i];
        out.push(activate && sum < 0 ? 0.02 * sum : sum);
    }
    return out;
}

/** The network's raw reading of a player's moves and the log of its own error estimate. */
function readMoves(moves: MoveFacts[], pace: number): { reading: number; logError: number } {
    const [first, second, third, last] = LAYERS;
    const pooled = new Array<number>(H2).fill(0);
    for (const m of moves) {
        const seen = dense(second, dense(first, moveInputs(m, pace), true), true);
        for (let i = 0; i < H2; i++) pooled[i] += seen[i] / moves.length;
    }
    const game = [...pooled, ...gameInputs(moves.length, pace)];
    const [reading, logError] = dense(last, dense(third, game, true), false);
    return { reading, logError: clamp(logError, -3, 1.5) };
}

/**
 * [chess.com rating, points a Lichess rating is higher]. The 290 comes from
 * matching 166 chess.com games (players rated 100 to 800) with Lichess games of
 * the same quality; it fits bullet and blitz, rapid was too noisy to tell. The
 * gap closing towards 2500 is an assumption: there was no data to check it.
 */
const LICHESS_GAP = [
    [1200, 290],
    [2000, 140],
    [2500, 0],
];

function toLichess(chesscom: number): number {
    let [prevRating, prevGap] = LICHESS_GAP[0];
    if (chesscom <= prevRating) return chesscom + prevGap;
    for (const [rating, gap] of LICHESS_GAP) {
        if (chesscom <= rating) {
            const t = (chesscom - prevRating) / (rating - prevRating);
            return chesscom + prevGap + t * (gap - prevGap);
        }
        [prevRating, prevGap] = [rating, gap];
    }
    return chesscom + prevGap;
}

type Scale = {
    min: number;
    max: number;
    /** How common a rating is before looking at the game. Kept broad on purpose. */
    prior: (rating: number) => number;
    toLichess: (rating: number) => number;
};

/**
 * `min` and `max` only bound the answer. Checked on real games: Lichess 500 to
 * 2600; chess.com 100 to about 650, above that it relies on `toLichess`.
 */
const SCALES: Record<RatingScaleName, Scale> = {
    // chess.com starts at 100 and has fewer players the higher you go.
    "chess.com": { min: 100, max: 2600, prior: (r) => Math.exp(-r / 800), toLichess },
    lichess: {
        min: 400,
        max: 2700,
        prior: (r) => Math.exp(-0.5 * ((r - 1500) / 600) ** 2) + 0.05,
        toLichess: (r) => r,
    },
};

const GRID_STEP = 20;

const dot = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i], 0);

/** Probability of each rating on the scale's grid, given a player's moves. */
function ratingPosterior(moves: MoveFacts[], pace: number, scale: Scale): number[] {
    const { reading, logError } = readMoves(moves, pace);
    const n = moves.length;
    const length = Math.log(n) - 3.3;
    const p: number[] = [];
    for (let rating = scale.min; rating <= scale.max; rating += GRID_STEP) {
        const z = (scale.toLichess(rating) - 1500) / 500;
        const expected = dot(model.expected, [
            1,
            z,
            z * z,
            z * z * z,
            pace,
            pace * pace,
            z * pace,
            length,
            z * length,
        ]);
        const variance = Math.exp(dot(model.logVariance, [1, 1 / n, z, z * z, pace, logError]));
        const off = reading - expected;
        p.push(
            (Math.exp((-0.5 * off * off) / variance) / Math.sqrt(variance)) * scale.prior(rating) +
                1e-300,
        );
    }
    const total = p.reduce((a, b) => a + b, 0);
    return p.map((x) => x / total);
}

/** The rating below which a share `q` of the probability lies. */
function quantile(posterior: number[], min: number, q: number): number {
    let sum = 0;
    for (let i = 0; i < posterior.length; i++) {
        if (sum + posterior[i] >= q) return min + GRID_STEP * (i - 0.5 + (q - sum) / posterior[i]);
        sum += posterior[i];
    }
    return min + GRID_STEP * (posterior.length - 1);
}

/**
 * Seconds per player to assume for a time control (40 moves of increment).
 * Several when it is unknown: the answer then covers all of them.
 */
function secondsOf(timeControl: string | null | undefined): number[] {
    const tc = timeControl?.trim() ?? "";
    // Daily / correspondence: read like a long game, the slowest in the training data.
    if (tc === "-" || /^\d+\/\d+$/.test(tc)) return [1800];
    const clock = /^(\d+)(?:\+(\d+))?$/.exec(tc);
    const total = clock ? Number(clock[1]) + 40 * Number(clock[2] ?? 0) : 0;
    return total > 0 ? [total] : [120, 300, 900];
}

/** With fewer evaluated moves than this, any number would be a guess. */
const MIN_MOVES = 8;
/** Differences below this are noise, so don't show them. */
const ROUND_TO = 50;

/** For the training scripts, so they compute exactly what the app does. */
export const playedEloInternals = { playerMoves, moveInputs, gameInputs, paceOf };

/**
 * Rating a player performed like in one game, from the engine evaluations
 * stored on the mainline. Never reads the players' real ratings. `null` when
 * too few moves are evaluated to say anything useful.
 */
export function estimatePlayedElo(
    root: TreeNode,
    color: Color,
    context: PlayedEloContext = {},
): PlayedElo | null {
    const moves = playerMoves(root, color);
    if (moves.length < MIN_MOVES) return null;
    const name = context.scale ?? "chess.com";
    const scale = SCALES[name];
    const options = secondsOf(context.timeControl).map((s) =>
        ratingPosterior(moves, paceOf(s), scale),
    );
    const posterior = options[0].map(
        (_, i) => options.reduce((sum, p) => sum + p[i], 0) / options.length,
    );
    const at = (q: number) =>
        clamp(
            Math.round(quantile(posterior, scale.min, q) / ROUND_TO) * ROUND_TO,
            scale.min,
            scale.max,
        );
    return { elo: at(0.5), low: at(0.1587), high: at(0.8413), scale: name };
}
