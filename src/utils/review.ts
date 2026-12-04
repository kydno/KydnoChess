import { type Color, makeUci, parseUci } from "chessops";
import { normalizeMove } from "chessops/chess";
import type { Score } from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import { getWinChance, normalizeScore } from "@/utils/score";
import type { TreeNode } from "@/utils/treeReducer";

/**
 * Chess.com-style game review computed from the scores stored on mainline nodes
 * (filled by live analysis and the background game pre-analysis).
 */

export type MoveClass =
    | "great"
    | "best"
    | "excellent"
    | "good"
    | "book"
    | "inaccuracy"
    | "mistake"
    | "miss"
    | "blunder";

export const MOVE_CLASSES: {
    key: MoveClass;
    label: string;
    color: string;
    /** short glyph shown in the round badge when there's no icon */
    glyph: string;
}[] = [
    { key: "great", label: "Great", color: "#5c8bb0", glyph: "!" },
    { key: "best", label: "Best", color: "#81b64c", glyph: "★" },
    { key: "excellent", label: "Excellent", color: "#96bc4b", glyph: "👍" },
    { key: "good", label: "Good", color: "#96af8b", glyph: "✓" },
    { key: "book", label: "Book", color: "#a88865", glyph: "≡" },
    { key: "inaccuracy", label: "Inaccuracy", color: "#f7c631", glyph: "?!" },
    { key: "mistake", label: "Mistake", color: "#ffa459", glyph: "?" },
    { key: "miss", label: "Miss", color: "#ff7769", glyph: "✕" },
    { key: "blunder", label: "Blunder", color: "#fa412d", glyph: "??" },
];

export const classColor = (c: MoveClass) => MOVE_CLASSES.find((m) => m.key === c)!.color;

export type ReviewPoint = {
    path: number[];
    /** White's win chance after this move, 0..100 (carried forward if unscored) */
    whiteWin: number;
    scored: boolean;
    cls: MoveClass | null;
    san?: string;
    ply: number;
};

export type PlayerReview = {
    accuracy: number | null;
    counts: Record<MoveClass, number>;
};

export type GameReview = {
    points: ReviewPoint[];
    white: PlayerReview;
    black: PlayerReview;
    scoredMoves: number;
    /** Moves whose position has the analysis' top move (needed for Best/Great). */
    engineChecked: number;
    totalMoves: number;
};

const emptyCounts = (): Record<MoveClass, number> => ({
    great: 0,
    best: 0,
    excellent: 0,
    good: 0,
    book: 0,
    inaccuracy: 0,
    mistake: 0,
    miss: 0,
    blunder: 0,
});

/** White's win chance for a node: engine score, or the result of a finished position. */
function whiteWinOf(node: TreeNode): number | null {
    const [pos] = positionFromFen(node.fen);
    if (pos?.isCheckmate()) return pos.turn === "white" ? 0 : 100;
    if (pos?.isStalemate() || pos?.isInsufficientMaterial()) return 50;
    if (node.score)
        return getWinChance(normalizeScore(node.score.value as Score["value"], "white"));
    return null;
}

/**
 * What the background analysis found for one position: the engine's top move
 * and its second-best line (MultiPV 2), keyed by the position's FEN.
 */
export type EngineBest = { best: string; second: Score | null };

/** Optional extra knowledge that makes the review more like chess.com's. */
export type ReviewExtras = {
    /** Plies from the start that follow known opening theory ("Book"). */
    bookPlies?: number;
    /** Engine top move (and runner-up) per position FEN, from the analysis. */
    engineBest?: Record<string, EngineBest>;
    /** Players' ratings (from the game headers); they soften the expected-points model. */
    ratings?: { white?: number | null; black?: number | null };
};

/**
 * chess.com's expected-points model depends on the players' rating: at low
 * ratings an engine advantage converts into a win much less reliably, so the
 * same eval swing costs fewer expected points. We model that by flattening
 * the (lichess) win-chance curve: the eval is multiplied by this factor before
 * it goes through the curve. 1 = the plain curve (strong players, or unknown
 * rating); it falls to 0.45 for beginners. chess.com doesn't publish its
 * curve, so this is an approximation of the idea, not of their numbers.
 */
export function ratingScale(rating: number | null | undefined): number {
    if (!rating || rating <= 0) return 1;
    return Math.max(0.45, Math.min(1, (rating + 1200) / 3200));
}

/** A position's evaluation for the expected-points model, from White's side. */
type Eval = { cp: number } | { win: number };

function evalOf(node: TreeNode): Eval | null {
    const [pos] = positionFromFen(node.fen);
    if (pos?.isCheckmate()) return { win: pos.turn === "white" ? 0 : 100 };
    if (pos?.isStalemate() || pos?.isInsufficientMaterial()) return { win: 50 };
    if (!node.score) return null;
    const value = node.score.value as Score["value"];
    // A forced mate is a won (lost) game: full expected points, not just "+10".
    if (value.type === "mate") return { win: value.value > 0 ? 100 : value.value < 0 ? 0 : 50 };
    return { cp: normalizeScore(value, "white") };
}

/** White's expected points (0..100) under a rating scale. */
function whiteExpected(e: Eval, scale: number): number {
    return "win" in e ? e.win : getWinChance(e.cp * scale);
}

/** The mover's expected points (0..100) for a position. */
function moverExpected(e: Eval, mover: Color, scale: number): number {
    const w = whiteExpected(e, scale);
    return mover === "white" ? w : 100 - w;
}

/**
 * Expected points the mover lost with the move from `before` to `after`.
 * The rating-flattened curve takes the sting out of swings in balanced
 * positions; taking the smaller of it and the plain curve also keeps the
 * plain curve's saturation, so a won (or lost) position that stays won
 * doesn't produce big losses either. The rating model only ever softens.
 */
function expectedLoss(before: Eval, after: Eval, mover: Color, scale: number): number {
    const lossAt = (s: number) =>
        Math.max(0, moverExpected(before, mover, s) - moverExpected(after, mover, s));
    return Math.min(lossAt(scale), lossAt(1));
}

type MoveContext = {
    /** Expected points the move lost (0 for the engine's top move). */
    loss: number;
    /** Expected points the opponent's previous move lost (0 if unknown). */
    prevLoss: number;
    /** Mover's expected points before the opponent's previous move (null if unknown). */
    beforeOpponent: number | null;
    /** Mover's expected points after the move. */
    afterExpected: number;
    /** Mover's win chance before the move (plain curve), for the MultiPV "only move" test. */
    before: number;
    isBook: boolean;
    /** Whether the move is the analysis' top move. */
    top: boolean;
    engine: EngineBest | undefined;
    mover: Color;
};

/** Expected-points thresholds (chess.com: 0.02 / 0.05 / 0.10 / 0.20). */
const EXCELLENT = 2;
const GOOD = 5;
const INACCURACY = 10;
const MISTAKE = 20;

function classify(ctx: MoveContext): MoveClass {
    const { loss, engine } = ctx;
    if (ctx.isBook && loss <= GOOD) return "book";

    // The opponent just made a mistake or blunder: a chance to punish it.
    const chance = ctx.prevLoss >= INACCURACY;
    // Punishing it is Great when the error is what turned the game, i.e. you
    // weren't already winning before it (chess.com: "critical to the outcome").
    const punished =
        chance && loss <= EXCELLENT && ctx.beforeOpponent !== null && ctx.beforeOpponent < 60;
    // Handing the gift back (ending up roughly where you were before it) is a
    // Miss; ending up clearly worse than that is judged as an error of its own.
    const missed =
        chance &&
        loss >= GOOD &&
        ctx.beforeOpponent !== null &&
        ctx.afterExpected >= ctx.beforeOpponent - GOOD;

    if (engine) {
        // The engine's own choice is never a mistake, whatever the evals around
        // it say (a deeper look at the next position can lower the eval).
        if (ctx.top) {
            // The only good move: the runner-up is much worse, in a position
            // that isn't already decided either way.
            if (engine.second && ctx.before > 10 && ctx.before < 90) {
                const secondWin = getWinChance(normalizeScore(engine.second.value, ctx.mover));
                if (ctx.before - secondWin >= 10) return "great";
            }
            return punished ? "great" : "best";
        }
        if (missed) return "miss";
        // Not the engine's choice: at most Excellent, however close.
        if (loss <= EXCELLENT) return "excellent";
    } else {
        if (punished) return "great";
        if (missed) return "miss";
        if (loss <= 1) return "best";
        if (loss <= EXCELLENT) return "excellent";
    }
    if (loss <= GOOD) return "good";
    if (loss <= INACCURACY) return "inaccuracy";
    if (loss <= MISTAKE) return "mistake";
    return "blunder";
}

/**
 * Whether the move into `node` is the analysis' top move. chessops writes
 * castling as king-takes-rook (e1h1), engines as e1g1, so both are normalised.
 */
function isEngineTop(parent: TreeNode, node: TreeNode, engine: EngineBest | undefined): boolean {
    if (!engine || !node.move) return false;
    const [pos] = positionFromFen(parent.fen);
    const top = parseUci(engine.best);
    if (!pos || !top) return false;
    return makeUci(normalizeMove(pos, top)) === makeUci(normalizeMove(pos, node.move));
}

/** Lichess move-accuracy formula from win-chance loss (with its +1 "uncertainty bonus"). */
function moveAccuracy(loss: number): number {
    return Math.max(0, Math.min(100, 103.1668 * Math.exp(-0.04354 * loss) - 3.1669 + 1));
}

const moverOf = (node: TreeNode): Color => (node.halfMoves % 2 === 1 ? "white" : "black");

/**
 * Review class (and plain win-chance loss, for accuracy) of the last move in
 * `chain` (root → … → grandparent → parent → node). Shared by the whole-game
 * review and the per-move badge so the two always agree.
 */
function assessMove(
    chain: TreeNode[],
    extras: ReviewExtras,
    isBook: boolean,
): { cls: MoveClass; accuracyLoss: number } | null {
    const node = chain[chain.length - 1];
    const parent = chain[chain.length - 2];
    const grand = chain.length >= 3 ? chain[chain.length - 3] : null;
    if (!parent) return null;
    const nodeEval = evalOf(node);
    const parentEval = evalOf(parent);
    const nodeWin = whiteWinOf(node);
    const parentWin = whiteWinOf(parent);
    if (!nodeEval || !parentEval || nodeWin === null || parentWin === null) return null;

    const mover = moverOf(node);
    const opponent: Color = mover === "white" ? "black" : "white";
    const scale = ratingScale(extras.ratings?.[mover]);
    const engine = extras.engineBest?.[parent.fen];
    const top = isEngineTop(parent, node, engine);
    // Playing the engine's top move loses nothing, even if the next eval dips.
    const loss = top ? 0 : expectedLoss(parentEval, nodeEval, mover, scale);

    let prevLoss = 0;
    let beforeOpponent: number | null = null;
    const grandEval = grand ? evalOf(grand) : null;
    if (grand && grandEval) {
        beforeOpponent = moverExpected(grandEval, mover, scale);
        if (!isEngineTop(grand, parent, extras.engineBest?.[grand.fen])) {
            const oppScale = ratingScale(extras.ratings?.[opponent]);
            prevLoss = expectedLoss(grandEval, parentEval, opponent, oppScale);
        }
    }

    const before = mover === "white" ? parentWin : 100 - parentWin;
    const after = mover === "white" ? nodeWin : 100 - nodeWin;
    const cls = classify({
        loss,
        prevLoss,
        beforeOpponent,
        afterExpected: moverExpected(nodeEval, mover, scale),
        before,
        isBook,
        top,
        engine,
        mover,
    });
    return { cls, accuracyLoss: top ? 0 : Math.max(0, before - after) };
}

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

function stdDev(xs: number[]): number {
    const m = mean(xs);
    return Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
}

/**
 * Lichess game accuracy: the average of a volatility-weighted mean and the
 * harmonic mean of the move accuracies. The harmonic mean makes a few bad
 * moves count for much more than in a plain average, like chess.com's.
 * `series` is White's win chance at every position (index 0 = start).
 */
function gameAccuracy(moves: { accuracy: number; ply: number }[], series: number[]): number | null {
    if (moves.length === 0) return null;
    const n = series.length - 1;
    const size = Math.max(2, Math.min(8, Math.floor(n / 10)));
    const windows: number[][] = [];
    for (let i = 0; i < size - 2; i++) windows.push(series.slice(0, size));
    for (let i = 0; i + size <= series.length; i++) windows.push(series.slice(i, i + size));
    const weightOf = (ply: number) => {
        const w = windows[ply - 1];
        return w ? Math.max(0.5, Math.min(12, stdDev(w))) : 0.5;
    };
    let wSum = 0;
    let wTotal = 0;
    let invSum = 0;
    for (const m of moves) {
        const w = weightOf(m.ply);
        wSum += m.accuracy * w;
        wTotal += w;
        invSum += 1 / Math.max(1, m.accuracy);
    }
    const weighted = wSum / wTotal;
    const harmonic = moves.length / invSum;
    return (weighted + harmonic) / 2;
}

export function computeReview(root: TreeNode, extras: ReviewExtras = {}): GameReview {
    // Mainline only: side variations stored in the game are never part of the review.
    const nodes: { node: TreeNode; path: number[] }[] = [];
    let node = root;
    let path: number[] = [];
    nodes.push({ node, path });
    while (node.children.length > 0) {
        node = node.children[0];
        path = [...path, 0];
        nodes.push({ node, path });
    }

    const white: PlayerReview = { accuracy: null, counts: emptyCounts() };
    const black: PlayerReview = { accuracy: null, counts: emptyCounts() };
    const accs: Record<Color, { accuracy: number; ply: number }[]> = { white: [], black: [] };
    const points: ReviewPoint[] = [];

    let lastKnown = whiteWinOf(root) ?? 50;
    const series = [lastKnown];
    let scoredMoves = 0;
    let engineChecked = 0;

    for (let i = 1; i < nodes.length; i++) {
        const { node, path } = nodes[i];
        const mover = moverOf(node);
        const win = whiteWinOf(node);
        const chain = nodes.slice(Math.max(0, i - 2), i + 1).map((n) => n.node);
        const assessed = assessMove(chain, extras, node.halfMoves <= (extras.bookPlies ?? 0));
        const cls = assessed?.cls ?? null;
        if (assessed) {
            if (extras.engineBest?.[nodes[i - 1].node.fen]) engineChecked++;
            (mover === "white" ? white : black).counts[assessed.cls]++;
            accs[mover].push({ accuracy: moveAccuracy(assessed.accuracyLoss), ply: i });
        }

        if (win !== null) {
            scoredMoves++;
            lastKnown = win;
        }
        series.push(lastKnown);
        points.push({
            path,
            whiteWin: win ?? lastKnown,
            scored: win !== null,
            cls,
            san: node.san ?? undefined,
            ply: node.halfMoves,
        });
    }

    white.accuracy = gameAccuracy(accs.white, series);
    black.accuracy = gameAccuracy(accs.black, series);

    return { points, white, black, scoredMoves, engineChecked, totalMoves: nodes.length - 1 };
}

/**
 * Review class of the move at `path`, anywhere in the tree (mainline or a
 * side line the user is exploring). Same rules as `computeReview`: it needs
 * the evals before and after the move, and the previous move for Miss / Great.
 */
export function classifyAt(
    root: TreeNode,
    path: number[],
    extras: ReviewExtras = {},
): MoveClass | null {
    if (path.length === 0) return null;
    const chain: TreeNode[] = [root];
    let n = root;
    for (const i of path) {
        if (!n.children[i]) return null;
        n = n.children[i];
        chain.push(n);
    }
    const node = chain[chain.length - 1];
    const onMainline = path.every((i) => i === 0);
    // Book only along the game itself; side lines are judged on their merits.
    const isBook = onMainline && node.halfMoves <= (extras.bookPlies ?? 0);
    return assessMove(chain.slice(-3), extras, isBook)?.cls ?? null;
}
