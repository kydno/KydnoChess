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
};

type MoveContext = {
    loss: number;
    opponentJustErred: boolean;
    /** Mover's win chance before the move. */
    before: number;
    isBook: boolean;
    playedUci: string | null;
    engine: EngineBest | undefined;
    mover: Color;
};

function classify(ctx: MoveContext): MoveClass {
    const { loss, engine } = ctx;
    if (ctx.isBook && loss <= 5) return "book";
    if (engine && ctx.playedUci) {
        // The engine's own choice is never a mistake, whatever the evals around
        // it say (a deeper look at the next position can lower the eval).
        if (ctx.playedUci === engine.best) {
            // The only good move: the runner-up is much worse, in a position
            // that isn't already decided either way.
            if (engine.second && ctx.before > 10 && ctx.before < 90) {
                const secondWin = getWinChance(normalizeScore(engine.second.value, ctx.mover));
                if (ctx.before - secondWin >= 10) return "great";
            }
            return "best";
        }
        if (ctx.opponentJustErred && loss >= 5 && loss <= 20) return "miss";
        // Not the engine's choice: at most Excellent, however close.
        if (loss <= 2.5) return "excellent";
    } else {
        if (ctx.opponentJustErred && loss >= 5 && loss <= 20) return "miss";
        if (loss <= 1) return "best";
        if (loss <= 2.5) return "excellent";
    }
    if (loss <= 5) return "good";
    if (loss <= 10) return "inaccuracy";
    if (loss <= 20) return "mistake";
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

/** Lichess move-accuracy formula from win-chance loss. */
function moveAccuracy(loss: number): number {
    return Math.max(0, Math.min(100, 103.1668 * Math.exp(-0.04354 * loss) - 3.1669));
}

export function computeReview(root: TreeNode, extras: ReviewExtras = {}): GameReview {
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
    const accs: Record<Color, number[]> = { white: [], black: [] };
    const points: ReviewPoint[] = [];

    let lastKnown = whiteWinOf(root) ?? 50;
    let prevWin = whiteWinOf(root);
    let prevLoss = 0;
    let scoredMoves = 0;
    let engineChecked = 0;

    for (let i = 1; i < nodes.length; i++) {
        const { node, path } = nodes[i];
        const mover: Color = node.halfMoves % 2 === 1 ? "white" : "black";
        const win = whiteWinOf(node);
        let cls: MoveClass | null = null;

        if (win !== null && prevWin !== null) {
            const before = mover === "white" ? prevWin : 100 - prevWin;
            const after = mover === "white" ? win : 100 - win;
            const parent = nodes[i - 1].node;
            const engine = extras.engineBest?.[parent.fen];
            const top = isEngineTop(parent, node, engine);
            // Playing the engine's top move loses nothing, even if the next eval dips.
            const loss = top ? 0 : Math.max(0, before - after);
            if (engine) engineChecked++;
            cls = classify({
                loss,
                opponentJustErred: prevLoss >= 10,
                before,
                isBook: node.halfMoves <= (extras.bookPlies ?? 0),
                playedUci: top ? engine!.best : node.move ? makeUci(node.move) : null,
                engine,
                mover,
            });
            (mover === "white" ? white : black).counts[cls]++;
            accs[mover].push(moveAccuracy(loss));
            prevLoss = loss;
        } else {
            prevLoss = 0;
        }

        if (win !== null) {
            scoredMoves++;
            lastKnown = win;
        }
        points.push({
            path,
            whiteWin: win ?? lastKnown,
            scored: win !== null,
            cls,
            san: node.san ?? undefined,
            ply: node.halfMoves,
        });
        prevWin = win;
    }

    const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
    white.accuracy = mean(accs.white);
    black.accuracy = mean(accs.black);

    return { points, white, black, scoredMoves, engineChecked, totalMoves: nodes.length - 1 };
}

/** Win-chance loss of the move into `node` (from `parent`), for its mover; null if unscored. */
function moveLoss(parent: TreeNode, node: TreeNode): number | null {
    const before = whiteWinOf(parent);
    const after = whiteWinOf(node);
    if (before === null || after === null) return null;
    const white = node.halfMoves % 2 === 1;
    return Math.max(0, white ? before - after : after - before);
}

/**
 * Review class of the move at `path`, anywhere in the tree (mainline or a
 * side line the user is exploring). Same rules as `computeReview`: it needs
 * the evals before and after the move, and the previous move's loss for "miss".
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
    const parent = chain[chain.length - 2];
    const engine = extras.engineBest?.[parent.fen];
    const top = isEngineTop(parent, node, engine);
    const rawLoss = moveLoss(parent, node);
    if (rawLoss === null) return null;
    const loss = top ? 0 : rawLoss;
    const grand = chain.length >= 3 ? chain[chain.length - 3] : null;
    const prevLoss =
        grand && !isEngineTop(grand, parent, extras.engineBest?.[grand.fen])
            ? (moveLoss(grand, parent) ?? 0)
            : 0;
    const mover: Color = node.halfMoves % 2 === 1 ? "white" : "black";
    const parentWin = whiteWinOf(parent) ?? 50;
    const onMainline = path.every((i) => i === 0);
    return classify({
        loss,
        opponentJustErred: prevLoss >= 10,
        before: mover === "white" ? parentWin : 100 - parentWin,
        // Book only along the game itself; side lines are judged on their merits.
        isBook: onMainline && node.halfMoves <= (extras.bookPlies ?? 0),
        playedUci: top ? engine!.best : node.move ? makeUci(node.move) : null,
        engine,
        mover,
    });
}
