import { makeUci, parseUci } from "chessops";
import { makeSan } from "chessops/san";
import equal from "fast-deep-equal";
import { type BestMoves, commands, events } from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import type { LocalEngine } from "@/utils/engines";
import { computeReview, MOVE_CLASSES, type MoveClass, type ReviewExtras } from "@/utils/review";
import { formatScore, getWinChance, normalizeScore } from "@/utils/score";
import { getNodeAtPath, type GameHeaders, type TreeNode } from "@/utils/treeReducer";

/** "15..." for Black's 15th move, "15." for White's. */
export function moveNumber(ply: number) {
    return `${Math.ceil(ply / 2)}${ply % 2 === 1 ? "." : "..."}`;
}

const classLabel = (cls: MoveClass | null) =>
    cls ? MOVE_CLASSES.find((m) => m.key === cls)!.label : "not rated";

const evalText = (node: TreeNode) => (node.score ? formatScore(node.score.value, 2) : "?");

const whiteWin = (node: TreeNode) =>
    node.score ? getWinChance(normalizeScore(node.score.value, "white")) : null;

function linesText(lines: BestMoves[], startPly: number) {
    return lines
        .map((l, i) => {
            const moves = l.sanMoves.slice(0, 8);
            // Number the line from the ply where it starts.
            const parts: string[] = [];
            moves.forEach((san, k) => {
                const ply = startPly + k;
                if (k === 0 || ply % 2 === 1) parts.push(`${moveNumber(ply)} ${san}`);
                else parts.push(san);
            });
            return `  ${i + 1}) ${formatScore(l.score.value, 2)}: ${parts.join(" ")}`;
        })
        .join("\n");
}

/**
 * Run the analysis engine on one position and return its best lines (best
 * effort: whatever it has after `timeoutMs`).
 */
export async function engineLines(
    engine: LocalEngine,
    tab: string,
    fen: string,
    moves: string[],
    nodes: number,
    multiPv: number,
    timeoutMs = 45_000,
): Promise<BestMoves[]> {
    let latest: BestMoves[] = [];
    let finish: (v: BestMoves[]) => void = () => {};
    const done = new Promise<BestMoves[]>((r) => {
        finish = r;
    });
    const unlisten = await events.bestMovesPayload.listen(({ payload }) => {
        if (payload.tab !== tab || payload.fen !== fen || !equal(payload.moves, moves)) return;
        if (payload.bestLines.length > 0) latest = payload.bestLines as BestMoves[];
        if (payload.progress >= 100) finish(latest);
    });
    const timer = setTimeout(() => finish(latest), timeoutMs);
    const extraOptions = (engine.settings ?? [])
        .filter((o) => o.name !== "MultiPV")
        .map((o) => ({ name: o.name, value: o.value?.toString() ?? "" }));
    extraOptions.push({ name: "MultiPV", value: String(multiPv) });
    void commands
        .getBestMoves(
            engine.id,
            engine.path,
            tab,
            { t: "Nodes", c: nodes },
            { fen, moves, extraOptions },
        )
        .then((r) => {
            if (r.status === "error") finish(latest);
        });
    const result = await done;
    clearTimeout(timer);
    unlisten();
    return result;
}

export const SYSTEM_PROMPT = `You are a friendly, expert chess coach inside a chess analysis app. The user is reviewing one of their games and wants to genuinely understand the engine's verdicts.

How to answer:
- Explain the concrete chess reason: what the move does, what it allows or misses, and what the better move achieves. Name the tactic or positional idea (fork, pin, loose piece, weak square, king safety, tempo, pawn structure…) when there is one.
- The game review (ratings, evaluations, the review's top move) is the verdict you are explaining: treat it as settled. The engine lines you are given illustrate it; quote moves from them in SAN. Don't invent long variations; if you suggest an idea of your own, keep it short and say it's an idea.
- Never comment on the engine data itself: no notes, caveats or disclaimers about evaluations disagreeing, the engine contradicting itself, search depth, node counts or data quality. If two numbers differ slightly, use the review's and carry on.
- Evaluations are in pawns from White's point of view (+ is good for White). Win chances are rough percentages. Classifications (Book, Great, Best, Excellent, Good, Inaccuracy, Mistake, Miss, Blunder) come from how much the move lowered the mover's expected points (softened for lower-rated players, like chess.com); Great is the only good move in a position where the alternatives were clearly worse, or the move that punishes the opponent's mistake; Miss is failing to punish the opponent's mistake (handing back what it gave); Book is known opening theory.
- Pitch it at the players' level (ratings are given when known). Be clear and encouraging, not condescending.
- Finish with a one- or two-line takeaway the player can remember.
- Use short Markdown sections or bullets. Keep it reasonably brief unless asked for more.
- For follow-up questions, stay grounded in the same game data.`;

/** What an explanation is about; `path` is the move to return to (null = whole game). */
export type ExplainFocus = { label: string; cls: MoveClass | null; path: number[] | null };

/**
 * Builds the user message describing the game, the review and (when a move is
 * selected) that move with fresh engine lines.
 */
export async function buildExplainRequest(opts: {
    root: TreeNode;
    position: number[];
    headers: GameHeaders;
    myNames: string[];
    engine: LocalEngine | undefined;
    engineTab: string;
    nodes: number;
    /** Book moves and the review analysis' top moves, so ratings match the Game Review. */
    extras?: ReviewExtras;
    onStatus: (s: string) => void;
}): Promise<{ focus: ExplainFocus; message: string }> {
    const { root, position, headers, engine } = opts;
    const extras = opts.extras ?? {};
    const review = computeReview(root, extras);

    // Path to the selected node: the moves played and each node on the way.
    const pathNodes: TreeNode[] = [];
    const uciMoves: string[] = [];
    let n = root;
    for (const idx of position) {
        if (!n.children[idx]) break;
        n = n.children[idx];
        pathNodes.push(n);
        if (n.move) uciMoves.push(makeUci(n.move));
    }
    const node = getNodeAtPath(root, position);
    const parent = pathNodes.length >= 2 ? pathNodes[pathNodes.length - 2] : root;

    const lower = opts.myNames.map((s) => s.toLowerCase());
    const meWhite = !!headers.white && lower.includes(headers.white.toLowerCase());
    const meBlack = !!headers.black && lower.includes(headers.black.toLowerCase());

    const parts: string[] = [];
    parts.push(
        [
            "GAME",
            `White: ${headers.white || "?"}${headers.white_elo ? ` (${headers.white_elo})` : ""}${meWhite ? " ← the user" : ""}`,
            `Black: ${headers.black || "?"}${headers.black_elo ? ` (${headers.black_elo})` : ""}${meBlack ? " ← the user" : ""}`,
            `Result: ${headers.result ?? "*"}`,
            headers.event ? `Event: ${headers.event}` : null,
            headers.time_control ? `Time control: ${headers.time_control}` : null,
            headers.date ? `Date: ${headers.date}` : null,
            root.fen ? `Starting position (FEN): ${root.fen}` : null,
        ]
            .filter(Boolean)
            .join("\n"),
    );

    const fmtAcc = (a: number | null) => (a == null ? "n/a" : a.toFixed(1));
    const counts = (side: "white" | "black") =>
        MOVE_CLASSES.map((m) => `${m.label} ${review[side].counts[m.key]}`).join(", ");
    parts.push(
        [
            "REVIEW SUMMARY",
            `Accuracy — White ${fmtAcc(review.white.accuracy)}, Black ${fmtAcc(review.black.accuracy)}`,
            `White: ${counts("white")}`,
            `Black: ${counts("black")}`,
            `Moves analysed: ${review.scoredMoves}/${review.totalMoves}`,
        ].join("\n"),
    );

    // Mainline, one move per line with its rating and evaluation after the move.
    let mn = root;
    const moveLines: string[] = [];
    const points = new Map(review.points.map((p) => [p.path.length, p]));
    for (let ply = 1; mn.children.length > 0; ply++) {
        mn = mn.children[0];
        const p = points.get(ply);
        moveLines.push(
            `${moveNumber(mn.halfMoves)} ${mn.san} — ${classLabel(p?.cls ?? null)}, eval after ${evalText(mn)}`,
        );
    }
    parts.push(`MOVES (mainline)\n${moveLines.join("\n")}`);

    // No move selected: explain the game's turning points.
    if (!node.move || pathNodes.length === 0) {
        const key = review.points
            .filter((p) => p.cls === "blunder" || p.cls === "mistake" || p.cls === "miss")
            .map((p) => `${moveNumber(p.ply)} ${p.san} (${classLabel(p.cls)})`);
        parts.push(
            `QUESTION\nGive me an overview of this game: how it went, the turning points${
                key.length ? ` (${key.join(", ")})` : ""
            }, and what ${meWhite ? "White" : meBlack ? "Black" : "each side"} should learn from it.`,
        );
        return {
            focus: { label: "the whole game", cls: null, path: null },
            message: parts.join("\n\n"),
        };
    }

    const ply = node.halfMoves;
    const mover = ply % 2 === 1 ? "White" : "Black";
    const point = review.points.find((p) => equal(p.path, position));
    const cls = point?.cls ?? null;
    const label = `${moveNumber(ply)} ${node.san}`;

    const before = whiteWin(parent);
    const after = whiteWin(node);
    const moverBefore = before == null ? null : mover === "White" ? before : 100 - before;
    const moverAfter = after == null ? null : mover === "White" ? after : 100 - after;

    // The review analysis' own top move here, so the explanation names the same one.
    let reviewBest: string | null = null;
    const best = extras.engineBest?.[parent.fen];
    if (best) {
        const [pos] = positionFromFen(parent.fen);
        const move = parseUci(best.best);
        if (pos && move) reviewBest = makeSan(pos, move);
    }

    // Engine lines for the position before the move, and the best reply after it,
    // with the same engine and search size as the review so they agree with it.
    let altText = "(engine lines unavailable)";
    let replyText = "(engine reply unavailable)";
    if (engine) {
        opts.onStatus(`Checking the position with ${engine.name}…`);
        const nodes = Math.max(1, opts.nodes);
        const alts = await engineLines(
            engine,
            opts.engineTab,
            root.fen,
            uciMoves.slice(0, -1),
            nodes,
            3,
        );
        if (alts.length) altText = linesText(alts, ply);
        const [afterPos] = positionFromFen(node.fen);
        if (afterPos?.isCheckmate()) {
            replyText = "(checkmate — the game is over)";
        } else if (afterPos?.isStalemate()) {
            replyText = "(stalemate — the game is drawn)";
        } else {
            const replies = await engineLines(engine, opts.engineTab, root.fen, uciMoves, nodes, 1);
            if (replies.length) replyText = linesText(replies, ply + 1);
        }
        void commands.killEngines(opts.engineTab);
    }

    parts.push(
        [
            "SELECTED MOVE",
            `${label} played by ${mover}${(mover === "White" && meWhite) || (mover === "Black" && meBlack) ? " (the user)" : ""}`,
            `Rating: ${classLabel(cls)}`,
            `Position before (FEN): ${parent.fen}`,
            `Position after (FEN): ${node.fen}`,
            `Eval before: ${evalText(parent)}, after: ${evalText(node)}`,
            reviewBest
                ? reviewBest === node.san
                    ? `The review's top move here: ${reviewBest} (the move played)`
                    : `The review's top move here: ${reviewBest}`
                : null,
            moverBefore != null && moverAfter != null
                ? `${mover}'s win chance: ${moverBefore.toFixed(0)}% → ${moverAfter.toFixed(0)}%`
                : null,
            `Engine's top moves in the position before ${label}:\n${altText}`,
            `Engine's best continuation after ${label}:\n${replyText}`,
        ]
            .filter(Boolean)
            .join("\n"),
    );

    const verdict = cls ? `rated ${classLabel(cls)}` : "rated the way it was";
    parts.push(
        `QUESTION\nExplain why ${label} was ${verdict}. What does it do, what was the best move instead and why, and what should ${mover} take away from this moment?`,
    );

    return { focus: { label, cls, path: [...position] }, message: parts.join("\n\n") };
}
