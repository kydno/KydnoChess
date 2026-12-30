import {
    type Chess,
    type Color,
    makeUci,
    parseSquare,
    type Move,
    opposite,
    parseUci,
    type Role,
} from "chessops";
import { normalizeMove } from "chessops/chess";
import type { Score } from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import { computeReview, type EngineBest, type ReviewExtras } from "@/utils/review";
import { getWinChance, normalizeScore } from "@/utils/score";
import type { TreeNode } from "@/utils/treeReducer";

/**
 * What went wrong in a reviewed game, in terms a beginner can act on. The Game Review says how
 * bad a move was; this says what kind of mistake it was, so the same kind can be counted over
 * many games. A mistake that fits none of these stays unnamed: better silent than wrong.
 */
export type MistakeKind = "hanging" | "freePiece" | "allowedMate" | "missedMate" | "stalemate";

export type Mistake = {
    kind: MistakeKind;
    /** Mainline ply of your move (1 = White's first move). */
    ply: number;
    /** Position before your move. */
    fen: string;
    /** Your move and the engine's, in UCI. */
    played: string;
    best: string;
    /** The opponent's answer that punishes it. */
    reply?: string;
    /** Win chance the move cost, 0..100. */
    cost: number;
    /** The piece lost (hanging) or left on the board (freePiece). */
    piece?: Role;
    /** The threat was already on the board before your move. */
    threatened?: boolean;
};

export const VALUE: Record<Role, number> = {
    pawn: 1,
    knight: 3,
    bishop: 3,
    rook: 5,
    queen: 9,
    king: 100,
};

/** Material a capture has to win to count: a piece for a pawn does, a bishop for a knight doesn't. */
export const MIN_GAIN = 2;
/** Win chance (0..100) a move has to cost: a named mistake should also have mattered. */
const MIN_COST = 10;
/** Forced mates longer than this are too deep to call missed at this level. */
const MAX_MATE = 3;

export function legalMoves(pos: Chess): Move[] {
    const moves: Move[] = [];
    for (const [from, dests] of pos.allDests()) {
        const pawn = pos.board.get(from)?.role === "pawn";
        for (const to of dests) {
            const last = to >= 56 || to < 8;
            moves.push(pawn && last ? { from, to, promotion: "queen" } : { from, to });
        }
    }
    return moves;
}

/** Piece a move takes, en passant included; castling (king takes own rook) takes nothing. */
export function capturedRole(pos: Chess, move: Move): Role | null {
    if (!("from" in move)) return null;
    const target = pos.board.get(move.to);
    if (target) return target.color === pos.turn ? null : target.role;
    const enPassant = pos.board.get(move.from)?.role === "pawn" && move.to === pos.epSquare;
    return enPassant ? "pawn" : null;
}

/**
 * Material a capture wins once both sides have taken back on that square for as long as it pays
 * (static exchange evaluation, with legal moves only, so pins and checks count).
 */
export function captureGain(pos: Chess, move: Move): number {
    const taken = capturedRole(pos, move);
    if (!taken || !("from" in move)) return 0;
    const next = pos.clone();
    next.play(move);
    let answer = 0;
    let cheapest: Move | null = null;
    let price = Number.POSITIVE_INFINITY;
    for (const from of next.board[next.turn]) {
        const role = next.board.get(from)!.role;
        if (VALUE[role] >= price || !next.dests(from).has(move.to)) continue;
        price = VALUE[role];
        cheapest = { from, to: move.to };
    }
    if (cheapest) answer = Math.max(0, captureGain(next, cheapest));
    return VALUE[taken] - answer;
}

export type Threat =
    | { type: "mate"; move: string }
    | { type: "capture"; move: string; piece: Role; square: number; gain: number };

/**
 * What the opponent would do if it were their move now: mate in one, or win a piece (most
 * valuable first). Null in check, when there is only that to deal with.
 */
export function opponentThreats(fen: string): Threat[] | null {
    const [pos] = positionFromFen(fen);
    if (!pos || pos.isCheck()) return null;
    pos.turn = opposite(pos.turn);
    pos.epSquare = undefined;
    return threatsIn(pos);
}

/** The side to move's mates in one and captures that win a piece, most valuable first. */
export function threatsIn(pos: Chess): Threat[] {
    const threats: Threat[] = [];
    for (const move of legalMoves(pos)) {
        const after = pos.clone();
        after.play(move);
        if (after.isCheckmate()) threats.push({ type: "mate", move: makeUci(move) });
        const piece = capturedRole(pos, move);
        const gain = piece ? captureGain(pos, move) : 0;
        if (piece && gain >= MIN_GAIN) {
            threats.push({ type: "capture", move: makeUci(move), piece, square: move.to, gain });
        }
    }
    const weight = (t: Threat) => (t.type === "mate" ? 1000 : t.gain);
    return threats.sort((a, b) => weight(b) - weight(a));
}

/** Moves to mate for `color` (negative: against), or null without a forced mate. */
function mateIn(score: Score | null | undefined, color: Color): number | null {
    if (score?.value.type !== "mate") return null;
    return color === "white" ? score.value.value : -score.value.value;
}

function playable(fen: string, uci: string | undefined): { pos: Chess; move: Move } | null {
    const [pos] = positionFromFen(fen);
    const parsed = uci ? parseUci(uci) : undefined;
    if (!pos || !parsed) return null;
    const move = normalizeMove(pos, parsed);
    return pos.isLegal(move) ? { pos, move } : null;
}

function nameMistake(
    before: TreeNode,
    after: TreeNode,
    best: string,
    line: string[],
    me: Color,
): Pick<Mistake, "kind" | "reply" | "piece" | "threatened"> | null {
    const [reply, comeback] = line;
    const [end] = positionFromFen(after.fen);
    if (end?.isStalemate()) return { kind: "stalemate" };

    const mateFor = mateIn(before.score, me);
    const mateAfter = mateIn(after.score, me);
    if (mateAfter !== null && mateAfter < 0 && mateAfter >= -MAX_MATE) {
        const threatened = opponentThreats(before.fen)?.some((t) => t.type === "mate") ?? false;
        return { kind: "allowedMate", reply, threatened };
    }
    if (mateFor !== null && mateFor > 0 && mateFor <= MAX_MATE && !(mateAfter && mateAfter > 0)) {
        return { kind: "missedMate" };
    }

    const mine = playable(before.fen, after.move ? makeUci(after.move) : undefined);
    const answer = playable(after.fen, reply);
    const ideal = playable(before.fen, best);
    const taken = mine && capturedRole(mine.pos, mine.move);
    const lost = answer
        ? captureGain(answer.pos, answer.move) -
          (taken ? VALUE[taken] : 0) -
          wonBack(answer.pos, answer.move, comeback)
        : 0;
    const offered = ideal ? captureGain(ideal.pos, ideal.move) : 0;

    if (answer && lost >= MIN_GAIN && "from" in answer.move) {
        const square = answer.move.to;
        const piece = capturedRole(answer.pos, answer.move)!;
        // If the best move leaves the same piece to be taken, losing it wasn't the mistake.
        const unavoidable = ideal && canStillTake(ideal.pos, ideal.move, square);
        if (!(unavoidable && offered >= MIN_GAIN)) {
            const moved = after.move && "from" in after.move && after.move.to === square;
            const threatened =
                !moved &&
                (opponentThreats(before.fen)?.some(
                    (t) => t.type === "capture" && t.square === square,
                ) ??
                    false);
            return { kind: "hanging", reply, piece, threatened };
        }
    }
    if (ideal && offered >= MIN_GAIN) {
        return { kind: "freePiece", piece: capturedRole(ideal.pos, ideal.move)! };
    }
    return null;
}

/** What your best answer to the opponent's capture wins on another square, if anything. */
function wonBack(pos: Chess, capture: Move, answer: string | undefined): number {
    const next = pos.clone();
    next.play(capture);
    const move = answer ? parseUci(answer) : undefined;
    if (!move || move.to === capture.to || !next.isLegal(move)) return 0;
    return Math.max(0, captureGain(next, move));
}

function canStillTake(pos: Chess, move: Move, square: number): boolean {
    const next = pos.clone();
    next.play(move);
    return legalMoves(next).some(
        (m) => "from" in m && m.to === square && captureGain(next, m) >= MIN_GAIN,
    );
}

/** Whether the same piece stands on `square` in all positions from `from` to `to`. */
function stays(line: TreeNode[], from: number, to: number, square: number): boolean {
    const pieceAt = (i: number) => positionFromFen(line[i].fen)[0]?.board.get(square);
    const piece = pieceAt(from);
    return (
        !!piece &&
        line.slice(from, to + 1).every((_, k) => {
            const now = pieceAt(from + k);
            return now?.role === piece.role && now.color === piece.color;
        })
    );
}

/**
 * The named mistakes `me` made in a game whose mainline has been evaluated. Which moves were
 * mistakes at all is up to the Game Review, so the two never disagree.
 */
export function findMistakes(
    line: TreeNode[],
    me: Color,
    extras: ReviewExtras & { engineBest: Record<string, EngineBest> },
    /** The engine's main line per position (FEN), starting with its best move. */
    lines: Record<string, string[]>,
): Mistake[] {
    const { points } = computeReview(line[0], extras);
    const start = line[0].score ? getWinChance(normalizeScore(line[0].score.value, "white")) : 50;
    const mistakes: Mistake[] = [];
    /** Pieces already named, with the position they were first seen in. */
    const atStake: { kind: MistakeKind; square: number; at: number }[] = [];
    points.forEach((point, i) => {
        const before = line[i];
        const after = line[i + 1];
        const [pos] = positionFromFen(before.fen);
        const wrong = point.cls === "mistake" || point.cls === "blunder" || point.cls === "miss";
        const best = extras.engineBest[before.fen]?.best;
        if (!wrong || !best || !after.move || pos?.turn !== me) return;
        const was = i > 0 ? points[i - 1].whiteWin : start;
        const cost = me === "white" ? was - point.whiteWin : point.whiteWin - was;
        if (cost < MIN_COST) return;
        const named = nameMistake(before, after, best, lines[after.fen] ?? [], me);
        if (!named) return;
        // A piece left hanging for several moves is one mistake, made on the first of them.
        const capture = named.kind === "hanging" ? named.reply : best;
        if (named.kind === "hanging" || named.kind === "freePiece") {
            const square = parseSquare(capture!.slice(2, 4))!;
            const at = named.kind === "hanging" ? i + 1 : i;
            const known = atStake.some(
                (s) =>
                    s.kind === named.kind && s.square === square && stays(line, s.at, at, square),
            );
            if (known) return;
            atStake.push({ kind: named.kind, square, at });
        }
        mistakes.push({
            ...named,
            ply: after.halfMoves,
            fen: before.fen,
            played: makeUci(after.move),
            best,
            cost,
        });
    });
    return mistakes;
}
