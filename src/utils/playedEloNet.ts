import type { Chess, Color, Move } from "chessops";
import {
    bishopAttacks,
    kingAttacks,
    knightAttacks,
    pawnAttacks,
    rookAttacks,
} from "chessops/attacks";
import type { MoveFacts } from "./playedElo";
import model from "./playedEloNet.json";

/*
 * The larger of the two "Played like" networks (playedEloNet.json).
 *
 * Trained on rated Lichess games with Lichess's own evals. Unlike the one in
 * playedElo.ts it also sees which piece moved where and what was attacked, and
 * it can pay more attention to some moves than to others. It answers on the
 * Lichess scale. Changing anything about the input means training again.
 */

const VALUE = { pawn: 1, knight: 3, bishop: 3, rook: 5, queen: 9, king: 0 } as const;
const ROLES = ["pawn", "knight", "bishop", "rook", "queen", "king"] as const;
const MAX_MOVES = 200;

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const flag = (on: boolean) => (on ? 1 : 0);

function attackers(pos: Chess, square: number, by: Color) {
    const { board } = pos;
    const straight = rookAttacks(square, board.occupied).intersect(board.rook.union(board.queen));
    const diagonal = bishopAttacks(square, board.occupied).intersect(
        board.bishop.union(board.queen),
    );
    return straight
        .union(diagonal)
        .union(knightAttacks(square).intersect(board.knight))
        .union(kingAttacks(square).intersect(board.king))
        .union(pawnAttacks(by === "white" ? "black" : "white", square).intersect(board.pawn))
        .intersect(board[by]);
}

/** What the network sees of one move besides `MoveFacts`, all before the move. */
export type BoardFacts = {
    givesCheck: boolean;
    castles: boolean;
    promotes: boolean;
    /** The square the piece goes to: attacked by the opponent, defended by us. */
    targetAttacked: boolean;
    targetDefended: boolean;
    targetAttackedByPawn: boolean;
    originAttacked: boolean;
    originDefended: boolean;
    /** Own pieces (no pawns) that are attacked and undefended. */
    hanging: number;
    /** The most valuable undefended piece of the opponent we attack, in pawns. */
    free: number;
    /** Value of the captured piece in pawns. */
    captured: number;
    /** Row of the table for "this kind of piece to this square". */
    pieceTo: number;
};

export function boardFacts(pos: Chess, move: Move, after: Chess): BoardFacts | null {
    const { board, turn: us } = pos;
    const them = us === "white" ? "black" : "white";
    const piece = "from" in move ? board.get(move.from) : undefined;
    if (!("from" in move) || !piece) return null;
    const { from } = move;
    // Castling comes as the king's own target square or as the square of the rook.
    const castles =
        piece.role === "king" &&
        (board[us].has(move.to) || Math.abs((move.to & 7) - (from & 7)) === 2);
    const to = castles ? (from & 56) + (move.to > from ? 6 : 2) : move.to;
    const target = board.get(to);
    const enPassant = piece.role === "pawn" && !target && (from & 7) !== (to & 7);

    let hanging = 0;
    let free = 0;
    for (const [square, { role, color }] of board) {
        if (role === "king") continue;
        const attacked = attackers(pos, square, color === us ? them : us).nonEmpty();
        if (!attacked || attackers(pos, square, color).nonEmpty()) continue;
        if (color === them) free = Math.max(free, VALUE[role]);
        else if (role !== "pawn") hanging++;
    }
    const threats = attackers(pos, to, them);
    return {
        givesCheck: after.isCheck(),
        castles,
        promotes: move.promotion !== undefined,
        targetAttacked: threats.nonEmpty(),
        targetDefended: attackers(pos, to, us).without(from).nonEmpty(),
        targetAttackedByPawn: threats.intersect(board.pawn).nonEmpty(),
        originAttacked: attackers(pos, from, them).nonEmpty(),
        originDefended: attackers(pos, from, us).nonEmpty(),
        hanging,
        free,
        captured: enPassant ? 1 : target && !castles ? VALUE[target.role] : 0,
        pieceTo: ROLES.indexOf(piece.role) * 64 + (us === "white" ? to : to ^ 56),
    };
}

/** 16-bit floats, base64. */
function decode(text: string): Float64Array {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float64Array.from({ length: bytes.length / 2 }, (_, i) => {
        const half = view.getUint16(2 * i, true);
        const sign = half & 0x8000 ? -1 : 1;
        const exponent = (half >> 10) & 31;
        const fraction = half & 1023;
        return exponent === 0
            ? sign * fraction * 2 ** -24
            : sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
    });
}

let layers: Map<string, Float64Array> | null = null;

/** The weights by name, unpacked on first use. */
function weights(name: string): Float64Array {
    if (!layers) {
        const all = decode(model.weights);
        layers = new Map();
        let start = 0;
        for (const [key, shape] of model.order as [string, number[]][]) {
            const size = shape.reduce((a, b) => a * b, 1);
            layers.set(key, all.subarray(start, start + size));
            start += size;
        }
    }
    return layers.get(name)!;
}

function dense(name: string, x: number[]): number[] {
    const w = weights(`${name}.weight`);
    return Array.from(weights(`${name}.bias`), (bias, o) => {
        let sum = bias;
        for (let i = 0; i < x.length; i++) sum += w[o * x.length + i] * x[i];
        return sum;
    });
}

const activate = (x: number[]) => x.map((v) => (v < 0 ? 0.02 * v : v));

const EMBEDDING = 12;

/** `basics` are the inputs both networks share (`moveInputs` in playedElo.ts). */
function inputs(m: MoveFacts, b: BoardFacts, basics: number[]): number[] {
    const loss = Math.max(0, m.before - m.after);
    return [
        ...basics,
        flag(b.givesCheck),
        flag(b.castles),
        flag(b.promotes),
        flag(b.targetAttacked),
        flag(b.targetDefended),
        flag(b.originAttacked),
        flag(b.originDefended),
        flag(b.targetAttackedByPawn),
        Math.min(b.hanging, 3) / 3,
        b.free / 5,
        b.captured / 5,
        flag(loss >= 3),
        flag(loss >= 20),
        flag(loss < 0.5),
        clamp(m.cpAfter - m.cpBefore, 0, 300) / 300,
        Math.sqrt(Math.min(loss, 50)) / 4,
        flag(loss < 0.5 && m.legal >= 20),
        ...weights("emb.weight").subarray(b.pieceTo * EMBEDDING, (b.pieceTo + 1) * EMBEDDING),
    ];
}

export type NetReading = {
    /** Lichess rating. */
    rating: number;
    /** The real rating is within this distance about two times in three. */
    range: number;
};

/**
 * Reads one player's game. `basics` and `game` give the inputs shared with the
 * other network, per move and for the whole game.
 */
export function readGame(
    all: { facts: MoveFacts; board: BoardFacts }[],
    basics: (m: MoveFacts) => number[],
    game: (moves: number) => number[],
): NetReading {
    const moves = all.slice(0, MAX_MOVES);
    const n = moves.length;
    const seen = moves.map(({ facts, board }) =>
        activate(dense("b", activate(dense("a", inputs(facts, board, basics(facts)))))),
    );
    const width = seen[0].map((_, i) => i);
    const mean = width.map((i) => seen.reduce((sum, v) => sum + v[i], 0) / n);
    const spread = width.map((i) =>
        Math.sqrt(seen.reduce((sum, v) => sum + (v[i] - mean[i]) ** 2, 0) / n + 1e-4),
    );
    // Four averages in which the network itself decides how much each move counts.
    const scores = seen.map((v) => dense("att", v));
    const attended = scores[0].flatMap((_, head) => {
        const top = Math.max(...scores.map((s) => s[head]));
        const share = scores.map((s) => Math.exp(s[head] - top));
        const total = share.reduce((a, b) => a + b, 0);
        return width.map((i) => seen.reduce((sum, v, k) => sum + (v[i] * share[k]) / total, 0));
    });
    const joined = [...mean, ...spread, ...attended, ...game(n)];
    const [reading, logError] = dense("o", activate(dense("d", activate(dense("c", joined)))));
    return {
        rating: reading * 500 + 1500,
        range: model.rangeFactor * 500 * Math.exp(clamp(logError, -3, 1.5)),
    };
}
