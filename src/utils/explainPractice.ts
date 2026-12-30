import {
    type Chess,
    type Color,
    makeSquare,
    type Move,
    opposite,
    parseUci,
    type Role,
    type Square,
} from "chessops";
import { between } from "chessops/attacks";
import { positionFromFen } from "@/utils/chessops";
import {
    captureGain,
    legalMoves,
    MIN_GAIN,
    opponentThreats,
    threatsIn,
    VALUE,
} from "@/utils/mistakes";
import type { PracticeCard } from "@/utils/today";

/**
 * Why a position or a move is what it is, in a sentence or two for a beginner. Only says what can
 * be read off the board; when none of it fits, it says nothing.
 */

type Piece = { role: Role; square: Square };
type Attack = {
    attacker: Piece;
    target: Piece;
    /** Material the capture wins after all exchanges. */
    gain: number;
    /** The cheapest piece that can take back. */
    defender: Piece | null;
};

const at = ({ role, square }: Piece) => `${role} on ${makeSquare(square)}`;
const side = (color: Color) => (color === "white" ? "White" : "Black");

/** The position as if it were the other side's move; null in check. */
function passed(fen: string): Chess | null {
    const [pos] = positionFromFen(fen);
    if (!pos || pos.isCheck()) return null;
    pos.turn = opposite(pos.turn);
    pos.epSquare = undefined;
    return pos;
}

function after(pos: Chess, move: Move): Chess {
    const next = pos.clone();
    next.play(move);
    return next;
}

/** Pieces of the side to move that can take on `square`, cheapest first. */
function takers(pos: Chess, square: Square): Piece[] {
    return legalMoves(pos)
        .flatMap((m) =>
            "from" in m && m.to === square
                ? [{ role: pos.board.get(m.from)!.role, square: m.from }]
                : [],
        )
        .sort((a, b) => VALUE[a.role] - VALUE[b.role]);
}

/** What the side to move attacks: the best capture on each square, most valuable piece first. */
function attacksIn(pos: Chess): Attack[] {
    const best = new Map<Square, Attack>();
    for (const move of legalMoves(pos)) {
        if (!("from" in move)) continue;
        const target = pos.board.get(move.to);
        if (!target || target.color === pos.turn) continue;
        const attacker = { role: pos.board.get(move.from)!.role, square: move.from };
        const gain = captureGain(pos, move);
        const known = best.get(move.to);
        if (known && known.gain >= gain) continue;
        best.set(move.to, {
            attacker,
            target: { role: target.role, square: move.to },
            gain,
            defender: takers(after(pos, move), move.to)[0] ?? null,
        });
    }
    return [...best.values()].sort((a, b) => VALUE[b.target.role] - VALUE[a.target.role]);
}

/** "The queen on d7 attacks your knight on b5, but the pawn on a4 protects it." */
function holds({ attacker, target, defender }: Attack, name: string): string {
    if (!defender) return `The ${at(attacker)} attacks ${name}.`;
    const trade = VALUE[attacker.role] <= VALUE[target.role];
    return trade
        ? `The ${at(attacker)} can take ${name}, but your ${at(defender)} takes back: an even trade.`
        : `The ${at(attacker)} attacks ${name}, but your ${at(defender)} protects it.`;
}

/** Why nothing big is threatened: what is attacked, and what holds it. */
export function whyNoThreat(fen: string): string {
    const pos = passed(fen);
    if (!pos) return "";
    const attacks = attacksIn(pos);
    const held = attacks.filter((a) => a.target.role !== "pawn" && a.gain <= 0 && a.defender);
    const pawn = attacks.find((a) => a.target.role === "pawn" && a.gain > 0);
    const parts = held.slice(0, 2).map((a) => holds(a, `your ${at(a.target)}`));
    if (parts.length === 0) {
        parts.push(`${side(pos.turn)} can't win a piece or give checkmate on the next move.`);
    }
    if (pawn) parts.push(`The most ${side(pos.turn)} could win is your ${at(pawn.target)}.`);
    return parts.join(" ");
}

/** Why the piece on `square` isn't what the opponent is after. */
export function whySafe(fen: string, square: Square): string {
    const pos = passed(fen);
    if (!pos) return "";
    const attack = attacksIn(pos).find((a) => a.target.square === square);
    if (!attack) return "Nothing can take it.";
    if (attack.gain > 0) return "It can be taken, but that isn't the big one.";
    return holds(attack, "it");
}

/** "Your rook on h8 was in the way…": what was wrong with the move you played in the game. */
export function whyWrong(item: PracticeCard, replyUci: string | undefined): string {
    if (item.type !== "own") return "";
    const [pos] = positionFromFen(item.fen);
    const move = parseUci(item.played);
    if (!pos || !move || !("from" in move) || !pos.isLegal(move)) return "";
    const me = pos.turn;
    const next = after(pos, move);
    if (item.kind === "stalemate") {
        return `${side(opposite(me))} had no legal move and wasn't in check, so it was a draw.`;
    }
    if (item.kind === "missedMate") return "There was a forced checkmate instead.";
    if (item.kind === "freePiece") {
        const target = pos.board.get(parseUci(item.best)?.to ?? -1);
        return target ? `You could have won the ${target.role} instead.` : "";
    }
    const reply = replyUci ? parseUci(replyUci) : undefined;
    if (!reply || !("from" in reply) || !next.isLegal(reply)) return "";
    if (item.kind === "allowedMate") {
        if (after(next, reply).isCheckmate()) return "That was checkmate.";
        return "That started a forced checkmate.";
    }
    if (item.kind !== "hanging") return "";

    const lost = next.board.get(reply.to);
    if (!lost) return "";
    const attacker = { role: next.board.get(reply.from)!.role, square: reply.from };
    const mover = { role: pos.board.get(move.from)!.role, square: move.from };
    if (move.to === reply.to) {
        return `The ${at(attacker)} was already covering ${makeSquare(move.to)}.`;
    }
    if (opponentThreats(item.fen)?.some((t) => t.type === "capture" && t.square === reply.to)) {
        return `The ${lost.role} was already under attack, and ${item.san} left it there.`;
    }
    const open = `It left your ${at({ role: lost.role, square: reply.to })} without enough protection.`;
    const before = passed(item.fen);
    if (!before) return open;
    if (between(attacker.square, reply.to).has(move.from)) {
        return `Your ${at(mover)} was in the way of the ${at(attacker)}. Moving it opened the line.`;
    }
    const guards = (p: Chess) =>
        p.isLegal(reply) ? takers(after(p, reply), reply.to).map((g) => g.square) : [];
    if (guards(before).includes(move.from) && !guards(next).includes(move.to)) {
        return `Your ${at(mover)} was protecting the ${lost.role}, and it moved away.`;
    }
    return open;
}

const BEST_ANYWAY = "Something can still be taken, but nothing else is better.";

/** What a good move does for you, or nothing when it takes more than a look at the board to see. */
export function whyGood(item: PracticeCard, fen: string, uci: string): string {
    const [pos] = positionFromFen(fen);
    const move = parseUci(uci);
    if (!pos || !move || !("from" in move) || !pos.isLegal(move)) return "";
    const mover = pos.board.get(move.from)!.role;
    const next = after(pos, move);
    if (next.isCheckmate()) return "It's checkmate.";
    // A puzzle's moves work together; one of them says little about the idea.
    const own = item.type === "own";
    if (own && item.kind === "missedMate" && uci === item.best) return "It forces checkmate.";

    const square = makeSquare(move.to);
    const taken = pos.board.get(move.to);
    if (taken && taken.color !== pos.turn) {
        const free = takers(next, move.to).length === 0;
        const gain = captureGain(pos, move);
        if (free) return `It takes the ${taken.role} on ${square}, and nothing can take back.`;
        if (gain >= MIN_GAIN) {
            return `It takes the ${taken.role} on ${square}, which is worth more than you give up.`;
        }
        if (gain === 0 && taken.role !== "pawn") {
            return `It trades your ${mover} for the ${taken.role} on ${square}.`;
        }
    }

    const threat = opponentThreats(fen)?.[0];
    const left = threatsIn(next);
    const otherwise = own && uci === item.best ? BEST_ANYWAY : "";
    const check = next.isCheck();
    if (threat?.type === "mate") {
        return left.some((t) => t.type === "mate") ? "" : "It stops the checkmate.";
    }
    if (threat) {
        const { piece } = threat;
        const lost = (on: Square) => left.some((t) => t.type === "capture" && t.square === on);
        if (move.from === threat.square) {
            return lost(move.to) ? otherwise : `It moves your ${piece} out of danger.`;
        }
        if (lost(threat.square)) return otherwise;
        if (check) return `It gives check, so there is no time to take your ${piece}.`;
        const capture = parseUci(threat.move)!;
        const guarded =
            next.isLegal(capture) &&
            takers(after(next, capture), threat.square).some((g) => g.square === move.to);
        return guarded
            ? `It protects your ${piece} with the ${mover}.`
            : `It stops the attack on your ${piece}.`;
    }
    if (!own) return "";
    if (item.kind === "stalemate") {
        return `${side(next.turn)} still has a move, so it isn't stalemate.`;
    }
    if (left.length > 0) return otherwise;
    if (pos.isCheck()) return "It gets out of check and keeps your pieces safe.";
    return "It doesn't win anything yet, but all your pieces stay safe.";
}
