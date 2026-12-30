import { type Color, makeSquare, parseSquare, parseUci, type Square } from "chessops";
import { makeSan } from "chessops/san";
import type { Score } from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import type { Threat } from "@/utils/mistakes";
import { getWinChance, normalizeScore } from "@/utils/score";

/** Pure logic of the practice board. */

/** Win chance (0..100) a move may give up and still count: what makes a mistake costs more. */
const ALLOWED_LOSS = 10;

/** Whether a move keeps the position, from the evaluations before and after it. */
export function keepsPosition(before: Score, after: Score, me: Color): boolean {
    const win = (s: Score) => getWinChance(normalizeScore(s.value, me));
    return win(before) - win(after) < ALLOWED_LOSS;
}

/** Whether clicking `square` answers "What is your opponent threatening?". */
export function isThreatened(threats: Threat[], square: Square, fen: string): boolean {
    const [pos] = positionFromFen(fen);
    return threats.some((t) =>
        t.type === "capture"
            ? t.square === square
            : // Mate: your king, or the square the mating piece lands on.
              pos?.board.kingOf(pos.turn) === square || parseSquare(t.move.slice(2, 4)) === square,
    );
}

/** The threat in words: "The pawn on a6 can take your bishop on b5." */
export function describeThreat(threat: Threat | undefined, fen: string): string {
    if (!threat) return "Nothing big is threatened here.";
    const [pos] = positionFromFen(fen);
    const move = parseUci(threat.move);
    if (!pos || !move || !("from" in move)) return "";
    if (threat.type === "mate") {
        pos.turn = pos.turn === "white" ? "black" : "white";
        return `${makeSan(pos, move)} would be checkmate.`;
    }
    const attacker = pos.board.get(move.from)?.role;
    return `The ${attacker} on ${makeSquare(move.from)} can take your ${threat.piece} on ${makeSquare(move.to)}.`;
}
