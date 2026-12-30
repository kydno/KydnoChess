import {
    type Color,
    makeSquare,
    makeUci,
    parseSquare,
    parseUci,
    type Role,
    type Square,
    type SquareName,
} from "chessops";
import { chessgroundMove } from "chessops/compat";
import { makeFen } from "chessops/fen";
import { makeSan, parseSan } from "chessops/san";
import type { Score } from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import type { Threat } from "@/utils/mistakes";
import { whyWrong } from "@/utils/explainPractice";
import { getWinChance, normalizeScore } from "@/utils/score";
import type { PracticeCard } from "@/utils/today";

/** Pure logic of the practice board. */

export const nameOf = (color: Color) => (color === "white" ? "White" : "Black");

/** A position on the board, with the move that led to it. */
export type Shown = { fen: string; lastMove?: [SquareName, SquareName] };

/** The position after a move, or null when it isn't legal. */
export function playMove(fen: string, uci: string): Shown | null {
    const [pos] = positionFromFen(fen);
    const move = parseUci(uci);
    if (!pos || !move || !pos.isLegal(move)) return null;
    pos.play(move);
    const [from, to] = chessgroundMove(move) as [SquareName, SquareName];
    return { fen: makeFen(pos.toSetup()), lastMove: [from, to] };
}

/** Where an exercise starts; puzzles begin with the opponent's move. */
export function startOf(item: PracticeCard): Shown {
    if (item.type === "own") return { fen: item.fen };
    return playMove(item.fen, item.moves[0]) ?? { fen: item.fen };
}

/** Whose move it is, and so which side you play in an exercise. */
export const sideToMove = (fen: string): Color => positionFromFen(fen)[0]?.turn ?? "white";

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

/** A move named in a text, with the moves (UCI) from the start of the exercise that lead to it. */
export type MoveLink = { san: string; line: string[] };

/** Cuts a text at the moves it names, in the order of `links`. */
export function splitMoves(text: string, links: MoveLink[]): { text: string; line?: string[] }[] {
    const parts: { text: string; line?: string[] }[] = [];
    let from = 0;
    for (const { san, line } of links) {
        const at = text.indexOf(san, from);
        if (at < 0) continue;
        if (at > from) parts.push({ text: text.slice(from, at) });
        parts.push({ text: san, line });
        from = at + san.length;
    }
    if (from < text.length) parts.push({ text: text.slice(from) });
    return parts;
}

/** One thing that happened in an exercise. Its moves can be played out again later. */
export type LogEntry = {
    /** Right, wrong, shown to you, or what happened in the game. */
    tone: "good" | "bad" | "shown" | "game";
    title: string;
    text?: string;
    titleLinks?: MoveLink[];
    textLinks?: MoveLink[];
};

/** The piece a move takes, if any. */
export function takenBy(fen: string, uci: string): Role | null {
    const [pos] = positionFromFen(fen);
    const move = parseUci(uci);
    if (!pos || !move || !("from" in move)) return null;
    const target = pos.board.get(move.to);
    if (target) return target.color === pos.turn ? null : target.role;
    return pos.board.get(move.from)?.role === "pawn" && move.to === pos.epSquare ? "pawn" : null;
}

/** "Black answers Bxa4 and takes your queen.", with Bxa4 as a link. */
export function describeReply(
    fen: string,
    uci: string,
    reply: string,
    tense: "now" | "then",
): Pick<LogEntry, "text" | "textLinks"> {
    const after = playMove(fen, uci);
    const [pos] = positionFromFen(after?.fen ?? "");
    const move = parseUci(reply);
    if (!after || !pos || !move || !pos.isLegal(move)) return {};
    const san = makeSan(pos, move);
    const taken = takenBy(after.fen, reply);
    const [answers, takes] = tense === "now" ? ["answers", "takes"] : ["answered", "took"];
    return {
        text: `${nameOf(pos.turn)} ${answers} ${san}${taken ? ` and ${takes} your ${taken}` : ""}.`,
        textLinks: [{ san, line: [uci, reply] }],
    };
}

/** What you did in the game this position comes from; null for a puzzle. */
export function gameEntry(item: PracticeCard): LogEntry | null {
    if (item.type !== "own") return null;
    const [pos] = positionFromFen(playMove(item.fen, item.played)?.fen ?? "");
    const reply = item.replySan && pos ? parseSan(pos, item.replySan) : undefined;
    const answer = reply ? describeReply(item.fen, item.played, makeUci(reply), "then") : {};
    return {
        tone: "game",
        title: `In your game you played ${item.san}`,
        titleLinks: [{ san: item.san, line: [item.played] }],
        ...answer,
        text: [answer.text, whyWrong(item, reply && makeUci(reply))].filter(Boolean).join(" "),
    };
}
