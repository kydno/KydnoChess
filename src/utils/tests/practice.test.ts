import { parseSquare } from "chessops";
import { expect, test } from "vitest";
import type { Score } from "@/bindings";
import { opponentThreats } from "../mistakes";
import { describeThreat, isThreatened, keepsPosition, splitMoves } from "../practice";

const cp = (value: number): Score => ({ value: { type: "cp", value }, wdl: null });
const RUY = "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4";
const MATE = "rnb1k1nr/pppp1ppp/8/2b1p3/2B1P2q/2N5/PPPP1PPP/R1BQK1NR w KQkq - 0 1";

test("a slightly worse move still counts, a piece-losing one doesn't", () => {
    expect(keepsPosition(cp(30), cp(0), "white")).toBe(true);
    expect(keepsPosition(cp(30), cp(-300), "white")).toBe(false);
    expect(keepsPosition(cp(30), cp(-300), "black")).toBe(true);
});

test("the piece in danger is the answer, and is named", () => {
    const threats = opponentThreats(RUY)!;
    expect(isThreatened(threats, parseSquare("b5")!, RUY)).toBe(true);
    expect(isThreatened(threats, parseSquare("f3")!, RUY)).toBe(false);
    expect(describeThreat(threats[0], RUY)).toBe("The pawn on a6 can take your bishop on b5.");
});

test("for a mate threat, the king or the mating square", () => {
    const threats = opponentThreats(MATE)!;
    expect(isThreatened(threats, parseSquare("e1")!, MATE)).toBe(true);
    expect(isThreatened(threats, parseSquare("f2")!, MATE)).toBe(true);
    expect(describeThreat(threats[0], MATE)).toBe("Qxf2# would be checkmate.");
});

test("moves in a text become links, in order, also when one is named twice", () => {
    const text = "Rf3 is a good move. In the game you played Rf3, and the answer was exf3.";
    const parts = splitMoves(text, [
        { san: "Rf3", line: ["f1f3"] },
        { san: "Rf3", line: ["f1f3"] },
        { san: "exf3", line: ["f1f3", "e4f3"] },
    ]);
    expect(parts.map((p) => p.text).join("")).toBe(text);
    expect(parts.filter((p) => p.line).map((p) => [p.text, p.line!.length])).toEqual([
        ["Rf3", 1],
        ["Rf3", 1],
        ["exf3", 2],
    ]);
});

test("a text without its moves stays as it is", () => {
    expect(splitMoves("Look again.", [{ san: "Rf3", line: ["f1f3"] }])).toEqual([
        { text: "Look again." },
    ]);
});
