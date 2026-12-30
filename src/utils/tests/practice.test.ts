import { parseSquare } from "chessops";
import { expect, test } from "vitest";
import type { Score } from "@/bindings";
import { opponentThreats } from "../mistakes";
import { describeThreat, isThreatened, keepsPosition } from "../practice";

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
