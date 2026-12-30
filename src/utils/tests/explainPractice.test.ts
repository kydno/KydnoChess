import { expect, test } from "vitest";
import { whyGood, whyNoThreat, whySafe, whyWrong } from "@/utils/explainPractice";
import { gameEntry } from "@/utils/practice";
import type { PracticeCard } from "@/utils/today";
import { parseSquare } from "chessops";

const own = (card: object) =>
    ({ type: "own", kind: "hanging", played: "a2a3", best: "a2a4", ...card }) as PracticeCard;

const QUIET = "3r1rk1/3q2b1/1p1p3p/pNp1p1p1/PnP1P1P1/1P5P/5P1N/R2QR1K1 w - - 0 23";
const HANGING_QUEEN = "r3kb1r/pppb1ppp/5q2/4p3/Qn1pP3/2PP1N2/PP2NPPP/2KR1B1R w kq - 5 11";

test("nothing threatened: what is attacked, and what protects it", () => {
    expect(whyNoThreat(QUIET)).toBe(
        "The queen on d7 attacks your knight on b5, but your pawn on a4 protects it.",
    );
    expect(whyNoThreat("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")).toBe(
        "Black can't win a piece or give checkmate on the next move.",
    );
});

test("an attacker worth the same makes it an even trade", () => {
    expect(whyNoThreat("2kr3r/8/8/8/6b1/5N2/6PP/6K1 w - - 0 1")).toContain(
        "but your pawn on g2 takes back: an even trade.",
    );
});

test("why a piece you clicked is safe", () => {
    expect(whySafe(QUIET, parseSquare("b5"))).toContain("your pawn on a4 protects it");
    expect(whySafe(QUIET, parseSquare("a1"))).toBe("Nothing can take it.");
});

test("what a good move does", () => {
    const good = (fen: string, best: string, more = {}) =>
        whyGood(own({ fen, best, ...more }), fen, best);
    expect(good(HANGING_QUEEN, "a4b3")).toBe("It moves your queen out of danger.");
    expect(good("r3k1r1/ppp1b2p/4Rp2/6p1/8/1P6/P1P2PPP/4R1K1 b q - 3 18", "g8g7")).toBe(
        "It protects your bishop with the rook.",
    );
    expect(good("4k1n1/2B4r/p1p1p2p/6p1/r1P1N3/8/P5PP/R2K3R b - - 0 21", "h7c7")).toBe(
        "It takes the bishop on c7, and nothing can take back.",
    );
    expect(good(QUIET, "h2f1")).toBe("It doesn't win anything yet, but all your pieces stay safe.");
    // A puzzle's idea takes more than one move, so it claims nothing it can't see.
    expect(whyGood({ type: "puzzle" } as PracticeCard, QUIET, "h2f1")).toBe("");
});

test("what was wrong with the move in the game", () => {
    const pinned = own({
        fen: "rnbqkb1r/ppp2pp1/3p1n2/4p3/4P1p1/2N2N1P/PPPP1P2/R1BQKB1R w KQkq - 0 6",
        played: "h3g4",
        san: "hxg4",
        replySan: "Rxh1",
    });
    expect(whyWrong(pinned, "h8h1")).toBe(
        "Your pawn on h3 was in the way of the rook on h8. Moving it opened the line.",
    );
    expect(whyWrong(own({ fen: HANGING_QUEEN, played: "c3b4", san: "cxb4" }), "d7a4")).toBe(
        "The queen was already under attack, and cxb4 left it there.",
    );
    expect(gameEntry(pinned)?.text).toBe(
        "Black answered Rxh1 and took your rook. Your pawn on h3 was in the way of the rook on h8. Moving it opened the line.",
    );
});
