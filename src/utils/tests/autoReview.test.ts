import { describe, expect, test } from "vitest";
import type { GameResult } from "@/bindings";
import { shouldReviewLoss } from "../autoReview";

const blackWins: GameResult = { type: "blackWins", reason: "checkmate" };
const whiteWins: GameResult = { type: "whiteWins", reason: "resignation" };
const draw: GameResult = { type: "draw", reason: "stalemate" };
const game = { firstTurn: "white", startPly: 0 } as const;

describe("review after a loss", () => {
    test("needs five moves of your own", () => {
        const white = (plies: number) =>
            shouldReviewLoss({ ...game, result: blackWins, player: "white", plies });
        expect([8, 9, 10].map(white)).toEqual([false, true, true]);
        const black = (plies: number) =>
            shouldReviewLoss({ ...game, result: whiteWins, player: "black", plies });
        expect([9, 10, 11].map(black)).toEqual([false, true, true]);
    });

    test("only after a loss", () => {
        for (const result of [whiteWins, draw]) {
            expect(shouldReviewLoss({ ...game, result, player: "white", plies: 60 })).toBe(false);
        }
    });

    test("moves from before the game started don't count", () => {
        const late = {
            result: blackWins,
            player: "white",
            firstTurn: "white",
            startPly: 20,
        } as const;
        expect(shouldReviewLoss({ ...late, plies: 28 })).toBe(false);
        expect(shouldReviewLoss({ ...late, plies: 29 })).toBe(true);
    });

    test("a position with Black to move", () => {
        const black = {
            result: whiteWins,
            player: "black",
            firstTurn: "black",
            startPly: 0,
        } as const;
        expect(shouldReviewLoss({ ...black, plies: 8 })).toBe(false);
        expect(shouldReviewLoss({ ...black, plies: 9 })).toBe(true);
    });
});
