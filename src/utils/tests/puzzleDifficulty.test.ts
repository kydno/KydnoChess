import { expect, test } from "vitest";
import {
    countStreak,
    medianSolveMs,
    nextRatingRange,
    type PuzzleFailure,
    type PuzzleResult,
    solveTimeMultiplier,
} from "../puzzleDifficulty";

// Three moves to find.
const puzzle = { rating: 1000, moves: ["a", "b", "c", "d", "e", "f"] };

function change(result: PuzzleResult): number {
    const [min, max] = nextRatingRange(puzzle, result);
    return (min + max) / 2 - puzzle.rating;
}
const solve = (seconds: number, streak = 0) =>
    change({ solved: true, timeSpentMs: seconds * 1000, streak });
const fail = (movesFound: number, failure: PuzzleFailure = "wrongPiece", streak = 0) =>
    change({ solved: false, failure, movesFound, streak });

test("a solve is always harder, more so when it was fast", () => {
    expect(solve(10)).toBe(120);
    expect(solve(60)).toBe(40);
    expect(solve(600)).toBe(20);
});

test("a fail is always easier, less so the more moves were found first", () => {
    expect(fail(0)).toBe(-80);
    expect(fail(1)).toBe(-64);
    expect(fail(2)).toBe(-48);
});

test("the right piece on the wrong square or a hint costs less than the wrong piece", () => {
    expect(fail(0, "solution")).toBe(-80);
    expect(fail(0, "wrongSquare")).toBe(-60);
    expect(fail(0, "hint")).toBe(-48);
});

test("streaks speed up the change, up to double and at most 200 points", () => {
    expect(solve(60, 2)).toBe(60);
    expect(solve(60, 10)).toBe(80);
    expect(fail(0, "wrongPiece", 2)).toBe(-120);
    expect(solve(1, 10)).toBe(200);
});

test("counts the streak without unfinished puzzles or the current one", () => {
    const puzzles = (["correct", "incorrect", "correct", "incomplete", "correct"] as const).map(
        (completion) => ({ completion }),
    );
    expect(countStreak(puzzles, 3, "correct")).toBe(2);
    expect(countStreak(puzzles, 3, "incorrect")).toBe(0);
    expect(countStreak(puzzles, 4, "correct")).toBe(1);
    expect(countStreak([], 0, "correct")).toBe(0);
});

test("the multiplier counts time per move and ignores untracked time", () => {
    expect(solveTimeMultiplier(20_000, 1)).toBe(1);
    expect(solveTimeMultiplier(20_000, 2)).toBe(2);
    expect(solveTimeMultiplier(0, 2)).toBe(1);
});

test("stays inside the rating slider's limits", () => {
    const failed = { solved: false, failure: "wrongPiece", movesFound: 0, streak: 0 } as const;
    const solved = { solved: true, timeSpentMs: 1000, streak: 0 } as const;
    expect(nextRatingRange({ ...puzzle, rating: 610 }, failed)).toEqual([600, 700]);
    expect(nextRatingRange({ ...puzzle, rating: 2790 }, solved)).toEqual([2700, 2800]);
});

test("a puzzle outside the wanted range doesn't yank the level", () => {
    const failed = { solved: false, failure: "wrongPiece", movesFound: 0, streak: 0 } as const;
    const solved = { solved: true, timeSpentMs: 60_000, streak: 0 } as const;
    const wantedRange: [number, number] = [1000, 1100];
    expect(nextRatingRange({ ...puzzle, rating: 1900, wantedRange }, solved)).toEqual([1090, 1190]);
    expect(nextRatingRange({ ...puzzle, rating: 700, wantedRange }, failed)).toEqual([870, 970]);
    expect(nextRatingRange({ ...puzzle, rating: 1050, wantedRange }, solved)).toEqual([1040, 1140]);
});

test("the median solve time ignores outliers, fails and untimed puzzles", () => {
    const solved = (timeSpent?: number) => ({ completion: "correct" as const, timeSpent });
    expect(medianSolveMs([])).toBe(null);
    expect(medianSolveMs([solved(), solved(0)])).toBe(null);
    expect(medianSolveMs([solved(8000), solved(900_000), solved(10_000)])).toBe(10_000);
    expect(medianSolveMs([solved(8000), solved(10_000)])).toBe(9000);
    expect(
        medianSolveMs([solved(8000), { completion: "incorrect" as const, timeSpent: 1000 }]),
    ).toBe(8000);
});
