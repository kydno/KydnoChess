import { expect, test } from "vitest";
import { userPuzzleRating } from "../puzzleRating";
import type { Puzzle } from "../puzzles";

let nextId = 1;
const result = (
    rating: number,
    completion: Puzzle["completion"],
    more: Partial<Puzzle> = {},
): Parameters<typeof userPuzzleRating>[0][number] => ({
    id: nextId++,
    db: "set",
    rating,
    rating_deviation: 80,
    completion,
    ...more,
});
const settled = Array.from({ length: 60 }, (_, i) =>
    result(1000, i % 2 === 0 ? "correct" : "incorrect"),
);
const change = (...puzzles: ReturnType<typeof result>[]) =>
    userPuzzleRating([...settled, ...puzzles]).rating - userPuzzleRating(settled).rating;

test("half the puzzles at a level solved means that level", () => {
    const { rating, results } = userPuzzleRating(settled);
    expect(rating).toBeGreaterThan(960);
    expect(rating).toBeLessThan(1040);
    expect(results).toBe(60);
});

test("big steps at first, small ones later", () => {
    const first = userPuzzleRating([result(1200, "correct")]).rating - userPuzzleRating([]).rating;
    expect(first).toBeGreaterThan(100);
    expect(change(result(1000, "correct"))).toBeLessThan(20);
});

test("harder puzzles give more and cost less", () => {
    expect(change(result(1400, "correct"))).toBeGreaterThan(change(result(800, "correct")));
    expect(change(result(1400, "incorrect"))).toBeGreaterThan(change(result(800, "incorrect")));
});

test("a solve always gains and a fail always loses", () => {
    expect(change(result(200, "correct"))).toBeGreaterThanOrEqual(1);
    expect(change(result(3000, "incorrect"))).toBeLessThanOrEqual(-1);
});

test("a hinted solve costs less than a fail", () => {
    const hinted = change(result(1000, "incorrect", { hint: "solved" }));
    expect(hinted).toBeLessThan(0);
    expect(hinted).toBeGreaterThan(change(result(1000, "incorrect")));
});

test("doing the same puzzle again hardly counts", () => {
    const again = { id: settled[0].id };
    expect(change(result(1000, "correct", again))).toBeLessThan(change(result(1000, "correct")));
});

test("unfinished puzzles don't count", () => {
    expect(change(result(1000, "incomplete"))).toBe(0);
    expect(userPuzzleRating([result(1000, "incomplete")]).results).toBe(0);
});
