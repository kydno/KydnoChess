import { describe, expect, test } from "vitest";
import {
    MAX_PUZZLE_HISTORY,
    type PuzzleRecord,
    recordPuzzles,
    shownCount,
    withHistory,
} from "../puzzleHistory";
import { ratingRangeFromHistory } from "../puzzleDifficulty";
import type { Completion } from "../puzzles";

const record = (startedAt: number, extra: Partial<PuzzleRecord> = {}): PuzzleRecord => ({
    id: startedAt,
    startedAt,
    fen: "",
    moves: [],
    rating: 1000,
    rating_deviation: 80,
    popularity: 0,
    nb_plays: 0,
    completion: "correct",
    ...extra,
});

describe("puzzle history", () => {
    test("adds, updates in place and drops what belongs to a tab", () => {
        const history = recordPuzzles([record(1), record(3)], [record(2, { analysisTab: "x" })]);
        expect(history.map((p) => p.startedAt)).toEqual([1, 2, 3]);
        expect(history[1]).not.toHaveProperty("analysisTab");
        const updated = recordPuzzles(history, [record(1, { themes: ["mate"] })]);
        expect(updated).toHaveLength(3);
        expect(updated[0].themes).toEqual(["mate"]);
    });

    test("keeps the same puzzle done twice as two results", () => {
        expect(recordPuzzles([record(1, { id: 7 })], [record(2, { id: 7 })])).toHaveLength(2);
    });

    test("drops the oldest results when full", () => {
        const full = Array.from({ length: MAX_PUZZLE_HISTORY }, (_, i) => record(i + 1));
        const history = recordPuzzles(full, [record(MAX_PUZZLE_HISTORY + 1)]);
        expect(history).toHaveLength(MAX_PUZZLE_HISTORY);
        expect(history[0].startedAt).toBe(2);
    });

    test("a new tab shows the last result, then one per puzzle drawn in it", () => {
        const history = [record(1), record(2), record(3)];
        expect(shownCount(withHistory(history, []), [])).toBe(1);
        expect(shownCount([], [])).toBe(0);
        const session = [record(4), record(5, { completion: "incomplete" })];
        expect(shownCount(withHistory([...history, record(4)], session), session)).toBe(2);
        // Opening an old one again doesn't unfold everything since.
        const replaying = [...session, record(1, { replayed: true })];
        const all = withHistory([...history, record(4)], replaying);
        expect(all).toHaveLength(5);
        expect(shownCount(all, replaying)).toBe(2);
    });
});

describe("level from the history", () => {
    const run = (results: [number, Completion][]) =>
        ratingRangeFromHistory(results.map(([rating, completion]) => ({ rating, completion })));
    const center = (results: [number, Completion][]) => {
        const range = run(results)!;
        return (range[0] + range[1]) / 2;
    };
    const mixed = (rating: number, solved: number, failed: number): [number, Completion][] => [
        ...Array<[number, Completion]>(failed).fill([rating, "incorrect"]),
        ...Array<[number, Completion]>(solved).fill([rating, "correct"]),
    ];

    test("needs a few results", () => {
        expect(run(mixed(1000, 2, 2))).toBeNull();
    });

    test("more solves give a higher level, within reason", () => {
        const levels = [mixed(1000, 2, 8), mixed(1000, 5, 5), mixed(1000, 10, 0)].map(center);
        expect(levels).toEqual(levels.toSorted((a, b) => a - b));
        expect(levels[0]).toBeGreaterThan(650);
        expect(levels[2]).toBeLessThan(1500);
    });

    test("solving 60% keeps the level about where it is", () => {
        const results = Array.from({ length: 30 }, (_, i): [number, Completion] => [
            1100,
            i % 5 < 3 ? "correct" : "incorrect",
        ]);
        expect(Math.abs(center(results) - 1100)).toBeLessThan(60);
    });

    test("recent results count most", () => {
        const improving = [...mixed(1000, 0, 10), ...mixed(1000, 10, 0)];
        const declining = [...mixed(1000, 10, 0), ...mixed(1000, 0, 10)];
        expect(center(improving)).toBeGreaterThan(center(declining));
    });
});
