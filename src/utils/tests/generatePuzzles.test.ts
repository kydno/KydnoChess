import { expect, test } from "vitest";
import {
    canMakePuzzles,
    databaseOwner,
    estimateSeconds,
    expectedPuzzles,
    finishTime,
    likelyPlayer,
    MAX_PUZZLE_NODES,
    MIN_PUZZLE_NODES,
    nodesHint,
    nodesToSlider,
    pickPlayer,
    playersByGames,
    playersLabel,
    positionsNeeded,
    puzzleSetFileName,
    roughDuration,
    sliderToNodes,
} from "../generatePuzzles";

const estimate = {
    games: 302,
    positions: 16_000,
    workers: 8,
    nodesPerSecond: 10_000_000,
    overheadMs: 5,
    puzzlesPerThousandPositions: 10,
};

test("time grows with puzzles and nodes until the games run out", () => {
    expect(positionsNeeded(estimate, 50)).toBe(5_000);
    expect(positionsNeeded(estimate, 1_000)).toBe(16_000);
    // 5,000 positions x (1M / 10M per second + 5 ms)
    expect(estimateSeconds(estimate, 1_000_000, 50)).toBeCloseTo(525);
    expect(estimateSeconds(estimate, 1_000_000, 1_000)).toBeCloseTo(1_680);
});

test("missing measurements don't produce nonsense", () => {
    expect(estimateSeconds({ ...estimate, nodesPerSecond: 0 }, 1_000, 10)).toBeNull();
    expect(positionsNeeded({ ...estimate, puzzlesPerThousandPositions: 0 }, 10)).toBe(16_000);
    expect(expectedPuzzles({ ...estimate, puzzlesPerThousandPositions: 0 })).toBe(0);
    expect(expectedPuzzles({ ...estimate, positions: 0 })).toBe(0);
});

test("expected puzzles are rounded to the slider step", () => {
    expect(expectedPuzzles(estimate)).toBe(160);
    expect(expectedPuzzles({ ...estimate, positions: 16_589 })).toBe(165);
    expect(expectedPuzzles({ ...estimate, positions: 40 })).toBe(1);
    expect(expectedPuzzles({ ...estimate, positions: 12_345_678 })).toBe(123_000);
});

test("the nodes slider covers its range in tidy numbers", () => {
    expect(sliderToNodes(nodesToSlider(MIN_PUZZLE_NODES))).toBe(MIN_PUZZLE_NODES);
    expect(sliderToNodes(nodesToSlider(MAX_PUZZLE_NODES))).toBe(MAX_PUZZLE_NODES);
    for (const n of [100_000, 250_000, 1_000_000]) {
        expect(sliderToNodes(nodesToSlider(n))).toBe(n);
    }
    expect(sliderToNodes(Math.round(nodesToSlider(123_456)))).toBe(120_000);
    expect(nodesHint(10_000)).toMatch(/^Quick/);
    expect(nodesHint(250_000)).toMatch(/^Balanced/);
    expect(nodesHint(5_000_000)).toMatch(/^Thorough/);
});

test("durations read naturally", () => {
    expect(roughDuration(0)).toBe("10 seconds");
    expect(roughDuration(41)).toBe("50 seconds");
    expect(roughDuration(58)).toBe("1 minute");
    expect(roughDuration(362)).toBe("6 minutes");
    expect(roughDuration(59.8 * 60)).toBe("1 hour");
    expect(roughDuration(80 * 60)).toBe("1 hour 20 minutes");
    expect(roughDuration(119 * 60)).toBe("2 hours");
    expect(roughDuration(50 * 3600)).toBe("2 days");
});

test("the finish time only shows for long runs", () => {
    const now = new Date(2026, 11, 27, 15, 0);
    expect(finishTime(300, now, "en-US")).toBeNull();
    expect(finishTime(40 * 60, now, "en-US")).toMatch(/^3:40\sPM$/);
    expect(finishTime(12 * 3600, now, "en-US")).toMatch(/^Mon.*3:00\sAM$/);
});

test("set names become safe file names", () => {
    expect(puzzleSetFileName("Ann games")).toBe("Ann games");
    expect(puzzleSetFileName(' ../a/b: "c"? ')).toBe("a b c");
    expect(puzzleSetFileName("mine.duckdb")).toBe("mine");
    expect(puzzleSetFileName("Партии")).toBe("Партии");
    expect(puzzleSetFileName("nul")).toBe("nul_");
    expect(puzzleSetFileName("  ... ")).toBe("");
});

test("Lc0 and Maia aren't offered, Stockfish-like engines are", () => {
    const lc0 = "/opt/homebrew/bin/lc0";
    expect(canMakePuzzles({ id: "lc0-maia-1100", name: "Maia 1100", path: lc0 })).toBe(false);
    expect(canMakePuzzles({ id: "x", name: "My net", path: lc0 })).toBe(false);
    expect(canMakePuzzles({ id: "stockfish", name: "Stockfish", path: "/e/stockfish" })).toBe(true);
    expect(canMakePuzzles({ id: "y", name: "Reckless", path: "C:\\e\\reckless.exe" })).toBe(true);
});

test("the likely player is you, else whoever is in most games, else nobody", () => {
    const games = ["a", "b", "c", "d", "e", "f"].map((other, i) =>
        i % 2 ? { white: "Me", black: other } : { white: other, black: "Me" },
    );
    const ranked = playersByGames(games);
    expect(ranked[0]).toEqual({ name: "Me", games: 6 });
    expect(likelyPlayer(ranked, 6, new Set())).toBe("Me");
    expect(likelyPlayer(ranked, 6, new Set(["c"]))).toBe("c");
    expect(likelyPlayer(ranked.slice(1), 6, new Set())).toBeNull();
    expect(databaseOwner("Ann Chess.com", "x.duckdb")).toBe("Ann");
    expect(databaseOwner("Games", "some_one_lichess.duckdb")).toBe("some_one");
    expect(databaseOwner("Caissabase", "caissabase.duckdb")).toBeNull();
});

test("Shift picks several players, a plain click just one", () => {
    expect(pickPlayer([], "Ann", false)).toEqual(["Ann"]);
    expect(pickPlayer(["Ann", "Bob"], "Cy", false)).toEqual(["Cy"]);
    expect(pickPlayer(["Ann"], "Bob", true)).toEqual(["Ann", "Bob"]);
    expect(pickPlayer(["Ann", "Bob"], "Ann", true)).toEqual(["Bob"]);
    expect(pickPlayer(["Ann"], "Ann", true)).toEqual(["Ann"]);
    // From "everyone", Shift starts a new selection; "everyone" always clears it.
    expect(pickPlayer([], "Ann", true)).toEqual(["Ann"]);
    expect(pickPlayer(["Ann", "Bob"], null, true)).toEqual([]);
});

test("names of picked players stay short", () => {
    expect(playersLabel(["Ann"])).toBe("Ann games");
    expect(playersLabel(["Ann", "Bob"])).toBe("Ann + Bob games");
    expect(playersLabel(["Ann", "Bob", "Cy"])).toBe("Ann + 2 others");
});

test("as many as possible takes going through every position", () => {
    const estimate = {
        games: 302,
        positions: 16_589,
        workers: 4,
        nodesPerSecond: 1_000_000,
        overheadMs: 0,
        puzzlesPerThousandPositions: 3,
    };
    expect(estimateSeconds(estimate, 100_000, Infinity)).toBeCloseTo(1658.9);
    expect(estimateSeconds(estimate, 100_000, 10)).toBeLessThan(1658.9);
});
