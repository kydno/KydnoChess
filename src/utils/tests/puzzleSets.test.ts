import { expect, test } from "vitest";
import { drawPuzzle, offRange, orderSets, puzzleSetName, seenIds } from "../puzzleSets";

type Drawn = { db?: string; id: number };
const row = (id: number, rating: number) => ({
    id,
    rating,
    fen: "",
    moves: "",
    rating_deviation: 0,
    popularity: 0,
    nb_plays: 0,
});
const ok = (id: number, rating: number) => ({ status: "ok" as const, data: row(id, rating) });

/** Draws `count` puzzles in a row, always from the first set in line. */
function drawMany(sets: string[], count: number, drawn: Drawn[] = []): string[] {
    const session = [...drawn];
    for (let i = 0; i < count; i++) session.push({ db: orderSets(sets, session)[0], id: i });
    return session.slice(drawn.length).map((p) => p.db!);
}

test("sets take turns, so even short sessions are balanced", () => {
    expect(drawMany(["a", "b"], 5)).toEqual(["a", "b", "a", "b", "a"]);
    expect(drawMany(["a", "b", "c"], 6)).toEqual(["a", "b", "c", "a", "b", "c"]);
});

test("a set ticked later catches up only briefly", () => {
    const old = Array.from({ length: 50 }, (_, id) => ({ db: "a", id }));
    const next = drawMany(["a", "b"], 10, old);
    expect(next.slice(0, 2)).toEqual(["b", "b"]);
    expect(next.filter((db) => db === "a")).toHaveLength(4);
});

test("puzzles from unknown or unticked sets don't affect the turns", () => {
    expect(orderSets(["a", "b"], [{}, { db: "gone" }, { db: "a" }])).toEqual(["b", "a"]);
});

test("ids are only excluded for the set they came from, or when that is unknown", () => {
    const puzzles = [{ db: "a", id: 1 }, { db: "b", id: 2 }, { id: 3 }];
    expect(seenIds("a", puzzles)).toEqual([1, 3]);
});

test("measures the distance outside a range", () => {
    expect(offRange(1050, [1000, 1100])).toBe(0);
    expect(offRange(900, [1000, 1100])).toBe(100);
    expect(offRange(1500, [1000, 1100])).toBe(400);
});

test("names a set after its file", () => {
    expect(puzzleSetName("/data/puzzles/My games.duckdb")).toBe("My games");
    expect(puzzleSetName("C:\\puzzles\\Lichess.db3")).toBe("Lichess");
});

const draw = (results: Record<string, ReturnType<typeof ok> | string>) =>
    drawPuzzle({
        sets: Object.keys(results),
        puzzles: [],
        range: [1000, 1100],
        fetch: async (set) => {
            const result = results[set];
            if (result === "throw") throw new Error("offline");
            return typeof result === "string" ? { status: "error", error: result } : result;
        },
    });

test("a slightly off-range puzzle is kept, a far one gives way to a better set", async () => {
    expect(await draw({ a: ok(1, 1300), b: ok(2, 1050) })).toMatchObject({ db: "a" });
    expect(await draw({ a: ok(1, 1301), b: ok(2, 1050) })).toMatchObject({ db: "b" });
    expect(await draw({ a: ok(1, 1900), b: ok(2, 2000) })).toMatchObject({ db: "a" });
    expect(await draw({ a: ok(1, 1900) })).toMatchObject({ db: "a" });
});

test("a failing set is skipped, and only all of them failing is an error", async () => {
    expect(await draw({ a: "No puzzles", b: ok(2, 1050) })).toMatchObject({ db: "b" });
    expect(await draw({ a: "throw", b: ok(2, 1050) })).toMatchObject({ db: "b" });
    expect(await draw({ a: "No puzzles", b: "throw" })).toEqual({ error: "a: No puzzles" });
});
