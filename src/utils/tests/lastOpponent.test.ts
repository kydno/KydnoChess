import { describe, expect, test } from "vitest";
import type { LocalEngine } from "../engines";
import { startingOpponent } from "../lastOpponent";

const engine = (id: string): LocalEngine => ({
    type: "local",
    id,
    name: id,
    version: "1",
    path: `/${id}`,
    settings: [{ name: "Threads", value: 1 }],
});
const stockfish = engine("stockfish");
const maia = engine("lc0-maia-1100");

describe("startingOpponent", () => {
    test("is the last one you played, set up the same way", () => {
        const settings = [{ name: "Threads", value: 4 }];
        const last = { engineId: maia.id, go: { t: "Nodes" as const, c: 1 }, settings };
        expect(startingOpponent([stockfish, maia], last)).toEqual({
            engine: maia,
            go: { t: "Nodes", c: 1 },
            engineSettings: settings,
        });
    });

    test("is the first installed engine before any game, at a budget that suits it", () => {
        expect(startingOpponent([stockfish, maia], null).engine).toBe(stockfish);
        expect(startingOpponent([stockfish, maia], null).go).toEqual({ t: "Nodes", c: 1_000_000 });
        expect(startingOpponent([maia], null).go).toEqual({ t: "Nodes", c: 1 });
    });

    test("falls back when the last one was removed", () => {
        const last = { engineId: "gone", go: { t: "Depth" as const, c: 3 } };
        const next = startingOpponent([stockfish], last);
        expect(next.engine).toBe(stockfish);
        expect(next.go).toEqual({ t: "Nodes", c: 1_000_000 });
        expect(startingOpponent([], last).engine).toBeNull();
    });
});
