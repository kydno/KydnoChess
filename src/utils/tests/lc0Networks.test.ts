import { describe, expect, test } from "vitest";
import { DEFAULT_ENGINE_DEFAULTS, DEFAULT_OPPONENT_NODES } from "@/state/engineDefaults";
import {
    engineElo,
    findLc0Network,
    type SearchRole,
    suggestedNodes,
    weightsFileName,
} from "../lc0Networks";

const NETWORKS = "/Users/me/Library/Application Support/org.encroissant.app/engines/networks";

function lc0(id: string, weights?: unknown, elo?: number | null) {
    return {
        id,
        path: "/opt/homebrew/bin/lc0",
        elo,
        settings: [
            ...(weights === undefined ? [] : [{ name: "WeightsFile", value: weights }]),
            { name: "MultiPV", value: 1 },
        ],
    };
}

const ROLES: SearchRole[] = ["hint", "opponent", "analysis", "evalBar"];

describe("findLc0Network", () => {
    test("matches the stable engine ids", () => {
        expect(findLc0Network({ id: "lc0-bt4-it332" })?.key).toBe("bt4-it332");
        expect(findLc0Network({ id: "lc0-little-demon-2" })?.key).toBe("little-demon-2");
        expect(findLc0Network({ id: "lc0-maia-1100" })?.key).toBe("maia-1100");
    });

    test("matches by weights file name when the id is unknown", () => {
        const random = "3b1c0ad2-0000-4000-8000-000000000000";
        expect(findLc0Network(lc0(random, `${NETWORKS}/BT4-it332.pb.gz`))?.key).toBe("bt4-it332");
        expect(
            findLc0Network(
                lc0(random, "C:\\nets\\BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz"),
            )?.key,
        ).toBe("bt4-it332");
        expect(findLc0Network(lc0(random, `${NETWORKS}/LD2.pb.gz`))?.key).toBe("little-demon-2");
        expect(findLc0Network(lc0(random, "maia-1500.pb.gz"))?.key).toBe("maia-1500");
        expect(findLc0Network(lc0(random, "/x/Maia_1900.pb.gz"))?.key).toBe("maia-1900");
    });

    test("does not match other networks or engines", () => {
        expect(findLc0Network(lc0("x", "/n/BT4-1024x15x32h-swa-6147500.pb.gz"))).toBeNull();
        expect(findLc0Network(lc0("x", "/n/maia-2000.pb.gz"))).toBeNull();
        expect(findLc0Network({ id: "my-engine", settings: [] })).toBeNull();
        expect(findLc0Network({ id: null })).toBeNull();
    });

    test("ignores non-string or empty WeightsFile values", () => {
        expect(weightsFileName(lc0("x", 42))).toBeNull();
        expect(weightsFileName(lc0("x", null))).toBeNull();
        expect(weightsFileName(lc0("x", "  "))).toBeNull();
        expect(findLc0Network(lc0("x", 42))).toBeNull();
    });
});

describe("engineElo", () => {
    test("uses the known-networks table when the engine has no elo", () => {
        expect(engineElo(lc0("lc0-bt4-it332", `${NETWORKS}/BT4-it332.pb.gz`))).toBe(3600);
        expect(engineElo(lc0("lc0-little-demon-2", `${NETWORKS}/LD2.pb.gz`))).toBe(3386);
        expect(engineElo(lc0("anything", "maia-1300.pb.gz"))).toBe(1300);
    });

    test("an explicit elo wins", () => {
        expect(engineElo(lc0("lc0-bt4-it332", undefined, 3500))).toBe(3500);
        expect(engineElo({ id: "stockfish", elo: 3635 })).toBe(3635);
    });

    test("falls back to the table for missing or invalid elo", () => {
        expect(engineElo(lc0("lc0-maia-1100", undefined, null))).toBe(1100);
        expect(engineElo(lc0("lc0-maia-1100", undefined, 0))).toBe(1100);
        expect(engineElo(lc0("lc0-maia-1100", undefined, Number.NaN))).toBe(1100);
    });

    test("unknown engines have no elo", () => {
        expect(engineElo({ id: "some-other-engine" })).toBeNull();
        expect(engineElo(lc0("x", "/n/unknown-net.pb.gz"))).toBeNull();
    });
});

describe("suggestedNodes", () => {
    test("Maia is always 1 node, whatever the role", () => {
        for (const level of [1100, 1500, 1900]) {
            for (const role of ROLES) {
                expect(suggestedNodes({ id: `lc0-maia-${level}` }, role)).toBe(1);
            }
        }
    });

    test("depends on network and role", () => {
        const bt4 = { id: "lc0-bt4-it332" };
        const ld2 = { id: "lc0-little-demon-2" };
        expect(suggestedNodes(bt4, "analysis")).toBe(1_000);
        expect(suggestedNodes(bt4, "opponent")).toBe(500);
        expect(suggestedNodes(ld2, "hint")).toBe(10_000);
        expect(suggestedNodes(ld2, "opponent")).toBe(5_000);
    });

    test("no suggestion for unknown engines", () => {
        expect(suggestedNodes({ id: "some-uuid" }, "analysis")).toBeNull();
    });

    test("Stockfish (stable id) has suggestions and an Elo", () => {
        expect(suggestedNodes({ id: "stockfish" }, "analysis")).toBe(1_500_000);
        expect(suggestedNodes({ id: "stockfish" }, "evalBar")).toBe(200_000);
        expect(engineElo({ id: "stockfish" })).toBe(3635);
        expect(engineElo({ id: "stockfish", elo: 3700 })).toBe(3700);
    });

    test("the built-in engine defaults match the suggestions", () => {
        for (const role of ["hint", "analysis", "evalBar"] as const) {
            const d = DEFAULT_ENGINE_DEFAULTS[role];
            expect(d.engineId).not.toBeNull();
            expect(suggestedNodes({ id: d.engineId }, role)).toBe(d.nodes);
        }
        expect(suggestedNodes({ id: "stockfish" }, "opponent")).toBe(DEFAULT_OPPONENT_NODES);
    });
});
