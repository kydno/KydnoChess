import { beforeEach, describe, expect, test, vi } from "vitest";
import { ENGINE_CATALOG, localEngineCatalog, mergeEngineLists } from "@/utils/engineCatalog";
import { type Engine, isStockfishEngine, withStableStockfishId } from "@/utils/engines";

describe("localEngineCatalog", () => {
    test("Apple Silicon gets only macOS arm64 or universal builds", () => {
        const list = localEngineCatalog("macos", "aarch64", false);
        expect(list.map((e) => e.name)).toEqual(
            expect.arrayContaining([
                "Stockfish",
                "Reckless",
                "PlentyChess",
                "Stormphrax",
                "Viridithas",
                "Halogen",
                "Velvet",
                "Avalanche",
            ]),
        );
        for (const e of list) {
            expect(e.os).toBe("macos");
            expect(e.arch === undefined || e.arch === "aarch64").toBe(true);
            expect(e.downloadLink).not.toMatch(/x86|\.exe$/);
        }
    });

    test("Intel Macs don't get arm64 builds", () => {
        for (const bmi2 of [true, false]) {
            for (const e of localEngineCatalog("macos", "x86_64", bmi2)) {
                expect(e.downloadLink).not.toMatch(/arm64|aarch64|apple|neon|m1/i);
            }
        }
    });

    test("old x86 CPUs only get fallback builds", () => {
        for (const e of localEngineCatalog("windows", "x86_64", false)) {
            expect(e.downloadLink).not.toMatch(/avx2|bmi2|-v3/i);
        }
    });

    test("one build per engine, raw binaries installed under their file name", () => {
        for (const os of ["macos", "windows", "linux"]) {
            for (const arch of ["aarch64", "x86_64"]) {
                for (const bmi2 of [true, false]) {
                    const list = localEngineCatalog(os, arch, bmi2);
                    expect(new Set(list.map((e) => e.name)).size).toBe(list.length);
                    for (const e of list) {
                        expect(e.downloadLink).toMatch(
                            /^https:\/\/github\.com\/[^/]+\/[^/]+\/releases\/download\//,
                        );
                        const isArchive = /\.(zip|tar|tar\.gz)$/.test(e.downloadLink);
                        expect(isArchive || e.downloadLink.endsWith(`/${e.path}`)).toBe(true);
                    }
                }
            }
        }
    });

    test("every catalog engine has a positive Elo", () => {
        for (const e of ENGINE_CATALOG) expect(e.elo).toBeGreaterThan(0);
    });
});

describe("mergeEngineLists", () => {
    test("remote wins for the same engine, Stockfish first, then by Elo", () => {
        const remote = [
            { name: "Komodo", elo: 3479, src: "remote" },
            { name: "Stockfish", elo: 3635, src: "remote" },
        ];
        const local = [
            { name: "stockfish", elo: 3649, src: "local" },
            { name: "Reckless", elo: 3644, src: "local" },
            { name: "Akimbo", elo: 3473, src: "local" },
        ];
        const merged = mergeEngineLists(remote, local);
        expect(merged.map((e) => `${e.name}:${e.src}`)).toEqual([
            "Stockfish:remote",
            "Reckless:local",
            "Komodo:remote",
            "Akimbo:local",
        ]);
    });

    test("works with no remote list", () => {
        expect(mergeEngineLists([], [{ name: "A", elo: 1 }]).map((e) => e.name)).toEqual(["A"]);
    });
});

const local = (id: string, name: string, path = `/e/${name}`): Engine => ({
    type: "local",
    id,
    name,
    version: "1",
    path,
});

describe("withStableStockfishId", () => {
    test("renames the first Stockfish when no engine has the stable id", () => {
        const onRenamed = vi.fn<(oldId: string) => void>();
        const out = withStableStockfishId(
            [local("lc0-bt4-it332", "Lc0 BT4"), local("uuid-1", "Stockfish")],
            onRenamed,
        );
        expect(out.map((e) => e.id)).toEqual(["lc0-bt4-it332", "stockfish"]);
        expect(onRenamed).toHaveBeenCalledWith("uuid-1");
    });

    test("matches by binary name too, but not Fairy-Stockfish", () => {
        expect(isStockfishEngine(local("x", "SF", "/e/stockfish/stockfish-macos-universal"))).toBe(
            true,
        );
        expect(isStockfishEngine(local("x", "Fairy-Stockfish", "/e/fairy-stockfish"))).toBe(false);
    });

    test("is a no-op when the stable id exists or there's no Stockfish", () => {
        const a = [local("stockfish", "Stockfish"), local("uuid-2", "Stockfish 18")];
        expect(withStableStockfishId(a)).toBe(a);
        const b = [local("lc0-maia-1100", "Maia 1100")];
        expect(withStableStockfishId(b)).toBe(b);
    });
});

describe("engine defaults migration", () => {
    beforeEach(() => {
        localStorage.clear();
        vi.resetModules();
    });

    const lc0Defaults = {
        hint: { engineId: "lc0-little-demon-2", nodes: 10_000 },
        opponent: { engineId: "lc0-maia-1100", nodes: 1 },
        analysis: { engineId: "lc0-bt4-it332", nodes: 1_000 },
        evalBar: { engineId: "lc0-little-demon-2", nodes: 10_000 },
    };

    test("saved Lc0 defaults switch to Stockfish once", async () => {
        localStorage.setItem("engine-defaults", JSON.stringify(lc0Defaults));
        const m = await import("@/state/engineDefaults");
        const d = m.readEngineDefaults();
        for (const role of ["hint", "analysis", "evalBar"] as const) {
            expect(d[role]).toEqual(m.DEFAULT_ENGINE_DEFAULTS[role]);
            expect(d[role].engineId).toBe("stockfish");
        }
        // From when the opponent had a default too.
        expect(d).not.toHaveProperty("opponent");
        expect(localStorage.getItem("engine-defaults-version")).toBe("3");

        // Afterwards the user's choice wins.
        localStorage.setItem(
            "engine-defaults",
            JSON.stringify({ ...d, hint: { engineId: "lc0-maia-1100", nodes: 1 } }),
        );
        vi.resetModules();
        const again = await import("@/state/engineDefaults");
        expect(again.readEngineDefaults().hint).toEqual({
            engineId: "lc0-maia-1100",
            nodes: 1,
        });
    });

    test("a saved Play Chess engine opponent is reset once so Stockfish is pre-selected", async () => {
        const maia = { type: "local", id: "lc0-maia-1100", name: "Maia 1100", path: "/lc0" };
        localStorage.setItem("engine-defaults-version", "2");
        localStorage.setItem(
            "game-player2-settings",
            JSON.stringify({
                type: "engine",
                engine: maia,
                engineSettings: [],
                go: { t: "Nodes", c: 1 },
            }),
        );
        localStorage.setItem(
            "game-player1-settings",
            JSON.stringify({ type: "human", name: "Me" }),
        );
        await import("@/state/engineDefaults");
        expect(JSON.parse(localStorage.getItem("game-player2-settings")!)).toEqual({
            type: "engine",
            engine: null,
            go: { t: "Nodes", c: 1_000_000 },
        });
        expect(JSON.parse(localStorage.getItem("game-player1-settings")!)).toEqual({
            type: "human",
            name: "Me",
        });
        expect(localStorage.getItem("engine-defaults-version")).toBe("3");
    });

    test("fresh installs get Stockfish defaults", async () => {
        const m = await import("@/state/engineDefaults");
        expect(m.readEngineDefaults()).toEqual(m.DEFAULT_ENGINE_DEFAULTS);
        expect(localStorage.getItem("engine-defaults")).toBeNull();
    });

    test("Stockfish's old id still resolves to the stable id", async () => {
        localStorage.setItem("engine-defaults-version", "3");
        localStorage.setItem(
            "engine-defaults",
            JSON.stringify({ ...lc0Defaults, analysis: { engineId: "old-uuid", nodes: 5 } }),
        );
        const m = await import("@/state/engineDefaults");
        m.rememberLegacyStockfishId("old-uuid");
        expect(m.readEngineDefaults().analysis).toEqual({ engineId: "stockfish", nodes: 5 });
        expect(m.readEngineDefaults().hint.engineId).toBe("lc0-little-demon-2");
    });
});
