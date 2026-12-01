import { atomWithStorage, createJSONStorage } from "jotai/utils";

export type EngineRole = "hint" | "opponent" | "analysis" | "evalBar";

export type EngineDefault = {
    /** id of a local engine from engines.json, or null for "no default" */
    engineId: string | null;
    /** search budget in nodes */
    nodes: number;
};

export type EngineDefaults = Record<EngineRole, EngineDefault>;

export const MIN_NODES = 1;
export const MAX_NODES = 100_000_000;

// Initial picks refer to the Lc0 engines registered in engines.json (stable ids);
// if an engine with that id doesn't exist the default simply reads as "none".
// Maia is meant to be played at 1 node (that's what makes it human-like).
// Node counts are sized for a typical gaming PC (around a GTX 1660 Super, 6 GB).
// Lc0 BT4 is the strongest network but heavy, so analysis uses ~1,000 nodes:
// still strong, and roughly a second per move there for the background game
// review (slower on Apple Metal, ~150 nodes/s on an M5). Hints and the in-game
// eval bar use the much lighter Little Demon 2; Maia plays at 1 node, which is
// what makes it human-like. Saved settings always win over these.
export const DEFAULT_ENGINE_DEFAULTS: EngineDefaults = {
    hint: { engineId: "lc0-little-demon-2", nodes: 10_000 },
    opponent: { engineId: "lc0-maia-1100", nodes: 1 },
    analysis: { engineId: "lc0-bt4-it332", nodes: 1_000 },
    // Fast enough to keep up move by move during a game (~1 s per position).
    evalBar: { engineId: "lc0-little-demon-2", nodes: 10_000 },
};

/**
 * Fills roles missing from stored settings with the defaults. The eval bar used
 * to follow the analysis engine, so without its own setting it keeps doing that.
 */
function withDefaults(v: Partial<EngineDefaults> | null | undefined): EngineDefaults {
    const analysis = { ...DEFAULT_ENGINE_DEFAULTS.analysis, ...v?.analysis };
    return {
        hint: { ...DEFAULT_ENGINE_DEFAULTS.hint, ...v?.hint },
        opponent: { ...DEFAULT_ENGINE_DEFAULTS.opponent, ...v?.opponent },
        analysis,
        evalBar: v?.evalBar
            ? { ...DEFAULT_ENGINE_DEFAULTS.evalBar, ...v.evalBar }
            : v?.analysis
              ? { ...analysis }
              : DEFAULT_ENGINE_DEFAULTS.evalBar,
    };
}

const STORAGE_KEY = "engine-defaults";

// Stored values from older versions may lack a role; fill gaps from the defaults.
const storage = createJSONStorage<EngineDefaults>(() => localStorage);
const mergingStorage: typeof storage = {
    ...storage,
    getItem: (key, initial) => {
        return withDefaults(storage.getItem(key, initial) as EngineDefaults);
    },
};

export const engineDefaultsAtom = atomWithStorage<EngineDefaults>(
    STORAGE_KEY,
    DEFAULT_ENGINE_DEFAULTS,
    mergingStorage,
    { getOnInit: true },
);

export function clampNodes(n: number): number {
    if (!Number.isFinite(n)) return MIN_NODES;
    return Math.min(MAX_NODES, Math.max(MIN_NODES, Math.round(n)));
}

/** Synchronous read, for places that can't subscribe to the atom (atom initializers). */
export function readEngineDefaults(): EngineDefaults {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return DEFAULT_ENGINE_DEFAULTS;
        return withDefaults(JSON.parse(raw) as Partial<EngineDefaults>);
    } catch {
        return DEFAULT_ENGINE_DEFAULTS;
    }
}
