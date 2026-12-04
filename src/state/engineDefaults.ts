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

/** Stable engine id of Stockfish in engines.json (see src/utils/engines.ts). */
export const STOCKFISH_ENGINE_ID = "stockfish";

// Every role defaults to Stockfish, which KydnoChess installs on first run
// (src/components/engines/StockfishSetup.tsx) under the stable id "stockfish".
// If no engine has that id the default simply reads as "none".
// Node budgets are sized for a laptop CPU at Stockfish's default single thread:
// Stockfish 19 searches ~1.6M nodes/s per thread on an Apple M5 (timed with
// `go nodes`), so
// - analysis / game review: 1.5M nodes, about 0.9 s and depth ~25 per move;
// - opponent: 1M nodes, about 0.6 s a move and still far stronger than any human
//   (lower it, or pick Maia/Patricia, for a gentler game);
// - hints: 300k nodes, ~0.2 s; the in-game eval bar: 200k nodes, ~0.12 s, so it
//   keeps up move by move.
// The Lc0 engines (BT4, Little Demon 2, Maia) stay selectable; their suggested
// budgets live in src/utils/lc0Networks.ts. Saved settings always win over these.
export const DEFAULT_ENGINE_DEFAULTS: EngineDefaults = {
    hint: { engineId: STOCKFISH_ENGINE_ID, nodes: 300_000 },
    opponent: { engineId: STOCKFISH_ENGINE_ID, nodes: 1_000_000 },
    analysis: { engineId: STOCKFISH_ENGINE_ID, nodes: 1_500_000 },
    evalBar: { engineId: STOCKFISH_ENGINE_ID, nodes: 200_000 },
};

const ROLES: EngineRole[] = ["hint", "opponent", "analysis", "evalBar"];

// ---- Migrations (localStorage, run once at module load, before the atom reads) ----

const STORAGE_KEY = "engine-defaults";
const VERSION_KEY = "engine-defaults-version";
/**
 * 2: Stockfish became the default for every role. Saved settings from before
 *    (pointing at Lc0 engines) are switched to Stockfish once.
 * 3: The Play Chess setup remembers its last players ("game-player1-settings",
 *    "game-player2-settings"); a saved engine player that isn't Stockfish is
 *    reset once so the picker pre-selects the opponent default (Stockfish).
 * After a step has run, the user's choices win.
 */
const CURRENT_VERSION = 3;
const PLAYER_SETTINGS_KEYS = ["game-player1-settings", "game-player2-settings"];
/** Ids Stockfish had before it got the stable id (random UUIDs from old installs). */
const LEGACY_STOCKFISH_IDS_KEY = "stockfish-legacy-ids";

function safeGet(key: string): string | null {
    try {
        return localStorage.getItem(key);
    } catch {
        return null;
    }
}

function safeSet(key: string, value: string): void {
    try {
        localStorage.setItem(key, value);
    } catch {
        // storage unavailable: nothing to migrate
    }
}

function legacyStockfishIds(): string[] {
    try {
        const v = JSON.parse(safeGet(LEGACY_STOCKFISH_IDS_KEY) ?? "[]");
        return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
    } catch {
        return [];
    }
}

/** Called when engines.json's Stockfish is moved to the stable id. */
export function rememberLegacyStockfishId(oldId: string): void {
    if (!oldId || oldId === STOCKFISH_ENGINE_ID) return;
    const ids = legacyStockfishIds();
    if (!ids.includes(oldId)) safeSet(LEGACY_STOCKFISH_IDS_KEY, JSON.stringify([...ids, oldId]));
}

/** Pure: the v1 → v2 step. Every role switches to Stockfish with its default budget. */
export function migrateToStockfishDefaults(
    _stored: Partial<EngineDefaults> | null | undefined,
): EngineDefaults {
    return {
        hint: { ...DEFAULT_ENGINE_DEFAULTS.hint },
        opponent: { ...DEFAULT_ENGINE_DEFAULTS.opponent },
        analysis: { ...DEFAULT_ENGINE_DEFAULTS.analysis },
        evalBar: { ...DEFAULT_ENGINE_DEFAULTS.evalBar },
    };
}

/**
 * Pure: the v2 → v3 step for one saved Play Chess player (JSON). Returns the new
 * JSON, or null to leave it as is. The engine is cleared so the engine picker
 * selects the opponent default once engines.json has loaded.
 */
export function migratePlayerToStockfish(raw: string | null): string | null {
    if (!raw) return null;
    try {
        const v = JSON.parse(raw);
        if (!v || v.type !== "engine" || v.engine?.id === STOCKFISH_ENGINE_ID) return null;
        const { engineSettings: _, ...rest } = v;
        return JSON.stringify({
            ...rest,
            engine: null,
            go: { t: "Nodes", c: DEFAULT_ENGINE_DEFAULTS.opponent.nodes },
        });
    } catch {
        return null;
    }
}

function runMigrations(): void {
    const version = Number.parseInt(safeGet(VERSION_KEY) ?? "1", 10) || 1;
    if (version >= CURRENT_VERSION) return;
    if (version < 2) {
        const raw = safeGet(STORAGE_KEY);
        if (raw) {
            let stored: Partial<EngineDefaults> | null = null;
            try {
                stored = JSON.parse(raw);
            } catch {
                stored = null;
            }
            safeSet(STORAGE_KEY, JSON.stringify(migrateToStockfishDefaults(stored)));
        }
    }
    if (version < 3) {
        for (const key of PLAYER_SETTINGS_KEYS) {
            const next = migratePlayerToStockfish(safeGet(key));
            if (next) safeSet(key, next);
        }
    }
    safeSet(VERSION_KEY, String(CURRENT_VERSION));
}

runMigrations();

/**
 * Fills roles missing from stored settings with the defaults. The eval bar used
 * to follow the analysis engine, so without its own setting it keeps doing that.
 */
function withDefaults(stored: Partial<EngineDefaults> | null | undefined): EngineDefaults {
    const v = mapLegacyIds(stored);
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

/** A role saved with Stockfish's old (pre-stable) id refers to "stockfish". */
function mapLegacyIds(
    v: Partial<EngineDefaults> | null | undefined,
): Partial<EngineDefaults> | null | undefined {
    if (!v) return v;
    const legacy = legacyStockfishIds();
    if (legacy.length === 0) return v;
    const out: Partial<EngineDefaults> = { ...v };
    for (const role of ROLES) {
        const d = out[role];
        if (d?.engineId && legacy.includes(d.engineId)) {
            out[role] = { ...d, engineId: STOCKFISH_ENGINE_ID };
        }
    }
    return out;
}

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
