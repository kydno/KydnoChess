/**
 * Known Lc0 networks (plus Stockfish, the default engine): a representative Elo
 * for each, and the node budget we suggest per engine role (Settings → Engine
 * Defaults).
 *
 * Engines registered without an `elo` (for example the hand-made entries in
 * engines.json) are matched here by engine id or by the file name of their
 * `WeightsFile` option, so they still show a rating. Nothing here is written back
 * to engines.json: an explicit `elo` on the engine always wins.
 *
 * This module is pure (no Tauri, no jotai) so it can be unit-tested directly.
 *
 * ## Elo: sources and assumptions
 *
 * The Stockfish card in Engines → Add → Download shows one headline rating
 * (Stockfish 19: 3635, on the CCRL 40/15 scale). The numbers below are meant to be
 * read the same way: the engine's strength on a rating list, not what it reaches
 * at the small node counts used in-app. Lc0 strength depends heavily on nodes and
 * hardware, so treat these as rough guides.
 *
 * - BT4-it332 (1024x15 transformer, the net Lc0 currently sends to TCEC/CCC):
 *   ~3600, derived: we found no BT4 entry on CCRL 40/15. On the CCRL 40/2 FRC
 *   list (computerchess.org.uk/404FRC, read 2026-12-01) "Lc0 0.32.1 RTX 5050
 *   BT4-it332" is 4079 and Stockfish 19 is 4114, a 35-point gap. Applied to the
 *   Stockfish 19 card's 3635 (so the two read consistently side by side) that
 *   gives ~3600. Assumes a mid-range modern GPU; on a GTX 1660 Super at 1,000
 *   nodes per move it plays well below this.
 * - Little Demon 2 (LD2, a small 2019 net that's strong on weak hardware):
 *   3386, the "Lc0 0.21.3 wLD2 64-bit" entry on CCRL 40/15 (computerchess.org.uk/4040,
 *   read 2026-12-01). The same list also has "Lc0 0.23.2 wLD2 64-bit" at 3089;
 *   we show the stronger entry, as the Stockfish card does.
 * - Maia 1100–1900 (CSSLab, github.com/CSSLab/maia-chess): each net was trained on
 *   Lichess games of players in one 100-point rating band (maia-1100 on
 *   1100–1199, and so on) and predicts their moves at 1 node. The Elo is that
 *   band's Lichess rating by design, not a CCRL rating; searching deeper than
 *   1 node makes it stronger and less human-like.
 *
 * ## Suggested nodes per role
 *
 * Sized for a GTX 1660 Super-class GPU (these were the defaults before Stockfish
 * became the default for every role in src/state/engineDefaults.ts): BT4 searches roughly 1,000 nodes/s there and LD2
 * roughly 10,000 nodes/s, so 1,000 and 10,000 nodes are about a second per move
 * for analysis, hints and the eval bar. As an opponent the big nets are already
 * far stronger than any human, so half a second per move keeps the game quick.
 * Maia always plays at 1 node: that is what makes it human-like.
 * (On Apple Metal BT4 only manages ~150 nodes/s, so these feel slower on a Mac.)
 */

import type { EngineRole } from "@/state/engineDefaults";

/** Engine Defaults roles, plus the engine you play against. */
export type SearchRole = EngineRole | "opponent";

export type Lc0Network = {
    /** Stable key used in this table. */
    key: string;
    /** Display name. */
    name: string;
    /** Representative Elo (see the notes above). */
    elo: number;
    /** Suggested search budget in nodes for each Engine Defaults role, and for playing against. */
    nodes: Record<SearchRole, number>;
    /** Engine ids that refer to this network (the ids in engines.json). */
    ids: string[];
    /** Matches the file name (no folders, lower-cased) of the WeightsFile option. */
    weights: RegExp;
    /** Hardware the suggested node budgets are sized for (shown in a tooltip). */
    hardware: string;
};

const everyRole = (n: number): Record<SearchRole, number> => ({
    hint: n,
    opponent: n,
    analysis: n,
    evalBar: n,
});

const MAIA_LEVELS = [1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900] as const;

const GPU = "a GTX 1660 Super-class GPU";

export const LC0_NETWORKS: readonly Lc0Network[] = [
    {
        // Not an Lc0 network, but the default engine for every role, so its
        // suggested budgets live here too (matched by its stable id only). They
        // equal the ones in state/engineDefaults.ts: ~1.6M nodes/s on one thread of an Apple M5.
        // Elo: Stockfish 19 on the same CCRL 40/15 scale as the Download card.
        key: "stockfish",
        name: "Stockfish",
        elo: 3635,
        nodes: { analysis: 1_500_000, hint: 300_000, evalBar: 200_000, opponent: 1_000_000 },
        ids: ["stockfish"],
        weights: /$^/,
        hardware: "a laptop CPU (one thread)",
    },
    {
        key: "bt4-it332",
        name: "BT4-it332",
        elo: 3600,
        nodes: { analysis: 1_000, hint: 1_000, evalBar: 1_000, opponent: 500 },
        ids: ["lc0-bt4-it332"],
        // "BT4-it332.pb.gz" (renamed) or the official
        // "BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz".
        weights: /^bt4-(?:it332|1024x15x32h-swa-6147500-policytune-332)\b/,
        hardware: GPU,
    },
    {
        key: "little-demon-2",
        name: "Little Demon 2",
        elo: 3386,
        nodes: { analysis: 10_000, hint: 10_000, evalBar: 10_000, opponent: 5_000 },
        ids: ["lc0-little-demon-2", "lc0-ld2"],
        weights: /^(?:ld2|little[-_ ]?demon[-_ ]?2)\b/,
        hardware: GPU,
    },
    ...MAIA_LEVELS.map((level): Lc0Network => ({
        key: `maia-${level}`,
        name: `Maia ${level}`,
        elo: level,
        nodes: everyRole(1),
        ids: [`lc0-maia-${level}`],
        weights: new RegExp(`^maia[-_]?${level}\\b`),
        hardware: GPU,
    })),
];

/** The parts of an engine this lookup needs (a LocalEngine fits). */
export type EngineLike = {
    id?: string | null;
    elo?: number | null;
    settings?: { name: string; value: unknown }[] | null;
};

function fileName(path: string): string {
    return path.split(/[\\/]/).pop()?.toLowerCase() ?? "";
}

/** File name of the engine's WeightsFile option, lower-cased, if it has one. */
export function weightsFileName(engine: EngineLike): string | null {
    const value = engine.settings?.find((s) => s.name.toLowerCase() === "weightsfile")?.value;
    if (typeof value !== "string" || !value.trim()) return null;
    return fileName(value.trim()) || null;
}

/** The known network this engine runs: by engine id first, then by weights file. */
export function findLc0Network(engine: EngineLike): Lc0Network | null {
    const id = engine.id?.toLowerCase();
    if (id) {
        const byId = LC0_NETWORKS.find((n) => n.ids.includes(id));
        if (byId) return byId;
    }
    const weights = weightsFileName(engine);
    if (weights) {
        const byWeights = LC0_NETWORKS.find((n) => n.weights.test(weights));
        if (byWeights) return byWeights;
    }
    return null;
}

/** Elo to show for an engine: its own `elo` if set, else the known network's. */
export function engineElo(engine: EngineLike): number | null {
    if (typeof engine.elo === "number" && Number.isFinite(engine.elo) && engine.elo > 0) {
        return engine.elo;
    }
    return findLc0Network(engine)?.elo ?? null;
}

/** Suggested nodes for this engine in this role, or null if it isn't a known network. */
export function suggestedNodes(engine: EngineLike, role: SearchRole): number | null {
    return findLc0Network(engine)?.nodes[role] ?? null;
}
