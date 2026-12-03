import { atom } from "jotai";
import { atomWithStorage } from "jotai/utils";
import type { Score } from "@/bindings";
import type { AnalysedBy } from "@/state/preAnalysis";
import type { EngineBest } from "@/utils/review";
import type { GameHeaders } from "@/utils/treeReducer";

/**
 * Games you've played or analysed in KydnoChess, shown under "Recent games" on
 * the home screen and used for the Suggested panel. Separate from the recent
 * *files* list (PGN files), which the home screen prunes by file existence.
 *
 * Each entry keeps its own copy of the moves and the mainline evaluations, so
 * a game can be reopened (and its analysis resumed) after its tab is closed.
 */
export type RecentGame = {
    /** "db:<database path>#<game id>" or "played:<game id>" */
    key: string;
    source: "database" | "played";
    database?: string;
    gameId?: number;
    /** Mainline as a PGN (headers + moves, no variations). */
    pgn: string;
    /** Mainline SAN moves joined by spaces, to check a reopened game still matches. */
    sanLine: string;
    headers: GameHeaders;
    lastOpened: number;
    /** Mainline length in plies. */
    totalMoves: number;
    /** Mainline positions with an evaluation (from analysis / pre-analysis). */
    scoredMoves: number;
    /** Evaluation per mainline ply (index 0 = the starting position). */
    scores: (Score | null)[];
    /** Furthest mainline ply you've stepped to. */
    furthestPly: number;
    /** Engine and nodes that produced the saved evaluations, when known. */
    analysedBy?: AnalysedBy | null;
    /** "Stop analysis" was pressed: don't resume automatically when reopened. */
    analysisStopped?: boolean;
    /** The analysis' top move (and runner-up score) per mainline ply, like `scores`. */
    engineBest?: (EngineBest | null)[];
};

const MAX_RECENT_GAMES = 40;

// getOnInit: read the saved list right away. Without it the atom is [] until
// something mounts it, and a game tab saving its progress first would replace
// the whole list (and its saved analysis) with just that game.
export const recentGamesAtom = atomWithStorage<RecentGame[]>("recent-games", [], undefined, {
    getOnInit: true,
});

/** Board tab → recent-game key, for tabs whose game isn't a database game (played here). */
export const tabRecentGameAtom = atomWithStorage<Record<string, string>>(
    "recent-game-tabs",
    {},
    undefined,
    { getOnInit: true },
);

const MAX_TAB_LINKS = 60;

/** Links a board tab to a recent game, keeping only the newest links. */
export const linkTabToRecentGameAtom = atom(null, (get, set, tab: string, key: string) => {
    const rest = Object.entries(get(tabRecentGameAtom)).filter(([t]) => t !== tab);
    // Object key order is insertion order, so the oldest links are dropped first.
    set(tabRecentGameAtom, Object.fromEntries([...rest, [tab, key]].slice(-MAX_TAB_LINKS)));
});

export const dbGameKey = (database: string, gameId: number) => `db:${database}#${gameId}`;

/** Insert or update an entry (newest first), keeping the list bounded. */
export const upsertRecentGameAtom = atom(
    null,
    (get, set, entry: Partial<RecentGame> & Pick<RecentGame, "key">) => {
        const current = get(recentGamesAtom);
        const existing = current.find((g) => g.key === entry.key);
        const merged = { ...existing, ...entry } as RecentGame;
        if (!merged.source || merged.pgn === undefined || !merged.headers) return;
        const rest = current.filter((g) => g.key !== entry.key);
        set(recentGamesAtom, [merged, ...rest].slice(0, MAX_RECENT_GAMES));
    },
);

/** Update an entry in place without moving it to the top (progress updates). */
export const patchRecentGameAtom = atom(
    null,
    (get, set, key: string, patch: Partial<RecentGame>) => {
        const current = get(recentGamesAtom);
        if (!current.some((g) => g.key === key)) return;
        set(
            recentGamesAtom,
            current.map((g) => (g.key === key ? { ...g, ...patch } : g)),
        );
    },
);

export type AnalysisStatus = "new" | "partial" | "unreviewed" | "done";

/**
 * - new: nothing analysed or looked at yet
 * - partial: some moves evaluated, not all
 * - unreviewed: every move evaluated, but you haven't stepped through to the end
 * - done: evaluated and reviewed to the last move
 */
export function analysisStatus(g: RecentGame): AnalysisStatus {
    if (g.totalMoves === 0) return "new";
    if (g.scoredMoves === 0 && g.furthestPly === 0) return "new";
    if (g.scoredMoves < g.totalMoves) return "partial";
    if (g.furthestPly < g.totalMoves) return "unreviewed";
    return "done";
}
