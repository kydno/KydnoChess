import type { createStore } from "jotai";
import { commands, type PuzzleGame } from "@/bindings";
import { activeTabAtom, tabsAtom } from "@/state/atoms";
import { preAnalysisRequestedFamily, preAnalysisStoppedFamily } from "@/state/preAnalysis";
import { dbGameKey, patchRecentGameAtom } from "@/state/recentGames";
import { getDatabases } from "@/utils/db";
import { openDatabaseGame } from "@/utils/recentGames";
import { unwrap } from "@/utils/unwrap";

/** Bigger databases take too long to search for a single position. */
const MAX_SEARCHED_GAMES = 500_000;

/** The game a puzzle was made from, or null if it isn't from one of your databases. */
export async function findPuzzleGame(set: string, puzzleId: number): Promise<PuzzleGame | null> {
    const databases = (await getDatabases())
        .flatMap((db) => (db.type === "success" ? [db] : []))
        .sort((a, b) => a.game_count - b.game_count);
    const searched = databases.filter((db) => db.game_count <= MAX_SEARCHED_GAMES);
    const files = (list: typeof databases) => list.map((db) => db.file);
    return unwrap(await commands.findPuzzleGame(set, puzzleId, files(databases), files(searched)));
}

/**
 * Opens the game where the puzzle starts (or goes to it, if it is open already)
 * and has it analysed, which only does what an earlier analysis hasn't.
 */
export async function openPuzzleGame(
    store: ReturnType<typeof createStore>,
    { database, game, ply }: PuzzleGame,
) {
    // After the mistake, like the puzzle.
    const position = Array<number>(ply + 1).fill(0);
    // A game whose analysis you once stopped would otherwise stay stopped.
    store.set(patchRecentGameAtom, dbGameKey(database, game.id), { analysisStopped: false });

    const open = store
        .get(tabsAtom)
        .find(
            ({ gameOrigin }) =>
                gameOrigin.kind === "database" &&
                gameOrigin.database === database &&
                gameOrigin.gameId === game.id,
        );
    if (!open) {
        const id = await openDatabaseGame(store, database, game, { position });
        store.set(preAnalysisRequestedFamily(id), true);
        return;
    }
    // Boards of tabs in the background live in the session storage.
    const saved = JSON.parse(sessionStorage.getItem(open.value) ?? "null");
    if (saved?.state) {
        saved.state.position = position;
        sessionStorage.setItem(open.value, JSON.stringify(saved));
    }
    store.set(preAnalysisStoppedFamily(open.value), false);
    store.set(preAnalysisRequestedFamily(open.value), true);
    store.set(activeTabAtom, open.value);
}
