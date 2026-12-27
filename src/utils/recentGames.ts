import type { createStore } from "jotai";
import type { Dispatch, SetStateAction } from "react";
import type { NormalizedGame, Score } from "@/bindings";
import { activeTabAtom, tabsAtom } from "@/state/atoms";
import {
    type RecentGame,
    linkTabToRecentGameAtom,
    upsertRecentGameAtom,
} from "@/state/recentGames";
import { getPGN } from "./chess";
import { computeReview } from "./review";
import { createTab, type Tab } from "./tabs";
import { type GameHeaders, getGameName, type TreeNode } from "./treeReducer";

type JotaiStore = ReturnType<typeof createStore>;

/** Mainline nodes from the root (index = ply). */
export function mainlineNodes(root: TreeNode): TreeNode[] {
    const out = [root];
    let n = root;
    while (n.children.length > 0) {
        n = n.children[0];
        out.push(n);
    }
    return out;
}

/** The parts of a recent-game entry that come from the board's game tree. */
export function snapshotGame(
    root: TreeNode,
    headers: GameHeaders,
): Pick<RecentGame, "pgn" | "headers" | "totalMoves" | "scoredMoves" | "scores"> {
    const review = computeReview(root);
    return {
        pgn: getPGN(root, {
            headers,
            glyphs: false,
            comments: false,
            variations: false,
            extraMarkups: false,
        }),
        headers,
        totalMoves: review.totalMoves,
        scoredMoves: review.scoredMoves,
        scores: mainlineNodes(root).map((n) => (n.score as Score | null) ?? null),
    };
}

export function recentGameTitle(g: RecentGame): string {
    return getGameName(g.headers);
}

/**
 * Opens a recent game in a new analysis tab. With `replaceTabId`, the new tab
 * takes that tab's place (e.g. the empty board or home tab you opened it from).
 */
export async function openRecentGame(store: JotaiStore, game: RecentGame, replaceTabId?: string) {
    const setTabs: Dispatch<SetStateAction<Tab[]>> = (u) => store.set(tabsAtom, u);
    const setActiveTab: Dispatch<SetStateAction<string | null>> = (u) =>
        store.set(activeTabAtom, u);

    const id = await createTab({
        tab: { name: recentGameTitle(game), type: "analysis" },
        setTabs,
        setActiveTab,
        pgn: game.pgn,
        headers: game.headers,
        gameOrigin:
            game.source === "database" && game.database && game.gameId !== undefined
                ? { kind: "database", database: game.database, gameId: game.gameId }
                : { kind: "none" },
    });

    if (game.source === "played") {
        store.set(linkTabToRecentGameAtom, id, game.key);
    }
    store.set(upsertRecentGameAtom, { key: game.key, lastOpened: Date.now() });

    replaceTab(store, replaceTabId, id);
    return id;
}

/** Puts tab `id` where `replaceTabId` was and drops the old (empty) tab. */
function replaceTab(store: JotaiStore, replaceTabId: string | undefined, id: string) {
    if (!replaceTabId || replaceTabId === id) return;
    store.set(tabsAtom, (prev) => {
        const oldIndex = prev.findIndex((t) => t.value === replaceTabId);
        const created = prev.find((t) => t.value === id);
        if (oldIndex === -1 || !created) return prev;
        const rest = prev.filter((t) => t.value !== id && t.value !== replaceTabId);
        rest.splice(Math.min(oldIndex, rest.length), 0, created);
        return rest;
    });
    sessionStorage.removeItem(replaceTabId);
    store.set(activeTabAtom, id);
}

/** Opens a game straight from a database (the analysis tab then records it as recent). */
export async function openDatabaseGame(
    store: JotaiStore,
    database: string,
    game: NormalizedGame,
    { replaceTabId, position }: { replaceTabId?: string; position?: number[] } = {},
) {
    const id = await createTab({
        tab: { name: `${game.white} - ${game.black}`, type: "analysis" },
        setTabs: (u) => store.set(tabsAtom, u),
        setActiveTab: (u) => store.set(activeTabAtom, u),
        pgn: game.moves,
        headers: game as unknown as GameHeaders,
        gameOrigin: { kind: "database", database, gameId: game.id },
        position,
    });
    replaceTab(store, replaceTabId, id);
    return id;
}
