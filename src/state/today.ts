import { atom } from "jotai";
import { atomWithStorage, createJSONStorage } from "jotai/utils";
import type { PracticeCard, ReviewedGame, ThreatAnswer } from "@/utils/today";

/** Saved lists that give up their oldest entries rather than fail when the storage is full. */
function listStorage<T>() {
    const json = createJSONStorage<T[]>(() => localStorage);
    return {
        ...json,
        setItem: (key: string, list: T[]) => {
            try {
                json.setItem(key, list);
            } catch {
                try {
                    json.setItem(key, list.slice(-Math.ceil(list.length / 2)));
                } catch {
                    // Still no room: it stays in memory until the page is closed.
                }
            }
        },
    };
}

/**
 * Games the Today section has reviewed, oldest first. Kept apart from "Recent games", which are
 * the ones you opened: reviewing in the background must not push those out.
 */
export const reviewedGamesAtom = atomWithStorage<ReviewedGame[]>(
    "today-reviewed-games",
    [],
    listStorage<ReviewedGame>(),
    { getOnInit: true },
);

/** Positions and missed puzzles to repeat, with when each is due. */
export const practiceCardsAtom = atomWithStorage<PracticeCard[]>(
    "today-practice-cards",
    [],
    listStorage<PracticeCard>(),
    { getOnInit: true },
);

export const threatAnswersAtom = atomWithStorage<ThreatAnswer[]>(
    "today-threat-answers",
    [],
    listStorage<ThreatAnswer>(),
    { getOnInit: true },
);

/** The last finished practice session. */
export const lastPracticeAtom = atomWithStorage<{ at: number; done: number; right: number } | null>(
    "today-last-practice",
    null,
    undefined,
    { getOnInit: true },
);

/** When new games were last fetched on their own (ms). */
export const lastSyncAtom = atomWithStorage<number>("today-last-sync", 0, undefined, {
    getOnInit: true,
});

/** What the background work is doing right now. */
export type TodayStatus = {
    syncing: boolean;
    /** The last fetch failed, e.g. without a connection. */
    syncFailed: boolean;
    /** Games found that still need a review; null when there are none. */
    reviewing: number | null;
};

export const todayStatusAtom = atom<TodayStatus>({
    syncing: false,
    syncFailed: false,
    reviewing: null,
});

/** Goes up when there may be new games to review. */
export const reviewRequestAtom = atom(0);
