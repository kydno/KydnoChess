import { atom } from "jotai";
import { atomWithStorage, createJSONStorage } from "jotai/utils";
import {
    MAX_PUZZLE_HISTORY,
    puzzleKey,
    type PuzzleRecord,
    recordPuzzles,
} from "@/utils/puzzleHistory";

const localJson = createJSONStorage<PuzzleRecord[]>(() => localStorage);

/** Every finished puzzle, oldest first. Outlives puzzle tabs, unlike their sessions. */
export const puzzleHistoryAtom = atomWithStorage<PuzzleRecord[]>(
    "puzzle-history",
    [],
    {
        ...localJson,
        setItem: (key, records) => {
            try {
                localJson.setItem(key, records);
            } catch {
                // Storage is full: older results matter less than being able to go on.
                localJson.setItem(key, records.slice(-MAX_PUZZLE_HISTORY / 10));
            }
        },
    },
    { getOnInit: true },
);

/** Adds finished puzzles, or replaces them if they are in the history already. */
export const recordPuzzlesAtom = atom(null, (get, set, puzzles: PuzzleRecord[]) => {
    const history = get(puzzleHistoryAtom);
    const known = new Map(history.map((p) => [puzzleKey(p), p]));
    const changed = puzzles.filter((p) => known.get(puzzleKey(p)) !== p);
    if (changed.length > 0) set(puzzleHistoryAtom, recordPuzzles(history, changed));
});
