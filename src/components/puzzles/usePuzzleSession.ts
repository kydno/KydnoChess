import { useSessionStorage } from "@mantine/hooks";
import { useSetAtom } from "jotai";
import { useCallback, useEffect, useRef } from "react";
import { recordPuzzlesAtom } from "@/state/puzzleHistory";
import { isRecord } from "@/utils/puzzleHistory";
import type { Puzzle } from "@/utils/puzzles";

/**
 * The puzzles of a tab's session. Finished ones also go into the puzzle history, which stays
 * when the tab is closed.
 *
 * Every change is computed and stored at once rather than on the next render, so time saved
 * while the page is closing or the tab is being switched isn't lost.
 */
export function usePuzzleSession(id: string) {
    const [puzzles, setPuzzles] = useSessionStorage<Puzzle[]>({
        key: `${id}-puzzles`,
        defaultValue: [],
        getInitialValueInEffect: false,
    });
    const latest = useRef(puzzles);
    const recordPuzzles = useSetAtom(recordPuzzlesAtom);

    const getPuzzles = useCallback(() => latest.current, []);
    const updatePuzzles = useCallback(
        (update: (puzzles: Puzzle[]) => Puzzle[]) => {
            const before = new Set(latest.current);
            latest.current = update(latest.current);
            setPuzzles(latest.current);
            recordPuzzles(latest.current.filter((p) => !before.has(p)).filter(isRecord));
        },
        [setPuzzles, recordPuzzles],
    );

    // Sessions from before there was a history: date their puzzles, which also records them.
    useEffect(() => {
        const session = getPuzzles();
        if (session.every((p) => p.startedAt !== undefined)) return;
        const now = Date.now();
        updatePuzzles((puzzles) =>
            puzzles.map((p, i) => ({
                ...p,
                startedAt: p.startedAt ?? now - (puzzles.length - i) * 1000,
            })),
        );
    }, [getPuzzles, updatePuzzles]);

    return { puzzles, getPuzzles, updatePuzzles };
}
