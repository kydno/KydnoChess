import { useCallback, useEffect, useRef } from "react";
import {
    type ActiveTimer,
    activeMs,
    isTimerPaused,
    recordInput,
    startTimer,
    stopTimer,
} from "@/utils/activeTimer";
import type { Puzzle } from "@/utils/puzzles";

const INPUT_EVENTS = ["pointermove", "pointerdown", "keydown", "wheel", "touchstart", "touchmove"];

export interface TimerReading {
    ms: number;
    paused: boolean;
}

/**
 * Times the puzzle at `index` while `running`. The puzzle's `timeSpent` is where the time is
 * kept: the timer continues from it, and writes it back whenever it stops (another puzzle, the
 * window hidden or closed, the tab switched).
 *
 * Returns a function that reads the timer, or gives null when it isn't running.
 */
export function usePuzzleTimer({
    index,
    running,
    getPuzzles,
    updatePuzzles,
}: {
    index: number;
    running: boolean;
    getPuzzles: () => Puzzle[];
    updatePuzzles: (update: (puzzles: Puzzle[]) => Puzzle[]) => void;
}): () => TimerReading | null {
    const timerRef = useRef<ActiveTimer | null>(null);

    useEffect(() => {
        const puzzle = getPuzzles()[index];
        if (!running || !puzzle) return;

        let timer = startTimer(puzzle.timeSpent ?? 0, Date.now());
        if (document.hidden) timer = stopTimer(timer, Date.now());
        timerRef.current = timer;

        const set = (next: ActiveTimer) => {
            timer = next;
            timerRef.current = next;
        };
        const save = () => {
            const timeSpent = activeMs(timer, Date.now());
            // A finished puzzle already has its final time.
            const isTimed = (p: Puzzle, i: number) =>
                i === index && p.id === puzzle.id && p.completion === "incomplete";
            if (getPuzzles().some(isTimed)) {
                updatePuzzles((puzzles) =>
                    puzzles.map((p, i) => (isTimed(p, i) ? { ...p, timeSpent } : p)),
                );
            }
        };

        let lastPointer = "";
        const onInput = (event: Event) => {
            if (event.type === "pointermove") {
                // Browsers also send moves when the page changes under a resting pointer.
                const { screenX, screenY } = event as PointerEvent;
                const pointer = `${screenX},${screenY}`;
                if (pointer === lastPointer) return;
                lastPointer = pointer;
            }
            set(recordInput(timer, Date.now()));
        };
        const onVisibilityChange = () => {
            if (document.hidden) {
                set(stopTimer(timer, Date.now()));
                save();
            } else {
                // Coming back to the window is input too.
                set(recordInput(timer, Date.now()));
            }
        };

        const options = { capture: true, passive: true };
        for (const type of INPUT_EVENTS) window.addEventListener(type, onInput, options);
        document.addEventListener("visibilitychange", onVisibilityChange);
        window.addEventListener("pagehide", save);
        return () => {
            for (const type of INPUT_EVENTS) window.removeEventListener(type, onInput, options);
            document.removeEventListener("visibilitychange", onVisibilityChange);
            window.removeEventListener("pagehide", save);
            save();
            timerRef.current = null;
        };
    }, [index, running, getPuzzles, updatePuzzles]);

    return useCallback(() => {
        const timer = timerRef.current;
        const now = Date.now();
        return timer && { ms: activeMs(timer, now), paused: isTimerPaused(timer, now) };
    }, []);
}
