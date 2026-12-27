import { useAtomValue } from "jotai";
import { type RefObject, useEffect, useEffectEvent } from "react";
import { eraseDrawablesOnClickAtom } from "@/state/atoms";

/**
 * Calls `clear` on every left click in the window, or only on those inside `within`, unless the
 * user turned the setting off.
 *
 * It acts on the press rather than the click, before the board handles it: by the time of the
 * click a move may have been played, and the drawings would be left behind on the last position.
 */
export function useClearDrawingsOnClick(
    clear: () => void,
    within?: RefObject<HTMLElement | null>,
): void {
    const enabled = useAtomValue(eraseDrawablesOnClickAtom);

    const onMouseDown = useEffectEvent((event: MouseEvent) => {
        // With Shift or Ctrl the left button draws, like the right one.
        if (event.button !== 0 || event.shiftKey || event.ctrlKey) return;
        if (within && !within.current?.contains(event.target as Node)) return;
        clear();
    });

    useEffect(() => {
        if (!enabled) return;
        const listener = (event: MouseEvent) => onMouseDown(event);
        window.addEventListener("mousedown", listener, true);
        return () => window.removeEventListener("mousedown", listener, true);
    }, [enabled]);
}
