import type { DrawShape } from "@lichess-org/chessground/draw";
import { produce } from "immer";
import type { TreeStore } from "@/state/store/tree";
import { getNodeAtPath } from "./treeReducer";

/**
 * Arrows and circles share one list per position with the ones loaded from a PGN (%cal, %csl).
 * Those drawn by hand carry this mark, so that a click can clear them and leave the loaded ones
 * alone. The mark is not written to the PGN.
 */
type DrawnShape = DrawShape & { drawn?: true };

export function markDrawn(shape: DrawShape): DrawShape {
    const drawn: DrawnShape = { ...shape, drawn: true };
    return drawn;
}

const isDrawn = (shape: DrawnShape) => shape.drawn === true;

/** Clears what was drawn by hand on the current position. */
export function clearDrawn(store: TreeStore) {
    if (!store.getState().currentNode().shapes.some(isDrawn)) return;
    store.setState(
        produce((state) => {
            const node = getNodeAtPath(state.root, state.position);
            node.shapes = node.shapes.filter((shape: DrawShape) => !isDrawn(shape));
            state.dirty = true;
        }),
    );
}

/** Makes the drawings at `path` permanent, as if they had been loaded with the game. */
export function keepDrawn(store: TreeStore, path: number[]) {
    if (!getNodeAtPath(store.getState().root, path).shapes.some(isDrawn)) return;
    store.setState(
        produce((state) => {
            for (const shape of getNodeAtPath(state.root, path).shapes as DrawnShape[]) {
                delete shape.drawn;
            }
        }),
    );
}
