import { expect, test } from "vitest";
import { createTreeStore } from "@/state/store/tree";
import { getPGN } from "../chess";
import { clearDrawn, keepDrawn, markDrawn } from "../drawings";

const loaded = { orig: "e4", brush: "red" } as const;
const arrow = { orig: "g1", dest: "f3", brush: "green" } as const;

function boardWithBoth() {
    const store = createTreeStore();
    store.getState().setShapes([loaded]);
    store.getState().setShapes([markDrawn(arrow)]);
    store.getState().save();
    return store;
}
const shapes = (store: ReturnType<typeof createTreeStore>) => store.getState().currentNode().shapes;

test("clears hand-drawn shapes and leaves loaded ones", () => {
    const store = boardWithBoth();
    clearDrawn(store);
    expect(shapes(store)).toEqual([loaded]);
    expect(store.getState().dirty).toBe(true);
});

test("changes nothing when there is nothing drawn", () => {
    const store = boardWithBoth();
    clearDrawn(store);
    store.getState().save();
    clearDrawn(store);
    expect(store.getState().dirty).toBe(false);
});

test("kept drawings survive clicks", () => {
    const store = boardWithBoth();
    keepDrawn(store, []);
    expect(store.getState().dirty).toBe(false);
    clearDrawn(store);
    expect(shapes(store)).toEqual([loaded, arrow]);
});

test("drawing the same arrow again removes it", () => {
    const store = boardWithBoth();
    store.getState().setShapes([markDrawn(arrow)]);
    expect(shapes(store)).toEqual([loaded]);
});

test("the mark is not saved to the PGN", () => {
    const { root, headers } = boardWithBoth().getState();
    const pgn = getPGN(root, {
        headers,
        comments: true,
        extraMarkups: true,
        glyphs: true,
        variations: true,
    });
    expect(pgn).toContain("cal");
    expect(pgn).not.toContain("drawn");
});
