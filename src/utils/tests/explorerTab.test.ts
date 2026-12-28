import { expect, test } from "vitest";
import { type Tab, withExplorerTab } from "../tabs";

const tab = (type: Tab["type"]): Tab => ({
    name: type,
    value: type,
    type,
    gameOrigin: { kind: "none" },
});
const types = (tabs: Tab[]) => tabs.map((t) => t.type);

test("the explorer gets one tab, after the others", () => {
    const tabs = withExplorerTab([tab("puzzles"), tab("analysis")]);
    expect(types(tabs)).toEqual(["puzzles", "analysis", "databases"]);
    expect(withExplorerTab(tabs)).toBe(tabs);
});

test("it takes the place of a lone empty tab", () => {
    expect(types(withExplorerTab([tab("new")]))).toEqual(["databases"]);
    expect(types(withExplorerTab([tab("new"), tab("play")]))).toEqual(["new", "play", "databases"]);
});
