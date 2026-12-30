import { expect, test } from "vitest";
import { isBusy } from "../backgroundReview";

const idle = {
    tabs: [
        { value: "home", type: "new" as const },
        { value: "game", type: "play" as const },
        { value: "puzzle", type: "puzzles" as const },
    ],
    activeTab: "home",
    boardVisible: true,
    isPlaying: () => false,
    isAnalysing: () => false,
    makingPuzzles: false,
};

test("reviews while you are on the home screen, even with a puzzle tab open behind it", () => {
    expect(isBusy(idle)).toBe(false);
});

test("waits for a game in any tab, on any page", () => {
    const isPlaying = (tab: string) => tab === "game";
    expect(isBusy({ ...idle, isPlaying })).toBe(true);
    expect(isBusy({ ...idle, isPlaying, boardVisible: false })).toBe(true);
});

test("waits while you are solving a puzzle, but not once you are on another page", () => {
    expect(isBusy({ ...idle, activeTab: "puzzle" })).toBe(true);
    expect(isBusy({ ...idle, activeTab: "puzzle", boardVisible: false })).toBe(false);
});

test("waits for the Game Review's analysis and for puzzle making", () => {
    expect(isBusy({ ...idle, isAnalysing: (tab) => tab === "game" })).toBe(true);
    expect(isBusy({ ...idle, makingPuzzles: true })).toBe(true);
});
