import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { Puzzle } from "@/utils/puzzles";
import { usePuzzleSession } from "./usePuzzleSession";
import { type TimerReading, usePuzzleTimer } from "./usePuzzleTimer";

const puzzle = (id: number, timeSpent?: number): Puzzle => ({
  id,
  fen: "",
  moves: [],
  rating: 1000,
  rating_deviation: 0,
  popularity: 0,
  nb_plays: 0,
  completion: "incomplete",
  timeSpent,
});

let root: Root;
let readTimer: () => TimerReading | null;
let session: ReturnType<typeof usePuzzleSession>;

function Harness({ index }: { index: number }) {
  session = usePuzzleSession("tab");
  readTimer = usePuzzleTimer({
    index,
    running: session.puzzles[index]?.completion === "incomplete",
    getPuzzles: session.getPuzzles,
    updatePuzzles: session.updatePuzzles,
  });
  return null;
}

const show = (index: number) => act(async () => root.render(<Harness index={index} />));
const storedTimes = () =>
  (JSON.parse(sessionStorage.getItem("tab-puzzles")!) as Puzzle[]).map((p) => p.timeSpent);
const wait = (ms: number) => vi.advanceTimersByTime(ms);
const press = () => window.dispatchEvent(new KeyboardEvent("keydown"));

function setHidden(hidden: boolean) {
  vi.spyOn(document, "hidden", "get").mockReturnValue(hidden);
  act(() => void document.dispatchEvent(new Event("visibilitychange")));
}

beforeEach(async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.useFakeTimers({ toFake: ["Date"] });
  sessionStorage.setItem("tab-puzzles", JSON.stringify([puzzle(1, 5000), puzzle(2)]));
  root = createRoot(document.createElement("div"));
  await show(0);
});

afterEach(() => {
  act(() => root.unmount());
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
  sessionStorage.clear();
});

test("continues from the stored time, and stores it when another puzzle is shown", async () => {
  wait(2000);
  expect(readTimer()).toEqual({ ms: 7000, paused: false });
  await show(1);
  expect(readTimer()?.ms).toBe(0);
  wait(3000);
  await show(0);
  expect(storedTimes()).toEqual([7000, 3000]);
  expect(readTimer()?.ms).toBe(7000);
});

test("pauses without input and resumes on the next one", () => {
  wait(600_000);
  expect(readTimer()).toEqual({ ms: 35_000, paused: true });
  press();
  wait(1000);
  expect(readTimer()).toEqual({ ms: 36_000, paused: false });
});

test("a resting pointer doesn't count as input", () => {
  const move = () =>
    window.dispatchEvent(new MouseEvent("pointermove", { screenX: 10, screenY: 10 }));
  move();
  wait(20_000);
  move();
  wait(20_000);
  expect(readTimer()?.paused).toBe(true);
});

test("hiding the window stops the timer and stores the time", () => {
  wait(1000);
  setHidden(true);
  expect(storedTimes()[0]).toBe(6000);
  wait(600_000);
  expect(readTimer()).toEqual({ ms: 6000, paused: true });
  setHidden(false);
  expect(readTimer()).toEqual({ ms: 6000, paused: false });
});

test("stores the time when the page closes or the tab is switched", () => {
  wait(1000);
  act(() => void window.dispatchEvent(new Event("pagehide")));
  expect(storedTimes()[0]).toBe(6000);
  wait(1000);
  act(() => root.unmount());
  expect(storedTimes()[0]).toBe(7000);
});

test("leaves the final time of a finished puzzle alone", () => {
  wait(1000);
  act(() =>
    session.updatePuzzles((puzzles) =>
      puzzles.map((p, i) => (i === 0 ? { ...p, completion: "correct", timeSpent: 6000 } : p)),
    ),
  );
  wait(1000);
  expect(readTimer()).toBe(null);
  act(() => root.unmount());
  expect(storedTimes()[0]).toBe(6000);
});
