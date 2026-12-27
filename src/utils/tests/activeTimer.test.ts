import { expect, test } from "vitest";
import {
    activeMs,
    IDLE_LIMIT_MS,
    isTimerPaused,
    recordInput,
    startTimer,
    stopTimer,
} from "../activeTimer";

test("counts all the time while there is regular input", () => {
    let timer = startTimer(0, 1000);
    for (let now = 1000; now <= 61_000; now += 10_000) timer = recordInput(timer, now);
    expect(activeMs(timer, 65_000)).toBe(64_000);
    expect(isTimerPaused(timer, 65_000)).toBe(false);
});

test("still thinking counts up to the limit, then the timer pauses", () => {
    const timer = startTimer(0, 0);
    expect(activeMs(timer, IDLE_LIMIT_MS - 1)).toBe(IDLE_LIMIT_MS - 1);
    expect(isTimerPaused(timer, IDLE_LIMIT_MS - 1)).toBe(false);
    expect(isTimerPaused(timer, IDLE_LIMIT_MS)).toBe(true);
    expect(activeMs(timer, 3_600_000)).toBe(IDLE_LIMIT_MS);
});

test("resumes on the next input without counting the break", () => {
    const back = recordInput(startTimer(0, 0), 3_600_000);
    expect(isTimerPaused(back, 3_600_000)).toBe(false);
    expect(activeMs(back, 3_605_000)).toBe(IDLE_LIMIT_MS + 5000);
});

test("hiding the window stops it right away, and only once", () => {
    const hidden = stopTimer(startTimer(0, 0), 5000);
    expect(isTimerPaused(hidden, 5000)).toBe(true);
    expect(activeMs(stopTimer(hidden, 9000), 60_000)).toBe(5000);
    expect(activeMs(recordInput(hidden, 60_000), 62_000)).toBe(7000);
});

test("hiding the window after going idle doesn't add the idle time", () => {
    expect(activeMs(stopTimer(startTimer(0, 0), 500_000), 600_000)).toBe(IDLE_LIMIT_MS);
});

test("continues from the time stored with a puzzle", () => {
    expect(activeMs(startTimer(12_000, 100_000), 103_000)).toBe(15_000);
});
