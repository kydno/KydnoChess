/**
 * How long without any input counts as having walked away.
 *
 * People do think without touching the mouse, so the time up to this limit still counts:
 * rolling back to the last input would erase real thinking, and make the visible clock jump
 * backwards. The price is that leaving the desk adds at most this much to the time.
 */
export const IDLE_LIMIT_MS = 30_000;

/**
 * A stopwatch that stops by itself when there is no input. The pause follows from the
 * timestamps, not from a timeout, so throttled background tabs and sleep can't upset it.
 */
export interface ActiveTimer {
    /** Time counted before `runningSince`. */
    countedMs: number;
    /** Start of the current run, or null while stopped. */
    runningSince: number | null;
    lastInput: number;
}

export function startTimer(countedMs: number, now: number): ActiveTimer {
    return { countedMs, runningSince: now, lastInput: now };
}

export function isTimerPaused(timer: ActiveTimer, now: number): boolean {
    return timer.runningSince === null || now - timer.lastInput >= IDLE_LIMIT_MS;
}

export function activeMs(timer: ActiveTimer, now: number): number {
    if (timer.runningSince === null) return timer.countedMs;
    const end = Math.min(now, timer.lastInput + IDLE_LIMIT_MS);
    return timer.countedMs + Math.max(0, end - timer.runningSince);
}

/** Keeps the timer going, or resumes it if it had paused. */
export function recordInput(timer: ActiveTimer, now: number): ActiveTimer {
    if (isTimerPaused(timer, now)) return startTimer(activeMs(timer, now), now);
    return { ...timer, lastInput: now };
}

/** Stops the timer until the next input. */
export function stopTimer(timer: ActiveTimer, now: number): ActiveTimer {
    return { ...timer, countedMs: activeMs(timer, now), runningSince: null };
}
