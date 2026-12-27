import type { Puzzle } from "./puzzles";

/** Oldest results are dropped after this many. */
export const MAX_PUZZLE_HISTORY = 2000;

/** A puzzle with a result, as kept after its tab is closed. */
export type PuzzleRecord = Puzzle & { startedAt: number };

/** The same puzzle can come up again later, so its id alone doesn't tell two results apart. */
export function puzzleKey(puzzle: Pick<Puzzle, "id" | "startedAt">): string {
    return `${puzzle.startedAt ?? 0}-${puzzle.id}`;
}

export function isRecord(puzzle: Puzzle): puzzle is PuzzleRecord {
    return puzzle.completion !== "incomplete" && puzzle.startedAt !== undefined;
}

const byTime = (a: Puzzle, b: Puzzle) => (a.startedAt ?? 0) - (b.startedAt ?? 0);

/** The history with `records` added, or updated if they were in it. */
export function recordPuzzles(history: PuzzleRecord[], records: PuzzleRecord[]): PuzzleRecord[] {
    const byKey = new Map(history.map((p) => [puzzleKey(p), p]));
    for (const { analysisTab: _tab, replayed: _replayed, ...record } of records) {
        byKey.set(puzzleKey(record), record);
    }
    return [...byKey.values()].toSorted(byTime).slice(-MAX_PUZZLE_HISTORY);
}

/** Everything done so far plus what is open in this tab, oldest first. */
export function withHistory(history: PuzzleRecord[], session: Puzzle[]): Puzzle[] {
    const byKey = new Map<string, Puzzle>(history.map((p) => [puzzleKey(p), p]));
    for (const puzzle of session) byKey.set(puzzleKey(puzzle), puzzle);
    return [...byKey.values()].toSorted(byTime);
}

/**
 * How many of the latest puzzles to show before "+N": those since this tab's session began, or
 * just the last one in a new tab.
 */
export function shownCount(all: Puzzle[], session: Puzzle[]): number {
    const drawnHere = session.filter((p) => !p.replayed);
    if (drawnHere.length === 0) return Math.min(1, all.length);
    const start = Math.min(...drawnHere.map((p) => p.startedAt ?? 0));
    return all.filter((p) => (p.startedAt ?? 0) >= start).length;
}
