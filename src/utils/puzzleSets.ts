import type { Puzzle as PuzzleRow } from "@/bindings";
import type { Puzzle } from "./puzzles";

/** Further than this outside the wanted range, another set gets a try. */
const MAX_OFF_RANGE = 200;

export function puzzleSetName(file: string): string {
    return (file.split(/[\\/]/).pop() ?? file).replace(/\.(duckdb|db3)$/i, "");
}

/** How far a rating lies outside a range; 0 inside it. */
export function offRange(rating: number, [min, max]: [number, number]): number {
    return Math.max(0, min - rating, rating - max);
}

/**
 * The sets in the order they should be tried for the next puzzle: least used first, then the
 * one that has waited longest.
 *
 * Only the last two rounds count. That gives strict turns, without a long run from one set to
 * make up for puzzles drawn before it was ticked or while it had nothing suitable.
 */
export function orderSets(sets: string[], puzzles: Pick<Puzzle, "db">[]): string[] {
    const drawn = puzzles.flatMap((p) => (p.db && sets.includes(p.db) ? [p.db] : []));
    const recent = drawn.slice(-2 * sets.length);
    const uses = (set: string) => recent.filter((db) => db === set).length;
    return sets.toSorted(
        (a, b) => uses(a) - uses(b) || recent.lastIndexOf(a) - recent.lastIndexOf(b),
    );
}

/** Ids from `set` already seen. Entries from before the set was recorded might be from it. */
export function seenIds(set: string, puzzles: Pick<Puzzle, "db" | "id">[]): number[] {
    return puzzles.filter((p) => !p.db || p.db === set).map((p) => p.id);
}

type Fetched = { status: "ok"; data: PuzzleRow } | { status: "error"; error: string };

/**
 * Draws the next puzzle from the set whose turn it is. Another set steps in when that one has
 * no puzzle, or only one far outside the range while the other has something closer.
 */
export async function drawPuzzle({
    sets,
    puzzles,
    range,
    fetch,
}: {
    sets: string[];
    puzzles: Pick<Puzzle, "db" | "id">[];
    range: [number, number];
    fetch: (set: string, exclude: number[]) => Promise<Fetched>;
}): Promise<{ db: string; puzzle: PuzzleRow } | { error: string }> {
    let best: { db: string; puzzle: PuzzleRow } | null = null;
    let error = "";
    for (const db of orderSets(sets, puzzles)) {
        let result: Fetched;
        try {
            result = await fetch(db, seenIds(db, puzzles));
        } catch (cause) {
            result = { status: "error", error: String(cause) };
        }
        if (result.status === "error") {
            error ||= `${puzzleSetName(db)}: ${result.error}`;
            continue;
        }
        const puzzle = result.data;
        const distance = offRange(puzzle.rating, range);
        if (distance <= MAX_OFF_RANGE) return { db, puzzle };
        if (!best || distance < offRange(best.puzzle.rating, range)) best = { db, puzzle };
    }
    return best ?? { error };
}
