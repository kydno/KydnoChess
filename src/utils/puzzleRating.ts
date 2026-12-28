import type { Puzzle } from "./puzzles";

/**
 * Your KydnoChess puzzle rating: Glicko, with each puzzle as an opponent of its own rating.
 * Worked out from the puzzle history every time, so it always agrees with it.
 */
const START_RATING = 1200;
/** How unsure the rating is, in points: big steps at first, then smaller ones. */
const START_DEVIATION = 350;
const MIN_DEVIATION = 60;
const LOWEST_RATING = 100;
/** Solved with a hint, and no wrong move: costs less than a fail. */
const HINTED_WEIGHT = 0.5;
/** A puzzle done before says little, as you may remember it. */
const REPEAT_WEIGHT = 0.25;

const Q = Math.LN10 / 400;
const weaken = (deviation: number) => 1 / Math.sqrt(1 + (3 * (Q * deviation) ** 2) / Math.PI ** 2);

export type UserPuzzleRating = {
    rating: number;
    /** Results it is based on. */
    results: number;
};

type Result = Pick<Puzzle, "id" | "db" | "rating" | "rating_deviation" | "completion" | "hint">;

/** `puzzles` are oldest first; ones without a result are skipped. */
export function userPuzzleRating(puzzles: Result[]): UserPuzzleRating {
    let rating = START_RATING;
    let deviation = START_DEVIATION;
    let results = 0;
    const seen = new Set<string>();
    for (const puzzle of puzzles) {
        if (puzzle.completion === "incomplete" || !puzzle.rating) continue;
        results++;
        const solved = puzzle.completion === "correct";
        const g = weaken(puzzle.rating_deviation || 0);
        const expected = 1 / (1 + 10 ** ((-g * (rating - puzzle.rating)) / 400));
        const information = Q ** 2 * g ** 2 * expected * (1 - expected);

        const key = `${puzzle.db ?? ""} ${puzzle.id}`;
        const weight =
            (seen.has(key) ? REPEAT_WEIGHT : 1) * (puzzle.hint === "solved" ? HINTED_WEIGHT : 1);
        seen.add(key);

        const variance = 1 / (1 / deviation ** 2 + weight * information);
        const change = weight * Q * variance * g * ((solved ? 1 : 0) - expected);
        // Every result shows, even a very easy puzzle solved.
        rating = Math.max(
            LOWEST_RATING,
            rating + (solved ? Math.max(1, change) : Math.min(-1, change)),
        );
        deviation = Math.max(MIN_DEVIATION, Math.sqrt(variance));
    }
    return { rating: Math.round(rating), results };
}
