import { makeUci } from "chessops";
import type { Puzzle } from "./puzzles";
import { type TreeNode, treeIteratorMainLine } from "./treeReducer";

export const MIN_PUZZLE_RATING = 600;
export const MAX_PUZZLE_RATING = 2800;

/** Rating drop for failing on the first move. */
const FAIL_STEP = 80;
/** Rating gain for a solve at normal speed. */
const SOLVE_STEP = 40;
/** Largest rating change from a single puzzle. */
const MAX_STEP = 200;
/** Seconds per move that count as normal speed. */
const NORMAL_SECONDS_PER_MOVE = 20;
/** Share of the drop forgiven as the solver gets close to the end of the puzzle. */
const PROGRESS_CREDIT = 0.6;
/** Half the width of the rating range the next puzzle is picked from. */
const RANGE_MARGIN = 50;

/** How a puzzle was failed, and how much of the drop it costs. */
const FAILURE_WEIGHT = {
    wrongPiece: 1,
    solution: 1,
    /** Right piece, wrong square. */
    wrongSquare: 0.75,
    hint: 0.6,
};

export type PuzzleFailure = keyof typeof FAILURE_WEIGHT;

export type PuzzleResult = {
    /** Puzzles in a row with this same outcome just before this one. */
    streak: number;
} & (
    | { solved: true; timeSpentMs: number }
    | { solved: false; failure: PuzzleFailure; movesFound: number }
);

/** How many of the puzzle's moves (both sides) are on the board's main line. */
export function countPlayedMoves(root: TreeNode, moves: string[]): number {
    const nodes = treeIteratorMainLine(root);
    nodes.next();
    let played = 0;
    for (const { node } of nodes) {
        if (!node.move || makeUci(node.move) !== moves[played]) break;
        played++;
    }
    return played;
}

/** Results in a row equal to `completion`, latest first, leaving out puzzle `current`. */
export function countStreak(
    puzzles: Pick<Puzzle, "completion">[],
    current: number,
    completion: "correct" | "incorrect",
): number {
    const results = puzzles.filter((p, i) => i !== current && p.completion !== "incomplete");
    const lastOther = results.findLastIndex((p) => p.completion !== completion);
    return results.length - 1 - lastOther;
}

/**
 * Median time of the solved puzzles, or null if none were timed. Unlike an average it isn't
 * thrown off by a few huge times, such as those recorded when the timer still ran while away.
 */
export function medianSolveMs(puzzles: Pick<Puzzle, "completion" | "timeSpent">[]): number | null {
    const times = puzzles
        .flatMap((p) => (p.completion === "correct" && p.timeSpent ? [p.timeSpent] : []))
        .toSorted((a, b) => a - b);
    if (times.length === 0) return null;
    const middle = times.length / 2;
    return (times[Math.ceil(middle) - 1] + times[Math.floor(middle)]) / 2;
}

/** 3x for fast solves down to 0.5x for slow ones; 1x when the time wasn't tracked. */
export function solveTimeMultiplier(timeSpentMs: number, solverMoves: number): number {
    if (timeSpentMs <= 0) return 1;
    const secondsPerMove = timeSpentMs / 1000 / solverMoves;
    return Math.min(3, Math.max(0.5, NORMAL_SECONDS_PER_MOVE / secondsPerMove));
}

/** Results needed before the history says anything about the level. */
const MIN_HISTORY = 5;
/** Results that count, and how much less each one counts than the one after it. */
const HISTORY_LENGTH = 30;
const HISTORY_DECAY = 0.94;
/** How often puzzles at the chosen level should be solved. */
const TARGET_SOLVE_RATE = 0.6;

function rangeAround(center: number): [number, number] {
    const limited = Math.min(
        MAX_PUZZLE_RATING - RANGE_MARGIN,
        Math.max(MIN_PUZZLE_RATING + RANGE_MARGIN, Math.round(center)),
    );
    return [limited - RANGE_MARGIN, limited + RANGE_MARGIN];
}

/**
 * Rating range to start a session at, from the latest results (oldest first): the level at
 * which someone with those results would solve about 60% of the puzzles. Null with too few.
 */
export function ratingRangeFromHistory(
    history: Pick<Puzzle, "rating" | "completion">[],
): [number, number] | null {
    const results = history.filter((p) => p.completion !== "incomplete").slice(-HISTORY_LENGTH);
    if (results.length < MIN_HISTORY) return null;
    const weighted = results.map((p, i) => ({
        rating: p.rating,
        score: p.completion === "correct" ? 1 : 0,
        weight: HISTORY_DECAY ** (results.length - 1 - i),
    }));
    const total = weighted.reduce((sum, r) => sum + r.weight, 0);
    const average = weighted.reduce((sum, r) => sum + r.rating * r.weight, 0) / total;
    // An imaginary draw or two at the average level, so that a perfect (or hopeless) run gives a
    // high (or low) level instead of an endless one.
    weighted.push({ rating: average, score: 0.5, weight: 2 });

    const expected = (skill: number, rating: number) => 1 / (1 + 10 ** ((rating - skill) / 400));
    let low = 0;
    let high = 4000;
    while (high - low > 1) {
        const skill = (low + high) / 2;
        const surplus = weighted.reduce(
            (sum, r) => sum + r.weight * (r.score - expected(skill, r.rating)),
            0,
        );
        if (surplus > 0) low = skill;
        else high = skill;
    }
    return rangeAround(low - 400 * Math.log10(TARGET_SOLVE_RATE / (1 - TARGET_SOLVE_RATE)));
}

/** Rating range for the next puzzle: harder after a solve, easier after a fail. */
export function nextRatingRange(
    puzzle: Pick<Puzzle, "rating" | "moves" | "wantedRange">,
    result: PuzzleResult,
): [number, number] {
    // moves[0] is the opponent's, then the two sides alternate.
    const solverMoves = Math.max(1, Math.floor(puzzle.moves.length / 2));
    const step = result.solved
        ? SOLVE_STEP * solveTimeMultiplier(result.timeSpentMs, solverMoves)
        : -FAIL_STEP *
          FAILURE_WEIGHT[result.failure] *
          (1 - PROGRESS_CREDIT * (result.movesFound / solverMoves));
    // Streaks mean the level is off, so move faster: +25% per result, up to double.
    const change = step * Math.min(2, 1 + 0.25 * result.streak);
    const limited = Math.min(MAX_STEP, Math.max(-MAX_STEP, change));
    // A puzzle from outside the wanted range says little about the level, so it counts as one
    // at the nearest edge of that range.
    const [wantedMin, wantedMax] = puzzle.wantedRange ?? [puzzle.rating, puzzle.rating];
    const level = Math.min(wantedMax, Math.max(wantedMin, puzzle.rating));
    return rangeAround(level + limited);
}
