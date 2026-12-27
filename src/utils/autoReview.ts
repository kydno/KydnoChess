import type { Color } from "chessops";
import type { GameResult } from "@/bindings";

/** Moves of your own a game needs before losing it opens its review. */
export const MIN_MOVES_FOR_REVIEW = 5;

/**
 * Whether a finished game should go straight to its review: `player` lost it, after playing at
 * least five moves in it. Moves that were on the board when the game started don't count.
 */
export function shouldReviewLoss({
    result,
    player,
    firstTurn,
    startPly,
    plies,
}: {
    result: GameResult;
    player: Color;
    /** Side to move in the position the move list starts from. */
    firstTurn: Color;
    /** Length of the move list when the game started, and when it ended. */
    startPly: number;
    plies: number;
}): boolean {
    if (result.type !== (player === "white" ? "blackWins" : "whiteWins")) return false;
    const offset = player === firstTurn ? 0 : 1;
    const movesUpTo = (ply: number) => Math.ceil(Math.max(0, ply - offset) / 2);
    return movesUpTo(plies) - movesUpTo(startPly) >= MIN_MOVES_FOR_REVIEW;
}
