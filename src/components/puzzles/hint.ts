import type { DrawShape } from "@lichess-org/chessground/draw";
import type { SquareName } from "chessops";

/**
 * The hint shown on a puzzle. It is kept apart from the user's own drawings, so clicking those
 * away leaves the hint alone. It goes when the position changes.
 */
export interface Hint {
    /** Position the hint is for. */
    fen: string;
    from: SquareName;
    /** The arrow's end; without it only the piece is circled. */
    to?: SquareName;
}

/** What "Get a Hint" shows next: circle, then arrow, then nothing. */
export function nextHint(
    shown: Hint | null,
    fen: string,
    move: { from: SquareName; to: SquareName },
): Hint | null {
    if (shown?.fen !== fen || shown.from !== move.from) return { fen, from: move.from };
    return shown.to ? null : { fen, ...move };
}

export function hintShapes(hint: Hint | null, fen: string): DrawShape[] {
    return hint?.fen === fen ? [{ orig: hint.from, dest: hint.to, brush: "green" }] : [];
}
