/**
 * Does a piece of text (an AI explanation) mention a particular move of the game?
 *
 * A move counts as mentioned when it appears with its move number ("13... dxe4",
 * "13...dxe4", "13. e4 dxe4" for Black's reply, "14. Qd4" for White), or as a
 * bare SAN ("dxe4") when that SAN occurs only once in the game, so it can't be
 * confused with another move. Check/mate signs and annotation glyphs are ignored.
 */
export type MoveRef = {
    /** SAN as stored, e.g. "Qxf2#" */
    san: string;
    /** half-move number of this move: 1 = White's first move */
    ply: number;
    /** SAN of White's move in the same move pair (for Black moves written "13. e4 dxe4") */
    whiteSanBefore?: string | null;
    /** true when this SAN appears only once in the whole game */
    uniqueInGame: boolean;
};

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const bareSan = (san: string) => san.replace(/[+#!?]+$/g, "");

/** SAN pattern: no letter/digit right before, optional +#!? after, then no letter/digit. */
const sanPattern = (san: string) => `${escape(bareSan(san))}[+#!?]*(?![A-Za-z0-9])`;

export function mentionsMove(text: string, move: MoveRef): boolean {
    if (!text || !move.san) return false;
    const n = Math.ceil(move.ply / 2);
    const white = move.ply % 2 === 1;
    const san = sanPattern(move.san);
    const num = `(?<![0-9])${n}`;

    const patterns: string[] = [];
    if (white) {
        patterns.push(`${num}\\.\\s*${san}`);
    } else {
        patterns.push(`${num}\\s*(?:\\.\\.\\.|…)\\s*${san}`);
        if (move.whiteSanBefore) {
            patterns.push(`${num}\\.\\s*${sanPattern(move.whiteSanBefore)}\\s+${san}`);
        }
    }
    if (move.uniqueInGame) {
        patterns.push(`(?<![A-Za-z0-9.…])${san}`);
    }
    return patterns.some((p) => new RegExp(p).test(text));
}
