import type { ExplainFocus } from "./explainContext";
import type { ChatMessage } from "./llm";
import { mainlineNodes } from "./recentGames";
import type { TreeNode } from "./treeReducer";

/** The game an explanation is about, by its moves: tabs and files come and go. */
export type GameLine = { startFen: string; line: string };

/** A finished "Explain why" answer (plus any follow-ups). */
export type SavedExplanation = GameLine & {
    id: string;
    createdAt: number;
    focus: ExplainFocus;
    /** messages[0] is the long analysis context; it isn't shown. */
    messages: ChatMessage[];
    /** Who answered, e.g. "OpenAI · gpt-5". */
    answeredBy: string;
};

export const MAX_EXPLANATIONS = 300;
/** Local storage holds about 5M characters for the whole app. */
export const MAX_EXPLANATION_CHARS = 1_200_000;

export function gameLine(root: TreeNode): GameLine {
    return {
        startFen: root.fen,
        line: mainlineNodes(root)
            .slice(1)
            .map((n) => n.san ?? "")
            .join(" "),
    };
}

/**
 * Whether an explanation belongs to the game on the board. In the tab it was asked
 * in, the game may have got longer or shorter since.
 */
export function isAboutGame(e: GameLine, game: GameLine, sameTab: boolean): boolean {
    if (e.startFen !== game.startFen) return false;
    if (e.line === game.line) return true;
    const [short, long] =
        e.line.length < game.line.length ? [e.line, game.line] : [game.line, e.line];
    return sameTab && (short === "" || long.startsWith(`${short} `));
}

/** Whether there is an answer worth keeping. */
export const isAnswered = (messages: ChatMessage[]) => {
    const last = messages.at(-1);
    return last?.role === "assistant" && last.content.trim() !== "";
};

/** Adds or replaces an explanation. When there are too many, the oldest go. */
export function saveExplanation(
    saved: SavedExplanation[],
    explanation: SavedExplanation,
    maxChars = MAX_EXPLANATION_CHARS,
): SavedExplanation[] {
    const all = [...saved.filter((e) => e.id !== explanation.id), explanation]
        .sort((a, b) => a.createdAt - b.createdAt)
        .slice(-MAX_EXPLANATIONS);
    let chars = 0;
    const kept = all.filter((e) => e.id !== explanation.id);
    chars += JSON.stringify(explanation).length;
    let from = kept.length;
    while (from > 0) {
        chars += JSON.stringify(kept[from - 1]).length;
        if (chars > maxChars) break;
        from--;
    }
    const recent = new Set(kept.slice(from).map((e) => e.id));
    return all.filter((e) => e.id === explanation.id || recent.has(e.id));
}
