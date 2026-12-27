import { describe, expect, test } from "vitest";
import { isAboutGame, isAnswered, type SavedExplanation, saveExplanation } from "../explanations";

const game = (line: string, startFen = "start") => ({ startFen, line });
const saved = (id: string, createdAt: number, length = 10): SavedExplanation => ({
    ...game("e4 e5"),
    id,
    createdAt,
    focus: { label: "1. e4", cls: null, path: [0] },
    messages: [{ role: "assistant", content: "x".repeat(length) }],
    answeredBy: "OpenAI · gpt",
});
const ids = (list: SavedExplanation[]) => list.map((e) => e.id);

describe("explanations", () => {
    test("come back with the same game, in any tab", () => {
        expect(isAboutGame(game("e4 e5"), game("e4 e5"), false)).toBe(true);
        expect(isAboutGame(game("e4 e5"), game("e4 c5"), true)).toBe(false);
        expect(isAboutGame(game("e4 e5"), game("e4 e5", "other"), true)).toBe(false);
    });

    test("stay in their tab when moves are added or removed", () => {
        expect(isAboutGame(game("e4 e5"), game("e4 e5 Nf3"), true)).toBe(true);
        expect(isAboutGame(game("e4 e5 Nf3"), game("e4 e5"), true)).toBe(true);
        expect(isAboutGame(game("e4 e5"), game("e4 e5 Nf3"), false)).toBe(false);
        expect(isAboutGame(game("e4 e"), game("e4 e5"), true)).toBe(false);
    });

    test("need an answer to be kept", () => {
        expect(isAnswered([{ role: "user", content: "context" }])).toBe(false);
        expect(isAnswered([{ role: "assistant", content: " " }])).toBe(false);
        expect(isAnswered([{ role: "assistant", content: "Because" }])).toBe(true);
    });

    test("a follow-up replaces the saved one", () => {
        const list = saveExplanation([saved("a", 1), saved("b", 2)], saved("a", 1, 50));
        expect(ids(list)).toEqual(["a", "b"]);
        expect(list[0].messages[0].content).toHaveLength(50);
    });

    test("the oldest go when there's too much, never the one just added", () => {
        const list = [saved("a", 1, 400), saved("b", 2, 400), saved("c", 3, 400)];
        expect(ids(saveExplanation(list, saved("d", 4, 400), 1500))).toEqual(["c", "d"]);
        expect(ids(saveExplanation(list, saved("a", 1, 900), 1500))).toEqual(["a"]);
    });
});
