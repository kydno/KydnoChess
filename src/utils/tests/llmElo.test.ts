import { expect, test } from "vitest";
import { findElo, modelKey, parseLeaderboard } from "../llmElo";

const row = (player_id: string, rating: number, games_played = 15, is_engine = false) => ({
    player_id,
    rating,
    rating_deviation: 100,
    games_played,
    is_engine,
});
const rows = parseLeaderboard([
    row("eubos", 2357, 111, true),
    row("claude-opus-5.6 (low)", 1861),
    row("claude-opus-5.6 (medium)", 1788),
    row("claude-opus-5.6 (high)", 1777),
    row("claude-haiku-4.5 (thinking)", 138, 5),
    row("claude-haiku-4.5 (no thinking)", -431, 90),
    row("gpt-5.2-chat", 700),
]);

test("the same model is recognised however a provider spells it", () => {
    for (const id of ["claude-opus-5-6", "anthropic/claude-opus-5.6:batch", "claude-opus-5.6"])
        expect(modelKey(id)).toBe("claude-opus-5-6");
    expect(modelKey("claude-haiku-4-5-20251001")).toBe("claude-haiku-4-5");
    expect(modelKey("gpt-5.2-2025-12-11")).toBe("gpt-5-2");
});

test("engines are left out", () => expect(rows).toHaveLength(6));

test("the rating is the one for the chosen effort", () => {
    expect(findElo(rows, "claude-opus-5-6", "low")).toMatchObject({
        rating: 1861,
        margin: 196,
        otherEffort: false,
    });
    expect(findElo(rows, "claude-opus-5-6", "high")?.rating).toBe(1777);
});

test("an untested effort uses the nearest tested one and says so", () => {
    expect(findElo(rows, "claude-opus-5-6", "max")).toMatchObject({
        effort: "high",
        otherEffort: true,
    });
});

test("a model without effort levels is rated without thinking", () => {
    expect(findElo(rows, "claude-haiku-4-5-20251001", null)?.rating).toBe(-431);
    expect(findElo(rows, "gpt-5.2-chat", "high")).toMatchObject({
        rating: 700,
        otherEffort: false,
    });
});

test("a model that isn't listed has no rating", () => {
    expect(findElo(rows, "claude-sonnet-5-6", "low")).toBeNull();
});
