import { parseUci } from "chessops";
import { expect, test } from "vitest";
import { isPlayedGame, playedGamePgn } from "../playedGames";
import { createNode, defaultTree } from "../treeReducer";

test("only finished games a person played in are kept", () => {
    expect(isPlayedGame({ result: "0-1", event: "Player vs Engine" })).toBe(true);
    expect(isPlayedGame({ result: "1/2-1/2", event: "Player Match" })).toBe(true);
    expect(isPlayedGame({ result: "*", event: "Player vs Engine" })).toBe(false);
    expect(isPlayedGame({ result: "1-0", event: "Engine Match" })).toBe(false);
});

test("a kept game has its clocks but not the eval bar's scores", () => {
    const { root, headers } = defaultTree();
    const node = (uci: string, san: string, halfMoves: number) => ({
        ...createNode({ fen: root.fen, move: parseUci(uci)!, san, halfMoves, clock: 298_000 }),
        score: { value: { type: "cp" as const, value: -30 }, wdl: null },
    });
    const first = node("f2f3", "f3", 1);
    first.children = [node("e7e5", "e5", 2), node("d7d5", "d5", 2)];
    root.children = [first];

    const pgn = playedGamePgn(root, { ...headers, white: "Player", result: "0-1" });
    expect(pgn).toContain('[White "Player"]');
    expect(pgn).toContain("1. f3 {[%clk 0:04:58] }");
    expect(pgn).toMatch(/ e5 .*0-1$/s);
    expect(pgn).not.toContain("d5");
    expect(pgn).not.toContain("%eval");
    // The game on the board is left as it was.
    expect(first.score).not.toBeNull();
    expect(first.children).toHaveLength(2);
});
