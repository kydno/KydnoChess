import { parseUci } from "chessops";
import { INITIAL_FEN, makeFen } from "chessops/fen";
import { describe, expect, test } from "vitest";
import type { Score } from "@/bindings";
import { positionFromFen } from "../chessops";
import { captureGain, findMistakes, opponentThreats } from "../mistakes";
import type { EngineBest } from "../review";
import { createNode, defaultTree, type TreeNode } from "../treeReducer";

const cp = (value: number): Score => ({ value: { type: "cp", value }, wdl: null });
const mate = (value: number): Score => ({ value: { type: "mate", value }, wdl: null });

/** The mistakes in one move from `fen`, given the engine's lines before and after it. */
function judge(
    fen: string,
    played: string,
    [before, best]: [Score, string],
    [after, ...reply]: [Score, ...string[]],
) {
    const { root } = defaultTree(fen);
    root.score = before;
    const [pos] = positionFromFen(fen);
    const me = pos!.turn;
    const move = parseUci(played)!;
    pos!.play(move);
    const node: TreeNode = createNode({
        move,
        san: played,
        fen: makeFen(pos!.toSetup()),
        halfMoves: me === "white" ? 1 : 2,
    });
    node.score = after;
    root.children.push(node);
    const engineBest: Record<string, EngineBest> = { [root.fen]: { best, second: null } };
    if (reply[0]) engineBest[node.fen] = { best: reply[0], second: null };
    return findMistakes([root, node], me, { engineBest }, { [node.fen]: reply });
}

// 1. e4 e5 2. Nf3 Nc6 3. Bb5 a6: the bishop is attacked.
const RUY = "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4";

describe("findMistakes", () => {
    test("a piece that was attacked and not moved", () => {
        const [m] = judge(RUY, "b1c3", [cp(30), "b5a4"], [cp(-300), "a6b5", "c3b5"]);
        expect(m).toMatchObject({ kind: "hanging", piece: "bishop", threatened: true });
    });

    test("a piece left hanging for several moves is one mistake", () => {
        const { root } = defaultTree(RUY);
        const [pos] = positionFromFen(RUY);
        const engineBest: Record<string, EngineBest> = {};
        const lines: Record<string, string[]> = {};
        const line = [root];
        const add = (fen: string, score: Score, best: string[]) => {
            line.at(-1)!.score = score;
            engineBest[fen] = { best: best[0], second: null };
            lines[fen] = best;
        };
        add(root.fen, cp(30), ["b5a4"]);
        // Nc3 leaves the bishop, Black misses it, d3 leaves it again.
        for (const [i, [uci, score, best]] of (
            [
                ["b1c3", cp(-300), ["a6b5", "c3b5"]],
                ["g8f6", cp(30), ["b5a4"]],
                ["d2d3", cp(-300), ["a6b5", "c3b5"]],
            ] as [string, Score, string[]][]
        ).entries()) {
            const move = parseUci(uci)!;
            pos!.play(move);
            const fen = makeFen(pos!.toSetup());
            const node = createNode({ move, san: uci, fen, halfMoves: i + 1 });
            line.at(-1)!.children.push(node);
            line.push(node);
            add(fen, score, best);
        }
        const mine = findMistakes(line, "white", { engineBest }, lines);
        expect(mine.map((m) => [m.kind, m.played])).toEqual([["hanging", "b1c3"]]);
    });

    test("a piece moved to where it can be taken wasn't threatened before", () => {
        // 1. e4 d5 2. exd5 Nc6: the knight steps into the pawn.
        const fen = "rnbqkbnr/ppp1pppp/8/3P4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2";
        const [m] = judge(fen, "b8c6", [cp(50), "g8f6"], [cp(600), "d5c6", "b7c6"]);
        expect(m).toMatchObject({ kind: "hanging", piece: "knight", threatened: false });
    });

    test("nothing is named when the piece is won straight back", () => {
        // Both bishops hang: after axb5 White takes the one on h4.
        const fen = "6k1/8/p7/1B6/7b/5N2/8/4K3 w - - 0 1";
        expect(judge(fen, "e1f1", [cp(400), "f3h4"], [cp(0), "a6b5", "f3h4"])).not.toContainEqual(
            expect.objectContaining({ kind: "hanging" }),
        );
    });

    test("an even trade is no mistake to name", () => {
        const trade = judge(RUY, "b5c6", [cp(30), "b5a4"], [cp(-200), "d7c6", "f3e5"]);
        expect(trade).toEqual([]);
    });

    test("a small loss is left alone", () => {
        expect(judge(RUY, "b1c3", [cp(30), "b5a4"], [cp(10), "a6b5", "c3b5"])).toEqual([]);
    });

    test("a free piece not taken", () => {
        const fen = "4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1";
        const [m] = judge(fen, "e1d2", [cp(500), "e4d5"], [cp(-100), "d5f6"]);
        expect(m).toMatchObject({ kind: "freePiece", piece: "knight" });
    });

    test("walking into mate, and missing one", () => {
        const start = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2";
        expect(judge(start, "g2g4", [cp(-80), "e2e4"], [mate(-1), "d8h4"])[0]).toMatchObject({
            kind: "allowedMate",
            threatened: false,
        });
        const back = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1";
        expect(judge(back, "a1a2", [mate(1), "a1a8"], [cp(0), "g7g6"])[0]?.kind).toBe("missedMate");
    });

    test("a win thrown away by stalemate", () => {
        const fen = "7k/4P3/4BP2/6KP/6P1/8/8/8 w - - 0 1";
        const [m] = judge(fen, "g5g6", [mate(2), "e6f5"], [cp(0)]);
        expect(m.kind).toBe("stalemate");
    });
});

describe("opponentThreats", () => {
    test("names the piece in danger", () => {
        expect(opponentThreats(RUY)?.[0]).toMatchObject({
            type: "capture",
            move: "a6b5",
            piece: "bishop",
        });
    });

    test("nothing at the start, and no question in check", () => {
        expect(opponentThreats(INITIAL_FEN)).toEqual([]);
        expect(opponentThreats("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")).toBeNull();
    });

    test("mate comes before any capture", () => {
        const fen = "rnb1k1nr/pppp1ppp/8/2b1p3/2B1P2q/2N5/PPPP1PPP/R1BQK1NR w KQkq - 0 1";
        expect(opponentThreats(fen)?.[0]).toEqual({ type: "mate", move: "h4f2" });
    });
});

test("captureGain counts the pieces taken back", () => {
    const [pos] = positionFromFen("4k3/8/2p5/3p4/8/8/8/3RK3 w - - 0 1");
    // Rook takes a pawn guarded by a pawn: +1 -5.
    expect(captureGain(pos!, parseUci("d1d5")!)).toBe(-4);
    const [free] = positionFromFen("4k3/8/8/3p4/8/8/8/3RK3 w - - 0 1");
    expect(captureGain(free!, parseUci("d1d5")!)).toBe(1);
});
