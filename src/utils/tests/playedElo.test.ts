import { parseUci } from "chessops";
import { makeFen } from "chessops/fen";
import { parseSan } from "chessops/san";
import { describe, expect, test } from "vitest";
import type { Score } from "@/bindings";
import { positionFromFen } from "../chessops";
import { estimatePlayedElo, mainlineMoves, playedEloInternals, withEvals } from "../playedElo";
import { createNode, defaultTree, type TreeNode } from "../treeReducer";
import arealWiiwii from "./fixtures/arealper7on-wiiwii-sf19.json";
import arealWiiwii10k from "./fixtures/arealper7on-wiiwii-sf19-10k.json";
import henryEighth from "./fixtures/henryeighth-sf19.json";
import henryEighth10k from "./fixtures/henryeighth-sf19-10k.json";

type FixtureScore = { type: string; value: number } | null;
type Fixture = { positions: { fen: string; score: FixtureScore }[] };

const cp = (value: number): Score => ({ value: { type: "cp", value }, wdl: null });

/** A mainline from a list of moves (SAN or UCI), with an eval for every position. */
function game(moves: string[], evals: (Score | null)[], startFen?: string): TreeNode {
    const { root } = defaultTree(startFen);
    const [pos] = positionFromFen(root.fen);
    if (!pos) throw new Error("bad start");
    root.score = evals[0];
    let parent = root;
    moves.forEach((text, i) => {
        const move = parseSan(pos, text) ?? parseUci(text);
        if (!move || !pos.isLegal(move)) throw new Error(`illegal ${text}`);
        pos.play(move);
        const node = createNode({
            move,
            san: text,
            fen: makeFen(pos.toSetup()),
            halfMoves: root.halfMoves + i + 1,
        });
        node.score = evals[i + 1];
        parent.children.push(node);
        parent = node;
    });
    return root;
}

/** The moves are found by matching each position to the next one. */
function fixtureGame(fixture: Fixture): TreeNode {
    const moves = fixture.positions.slice(1).map(({ fen }, i) => {
        const [pos] = positionFromFen(fixture.positions[i].fen);
        for (const [from, dests] of pos!.allDests()) {
            for (const to of dests) {
                for (const promotion of [undefined, "queen", "knight"] as const) {
                    const next = pos!.clone();
                    if (promotion && next.board.get(from)?.role !== "pawn") continue;
                    next.play({ from, to, promotion });
                    if (makeFen(next.toSetup()) === fen) return { from, to, promotion };
                }
            }
        }
        throw new Error(`no move to ${fen}`);
    });
    const { root } = defaultTree();
    const score = (s: FixtureScore) => (s ? ({ value: s, wdl: null } as Score) : null);
    root.score = score(fixture.positions[0].score);
    let parent = root;
    moves.forEach((move, i) => {
        const { fen, score: s } = fixture.positions[i + 1];
        const node = createNode({ move, san: "", fen, halfMoves: i + 1 });
        node.score = score(s);
        parent.children.push(node);
        parent = node;
    });
    return root;
}

// 24 quiet moves each: a Ruy Lopez main line.
const RUY =
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7 Nbd2 Bb7 Bc2 Re8 Nf1 Bf8 Ng3 g6 a4 c5 d5 c4 Bg5 h6 Be3 Nc5 Qd2 h5 Bg5 Be7 Ra3 Rb8 Rea1 Bc8 axb5 axb5 Be3 Bf8".split(
        " ",
    );
const flat = RUY.map(() => cp(25));
const BLITZ = { timeControl: "300", scale: "chess.com" } as const;

describe("estimatePlayedElo", () => {
    test("moves that lose nothing score high, repeated blunders score low", () => {
        const good = game(RUY, [cp(25), ...flat]);
        // White throws the game away and Black hands it straight back.
        const wild = game(RUY, [
            cp(25),
            ...RUY.map((_, i) => cp(i < 10 ? 25 : i % 2 === 0 ? -500 : 300)),
        ]);
        for (const color of ["white", "black"] as const) {
            const best = estimatePlayedElo(good, color, BLITZ)!;
            const worst = estimatePlayedElo(wild, color, BLITZ)!;
            expect(best.elo).toBeGreaterThan(1300);
            expect(worst.elo).toBeLessThan(700);
        }
    });

    test("judges each player on their own moves", () => {
        // Only Black errs: 60 more centipawns for White after every Black move.
        const root = game(RUY, [
            cp(25),
            ...RUY.map((_, i) => cp(25 + 60 * Math.max(0, Math.floor((i + 1) / 2) - 5))),
        ]);
        const white = estimatePlayedElo(root, "white", BLITZ)!;
        const black = estimatePlayedElo(root, "black", BLITZ)!;
        expect(white.elo).toBeGreaterThan(black.elo + 100);
    });

    test("the range contains the estimate and stays on the scale", () => {
        for (const fixture of [arealWiiwii, henryEighth]) {
            for (const color of ["white", "black"] as const) {
                const e = estimatePlayedElo(fixtureGame(fixture), color, BLITZ)!;
                expect(e.low).toBeLessThan(e.elo);
                expect(e.high).toBeGreaterThan(e.elo);
                expect(e.low).toBeGreaterThanOrEqual(100);
                expect(e.high).toBeLessThanOrEqual(2600);
            }
        }
    });

    test("null when there are too few evaluated moves", () => {
        expect(estimatePlayedElo(game(RUY.slice(0, 10), flat.slice(0, 11)), "white")).toBeNull();
        expect(estimatePlayedElo(game(RUY, [null, ...RUY.map(() => null)]), "white")).toBeNull();
        expect(estimatePlayedElo(defaultTree().root, "black")).toBeNull();
        // Evals still being filled in: only the first moves are known.
        const partial = game(RUY, [cp(25), ...RUY.map((_, i) => (i < 12 ? cp(25) : null))]);
        expect(estimatePlayedElo(partial, "white")).toBeNull();
    });

    test("doesn't look at anything but the moves, evals, time control and scale", () => {
        const root = fixtureGame(henryEighth);
        const plain = estimatePlayedElo(root, "white", BLITZ);
        // Extra context a caller could pass along, ratings and result included.
        const headers = {
            ...BLITZ,
            ratings: { white: 2800, black: 2700 },
            white_elo: 2800,
            black_elo: 2700,
            result: "0-1",
        };
        expect(estimatePlayedElo(root, "white", headers)).toEqual(plain);
    });

    test("works from a custom position with Black to move", () => {
        // The same game from after 1.e4: Black moves first.
        const [pos] = positionFromFen(defaultTree().root.fen);
        pos!.play(parseSan(pos!, "e4")!);
        const start = makeFen(pos!.toSetup());
        // Black's moves cost nothing, White's cost 60 centipawns each from move 6 on.
        const evals = [
            cp(25),
            ...RUY.slice(1).map((_, i) => cp(25 - 60 * Math.max(0, Math.floor((i + 1) / 2) - 5))),
        ];
        const root = game(RUY.slice(1), evals, start);
        const white = estimatePlayedElo(root, "white", BLITZ)!;
        const black = estimatePlayedElo(root, "black", BLITZ)!;
        expect(black.elo).toBeGreaterThan(white.elo + 100);
    });

    test("answers on the chosen rating scale", () => {
        const root = fixtureGame(henryEighth);
        const on = (scale: "chess.com" | "lichess") => estimatePlayedElo(root, "white", { scale })!;
        expect(on("chess.com").scale).toBe("chess.com");
        expect(on("lichess").scale).toBe("lichess");
        // The same play is worth a higher number on Lichess.
        expect(on("lichess").elo).toBeGreaterThan(on("chess.com").elo);
    });

    test("accepts any time control header", () => {
        const root = fixtureGame(henryEighth);
        for (const timeControl of ["600", "180+2", "1/86400", "-", "?", "", null, undefined]) {
            const e = estimatePlayedElo(root, "black", { timeControl })!;
            expect(Number.isFinite(e.elo + e.low + e.high)).toBe(true);
        }
    });

    // The model is made for PLAYED_ELO_ANALYSIS (30,000 nodes). The shallow one
    // has a third of that, on games as short as 11 moves a side.
    test("a very shallow analysis stays within the usual error of a deep one", () => {
        for (const [deep, shallow] of [
            [arealWiiwii, arealWiiwii10k],
            [henryEighth, henryEighth10k],
        ]) {
            for (const color of ["white", "black"] as const) {
                const a = estimatePlayedElo(fixtureGame(deep), color, BLITZ)!;
                const b = estimatePlayedElo(fixtureGame(shallow), color, BLITZ)!;
                expect(Math.abs(a.elo - b.elo)).toBeLessThanOrEqual(300);
            }
        }
    });

    test("real chess.com games of beginners get beginner ratings", () => {
        // 652 vs 278 and 100 vs 424 on chess.com.
        for (const [fixture, timeControl] of [
            [henryEighth, "600"],
            [arealWiiwii, "600"],
        ] as const) {
            for (const color of ["white", "black"] as const) {
                const e = estimatePlayedElo(fixtureGame(fixture), color, { timeControl })!;
                expect(e.elo).toBeLessThan(1300);
            }
        }
    });
});

// Expected values from a separate implementation of the encoder and the network.
test("the larger network reads a game as it did in training", () => {
    const { playerMoves, paceOf, readBoards } = playedEloInternals;
    for (const [fixture, white, black] of [
        [henryEighth, 730.7, 931.49],
        [arealWiiwii, 898.88, 938.41],
    ] as const) {
        const root = fixtureGame(fixture);
        const read = (color: "white" | "black") =>
            readBoards(playerMoves(root, color), paceOf(300)).rating;
        expect(read("white")).toBeCloseTo(white, 1);
        expect(read("black")).toBeCloseTo(black, 1);
    }
});

test("the quick analysis replaces every eval of the main line, by position", () => {
    const root = game(["e2e4", "e7e5", "g1f3"], [20, 30, 25, 40].map(cp));
    root.children.push(root.children[0]);
    expect(mainlineMoves(root)).toEqual(["e2e4", "e7e5", "g1f3"]);
    const eval2 = root.children[0].children[0].score!;
    const line = withEvals(root, [null, eval2, null, eval2]);
    expect(line.score).toBeNull();
    expect(line.children).toHaveLength(1);
    expect(line.children[0].score).toEqual(eval2);
    expect(line.children[0].children[0].score).toBeNull();
    // The game itself keeps its evals.
    expect(root.score).not.toBeNull();
});
