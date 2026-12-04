import { makeFen } from "chessops/fen";
import { parseSan } from "chessops/san";
import { describe, expect, test } from "vitest";
import type { Score } from "@/bindings";
import { positionFromFen } from "../chessops";
import { computeReview, type EngineBest, MOVE_CLASSES, type MoveClass } from "../review";
import { createNode, defaultTree, type TreeNode } from "../treeReducer";
import fixture from "./fixtures/henryeighth-sf19.json";

// chess.com Live Chess, 2026-12-03: HenryEighth (652) – ARealPer7on (278), 1-0,
// Queen's Pawn Game: Chigorin Variation. The fixture holds what the app's
// background analysis stores for each mainline position with its default
// review settings (Stockfish 19, 1,500,000 nodes, MultiPV 2, 1 thread), so
// this test needs no engine. Regenerate with
//   node scripts/review-fixture.mjs <stockfish> 1500000 "<the SANs below>"
// The test guards the goal: accuracy within 5 and every classification count
// within 2 of chess.com's own review of the game, for both players.
type FixtureScore = { type: "cp" | "mate"; value: number } | null;
type FixturePosition = {
    ply: number;
    fen: string;
    score: FixtureScore;
    best: string | null;
    second: FixtureScore;
};
const positions = (fixture as { positions: FixturePosition[] }).positions;

const SANS =
    "d4 d5 Nf3 Nc6 e3 e6 Bd3 Nf6 O-O g5 Ne5 Nxe5 dxe5 Nd7 Bd2 Nxe5 f4 gxf4 exf4 Ng6 Nc3 d4 Na4 b5 f5 exf5 Bxf5 Bxf5 Rxf5 bxa4 Qe1+ Qe7 Qxe7+ Nxe7 Rf4 Bh6 Rxd4 Bxd2 Rxd2 Nf5 Re1+ Kf8 Re4 c5 Rxa4 Nd4 c3 Nf5 Rd5 Ne3 Rxc5 Nd1 b4 h5 h4 Re8 Kf1 Ne3+ Kf2 Ng4+ Kg3 Re3+ Kf4 a5 Rc8+ Kg7 Rxh8 Kxh8 Rxa5 Rxc3 Rxh5+ Kg7 Kxg4 Rc4+ Kf5 Rxb4 Rg5+ Kf8 h5 Rb5+ Kg4 Rb4+ Kf5 Ra4 h6 Rxa2 h7 Ra5+ Kg4 Ra4+ Kh5 Ra1 Kg4 Ke7 h8=Q".split(
        " ",
    );

const toScore = (s: FixtureScore): Score | null => (s ? { value: s, wdl: null } : null);

function gameTree(): TreeNode {
    const { root } = defaultTree();
    root.score = toScore(positions[0].score);
    const [pos] = positionFromFen(root.fen);
    if (!pos) throw new Error("bad start");
    let parent: TreeNode = root;
    SANS.forEach((san, i) => {
        const move = parseSan(pos, san);
        if (!move) throw new Error(`illegal ${san}`);
        pos.play(move);
        const node = createNode({ move, san, fen: makeFen(pos.toSetup()), halfMoves: i + 1 });
        if (node.fen !== positions[i + 1].fen) throw new Error(`fixture out of sync at ${i + 1}`);
        node.score = toScore(positions[i + 1].score);
        parent.children.push(node);
        parent = node;
    });
    return root;
}

const engineBest: Record<string, EngineBest> = {};
for (const p of positions) {
    if (p.best) engineBest[p.fen] = { best: p.best, second: toScore(p.second) };
}

// What the app computes for this game: the opening table names the positions
// up to 2...Nc6 (Chigorin Variation), and the ratings come from the headers.
const extras = { bookPlies: 4, engineBest, ratings: { white: 652, black: 278 } };

// chess.com's Game Review of this game.
const CHESSCOM: Record<"white" | "black", { accuracy: number } & Record<MoveClass, number>> = {
    white: {
        accuracy: 58.3,
        great: 6,
        book: 3,
        best: 13,
        excellent: 5,
        good: 4,
        inaccuracy: 7,
        mistake: 5,
        miss: 4,
        blunder: 0,
    },
    black: {
        accuracy: 49.4,
        great: 1,
        book: 2,
        best: 13,
        excellent: 6,
        good: 6,
        inaccuracy: 5,
        mistake: 8,
        miss: 5,
        blunder: 1,
    },
};

describe("review matches chess.com on a real game (Stockfish 19 fixture)", () => {
    const review = computeReview(gameTree(), extras);

    test("every move is classified; prints the comparison", () => {
        const total = (c: Record<string, number>) => Object.values(c).reduce((a, b) => a + b, 0);
        expect(total(review.white.counts)).toBe(48);
        expect(total(review.black.counts)).toBe(47);
        const rows = [
            ["", "ours W", "c.com W", "ours B", "c.com B"],
            [
                "accuracy",
                review.white.accuracy!.toFixed(1),
                String(CHESSCOM.white.accuracy),
                review.black.accuracy!.toFixed(1),
                String(CHESSCOM.black.accuracy),
            ],
            ...MOVE_CLASSES.map(({ key }) => [
                key,
                String(review.white.counts[key]),
                String(CHESSCOM.white[key]),
                String(review.black.counts[key]),
                String(CHESSCOM.black[key]),
            ]),
        ];
        const moves = review.points.map(
            (p) => `${Math.ceil(p.ply / 2)}${p.ply % 2 ? "." : "..."}${p.san} ${p.cls}`,
        );
        console.log(
            `${rows.map((r) => r.map((c) => c.padStart(10)).join("")).join("\n")}\n\n${moves.join("\n")}`,
        );
    });

    for (const color of ["white", "black"] as const) {
        test(`${color}: accuracy within ±5 of chess.com`, () => {
            expect(
                Math.abs(review[color].accuracy! - CHESSCOM[color].accuracy),
            ).toBeLessThanOrEqual(5);
        });
        test(`${color}: every classification count within ±2 of chess.com`, () => {
            for (const { key } of MOVE_CLASSES) {
                expect
                    .soft(Math.abs(review[color].counts[key] - CHESSCOM[color][key]), key)
                    .toBeLessThanOrEqual(2);
            }
        });
    }
});
