import { makeFen } from "chessops/fen";
import { parseSan } from "chessops/san";
import { describe, expect, test } from "vitest";
import type { Score } from "@/bindings";
import { positionFromFen } from "../chessops";
import { computeReview } from "../review";
import { createNode, defaultTree, type TreeNode } from "../treeReducer";

// A real chess.com game (White rated 652, Black 278, 1-0) with the
// evaluations a quick Lc0 analysis stored for it (centipawns, White's view,
// index 0 = start). chess.com's own review of it: accuracy 58.3 / 49.4,
// blunders 0 / 1, great moves 6 / 1, misses 4 / 5.
const SANS =
    "d4 d5 Nf3 Nc6 e3 e6 Bd3 Nf6 O-O g5 Ne5 Nxe5 dxe5 Nd7 Bd2 Nxe5 f4 gxf4 exf4 Ng6 Nc3 d4 Na4 b5 f5 exf5 Bxf5 Bxf5 Rxf5 bxa4 Qe1+ Qe7 Qxe7+ Nxe7 Rf4 Bh6 Rxd4 Bxd2 Rxd2 Nf5 Re1+ Kf8 Re4 c5 Rxa4 Nd4 c3 Nf5 Rd5 Ne3 Rxc5 Nd1 b4 h5 h4 Re8 Kf1 Ne3+ Kf2 Ng4+ Kg3 Re3+ Kf4 a5 Rc8+ Kg7 Rxh8 Kxh8 Rxa5 Rxc3 Rxh5+ Kg7 Kxg4 Rc4+ Kf5 Rxb4 Rg5+ Kf8 h5 Rb5+ Kg4 Rb4+ Kf5 Ra4 h6 Rxa2 h7 Ra5+ Kg4 Ra4+ Kh5 Ra1 Kg4 Ke7 h8=Q".split(
        " ",
    );
const SCORES = [
    29, 21, 25, 16, 46, 34, 53, 43, 41, 31, 118, 78, 92, 74, 92, 30, 40, -92, -26, -143, -24, -62,
    126, -73, 137, 63, 382, -27, 97, 92, 91, -436, -165, -667, -565, -653, -502, -492, -537, -505,
    -491, -470, -463, -494, -300, -436, -413, -413, -132, -211, -163, -345, 70, -217, -130, -159,
    -52, -348, -202, -200, -190, -191, -96, -131, 175, 43, 370, 325, 333, 349, 471, 481, 459, 432,
    413, 178, 306, 313, 447, 26, 352, 115, 411, 70, 59, 63, 335, 328, 309, 22, 932, 1000, 1113, 649,
    938, 958,
];

const cp = (value: number): Score => ({ value: { type: "cp", value }, wdl: null });

function gameTree(sans: string[], scores: (number | null)[]): TreeNode {
    const { root } = defaultTree();
    root.score = scores[0] == null ? null : cp(scores[0]);
    const [pos] = positionFromFen(root.fen);
    if (!pos) throw new Error("bad start");
    let parent: TreeNode = root;
    sans.forEach((san, i) => {
        const move = parseSan(pos, san);
        if (!move) throw new Error(`illegal ${san}`);
        pos.play(move);
        const node = createNode({ move, san, fen: makeFen(pos.toSetup()), halfMoves: i + 1 });
        const s = scores[i + 1];
        node.score = s == null ? null : cp(s);
        parent.children.push(node);
        parent = node;
    });
    return root;
}

describe("review of a low-rated chess.com game", () => {
    const extras = { bookPlies: 4, ratings: { white: 652, black: 278 } };

    test("classifications are in chess.com's ballpark", () => {
        const review = computeReview(gameTree(SANS, SCORES), extras);
        const { white, black } = review;
        // Rating-aware expected points: swings in a sharp, low-rated game are
        // mostly mistakes and misses, not a pile of blunders. (These evals come
        // without the engine's replies, so the "must lose material" test for
        // Blunder can't run here; reviewChesscom.test.ts covers that.)
        expect(white.counts.blunder).toBeLessThanOrEqual(4);
        expect(black.counts.blunder).toBeLessThanOrEqual(2);
        // Punishing the opponent's errors earns Great moves.
        expect(white.counts.great).toBeGreaterThan(0);
        expect(white.counts.miss + black.counts.miss).toBeGreaterThan(4);
        // Every move is counted once, mainline only.
        const total = (c: Record<string, number>) => Object.values(c).reduce((a, b) => a + b, 0);
        expect(total(white.counts)).toBe(48);
        expect(total(black.counts)).toBe(47);
    });

    test("accuracy uses a harsher game formula, not a plain mean", () => {
        const review = computeReview(gameTree(SANS, SCORES), extras);
        // chess.com: 58.3 / 49.4 (these quick Lc0 evals are noisier than the
        // Stockfish fixture in reviewChesscom.test.ts, which matches within 5).
        expect(review.white.accuracy!).toBeGreaterThan(45);
        expect(review.white.accuracy!).toBeLessThan(65);
        expect(review.black.accuracy!).toBeGreaterThan(38);
        expect(review.black.accuracy!).toBeLessThan(review.white.accuracy!);
        // Ratings only affect the classifications, not accuracy.
        const unrated = computeReview(gameTree(SANS, SCORES), { bookPlies: 4 });
        expect(unrated.white.accuracy).toBeCloseTo(review.white.accuracy!, 6);
    });

    test("side variations are ignored", () => {
        const root = gameTree(SANS, SCORES);
        // 27. Rd4 instead of 27. b4, as a variation after 26...Nd1.
        let n = root;
        for (let i = 0; i < 52; i++) n = n.children[0];
        const side = gameTree(
            [...SANS.slice(0, 52), "Rd4", "Nxb2"],
            [...SCORES.slice(0, 53), -900, 900],
        );
        let s = side;
        for (let i = 0; i < 53; i++) s = s.children[0];
        n.children.push(s);
        const withSide = computeReview(root, extras);
        const plain = computeReview(gameTree(SANS, SCORES), extras);
        expect(withSide.white).toEqual(plain.white);
        expect(withSide.black).toEqual(plain.black);
        expect(withSide.totalMoves).toBe(95);
    });

    test("a review in progress (unscored moves) still has a finite accuracy", () => {
        const partial = SCORES.map((s, i) => (i > 30 && i % 3 === 0 ? null : s));
        const review = computeReview(gameTree(SANS, partial), extras);
        expect(Number.isFinite(review.white.accuracy!)).toBe(true);
        expect(Number.isFinite(review.black.accuracy!)).toBe(true);
    });
});
