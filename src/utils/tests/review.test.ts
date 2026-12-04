import { makeUci } from "chessops";
import { makeFen } from "chessops/fen";
import { parseSan } from "chessops/san";
import { describe, expect, test } from "vitest";
import type { Score } from "@/bindings";
import { positionFromFen } from "../chessops";
import { computeReview, type ReviewExtras } from "../review";
import { createNode, defaultTree, type TreeNode } from "../treeReducer";

const cp = (value: number): Score => ({ value: { type: "cp", value }, wdl: null });

/** A mainline from the starting position; scores[i] is the eval after ply i (0 = start). */
function line(sans: string[], scores: (number | null)[]) {
    const { root } = defaultTree();
    root.score = scores[0] == null ? null : cp(scores[0]);
    const [pos] = positionFromFen(root.fen);
    if (!pos) throw new Error("bad start");
    const fens = [root.fen];
    const ucis: string[] = [];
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
        fens.push(node.fen);
        ucis.push(makeUci(move));
    });
    return { root, fens, ucis };
}

describe("computeReview classifications", () => {
    test("engine's top move is Best; a near-equal other move is only Excellent", () => {
        const { root, fens, ucis } = line(["e4", "e5"], [20, 25, 30]);
        const extras: ReviewExtras = {
            engineBest: {
                [fens[0]]: { best: ucis[0], second: cp(15) }, // e4 was the top move
                [fens[1]]: { best: "c7c5", second: null }, // e5 wasn't
            },
        };
        const review = computeReview(root, extras);
        expect(review.points.map((p) => p.cls)).toEqual(["best", "excellent"]);
    });

    test("the only good move in an open position is Great", () => {
        // Runner-up drops White from ~52% to well under 40%.
        const { root, fens, ucis } = line(["e4"], [20, 25]);
        const review = computeReview(root, {
            engineBest: { [fens[0]]: { best: ucis[0], second: cp(-300) } },
        });
        expect(review.points[0].cls).toBe("great");
    });

    test("not Great when the game is already decided", () => {
        const { root, fens, ucis } = line(["e4"], [900, 905]);
        const review = computeReview(root, {
            engineBest: { [fens[0]]: { best: ucis[0], second: cp(100) } },
        });
        expect(review.points[0].cls).toBe("best");
    });

    test("opening theory is Book, unless it was a real error", () => {
        const { root } = line(["e4", "e5", "Nf3"], [20, 25, 30, 25]);
        const review = computeReview(root, { bookPlies: 2 });
        expect(review.points.map((p) => p.cls)).toEqual(["book", "book", "best"]);

        const bad = line(["e4", "e5"], [20, 25, 400]);
        expect(computeReview(bad.root, { bookPlies: 2 }).points[1].cls).toBe("blunder");
    });

    test("the engine's top move is never a Blunder, even if the next eval drops", () => {
        // e5 was the engine's choice, but the deeper look after it says +4 for White.
        const { root, fens, ucis } = line(["e4", "e5"], [20, 25, 400]);
        const review = computeReview(root, {
            engineBest: { [fens[1]]: { best: ucis[1], second: null } },
        });
        expect(review.points[1].cls).toBe("best");
        expect(review.black.accuracy).toBeCloseTo(100, 0);
        expect(review.engineChecked).toBe(1);
    });

    test("castling matches the engine's e1g1 notation", () => {
        const sans = ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "O-O"];
        const { root, fens } = line(sans, [20, 20, 20, 20, 20, 20, 20, -500]);
        const review = computeReview(root, {
            engineBest: { [fens[6]]: { best: "e1g1", second: null } },
        });
        expect(review.points[6].cls).toBe("best");
    });

    test("without engine top moves it falls back to win-chance loss alone", () => {
        const { root } = line(["e4", "e5"], [20, 25, 30]);
        expect(computeReview(root).points.map((p) => p.cls)).toEqual(["best", "best"]);
    });

    test("a lost or won position that stays so isn't a blunder", () => {
        // +10 → +5 and -6 → -9 for White: decided games stay decided.
        const won = line(["e4", "e5", "Nf3"], [20, 20, 1000, 500]);
        expect(computeReview(won.root).points[2].cls).not.toBe("blunder");
        const lost = line(["e4", "e5", "Nf3"], [20, 20, -600, -900]);
        expect(["good", "inaccuracy"]).toContain(computeReview(lost.root).points[2].cls);
    });

    test("a forced mate counts as fully won", () => {
        const { root } = line(["e4", "e5", "Nf3"], [20, 20, 20, 900]);
        root.children[0].children[0].score = { value: { type: "mate", value: 5 }, wdl: null };
        // Mate in 5 → +9: still winning, at most a small loss.
        expect(["best", "excellent", "good"]).toContain(computeReview(root).points[2].cls);
    });

    test("low ratings soften the expected-points loss", () => {
        // +1.0 → -1.5 for White.
        const { root } = line(["e4", "e5", "Nf3"], [20, 20, 100, -150]);
        expect(computeReview(root).points[2].cls).toBe("blunder");
        const rated = computeReview(root, { ratings: { white: 500, black: 500 } });
        expect(rated.points[2].cls).toBe("mistake");
    });

    test("punishing the opponent's mistake is Great; handing it back is a Miss", () => {
        // Black's e5 throws away ~1.5 pawns; White keeps it (Great) or gives it back (Miss).
        const kept = line(["e4", "e5", "Nf3"], [20, 20, 200, 205]);
        expect(computeReview(kept.root).points[2].cls).toBe("great");
        const missed = line(["e4", "e5", "Nf3"], [20, 20, 200, 20]);
        expect(computeReview(missed.root).points[2].cls).toBe("miss");
        // Giving back far more than the gift is an error of its own.
        const worse = line(["e4", "e5", "Nf3"], [20, 20, 200, -400]);
        expect(computeReview(worse.root).points[2].cls).toBe("blunder");
    });

    test("with engine data, only the top move can be Great", () => {
        const { root, fens } = line(["e4", "e5", "Nf3"], [20, 20, 200, 205]);
        const review = computeReview(root, {
            engineBest: { [fens[2]]: { best: "f1c4", second: null } },
        });
        expect(review.points[2].cls).toBe("excellent");
    });
});
