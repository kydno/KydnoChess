import { makeFen } from "chessops/fen";
import { parseSan } from "chessops/san";
import { describe, expect, test } from "vitest";
import type { Score } from "@/bindings";
import { positionFromFen } from "../chessops";
import { computeReview, type EngineBest, MOVE_CLASSES, type MoveClass } from "../review";
import { createNode, defaultTree, type TreeNode } from "../treeReducer";
import arealWiiwii from "./fixtures/arealper7on-wiiwii-sf19.json";
import arealWiiwii10k from "./fixtures/arealper7on-wiiwii-sf19-10k.json";
import henryEighth from "./fixtures/henryeighth-sf19.json";
import henryEighth10k from "./fixtures/henryeighth-sf19-10k.json";

// Real chess.com games next to chess.com's own Game Review of them. Each
// fixture holds what the app's background analysis stores for every mainline
// position (Stockfish 19, MultiPV 2, 1 thread; top-line score from White's
// side, top move, second line's score), so this test needs no engine.
// Regenerate one with
//   node scripts/review-fixture.mjs <stockfish> <nodes> "<the game's SANs>"
// The games reviewed at the app's default 1,500,000 nodes guard the goal:
// accuracy within 5 and every classification count within 2 of chess.com's,
// for both players. The 10,000-node fixtures (a quick analysis) are only
// printed, to show how much a shallow search moves the numbers.
type FixtureScore = { type: "cp" | "mate"; value: number } | null;
type FixturePosition = {
    ply: number;
    fen: string;
    score: FixtureScore;
    best: string | null;
    second: FixtureScore;
};
type Fixture = { nodes: number; positions: FixturePosition[] };
type Target = { accuracy: number } & Record<MoveClass, number>;

type Game = {
    name: string;
    sans: string[];
    ratings: { white: number; black: number };
    /** What the app's opening-table lookup (useBookPlies) gives for the game. */
    bookPlies: number;
    chesscom: { white: Target; black: Target };
    fixtures: Fixture[];
};

const GAMES: Game[] = [
    {
        // Live Chess 2026-12-03, 1-0, Queen's Pawn Game: Chigorin Variation.
        // The opening table names the positions up to 2...Nc6.
        name: "HenryEighth (652) – ARealPer7on (278)",
        sans: "d4 d5 Nf3 Nc6 e3 e6 Bd3 Nf6 O-O g5 Ne5 Nxe5 dxe5 Nd7 Bd2 Nxe5 f4 gxf4 exf4 Ng6 Nc3 d4 Na4 b5 f5 exf5 Bxf5 Bxf5 Rxf5 bxa4 Qe1+ Qe7 Qxe7+ Nxe7 Rf4 Bh6 Rxd4 Bxd2 Rxd2 Nf5 Re1+ Kf8 Re4 c5 Rxa4 Nd4 c3 Nf5 Rd5 Ne3 Rxc5 Nd1 b4 h5 h4 Re8 Kf1 Ne3+ Kf2 Ng4+ Kg3 Re3+ Kf4 a5 Rc8+ Kg7 Rxh8 Kxh8 Rxa5 Rxc3 Rxh5+ Kg7 Kxg4 Rc4+ Kf5 Rxb4 Rg5+ Kf8 h5 Rb5+ Kg4 Rb4+ Kf5 Ra4 h6 Rxa2 h7 Ra5+ Kg4 Ra4+ Kh5 Ra1 Kg4 Ke7 h8=Q".split(
            " ",
        ),
        ratings: { white: 652, black: 278 },
        bookPlies: 4,
        chesscom: {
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
        },
        fixtures: [henryEighth, henryEighth10k] as Fixture[],
    },
    {
        // Live Chess 2026-12-02 (chess.com/game/live/188531139046), 0-1 by
        // resignation, Petrov's Defense: 3.d3 Nc6 by transposition. The opening
        // table names the positions up to 2...Nc6 (chess.com's book goes one
        // move further).
        name: "ARealPer7on (100) – wii_wii (424)",
        sans: "e4 e5 Nf3 Nc6 d3 Nf6 Nc3 d5 Bg5 d4 Bxf6 Qxf6 Ne2 Nb4 c3 Nc6 Qa4 Bd7 O-O-O Nb4 cxb4 Bxa4".split(
            " ",
        ),
        ratings: { white: 100, black: 424 },
        bookPlies: 4,
        chesscom: {
            white: {
                accuracy: 57.4,
                great: 0,
                book: 3,
                best: 0,
                excellent: 3,
                good: 0,
                inaccuracy: 3,
                mistake: 1,
                miss: 0,
                blunder: 1,
            },
            black: {
                accuracy: 82.4,
                great: 1,
                book: 3,
                best: 2,
                excellent: 1,
                good: 2,
                inaccuracy: 2,
                mistake: 0,
                miss: 0,
                blunder: 0,
            },
        },
        fixtures: [arealWiiwii, arealWiiwii10k] as Fixture[],
    },
];

/** The app's default review depth (Settings → Engine Defaults). */
const DEFAULT_NODES = 1_500_000;

const toScore = (s: FixtureScore): Score | null => (s ? { value: s, wdl: null } : null);

function gameTree(sans: string[], positions: FixturePosition[]): TreeNode {
    const { root } = defaultTree();
    root.score = toScore(positions[0].score);
    const [pos] = positionFromFen(root.fen);
    if (!pos) throw new Error("bad start");
    let parent: TreeNode = root;
    sans.forEach((san, i) => {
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

function reviewOf(game: Game, fixture: Fixture) {
    const engineBest: Record<string, EngineBest> = {};
    for (const p of fixture.positions) {
        if (p.best) engineBest[p.fen] = { best: p.best, second: toScore(p.second) };
    }
    return computeReview(gameTree(game.sans, fixture.positions), {
        bookPlies: game.bookPlies,
        engineBest,
        ratings: game.ratings,
    });
}

function table(game: Game, review: ReturnType<typeof computeReview>): string {
    const { white, black } = game.chesscom;
    const rows = [
        ["", "ours W", "c.com W", "ours B", "c.com B"],
        [
            "accuracy",
            review.white.accuracy!.toFixed(1),
            String(white.accuracy),
            review.black.accuracy!.toFixed(1),
            String(black.accuracy),
        ],
        ...MOVE_CLASSES.map(({ key }) => [
            key,
            String(review.white.counts[key]),
            String(white[key]),
            String(review.black.counts[key]),
            String(black[key]),
        ]),
    ];
    const moves = review.points.map(
        (p) => `${Math.ceil(p.ply / 2)}${p.ply % 2 ? "." : "..."}${p.san} ${p.cls}`,
    );
    return `${rows.map((r) => r.map((c) => c.padStart(10)).join("")).join("\n")}\n\n${moves.join(" ")}`;
}

const total = (c: Record<string, number>) => Object.values(c).reduce((a, b) => a + b, 0);

for (const game of GAMES) {
    for (const fixture of game.fixtures) {
        const label = `${game.name}, Stockfish 19 at ${fixture.nodes.toLocaleString("en")} nodes`;
        describe(`review vs chess.com: ${label}`, () => {
            const review = reviewOf(game, fixture);

            test("every move is classified; prints the comparison", () => {
                expect(total(review.white.counts)).toBe(Math.ceil(game.sans.length / 2));
                expect(total(review.black.counts)).toBe(Math.floor(game.sans.length / 2));
                console.log(`${label}\n${table(game, review)}`);
            });

            if (fixture.nodes !== DEFAULT_NODES) return;
            for (const color of ["white", "black"] as const) {
                const target = game.chesscom[color];
                test(`${color}: accuracy within ±5 of chess.com`, () => {
                    expect(Math.abs(review[color].accuracy! - target.accuracy)).toBeLessThanOrEqual(
                        5,
                    );
                });
                test(`${color}: every classification count within ±2 of chess.com`, () => {
                    for (const { key } of MOVE_CLASSES) {
                        expect
                            .soft(Math.abs(review[color].counts[key] - target[key]), key)
                            .toBeLessThanOrEqual(2);
                    }
                });
            }
        });
    }
}
