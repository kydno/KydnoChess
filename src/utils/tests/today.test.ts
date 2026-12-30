import { createEmptyCard } from "ts-fsrs";
import { describe, expect, test } from "vitest";
import type { MistakeKind } from "../mistakes";
import type { PuzzleRecord } from "../puzzleHistory";
import {
    collectCards,
    countsForReview,
    findingHeadline,
    findPattern,
    gradeCard,
    mistakeTrend,
    pendingBuckets,
    planSession,
    type PracticeCard,
    type ReviewedGame,
    threatsThisWeek,
    trendCaption,
} from "../today";

const DAY = 24 * 3600 * 1000;
const NOW = new Date(2026, 5, 15, 12);

/** Game number `n`, 0 being the newest, with these mistakes. */
function game(n: number, kinds: MistakeKind[] = [], cost = 30, threatened = false): ReviewedGame {
    return {
        key: `g${n}`,
        database: "db",
        gameId: n,
        playedAt: NOW.getTime() - (n + 1) * DAY,
        opponent: "Someone",
        result: "lost",
        myMoves: 30,
        mistakes: kinds.map((kind, i) => ({
            kind,
            ply: 9 + 2 * i,
            fen: `game ${n}-${i}`,
            played: "a2a3",
            best: "b2b3",
            san: "a3",
            before: { value: { type: "cp", value: 0 }, wdl: null },
            cost,
            threatened,
        })),
    };
}
const games = (kindsOf: (n: number) => MistakeKind[], count: number) =>
    Array.from({ length: count }, (_, n) => game(n, kindsOf(n)));

describe("findPattern", () => {
    test("says nothing with fewer than ten games, however bad they were", () => {
        expect(findPattern(games(() => ["hanging"], 9))).toBeNull();
    });

    test("says nothing about a mistake made only twice", () => {
        expect(findPattern(games((n) => (n < 2 ? ["hanging"] : []), 10))).toBeNull();
    });

    test("counts games, not mistakes, and looks at the latest ten only", () => {
        const twice = games((n) => (n < 3 || n > 10 ? ["hanging", "hanging"] : []), 15);
        const finding = findPattern(twice)!;
        expect(findingHeadline(finding)).toBe(
            "You left a piece hanging in 3 of your last 10 games.",
        );
        expect(finding.games.map((g) => g.key)).toEqual(["g0", "g1", "g2"]);
    });

    test("picks what cost the most, not what happened most often", () => {
        const all = Array.from({ length: 10 }, (_, n) =>
            n < 3 ? game(n, ["allowedMate"], 80) : game(n, ["freePiece"], 12),
        );
        expect(findPattern(all)?.kind).toBe("allowedMate");
    });

    test("a rarer mistake shows over twenty games", () => {
        expect(findPattern(games((n) => (n % 5 === 0 ? ["hanging"] : []), 20))?.window).toBe(20);
    });
});

describe("mistakeTrend", () => {
    test("needs two full sets of ten games", () => {
        expect(
            mistakeTrend(
                games(() => ["hanging"], 19),
                "hanging",
            ),
        ).toBeNull();
    });

    test("counts mistakes against moves; a small difference is no change", () => {
        const trend = mistakeTrend(
            games(
                (n) => (n < 3 ? ["hanging", "hanging"] : n >= 10 && n < 15 ? ["hanging"] : []),
                20,
            ),
            "hanging",
        )!;
        expect(trend.buckets.map((b) => [b.mistakes, b.moves])).toEqual([
            [5, 300],
            [6, 300],
        ]);
        expect(trend.verdict).toBe("same");
        expect(trendCaption("hanging", trend)).toBe(
            "The share of your moves that left a piece hanging. In your last 10 games: about 1 in 50.",
        );
    });

    test("the same number of mistakes in much longer games is rarer", () => {
        const all = games(() => ["hanging"], 20).map((g, n) =>
            n < 10 ? { ...g, myMoves: 90 } : g,
        );
        expect(mistakeTrend(all, "hanging")?.verdict).toBe("rarer");
    });

    test("never made in twenty games is no change", () => {
        const trend = mistakeTrend(
            games(() => [], 20),
            "hanging",
        )!;
        expect(trend.verdict).toBe("same");
        expect(trendCaption("hanging", trend)).toContain("In your last 10 games: none.");
    });

    test("tells rarer from more often", () => {
        const oldOnes = games((n) => (n >= 10 ? ["hanging"] : []), 20);
        const newOnes = games((n) => (n < 10 ? ["hanging"] : []), 20);
        expect(mistakeTrend(oldOnes, "hanging")?.verdict).toBe("rarer");
        expect(mistakeTrend(newOnes, "hanging")?.verdict).toBe("more");
    });
});

const puzzle = (id: number, daysAgo: number, right: boolean, db = "Lichess.duckdb") =>
    ({
        id,
        db,
        fen: `puzzle ${id}`,
        moves: ["e2e4", "e7e5"],
        rating: 800,
        completion: right ? "correct" : "incorrect",
        startedAt: NOW.getTime() - daysAgo * DAY,
    }) as PuzzleRecord;

describe("practice cards", () => {
    test("only missed puzzles come back, and not on the same day", () => {
        const cards = collectCards([], [], [puzzle(1, 0, false), puzzle(2, 3, true)]);
        expect(cards).toHaveLength(1);
        expect(planSession(cards, null, NOW)).toHaveLength(0);
        expect(planSession(cards, null, new Date(NOW.getTime() + 2 * DAY))).toHaveLength(1);
    });

    test("solving a missed puzzle elsewhere puts it off; collecting twice changes nothing", () => {
        const missed = collectCards([], [], [puzzle(1, 5, false)]);
        const solved = collectCards(missed, [], [puzzle(1, 5, false), puzzle(1, 1, true)]);
        expect(solved[0].card.due.getTime()).toBeGreaterThan(missed[0].card.due.getTime());
        expect(collectCards(solved, [], [puzzle(1, 5, false), puzzle(1, 1, true)])).toBe(solved);
    });

    test("dates survive being saved as JSON", () => {
        const saved: PracticeCard[] = JSON.parse(
            JSON.stringify(collectCards([], [], [puzzle(1, 5, false)])),
        );
        expect(collectCards(saved, [], [puzzle(1, 5, false)])).toBe(saved);
        expect(planSession(saved, null, NOW)).toHaveLength(1);
        expect(gradeCard(saved[0].card, true, NOW).due.getTime()).toBeGreaterThan(NOW.getTime());
    });

    test("a right answer waits longer than a wrong one", () => {
        const card = createEmptyCard(NOW);
        const right = gradeCard(card, true, NOW).due.getTime();
        const wrong = gradeCard(card, false, NOW).due.getTime();
        expect(right).toBeGreaterThan(wrong);
        expect(wrong - NOW.getTime()).toBeGreaterThanOrEqual(DAY / 2);
    });

    test("a full session: the mistake to fix, then puzzles, those from games first", () => {
        const history = [
            ...Array.from({ length: 5 }, (_, i) => puzzle(i, 5, false)),
            puzzle(99, 4, false, "My games.duckdb"),
        ];
        const cards = collectCards(
            [],
            games(() => ["hanging", "freePiece"], 8),
            history,
        );
        const session = planSession(cards, "hanging", NOW);
        expect(session).toHaveLength(10);
        expect(session.slice(0, 6).every((c) => c.type === "own" && c.kind === "hanging")).toBe(
            true,
        );
        expect(session[6].id).toBe("puzzle My games.duckdb 99");
    });

    test("your other mistakes come when the one to fix isn't due", () => {
        const cards = collectCards(
            [],
            games((n) => (n < 2 ? ["hanging"] : ["freePiece"]), 4),
            [],
        );
        const kinds = planSession(cards, "hanging", NOW).map((c) => c.type === "own" && c.kind);
        expect(kinds).toEqual(["hanging", "hanging", "freePiece", "freePiece"]);
    });

    test("a session is only as long as what is due", () => {
        const cards = collectCards(
            [],
            games(() => ["hanging"], 3),
            [puzzle(1, 5, false)],
        );
        expect(planSession(cards, "hanging", NOW)).toHaveLength(4);
    });

    test("a position comes once a day, also when a puzzle was made from the same one", () => {
        const fen = "r3kb1r/pppb1ppp/5q2/4p3/Qn1pP3/2PP1N2/PP2NPPP/2KR1B1R w kq - 5 11";
        const [own] = collectCards(
            [],
            games(() => ["hanging"], 1),
            [],
        );
        const [missed] = collectCards([], [], [puzzle(1, 5, false)]);
        const cards = [
            // The puzzle starts one move earlier, with the opponent's move.
            {
                ...missed,
                fen: "r1b1kb1r/ppp2ppp/5q2/4p3/Qn1pP3/2PP1N2/PP2NPPP/2KR1B1R b kq - 4 10",
                moves: ["c8d7", "a4b3"],
            } as PracticeCard,
            { ...own, fen } as PracticeCard,
        ];
        expect(planSession(cards, "hanging", NOW).map((c) => c.type)).toEqual(["own"]);
        const done = cards.map((c) =>
            c.type === "own" ? { ...c, card: gradeCard(c.card, false, NOW) } : c,
        );
        expect(planSession(done, "hanging", NOW)).toEqual([]);
        expect(planSession(done, "hanging", new Date(NOW.getTime() + DAY))).toHaveLength(1);
    });

    test("a game gives one position a day", () => {
        const cards = collectCards([], [game(1, ["hanging", "hanging"]), game(2, ["hanging"])], []);
        const session = planSession(cards, "hanging", NOW);
        expect(session.map((c) => c.id)).toEqual(["own g1 9", "own g2 9"]);
        // The one to fix goes first, also when the game had another mistake before it.
        const mixed = collectCards([], [game(1, ["freePiece", "hanging"])], []);
        expect(planSession(mixed, "hanging", NOW).map((c) => c.id)).toEqual(["own g1 11"]);
        const done = cards.map((c) =>
            c.id === "own g1 9" ? { ...c, card: gradeCard(c.card, true, NOW) } : c,
        );
        expect(planSession(done, "hanging", NOW).map((c) => c.id)).toEqual(["own g2 9"]);
        const tomorrow = new Date(NOW.getTime() + DAY);
        expect(planSession(done, "hanging", tomorrow).map((c) => c.id)).toContain("own g1 11");
    });

    test("without missed puzzles a session is short, not topped up to ten", () => {
        const cards = collectCards(
            [],
            games(() => ["hanging"], 12),
            [],
        );
        expect(planSession(cards, "hanging", NOW)).toHaveLength(6);
    });
});

test("which games count", () => {
    const base = { result: "1-0" as const, ply_count: 40 };
    expect(countsForReview({ ...base, time_control: "600+5" })).toBe(true);
    expect(countsForReview({ ...base, time_control: "1/86400" })).toBe(true);
    expect(countsForReview({ ...base, time_control: "60" })).toBe(false);
    expect(countsForReview({ ...base, time_control: "600", ply_count: 7 })).toBe(false);
    expect(countsForReview({ ...base, time_control: "600", result: "*" })).toBe(false);
});

test("threat answers count for a week", () => {
    const now = NOW.getTime();
    const answers = [
        { at: now - 8 * DAY, right: true },
        { at: now - DAY, right: true },
        { at: now, right: false },
    ];
    expect(threatsThisWeek(answers, now)).toEqual({ right: 1, total: 2 });
});

test("the chart keeps room for bars the review still has to fill", () => {
    const trend = mistakeTrend(
        games(() => [], 20),
        "hanging",
    )!;
    expect(pendingBuckets(trend, 20, 40)).toBe(4);
    expect(pendingBuckets(trend, 24, 11)).toBe(1);
    expect(pendingBuckets(trend, 20, 500)).toBe(4);
    expect(pendingBuckets(trend, 20, null)).toBe(0);
});
