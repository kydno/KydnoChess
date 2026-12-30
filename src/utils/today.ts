import { type Card, createEmptyCard, fsrs, type Grade, generatorParameters, Rating } from "ts-fsrs";
import type { NormalizedGame, Score } from "@/bindings";
import type { Mistake, MistakeKind } from "@/utils/mistakes";
import type { PuzzleRecord } from "@/utils/puzzleHistory";
import { startOf } from "@/utils/practice";
import { puzzleSetName } from "@/utils/puzzleSets";

/** Pure logic of the home screen's Today section: what to fix, whether it helps, what to practice. */

// ---- Reviewed games ----

/** What the background review keeps of a game. */
export type ReviewedGame = {
    /** dbGameKey of the game. */
    key: string;
    database: string;
    gameId: number;
    /** When it was played (ms). */
    playedAt: number;
    opponent: string;
    result: "won" | "lost" | "drew";
    /** How many moves you made in it. */
    myMoves: number;
    mistakes: (Mistake & {
        san: string;
        bestSan?: string;
        /** The opponent's answer, as written in a move list. */
        replySan?: string;
        /** Evaluation before the move, from White's side. */
        before: Score;
    })[];
};

/** The trend counts games in sets of ten, at most this many of them. */
const BUCKET = 10;
const MAX_BUCKETS = 6;

/** Below this the clock causes most mistakes, not a habit. */
const MIN_BASE_SECONDS = 180;
/** Shorter games were given up or barely begun. */
const MIN_PLIES = 14;

/** Seconds each side starts with; null when there is no such clock (daily games, unknown). */
function baseSeconds(timeControl: string | null | undefined): number | null {
    const match = /^(\d+)(?:\+\d+)?$/.exec(timeControl ?? "");
    return match ? Number(match[1]) : null;
}

/** Whether a game says something about how you play. */
export function countsForReview(
    game: Pick<NormalizedGame, "result" | "time_control" | "ply_count">,
): boolean {
    const base = baseSeconds(game.time_control);
    return (
        game.result !== "*" &&
        (base === null || base >= MIN_BASE_SECONDS) &&
        (game.ply_count ?? 0) >= MIN_PLIES
    );
}

/** Games to review, newest first: enough to see a mistake get rarer. */
export const REVIEWED_GAMES = BUCKET * MAX_BUCKETS;

/** When a database game was played (ms, UTC); 0 without a date. */
export function playedAt(game: Pick<NormalizedGame, "date" | "time">): number {
    const [year, month, day] = (game.date ?? "").split(".").map(Number);
    if (!year) return 0;
    const [hour = 0, minute = 0, second = 0] = (game.time ?? "").split(":").map(Number);
    const at = Date.UTC(year, (month || 1) - 1, day || 1, hour, minute, second);
    return Number.isFinite(at) ? at : 0;
}

const newestFirst = (games: ReviewedGame[]) => games.toSorted((a, b) => b.playedAt - a.playedAt);

// ---- The finding ----

/** Latest games to look at, and how many of them need the mistake before it is a pattern. */
const WINDOWS = [
    { games: 10, repeats: 3 },
    { games: 20, repeats: 4 },
];

export type Finding = {
    kind: MistakeKind;
    /** Latest games looked at. */
    window: number;
    /** Those with the mistake, newest first. */
    games: ReviewedGame[];
    /** Of those, how many where the threat was on the board before your move. */
    threatened: number;
};

/** The repeated mistake that cost the most over your latest games, or null without a pattern. */
export function findPattern(reviewed: ReviewedGame[]): Finding | null {
    for (const { games: window, repeats } of WINDOWS) {
        if (reviewed.length < window) return null;
        const latest = newestFirst(reviewed).slice(0, window);
        const cost = new Map<MistakeKind, number>();
        const seen = new Map<MistakeKind, Set<string>>();
        for (const game of latest) {
            for (const m of game.mistakes) {
                cost.set(m.kind, (cost.get(m.kind) ?? 0) + m.cost);
                seen.set(m.kind, (seen.get(m.kind) ?? new Set()).add(game.key));
            }
        }
        const [kind] = [...cost.keys()]
            .filter((k) => seen.get(k)!.size >= repeats)
            .sort((a, b) => cost.get(b)! - cost.get(a)!);
        if (!kind) continue;
        const games = latest.filter((g) => seen.get(kind)!.has(g.key));
        const threatened = games.filter((g) =>
            g.mistakes.some((m) => m.kind === kind && m.threatened),
        ).length;
        return { kind, window, games, threatened };
    }
    return null;
}

const HEADLINES: Record<MistakeKind, string> = {
    hanging: "You left a piece hanging",
    freePiece: "You missed a chance to win a piece",
    allowedMate: "You walked into checkmate",
    missedMate: "You missed a checkmate",
    stalemate: "You let a win slip into stalemate",
};

/** What the practice list calls puzzles made from this mistake. */
export const PRACTICE_LABELS: Record<MistakeKind, string> = {
    hanging: "Your own hanging pieces",
    freePiece: "Pieces you could have won",
    allowedMate: "Checkmates you walked into",
    missedMate: "Checkmates you missed",
    stalemate: "Wins that became stalemate",
};

export const findingHeadline = ({ kind, games, window }: Finding) =>
    `${HEADLINES[kind]} in ${games.length} of your last ${window} games.`;

/** One mistake in a line: "Move 4: Nc3 lost the bishop to axb5". */
export function describeMistake(m: ReviewedGame["mistakes"][number]): string {
    const move = `Move ${Math.ceil(m.ply / 2)}: ${m.san}`;
    switch (m.kind) {
        case "hanging":
            return `${move} lost the ${m.piece} to ${m.replySan ?? "a capture"}`;
        case "freePiece":
            return `${move} instead of ${m.bestSan ?? "a capture"}, which wins a ${m.piece}`;
        case "allowedMate":
            return `${move} let your opponent force checkmate with ${m.replySan ?? "the next move"}`;
        case "missedMate":
            return `${move} instead of ${m.bestSan ?? "a move"}, which forces checkmate`;
        case "stalemate":
            return `${move} was stalemate in a won game`;
    }
}

// ---- Is it getting rarer? ----

/**
 * How far the latest rate has to be from the earlier one, in standard errors, before the page calls
 * it a change. Chance alone gets past this in about one of ten comparisons.
 */
const REAL_CHANGE = 1.65;

export type Trend = {
    /** Oldest first; the last one is your latest ten games. */
    buckets: { from: number; to: number; mistakes: number; moves: number }[];
    verdict: "rarer" | "same" | "more";
};

/** The share of your moves that were this mistake, per ten games; null until there are twenty. */
export function mistakeTrend(reviewed: ReviewedGame[], kind: MistakeKind): Trend | null {
    const games = newestFirst(reviewed);
    const buckets: Trend["buckets"] = [];
    for (let i = 0; i + BUCKET <= games.length && buckets.length < MAX_BUCKETS; i += BUCKET) {
        const set = games.slice(i, i + BUCKET);
        buckets.unshift({
            from: set[BUCKET - 1].playedAt,
            to: set[0].playedAt,
            mistakes: sum(set, (g) => g.mistakes.filter((m) => m.kind === kind).length),
            moves: sum(set, (g) => g.myMoves),
        });
    }
    if (buckets.length < 2) return null;
    const latest = buckets[buckets.length - 1];
    const earlier = buckets.slice(0, -1);
    const before = {
        mistakes: sum(earlier, (b) => b.mistakes),
        moves: sum(earlier, (b) => b.moves),
    };
    const overall = (latest.mistakes + before.mistakes) / (latest.moves + before.moves);
    const error = Math.sqrt(overall * (1 - overall) * (1 / latest.moves + 1 / before.moves));
    const change = latest.mistakes / latest.moves - before.mistakes / before.moves;
    const real = error > 0 && Math.abs(change) >= REAL_CHANGE * error;
    return { buckets, verdict: !real ? "same" : change < 0 ? "rarer" : "more" };
}

/** Sets of ten games the background review will still add to the trend. */
export function pendingBuckets(trend: Trend, reviewed: number, reviewing: number | null): number {
    if (reviewing === null) return 0;
    const expected = Math.min(MAX_BUCKETS, Math.floor((reviewed + reviewing) / BUCKET));
    return Math.max(0, expected - trend.buckets.length);
}

const sum = <T>(items: T[], of: (item: T) => number) => items.reduce((n, x) => n + of(x), 0);

const SHARE_LABELS: Record<MistakeKind, string> = {
    hanging: "left a piece hanging",
    freePiece: "missed a chance to win a piece",
    allowedMate: "walked into checkmate",
    missedMate: "missed a checkmate",
    stalemate: "let a win slip into stalemate",
};

/** What the trend's percentages mean, with the latest one as "1 in 40". */
export function trendCaption(kind: MistakeKind, { buckets }: Trend): string {
    const { mistakes, moves } = buckets[buckets.length - 1];
    const lately = mistakes > 0 ? `about 1 in ${Math.round(moves / mistakes)}` : "none";
    return `The share of your moves that ${SHARE_LABELS[kind]}. In your last ${BUCKET} games: ${lately}.`;
}

// ---- Practice cards ----

type OwnPosition = {
    type: "own";
    kind: MistakeKind;
    fen: string;
    played: string;
    san: string;
    best: string;
    replySan?: string;
    before: Score;
    opponent: string;
    ply: number;
};
type MissedPuzzle = { type: "puzzle"; fen: string; moves: string[]; rating: number; db?: string };

/** Something to practice, with when it is due again. */
export type PracticeCard = { id: string; card: Card } & (OwnPosition | MissedPuzzle);

const DAY_MS = 24 * 3600 * 1000;
const scheduler = fsrs(generatorParameters({ enable_fuzz: true }));

/**
 * The card after an answer: right on the first try, or not. New and forgotten cards would come
 * back within minutes; a session is once a day, so those wait whole days instead: one after a
 * miss, and as long as FSRS expects you to remember it after a right answer.
 */
export function gradeCard(card: Card, right: boolean, now: Date): Card {
    const grade: Grade = right ? Rating.Good : Rating.Again;
    const next = scheduler.repeat(card, now)[grade].card;
    if (next.scheduled_days > 0) return next;
    const days = right ? Math.max(1, Math.round(next.stability)) : 1;
    return { ...next, scheduled_days: days, due: new Date(now.getTime() + days * DAY_MS) };
}

const lastReview = (card: Card) => (card.last_review ? new Date(card.last_review).getTime() : 0);

/**
 * Adds what is new to the practice cards: named mistakes from reviewed games, due at once, and
 * puzzles you missed, due a day later. Doing a puzzle again elsewhere counts as a repeat.
 */
export function collectCards(
    cards: PracticeCard[],
    reviewed: ReviewedGame[],
    history: PuzzleRecord[],
): PracticeCard[] {
    const byId = new Map(cards.map((c) => [c.id, c]));
    let changed = false;
    for (const game of reviewed) {
        for (const m of game.mistakes) {
            const id = `own ${game.key} ${m.ply}`;
            if (byId.has(id)) continue;
            changed = true;
            byId.set(id, {
                id,
                type: "own",
                kind: m.kind,
                fen: m.fen,
                played: m.played,
                san: m.san,
                best: m.best,
                replySan: m.replySan,
                before: m.before,
                opponent: game.opponent,
                ply: m.ply,
                card: createEmptyCard(new Date(game.playedAt)),
            });
        }
    }
    for (const p of history) {
        const id = `puzzle ${p.db ?? ""} ${p.id}`;
        const known = byId.get(id);
        const right = p.completion === "correct";
        if (known ? p.startedAt <= lastReview(known.card) : right || p.moves.length < 2) continue;
        const at = new Date(p.startedAt);
        const { fen, moves, rating, db } = p;
        changed = true;
        byId.set(id, {
            ...(known ?? { id, type: "puzzle", fen, moves, rating, db }),
            card: gradeCard(known?.card ?? createEmptyCard(at), right, at),
        });
    }
    return changed ? [...byId.values()] : cards;
}

// ---- Today's session ----

/** The most positions in one session, at about a minute each. Fewer when fewer are due. */
export const SESSION_SIZE = 10;
/** The most of your own mistakes in it. A session isn't topped up to reach a number. */
const OWN_SHARE = 6;

const endOfDay = (now: Date) => new Date(now).setHours(23, 59, 59, 999);
/** The game one of your own mistakes was made in; null for a puzzle. */
const gameOf = (c: PracticeCard) =>
    c.type === "own" ? c.id.slice(0, c.id.lastIndexOf(" ")) : null;
/** The pieces and whose move it is: the same position can come from a game and from a puzzle. */
const positionOf = (c: PracticeCard) => startOf(c).fen.split(" ", 2).join(" ");
const isDue = (c: PracticeCard, now: Date) => new Date(c.card.due).getTime() <= endOfDay(now);

/** Whether a puzzle comes from a set made from games, not the Lichess collection. */
const fromGames = (c: PracticeCard) =>
    c.type === "puzzle" && !!c.db && !/lichess/i.test(puzzleSetName(c.db));

/**
 * The cards that are due, each position once. One you have already practiced that isn't due again
 * is left out, whichever card it was on.
 */
export function duePositions(cards: PracticeCard[], now: Date): PracticeCard[] {
    const seen = new Set(cards.filter((c) => !isDue(c, now)).map(positionOf));
    const isNew = (c: PracticeCard) => {
        const position = positionOf(c);
        return !seen.has(position) && !!seen.add(position);
    };
    const all = cards.filter((c) => isDue(c, now));
    // Your own mistakes first: they say what you played, a puzzle of the same position doesn't.
    return [
        ...all.filter((c) => c.type === "own").filter(isNew),
        ...all.filter((c) => c.type === "puzzle").filter(isNew),
    ];
}

/**
 * The next session: a few of your mistakes, the one to fix first, then the missed puzzles that are
 * due, those from games before others. A game gives one mistake a day: two of them a few moves apart
 * are nearly the same board.
 */
export function planSession(
    cards: PracticeCard[],
    kind: MistakeKind | null,
    now: Date,
): PracticeCard[] {
    const due = duePositions(cards, now);
    const own = due
        .filter((c) => c.type === "own")
        .toSorted((a, b) => new Date(b.card.due).getTime() - new Date(a.card.due).getTime());
    const main = own.filter((c) => c.type === "own" && c.kind === kind);
    const others = own.filter((c) => !main.includes(c));
    const puzzles = due
        .filter((c) => c.type === "puzzle")
        .toSorted(
            (a, b) =>
                Number(fromGames(b)) - Number(fromGames(a)) ||
                new Date(a.card.due).getTime() - new Date(b.card.due).getTime(),
        );
    const today = now.toDateString();
    const practiced = cards.filter((c) => new Date(lastReview(c.card)).toDateString() === today);
    const games = new Set(practiced.map(gameOf));
    const mistakes = [...main, ...others]
        .filter((c) => !games.has(gameOf(c)) && !!games.add(gameOf(c)))
        .slice(0, OWN_SHARE);
    return [...mistakes, ...puzzles.slice(0, SESSION_SIZE - mistakes.length)];
}

// ---- The threat habit ----

export type ThreatAnswer = { at: number; right: boolean };

/** First answers to "What is your opponent threatening?" in the last seven days. */
export function threatsThisWeek(answers: ThreatAnswer[], now: number) {
    const week = answers.filter((a) => a.at > now - 7 * DAY_MS);
    return { right: week.filter((a) => a.right).length, total: week.length };
}
