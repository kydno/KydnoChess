import { makeUci, parseUci } from "chessops";
import { makeSanAndPlay } from "chessops/san";
import type { createStore } from "jotai";
import { commands, type NormalizedGame, type Score } from "@/bindings";
import { activeTabAtom, enginesAtom, gameStateFamily, sessionsAtom, tabsAtom } from "@/state/atoms";
import { engineDefaultsAtom } from "@/state/engineDefaults";
import { preAnalysisRunningFamily } from "@/state/preAnalysis";
import { dbGameKey } from "@/state/recentGames";
import { lastSyncAtom, practiceCardsAtom, reviewedGamesAtom, todayStatusAtom } from "@/state/today";
import { syncableAccounts, syncAccountGames } from "@/utils/accountSync";
import { parsePGN } from "@/utils/chess";
import { positionFromFen } from "@/utils/chessops";
import { getDatabases, query_games } from "@/utils/db";
import type { LocalEngine } from "@/utils/engines";
import { evaluatePosition } from "@/utils/evaluatePosition";
import { canMakePuzzles } from "@/utils/generatePuzzles";
import { findMistakes } from "@/utils/mistakes";
import { puzzleHistoryAtom } from "@/state/puzzleHistory";
import { openPuzzleGame } from "@/utils/puzzleGames";
import { puzzleRunAtom } from "@/utils/puzzleGenerationRun";
import { mainlineNodes } from "@/utils/recentGames";
import type { EngineBest } from "@/utils/review";
import type { Tab } from "@/utils/tabs";
import {
    collectCards,
    countsForReview,
    playedAt,
    REVIEWED_GAMES,
    type ReviewedGame,
} from "./today";

type JotaiStore = ReturnType<typeof createStore>;

/**
 * Nodes per position. Pieces left hanging don't need the Game Review's full budget: with this one
 * the mistakes were checked by hand, and a game takes about 15 seconds on one thread.
 */
export const REVIEW_NODES = 300_000;
const ENGINE_TAB = "today-review";
/** Opening the home screen again within this time doesn't ask the site for games again. */
const SYNC_EVERY_MS = 10 * 60 * 1000;
const PAUSE_MS = 2000;

/** Stockfish for the background review: the analysis default if it is one, else any. */
export function reviewEngine(store: JotaiStore): LocalEngine | null {
    const engines = (store.get(enginesAtom) ?? []).filter(
        (e): e is LocalEngine => e.type === "local" && canMakePuzzles(e),
    );
    const { engineId } = store.get(engineDefaultsAtom).analysis;
    return engines.find((e) => e.id === engineId) ?? engines[0] ?? null;
}

/**
 * Whether the engine should stay quiet: a game is being played (in any tab, its clock may be
 * running), you are looking at a puzzle, practice or analysis board, or puzzles are being made.
 */
export function isBusy({
    tabs,
    activeTab,
    boardVisible,
    isPlaying,
    isAnalysing,
    makingPuzzles,
}: {
    tabs: Pick<Tab, "value" | "type">[];
    activeTab: string | null;
    /** The boards page is open and showing, not e.g. Settings. */
    boardVisible: boolean;
    isPlaying: (tab: string) => boolean;
    isAnalysing: (tab: string) => boolean;
    makingPuzzles: boolean;
}): boolean {
    if (makingPuzzles || tabs.some((t) => isPlaying(t.value) || isAnalysing(t.value))) return true;
    const active = tabs.find((t) => t.value === activeTab);
    return boardVisible && !!active && ["puzzles", "today", "analysis"].includes(active.type);
}

function busyNow(store: JotaiStore): boolean {
    return isBusy({
        tabs: store.get(tabsAtom),
        activeTab: store.get(activeTabAtom),
        // Not in a browser tab left open behind others: that would hold up the review for good.
        boardVisible: window.location.pathname === "/" && document.visibilityState === "visible",
        isPlaying: (tab) => store.get(gameStateFamily(tab)) === "playing",
        isAnalysing: (tab) => store.get(preAnalysisRunningFamily(tab)),
        makingPuzzles: store.get(puzzleRunAtom)?.state === "running",
    });
}

/**
 * Fetches new games of the linked accounts, unless that was done a moment ago. Resolves to
 * whether it looked for them, so there may be some to review.
 */
export async function fetchNewGames(store: JotaiStore): Promise<boolean> {
    const status = store.get(todayStatusAtom);
    if (status.syncing || Date.now() - store.get(lastSyncAtom) < SYNC_EVERY_MS) {
        return false;
    }
    // At once, so that another browser tab doesn't import the same games a second time.
    store.set(lastSyncAtom, Date.now());
    store.set(todayStatusAtom, (s) => ({ ...s, syncing: true, syncFailed: false }));
    let failed = false;
    try {
        const accounts = syncableAccounts(store.get(sessionsAtom), await getDatabases());
        for (const account of accounts) {
            try {
                await syncAccountGames(store, account);
            } catch (e) {
                console.error(e);
                failed = true;
            }
        }
        // Nothing was fetched: try again next time.
        if (accounts.length === 0) store.set(lastSyncAtom, 0);
    } catch (e) {
        console.error(e);
        failed = true;
    } finally {
        if (failed) store.set(lastSyncAtom, 0);
        store.set(todayStatusAtom, (s) => ({ ...s, syncing: false, syncFailed: failed }));
    }
    return true;
}

/** The latest games of a database, more than are reviewed: some don't count. */
const loadGames = async (file: string) =>
    (
        await query_games(file, {
            options: {
                page: 1,
                pageSize: REVIEWED_GAMES * 5,
                sort: "date",
                direction: "desc",
                skipCount: true,
            },
        })
    ).data;

/** Opens a reviewed game right after the mistake at `ply`. */
export async function showMistake(store: JotaiStore, reviewed: ReviewedGame, ply: number) {
    const games = await loadGames(reviewed.database);
    const game = games.find((g) => g.id === reviewed.gameId);
    if (!game) throw new Error("This game is no longer in your database.");
    await openPuzzleGame(store, { database: reviewed.database, game, ply: ply - 1 });
}

type Candidate = { database: string; game: NormalizedGame; me: "white" | "black" };

/** Your latest games that count, newest first, from the linked accounts' databases. */
async function latestGames(store: JotaiStore): Promise<Candidate[]> {
    const accounts = syncableAccounts(store.get(sessionsAtom), await getDatabases());
    const found: Candidate[] = [];
    for (const { database, username } of accounts) {
        if (!database) continue;
        const name = username.toLowerCase();
        for (const game of await loadGames(database.file)) {
            const me =
                game.white.toLowerCase() === name
                    ? "white"
                    : game.black.toLowerCase() === name
                      ? "black"
                      : null;
            if (me && countsForReview(game)) found.push({ database: database.file, game, me });
        }
    }
    return found.toSorted((a, b) => playedAt(b.game) - playedAt(a.game)).slice(0, REVIEWED_GAMES);
}

function sanOf(fen: string, uci: string | undefined): string | undefined {
    const [pos] = positionFromFen(fen);
    const move = uci ? parseUci(uci) : undefined;
    return pos && move ? makeSanAndPlay(pos, move) : undefined;
}

/** Reviews one game; null when it was stopped or the engine gave up. */
async function reviewGame(
    { database, game, me }: Candidate,
    engine: LocalEngine,
    signal: AbortSignal,
    waitForQuiet: () => Promise<boolean>,
): Promise<ReviewedGame | null> {
    const { root } = await parsePGN(game.moves, game.fen);
    const line = mainlineNodes(root);
    const engineBest: Record<string, EngineBest> = {};
    const lines: Record<string, string[]> = {};
    const moves: string[] = [];
    for (const node of line) {
        if (node.move) moves.push(makeUci(node.move));
        // Evaluations saved in the PGN may come from any engine and have no best move.
        node.score = null;
        const [pos] = positionFromFen(node.fen);
        if (!pos || pos.isEnd()) continue;
        for (;;) {
            if (!(await waitForQuiet())) return null;
            const result = await evaluatePosition({
                engine,
                tab: ENGINE_TAB,
                nodes: REVIEW_NODES,
                fen: root.fen,
                moves,
                options: { Threads: "1" },
                signal,
            });
            if (signal.aborted) return null;
            if (result === "retry") {
                await new Promise((r) => setTimeout(r, PAUSE_MS));
                continue;
            }
            if (!result) return null;
            node.score = result.score as Score;
            if (result.best) engineBest[node.fen] = result.best;
            lines[node.fen] = result.line;
            break;
        }
    }
    const ratings = { white: game.white_elo, black: game.black_elo };
    const won = game.result === (me === "white" ? "1-0" : "0-1");
    return {
        key: dbGameKey(database, game.id),
        database,
        gameId: game.id,
        playedAt: playedAt(game),
        opponent: me === "white" ? game.black : game.white,
        result: game.result === "1/2-1/2" ? "drew" : won ? "won" : "lost",
        myMoves: line.slice(0, -1).filter((n) => positionFromFen(n.fen)[0]?.turn === me).length,
        mistakes: findMistakes(line, me, { engineBest, ratings }, lines).map((m) => {
            const before = line.findIndex((n) => n.halfMoves === m.ply) - 1;
            return {
                ...m,
                san: line[before + 1].san ?? m.played,
                bestSan: sanOf(m.fen, m.best),
                replySan: sanOf(line[before + 1].fen, m.reply),
                before: line[before].score!,
            };
        }),
    };
}

/** Adds new mistakes and missed puzzles to the practice cards. */
export function refreshCards(store: JotaiStore) {
    const cards = store.get(practiceCardsAtom);
    const next = collectCards(cards, store.get(reviewedGamesAtom), store.get(puzzleHistoryAtom));
    if (next !== cards) store.set(practiceCardsAtom, next);
}

/**
 * Reviews your latest games that haven't been, newest first, one position at a time on one
 * thread, and waits whenever you need the engine or are concentrating. Runs until done or
 * `signal` is aborted.
 */
export async function reviewLatestGames(store: JotaiStore, signal: AbortSignal) {
    const engine = reviewEngine(store);
    if (!engine) return;
    let engineLoaded = false;
    const waitForQuiet = async () => {
        while (!signal.aborted && busyNow(store)) {
            // Its memory is better used by the game or analysis you are in.
            if (engineLoaded) await commands.killEngines(ENGINE_TAB);
            engineLoaded = false;
            await new Promise((r) => setTimeout(r, PAUSE_MS));
        }
        engineLoaded = true;
        return !signal.aborted;
    };
    try {
        const latest = await latestGames(store);
        const known = new Set(store.get(reviewedGamesAtom).map((g) => g.key));
        const todo = latest.filter(
            ({ database, game }) => !known.has(dbGameKey(database, game.id)),
        );
        for (let i = 0; i < todo.length; i++) {
            if (signal.aborted) return;
            store.set(todayStatusAtom, (s) => ({ ...s, reviewing: todo.length - i }));
            const reviewed = await reviewGame(todo[i], engine, signal, waitForQuiet);
            if (signal.aborted) return;
            // The engine gave no answer: leave the game for the next time.
            if (!reviewed) continue;
            const keep = new Set(latest.map(({ database, game }) => dbGameKey(database, game.id)));
            store.set(reviewedGamesAtom, (games) =>
                [...games.filter((g) => keep.has(g.key) && g.key !== reviewed.key), reviewed].sort(
                    (a, b) => a.playedAt - b.playedAt,
                ),
            );
            refreshCards(store);
        }
    } finally {
        store.set(todayStatusAtom, (s) => ({ ...s, reviewing: null }));
        // Waited for, or it could hit the engine of the review that takes over from this one.
        await commands.killEngines(ENGINE_TAB);
    }
}
