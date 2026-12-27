import { notifications } from "@mantine/notifications";
import { getDefaultStore } from "jotai";
import { atomWithStorage } from "jotai/utils";
import { commands, type GeneratePuzzlesOptions, type PuzzleGenerationStatus } from "@/bindings";
import { formatNumber } from "@/utils/format";

/**
 * The puzzle-making run in progress (or just finished). It lives outside React
 * and in localStorage because the backend keeps working while the window is
 * closed, the puzzles tab isn't on screen, or the page reloads.
 */
export type PuzzleRun = {
    id: string;
    /** Name of the set, without extension. */
    name: string;
    output: string;
    /** Puzzles asked for; null for as many as there are. */
    target: number | null;
    state: "running" | "finished" | "failed";
    stopping: boolean;
    status: PuzzleGenerationStatus | null;
    error: string | null;
    /** The puzzles page has been told about the new set. */
    delivered: boolean;
};

const STORAGE_KEY = "puzzle-generation-run";
const POLL_MS = 1000;
/** Polls in a row without an answer before a run counts as lost. */
const MAX_MISSES = 4;

export const puzzleRunAtom = atomWithStorage<PuzzleRun | null>(STORAGE_KEY, null, undefined, {
    getOnInit: true,
});

const store = getDefaultStore();
/** Runs whose generatePuzzles call from this page is still pending. */
const inFlight = new Set<string>();
const watched = new Set<string>();

/** Straight from storage, so runs finished or dismissed in another browser tab count. */
function readRun(): PuzzleRun | null {
    try {
        return JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as PuzzleRun | null;
    } catch {
        return null;
    }
}

function patchRun(id: string, patch: Partial<PuzzleRun>): PuzzleRun | null {
    const run = readRun();
    if (run?.id !== id) return null;
    const next = { ...run, ...patch };
    store.set(puzzleRunAtom, next);
    return next;
}

const isConnectionLoss = (error: unknown) => /^Lost connection/i.test(String(error));

/** Backend errors in words that say what to do. */
export function puzzleErrorText(error: unknown): string {
    const text = error instanceof Error ? error.message : String(error);
    if (/unknown command/i.test(text)) {
        return "This needs a newer KydnoChess backend. Restart KydnoChess and try again.";
    }
    if (isConnectionLoss(text)) return "Lost connection to KydnoChess. Try again in a moment.";
    return text;
}

export function puzzleRunSummary(run: PuzzleRun): {
    title: string;
    message: string;
    color: string;
} {
    const found = run.status?.puzzlesFound ?? 0;
    const puzzles = `${formatNumber(found)} ${found === 1 ? "puzzle" : "puzzles"}`;
    if (run.state === "failed") {
        return {
            title: "Couldn't finish making puzzles",
            message: run.error || "Something went wrong.",
            color: "red",
        };
    }
    if (run.status?.cancelled) {
        return found > 0
            ? { title: "Stopped", message: `Kept ${puzzles} in "${run.name}".`, color: "blue" }
            : { title: "Stopped", message: "No puzzles had been found yet.", color: "gray" };
    }
    return found > 0
        ? {
              title: "Your puzzles are ready",
              message: `${puzzles} added to "${run.name}".`,
              color: "green",
          }
        : {
              title: "No new puzzles found",
              message: "Try more nodes, more games, or everyone's games.",
              color: "yellow",
          };
}

function finishRun(id: string, result: Partial<PuzzleRun> & Pick<PuzzleRun, "state">) {
    const current = readRun();
    if (current?.id !== id || current.state !== "running") {
        // Already finished or dismissed in another browser tab: just catch up.
        store.set(puzzleRunAtom, current);
        return;
    }
    const run = patchRun(id, { ...result, stopping: false });
    if (run) notifications.show({ id: "puzzle-generation", ...puzzleRunSummary(run) });
}

async function watchRun(id: string) {
    if (watched.has(id)) return;
    watched.add(id);
    let misses = 0;
    for (;;) {
        const run = readRun();
        if (run?.id !== id || run.state !== "running") break;
        try {
            const status = await commands.getPuzzleGeneration(id);
            if (status) {
                misses = 0;
                // While our own call is pending its answer decides, so that an
                // error isn't mistaken for a finished run without puzzles.
                if (status.finished && !inFlight.has(id)) {
                    finishRun(id, { state: "finished", status });
                    break;
                }
                if (readRun()?.state === "running") patchRun(id, { status });
            } else if (!inFlight.has(id) && ++misses >= MAX_MISSES) {
                finishRun(id, {
                    state: "failed",
                    error: "KydnoChess was restarted before this was done, so its puzzles weren't saved.",
                });
                break;
            }
        } catch (error) {
            // A dropped connection says nothing about the run: ask again.
            if (!isConnectionLoss(error) && !inFlight.has(id) && ++misses >= MAX_MISSES) {
                finishRun(id, { state: "failed", error: puzzleErrorText(error) });
                break;
            }
        }
        await new Promise((resolve) => setTimeout(resolve, POLL_MS));
    }
    watched.delete(id);
}

async function runGeneration(id: string, options: GeneratePuzzlesOptions) {
    inFlight.add(id);
    try {
        const result = await commands.generatePuzzles(id, options);
        inFlight.delete(id);
        if (result.status === "ok") {
            finishRun(id, { state: "finished", status: result.data });
        } else if (!isConnectionLoss(result.error)) {
            finishRun(id, { state: "failed", error: puzzleErrorText(result.error) });
        }
        // On a lost connection the backend may still be working: watchRun carries on.
    } catch (error) {
        inFlight.delete(id);
        finishRun(id, { state: "failed", error: puzzleErrorText(error) });
    }
}

export function startPuzzleRun(name: string, options: GeneratePuzzlesOptions) {
    const current = readRun();
    if (current?.state === "running") {
        // Started in another browser tab: show that one instead.
        store.set(puzzleRunAtom, current);
        void watchRun(current.id);
        return;
    }
    const id = `puzzles-${crypto.randomUUID()}`;
    store.set(puzzleRunAtom, {
        id,
        name,
        output: options.output,
        target: options.maxPuzzles,
        state: "running",
        stopping: false,
        status: null,
        error: null,
        delivered: false,
    });
    void runGeneration(id, options);
    void watchRun(id);
}

/** Stops the run; the puzzles found so far stay in the set. */
export async function stopPuzzleRun(id: string) {
    patchRun(id, { stopping: true });
    try {
        const result = await commands.cancelAnalysis(id);
        if (result.status === "error") throw result.error;
    } catch (error) {
        patchRun(id, { stopping: false });
        notifications.show({
            id: "puzzle-generation",
            title: "Couldn't stop",
            message: puzzleErrorText(error),
            color: "red",
        });
    }
}

/** True once per run: the caller is the one to pass the new set on. */
export function claimPuzzleRunDelivery(id: string): boolean {
    const run = readRun();
    if (run?.id !== id || run.delivered) return false;
    patchRun(id, { delivered: true });
    return true;
}

/** Before clearing the saved data: without its id, a run could no longer be stopped. */
export async function stopActivePuzzleRun() {
    const run = readRun();
    if (run?.state === "running") await stopPuzzleRun(run.id);
}

/** Forgets a run that is over, so the window shows the setup again. */
export function dismissPuzzleRun() {
    if (readRun()?.state !== "running") store.set(puzzleRunAtom, null);
}

// Pick a run back up after a page reload.
const stored = readRun();
if (stored?.state === "running") void watchRun(stored.id);
