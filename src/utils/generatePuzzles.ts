import type { PuzzleGenerationEstimate } from "@/bindings";
import { findLc0Network } from "@/utils/lc0Networks";

/** Pure helpers for "Puzzles from your own games" (GeneratePuzzles.tsx). */

export const MIN_PUZZLE_NODES = 10_000;
export const MAX_PUZZLE_NODES = 5_000_000;
export const DEFAULT_PUZZLE_NODES = 250_000;
export const DEFAULT_PUZZLE_COUNT = 100;

// ---- Time and yield ----

/** Positions the engine has to look at to find `maxPuzzles` puzzles (Infinity for all). */
export function positionsNeeded(
    estimate: Pick<PuzzleGenerationEstimate, "positions" | "puzzlesPerThousandPositions">,
    maxPuzzles: number,
): number {
    const perPosition = estimate.puzzlesPerThousandPositions / 1000;
    if (!(perPosition > 0)) return estimate.positions;
    return Math.min(estimate.positions, Math.ceil(maxPuzzles / perPosition));
}

/** How long a run takes, in seconds; null when the engine's speed isn't known. */
export function estimateSeconds(
    estimate: PuzzleGenerationEstimate,
    nodes: number,
    maxPuzzles: number,
): number | null {
    // nodesPerSecond is the total over all workers.
    if (!(estimate.nodesPerSecond > 0)) return null;
    return (
        positionsNeeded(estimate, maxPuzzles) *
        (nodes / estimate.nodesPerSecond + estimate.overheadMs / 1000)
    );
}

/** Step of the "how many" slider for a given maximum. */
export function puzzleCountStep(max: number): number {
    if (max <= 100) return 1;
    if (max <= 500) return 5;
    if (max <= 2_000) return 10;
    return 10 ** Math.floor(Math.log10(max) - 2);
}

/** How many puzzles these games should give at least, rounded to the slider's step. */
export function expectedPuzzles(
    estimate: Pick<PuzzleGenerationEstimate, "positions" | "puzzlesPerThousandPositions">,
): number {
    const raw = (estimate.positions * estimate.puzzlesPerThousandPositions) / 1000;
    if (!Number.isFinite(raw) || raw <= 0) return 0;
    const step = puzzleCountStep(raw);
    // A handful of games can still hold a puzzle, so never round down to none.
    return Math.max(1, Math.floor(raw / step) * step);
}

// ---- Nodes slider: log10 space in hundredths, like Settings → Engine Defaults ----

export const nodesToSlider = (nodes: number) => Math.log10(nodes) * 100;

export function sliderToNodes(value: number): number {
    const raw = 10 ** (value / 100);
    // Two significant figures, so dragging lands on tidy numbers.
    const magnitude = 10 ** (Math.floor(Math.log10(raw) + 1e-9) - 1);
    const nodes = Math.round(raw / magnitude) * magnitude;
    return Math.min(MAX_PUZZLE_NODES, Math.max(MIN_PUZZLE_NODES, nodes));
}

export function nodesHint(nodes: number): string {
    if (nodes < 100_000) return "Quick: finds clear blunders, can miss deeper tactics.";
    if (nodes < 1_000_000) return "Balanced: finds most tactics.";
    return "Thorough: finds deeper tactics, but takes much longer.";
}

// ---- Wording ----

const plural = (n: number, unit: string) => `${n} ${unit}${n === 1 ? "" : "s"}`;

/** Rounded duration in words: "40 seconds", "6 minutes", "1 hour 20 minutes", "2 days". */
export function roughDuration(seconds: number): string {
    if (seconds <= 50) return `${Math.max(1, Math.ceil(seconds / 10)) * 10} seconds`;
    const minutes = Math.max(1, Math.round(seconds / 60));
    if (minutes < 60) return plural(minutes, "minute");
    if (minutes < 24 * 60) {
        const tens = Math.round(minutes / 10) * 10;
        const rest = tens % 60;
        const hours = Math.floor(tens / 60);
        return rest ? `${plural(hours, "hour")} ${rest} minutes` : plural(hours, "hour");
    }
    return plural(Math.round(minutes / (24 * 60)), "day");
}

/** Clock time a long run ends ("3:40 PM", "Tue 3:40 PM"); null for short runs. */
export function finishTime(seconds: number, now = new Date(), locale?: string): string | null {
    if (seconds < 20 * 60) return null;
    const end = new Date(now.getTime() + seconds * 1000);
    const time: Intl.DateTimeFormatOptions = { hour: "numeric", minute: "2-digit" };
    if (end.toDateString() === now.toDateString()) return end.toLocaleTimeString(locale, time);
    const day: Intl.DateTimeFormatOptions =
        seconds < 6 * 24 * 3600 ? { weekday: "short" } : { month: "short", day: "numeric" };
    return end.toLocaleString(locale, { ...day, ...time });
}

// ---- File name ----

/** The set's name as a safe file name without extension; "" if nothing is left. */
export function puzzleSetFileName(name: string): string {
    const clean = name
        .replace(/[\\/:*?"<>|\p{Cc}]/gu, " ")
        .replace(/\s+/g, " ")
        .trim()
        .replace(/(\.(duckdb|db3))+$/i, "")
        .slice(0, 80)
        .replace(/^[. ]+|[. ]+$/g, "");
    // Names Windows reserves for devices.
    return /^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$/i.test(clean) ? `${clean}_` : clean;
}

// ---- Engines ----

/**
 * Whether an engine searches the way the node slider assumes. Lc0 and its
 * networks (Maia, BT4, ...) do a few hundred slow nodes where Stockfish does
 * millions, so the same number would mean something else entirely.
 */
export function canMakePuzzles(engine: {
    id: string;
    name: string;
    path: string;
    settings?: { name: string; value: unknown }[] | null;
}): boolean {
    const file = engine.path.split(/[\\/]/).pop() ?? "";
    if (/^(lc0|lczero|leela|maia)/i.test(file)) return false;
    if (/\b(lc0|lczero|leela|maia)\b/i.test(engine.name)) return false;
    if (engine.settings?.some((s) => s.name.toLowerCase() === "weightsfile" && s.value)) {
        return false;
    }
    const known = findLc0Network(engine);
    return !known || known.key === "stockfish";
}

// ---- Whose games ----

/** Account name an import database belongs to ("Ann Chess.com"), if any. */
export function databaseOwner(title: string, filename: string): string | null {
    const match =
        title.match(/^(.+?) (?:Chess\.com|Lichess)$/i) ??
        filename.match(/^(.+)_(?:chesscom|lichess)\.(?:duckdb|db3)$/i);
    return match ? match[1].trim() : null;
}

/** Players by how many of these games they played, most first. */
export function playersByGames(
    games: { white: string; black: string }[],
): { name: string; games: number }[] {
    const counts = new Map<string, number>();
    for (const game of games) {
        for (const name of new Set([game.white, game.black])) {
            if (!name || name === "?" || name === "Unknown") continue;
            counts.set(name, (counts.get(name) ?? 0) + 1);
        }
    }
    return [...counts]
        .map(([name, count]) => ({ name, games: count }))
        .sort((a, b) => b.games - a.games || a.name.localeCompare(b.name));
}

/**
 * Whose games these most likely are: one of your own names if it plays here,
 * else someone in more than half of the sampled games, else nobody (null).
 */
export function likelyPlayer(
    ranked: { name: string; games: number }[],
    sampled: number,
    myNames: Set<string>,
): string | null {
    const mine = ranked.find((p) => myNames.has(p.name.toLowerCase()));
    if (mine) return mine.name;
    const top = ranked[0];
    return top && sampled >= 5 && top.games > sampled / 2 ? top.name : null;
}

/**
 * The picked players (empty for everyone) after choosing one more option, with
 * `player` null for "everyone". Normally that replaces the choice; with Shift held
 * (`several`) it adds the player, or takes them out again if they were in.
 */
export function pickPlayer(picked: string[], player: string | null, several: boolean): string[] {
    if (player === null) return [];
    if (!several) return [player];
    if (!picked.includes(player)) return [...picked, player];
    // Taking out the last one would quietly switch to everyone.
    return picked.length > 1 ? picked.filter((name) => name !== player) : picked;
}

/** Suggested set name for some players: "Ann games", "Ann + Bob games", "Ann + 2 others". */
export function playersLabel(names: string[]): string {
    if (names.length > 2) return `${names[0]} + ${names.length - 1} others`;
    return `${names.join(" + ")} games`;
}
