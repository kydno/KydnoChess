// How well each LLM plays chess, from LLM Chess Benchmark (chessbenchllm.onrender.com):
// games against engines and other LLMs, on the Lichess Classical rating scale, listed
// per model and effort level, e.g. "claude-opus-5.6 (low)".
import { fetch as proxyFetch } from "@tauri-apps/plugin-http";
import type { LlmEffort } from "@/state/llm";

export const LEADERBOARD_URL = "https://chessbenchllm.onrender.com/";

export type EloRow = {
    /** `modelKey` of the model. */
    model: string;
    /** Effort level, "thinking" (on, no level given) or null (not stated). */
    effort: Exclude<LlmEffort, "default"> | "thinking" | null;
    rating: number;
    /** Half the width of the 95% interval. */
    margin: number;
    games: number;
};

/** One spelling per model: "anthropic/claude-opus-5.6:batch" and "claude-opus-5-6" match. */
export function modelKey(id: string): string {
    return id
        .toLowerCase()
        .replace(/^.*\//, "")
        .replace(/:.*$/, "")
        .replace(/-(latest|20\d{6}|20\d\d-\d\d-\d\d)$/, "")
        .replaceAll(".", "-");
}

/** Every effort level there is, lowest first. */
export const EFFORT_ORDER = ["none", "minimal", "low", "medium", "high", "xhigh", "max"] as const;

type ApiRow = {
    player_id: string;
    rating: number;
    rating_deviation: number;
    games_played: number;
    is_engine?: boolean;
};

export function parseLeaderboard(rows: ApiRow[]): EloRow[] {
    return rows
        .filter((r) => !r.is_engine && Number.isFinite(r.rating))
        .map((r) => {
            const [, name, level] = r.player_id.match(/^(.*?)(?: \(([^)]*)\))?$/)!;
            const effort = level === "no thinking" ? "none" : level;
            return {
                model: modelKey(name),
                effort:
                    effort === "thinking" || EFFORT_ORDER.some((e) => e === effort)
                        ? (effort as EloRow["effort"])
                        : null,
                rating: Math.round(r.rating),
                margin: Math.round(1.96 * r.rating_deviation),
                games: r.games_played,
            };
        });
}

export async function fetchLeaderboard(): Promise<EloRow[]> {
    const res = await proxyFetch(`${LEADERBOARD_URL}api/leaderboard`);
    if (!res.ok) throw new Error(`Leaderboard error ${res.status}`);
    return parseLeaderboard(await res.json());
}

/** The rating of `modelId` measured at exactly this level, if there is one. */
export function findExactElo(
    rows: EloRow[],
    modelId: string,
    effort: EloRow["effort"],
): EloRow | null {
    const key = modelKey(modelId);
    return rows.find((r) => r.model === key && r.effort === effort) ?? null;
}

/**
 * The rating of `modelId` at `effort` (null: the model has no effort levels, so it answers
 * without thinking). Also takes a rating listed without a level, but never one measured at
 * a different level.
 */
export function findElo(
    rows: EloRow[],
    modelId: string,
    effort: Exclude<LlmEffort, "default"> | null,
): EloRow | null {
    const level = effort ?? "none";
    return (
        findExactElo(rows, modelId, level) ??
        (level === "none" ? null : findExactElo(rows, modelId, "thinking")) ??
        findExactElo(rows, modelId, null)
    );
}
