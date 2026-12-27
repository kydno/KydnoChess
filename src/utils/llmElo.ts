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

export type LlmElo = EloRow & {
    /** The rating was measured at a different effort level than the one asked for. */
    otherEffort: boolean;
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

/**
 * The rating of `modelId` at `effort` (null: the model has no effort levels, so it answers
 * without thinking). Falls back to the nearest level that was tested.
 */
export function findElo(
    rows: EloRow[],
    modelId: string,
    effort: Exclude<LlmEffort, "default"> | null,
): LlmElo | null {
    const key = modelKey(modelId);
    const wanted = EFFORT_ORDER.indexOf(effort ?? "none");
    const distance = (row: EloRow) => {
        if (row.effort === null) return 0;
        if (row.effort === "thinking") return wanted === 0 ? 10 : 0.5;
        const steps = Math.abs(EFFORT_ORDER.indexOf(row.effort) - wanted);
        // Thinking or not matters more than how much.
        return steps && (row.effort === "none" || wanted === 0) ? steps + 10 : steps;
    };
    const best = rows
        .filter((r) => r.model === key)
        .sort((a, b) => distance(a) - distance(b) || b.games - a.games)[0];
    return best ? { ...best, otherEffort: distance(best) > 0 } : null;
}
