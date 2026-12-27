import type { GoMode } from "@/bindings";
import { DEFAULT_OPPONENT_NODES } from "@/state/engineDefaults";
import type { EngineSettings, LocalEngine } from "./engines";
import { suggestedNodes } from "./lc0Networks";

/** The engine you last started a game with, set up as it was. */
export type LastOpponent = {
    engineId: string;
    go: GoMode;
    settings?: EngineSettings;
};

/**
 * What the Play Chess setup starts with when you choose an engine: your last
 * opponent, or the first engine there is if you have none (or removed it).
 */
export function startingOpponent(
    engines: LocalEngine[],
    last: LastOpponent | null,
): { engine: LocalEngine | null; go: GoMode; engineSettings?: EngineSettings } {
    const engine = engines.find((e) => e.id === last?.engineId);
    if (engine && last) {
        return {
            engine,
            go: last.go,
            engineSettings: last.settings ?? engine.settings ?? undefined,
        };
    }
    const first = engines[0] ?? null;
    const nodes = (first && suggestedNodes(first, "opponent")) ?? DEFAULT_OPPONENT_NODES;
    return {
        engine: first,
        go: { t: "Nodes", c: nodes },
        engineSettings: first?.settings ?? undefined,
    };
}
