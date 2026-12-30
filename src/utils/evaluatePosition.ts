import equal from "fast-deep-equal";
import { commands, events, type Score } from "@/bindings";
import type { LocalEngine } from "@/utils/engines";
import type { EngineBest } from "@/utils/review";
import { RECONNECTED_EVENT } from "@/web/reconnect";

export type Evaluation = {
    score: Score;
    best: EngineBest | null;
    /** The engine's main line, starting with its best move (UCI). */
    line: string[];
};

/**
 * Evaluates the position after `moves` for the Game Review. Null when the engine has no answer
 * (or `signal` was aborted); "retry" when the request never reached it, e.g. because the backend
 * restarted or the connection dropped, so the same position should be asked again.
 */
export function evaluatePosition({
    engine,
    tab,
    nodes,
    fen,
    moves,
    options = {},
    signal,
}: {
    engine: LocalEngine;
    tab: string;
    nodes: number;
    fen: string;
    moves: string[];
    /** Engine options that replace the engine's own settings. */
    options?: Record<string, string>;
    signal?: AbortSignal;
}): Promise<Evaluation | null | "retry"> {
    return new Promise((resolvePromise) => {
        const settle = (result: Evaluation | null | "retry") => {
            window.removeEventListener(RECONNECTED_EVENT, onReconnect);
            signal?.removeEventListener("abort", onAbort);
            unlisten.then((f) => f());
            resolvePromise(result);
        };
        // After the backend connection drops and comes back, a result from
        // before the drop is lost: ask again.
        const onReconnect = () => settle("retry");
        const onAbort = () => settle(null);
        const unlisten = events.bestMovesPayload.listen(({ payload }) => {
            if (payload.tab !== tab || payload.progress < 100) return;
            if (payload.fen !== fen || !equal(payload.moves, moves)) return;
            const [first, second] = payload.bestLines;
            if (!first) return settle(null);
            // The top move and the runner-up (MultiPV 2) let the review tell
            // "Best" (the engine's choice) and "Great" (the only good move) apart.
            settle({
                score: first.score,
                best: first.uciMoves[0]
                    ? { best: first.uciMoves[0], second: second?.score ?? null }
                    : null,
                line: first.uciMoves,
            });
        });
        window.addEventListener(RECONNECTED_EVENT, onReconnect);
        signal?.addEventListener("abort", onAbort);
        if (signal?.aborted) return settle(null);

        const replaced = { MultiPV: "2", ...options };
        const extraOptions = [
            ...(engine.settings ?? [])
                .filter((o) => !(o.name in replaced))
                .map((o) => ({ name: o.name, value: o.value?.toString() ?? "" })),
            ...Object.entries(replaced).map(([name, value]) => ({ name, value })),
        ];
        commands
            .getBestMoves(
                engine.id,
                engine.path,
                tab,
                { t: "Nodes", c: nodes },
                { fen, moves, extraOptions },
            )
            .then(
                (r) => {
                    if (r.status === "error") settle(null);
                },
                () => settle("retry"),
            );
    });
}
