import { makeUci } from "chessops";
import equal from "fast-deep-equal";
import { useAtomValue, useSetAtom } from "jotai";
import { useContext, useEffect } from "react";
import { useStore } from "zustand";
import { commands, events, type Score } from "@/bindings";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { activeTabAtom, enginesAtom } from "@/state/atoms";
import { engineDefaultsAtom } from "@/state/engineDefaults";
import {
  analysedByFamily,
  preAnalysisRunningFamily,
  reanalyseNonceFamily,
} from "@/state/preAnalysis";
import { RECONNECTED_EVENT } from "@/web/reconnect";
import type { TreeNode } from "@/utils/treeReducer";
import { positionFromFen } from "@/utils/chessops";
import type { LocalEngine } from "@/utils/engines";

type MainlineEntry = { node: TreeNode; path: number[]; moves: string[] };

function mainline(root: TreeNode): MainlineEntry[] {
  const out: MainlineEntry[] = [{ node: root, path: [], moves: [] }];
  let node = root;
  let path: number[] = [];
  let moves: string[] = [];
  while (node.children.length > 0) {
    node = node.children[0];
    path = [...path, 0];
    moves = node.move ? [...moves, makeUci(node.move)] : moves;
    out.push({ node, path, moves });
  }
  return out;
}

const isOnMainline = (position: number[]) => position.every((i) => i === 0);

/**
 * As soon as a loaded, finished game is opened, this evaluates every mainline
 * position in the background with the default analysis engine (Settings → Engine
 * Defaults) and stores each score on its node, so the eval bar, graph and Game
 * Review fill in while you look through the game.
 */
export default function GamePreAnalysis() {
  const store = useContext(TreeStateContext)!;
  const result = useStore(store, (s) => s.headers.result);
  const gameLength = useStore(store, (s) => mainline(s.root).length);
  const rootFen = useStore(store, (s) => s.root.fen);
  const activeTab = useAtomValue(activeTabAtom);
  const analysisDefault = useAtomValue(engineDefaultsAtom).analysis;
  const engines = useAtomValue(enginesAtom);
  const setRunning = useSetAtom(preAnalysisRunningFamily(activeTab ?? ""));
  const setAnalysedBy = useSetAtom(analysedByFamily(activeTab ?? ""));
  const reanalyseNonce = useAtomValue(reanalyseNonceFamily(activeTab ?? ""));
  const engine = (engines ?? []).find(
    (e): e is LocalEngine => e.type === "local" && e.id === analysisDefault.engineId,
  );

  const engineOptionsKey = JSON.stringify(engine?.settings ?? []);

  // Start right away for a finished game (re-evaluated if another game is loaded).
  const armed = !!result && result !== "*" && gameLength > 2;

  useEffect(() => {
    if (!armed || !engine || !activeTab) return;
    const tab = `${activeTab}-preanalysis`;
    let cancelled = false;
    // "retry": the request never reached the engine (e.g. the backend restarted or
    // the connection dropped) — try the same position again instead of giving up.
    let settle: ((s: Score | null | "retry") => void) | null = null;
    const skipped = new Set<string>();

    const evaluate = (fen: string, moves: string[]) =>
      new Promise<Score | null | "retry">((outerResolve) => {
        // After the backend connection drops and comes back, a result from
        // before the drop is lost: ask again.
        const onReconnect = () => {
          unlisten.then((f) => f());
          resolve("retry");
        };
        window.addEventListener(RECONNECTED_EVENT, onReconnect);
        const resolve = (v: Score | null | "retry") => {
          window.removeEventListener(RECONNECTED_EVENT, onReconnect);
          outerResolve(v);
        };
        settle = resolve;
        const unlisten = events.bestMovesPayload.listen(({ payload }) => {
          if (payload.tab !== tab || payload.progress < 100) return;
          if (payload.fen !== fen || !equal(payload.moves, moves)) return;
          unlisten.then((f) => f());
          resolve((payload.bestLines[0]?.score as Score | undefined) ?? null);
        });
        const extraOptions = (engine.settings ?? [])
          .filter((o) => o.name !== "MultiPV")
          .map((o) => ({ name: o.name, value: o.value?.toString() ?? "" }));
        extraOptions.push({ name: "MultiPV", value: "1" });
        commands
          .getBestMoves(
            engine.id,
            engine.path,
            tab,
            { t: "Nodes", c: analysisDefault.nodes },
            { fen, moves, extraOptions },
          )
          .then(
            (r) => {
              if (r.status === "error") {
                unlisten.then((f) => f());
                resolve(null);
              }
            },
            () => {
              unlisten.then((f) => f());
              resolve("retry");
            },
          );
      });

    setRunning(true);
    (async () => {
      while (!cancelled) {
        const { root, position } = store.getState();
        const line = mainline(root);
        const here = isOnMainline(position) ? Math.min(position.length, line.length - 1) : 0;
        // The rest of the game first, then anything before the current move.
        const order = [...line.slice(here + 1), ...line.slice(0, here + 1).reverse()];
        const next = order.find((m) => {
          if (m.node.score || skipped.has(m.node.fen)) return false;
          const [pos] = positionFromFen(m.node.fen);
          return !!pos && !pos.isEnd();
        });
        if (!next) break;

        const score = await evaluate(root.fen, next.moves);
        if (cancelled) break;
        if (score === "retry") {
          await new Promise((r) => setTimeout(r, 2000));
          continue;
        }
        if (score) {
          // Re-resolve the node: the tree may have changed while we waited.
          const now = mainline(store.getState().root).find((m) => equal(m.moves, next.moves));
          if (now && !now.node.score) {
            store.getState().setScoreAt(now.path, score);
            setAnalysedBy({ engineId: engine.id, engineName: engine.name, nodes: analysisDefault.nodes });
          }
          else if (!now) skipped.add(next.node.fen);
        } else {
          skipped.add(next.node.fen);
        }
      }
      if (!cancelled) {
        setRunning(false);
        void commands.killEngines(tab);
      }
    })();

    return () => {
      cancelled = true;
      setRunning(false);
      settle?.(null);
      void commands.killEngines(tab);
    };
  }, [
    armed,
    engine?.id,
    engine?.path,
    analysisDefault.nodes,
    activeTab,
    store,
    setRunning,
    rootFen,
    reanalyseNonce,
    setAnalysedBy,
    // Restart when the engine's own options (threads, backend…) change.
    engineOptionsKey,
  ]);

  return null;
}
