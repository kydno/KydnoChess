import { useAtomValue, useStore as useJotaiStore } from "jotai";
import { useContext, useEffect, useState } from "react";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { activeTabAtom, tabsAtom } from "@/state/atoms";
import { analysedByFamily, engineBestFamily, preAnalysisStoppedFamily } from "@/state/preAnalysis";
import {
  dbGameKey,
  patchRecentGameAtom,
  recentGamesAtom,
  tabRecentGameAtom,
  upsertRecentGameAtom,
} from "@/state/recentGames";
import { mainlineNodes, snapshotGame } from "@/utils/recentGames";
import type { EngineBest } from "@/utils/review";

const SAVE_EVERY_MS = 1500;

/**
 * Keeps "Recent games" up to date for the analysis tab it's mounted in:
 * database games and games played in KydnoChess are recorded with their
 * evaluations and how far you've stepped through them. Reopening one restores
 * the saved evaluations, so pre-analysis carries on where it stopped.
 */
export default function RecentGameTracker() {
  const tree = useContext(TreeStateContext)!;
  const jotai = useJotaiStore();
  // Pinned to the tab this board mounted in, so a tab switch can't mix games up.
  const [myTabId] = useState(() => jotai.get(activeTabAtom));
  const tab = useAtomValue(tabsAtom).find((t) => t.value === myTabId);
  const tabKeys = useAtomValue(tabRecentGameAtom);

  const origin = tab?.gameOrigin;
  const key =
    origin?.kind === "database"
      ? dbGameKey(origin.database, origin.gameId)
      : myTabId
        ? tabKeys[myTabId]
        : undefined;

  useEffect(() => {
    if (!key) return;
    const isDb = origin?.kind === "database";

    // A game you stopped stays stopped when you reopen it.
    const saved = jotai.get(recentGamesAtom).find((g) => g.key === key);
    if (saved?.analysisStopped) jotai.set(preAnalysisStoppedFamily(myTabId ?? ""), true);

    // Restore saved evaluations onto a matching mainline. After a page reload
    // the moves load a moment later, so wait for them: saving before restoring
    // would overwrite the saved analysis with an empty one.
    let restored = false;
    const restore = (): boolean => {
      const { root } = tree.getState();
      if (root.children.length === 0) return false;
      restored = true;
      const saved = jotai.get(recentGamesAtom).find((g) => g.key === key);
      const line = mainlineNodes(root);
      if (!saved || saved.scores.length !== line.length || saved.totalMoves !== line.length - 1) {
        return true;
      }
      const sameMoves = saved.sanLine === line.map((n) => n.san ?? "").join(" ");
      if (sameMoves) {
        if (saved.analysedBy) jotai.set(analysedByFamily(myTabId ?? ""), saved.analysedBy);
        if (saved.engineBest?.length === line.length) {
          const bestByFen: Record<string, EngineBest> = {};
          line.forEach((node, ply) => {
            const best = saved.engineBest?.[ply];
            if (best) bestByFen[node.fen] = best;
          });
          jotai.set(engineBestFamily(myTabId ?? ""), (m) => ({ ...bestByFen, ...m }));
        }
        line.forEach((node, ply) => {
          const score = saved.scores[ply];
          if (score && !node.score) tree.getState().setScoreAt(Array(ply).fill(0), score);
        });
      }
      return true;
    };
    restore();

    // Opening the game moves it to the top of Recent games, even if its
    // moves arrive after this first call.
    let pendingTop = false;
    const record = (top: boolean) => {
      if (!restored && !restore()) {
        pendingTop ||= top;
        return;
      }
      if (pendingTop) {
        top = true;
        pendingTop = false;
      }
      const { root, headers, position } = tree.getState();
      if (root.children.length === 0) return;
      const current = jotai.get(recentGamesAtom).find((g) => g.key === key);
      const onMainline = position.every((i) => i === 0);
      const furthestPly = Math.max(current?.furthestPly ?? 0, onMainline ? position.length : 0);
      const snap = {
        ...snapshotGame(root, headers),
        sanLine: mainlineNodes(root)
          .map((n) => n.san ?? "")
          .join(" "),
        furthestPly,
        analysedBy: jotai.get(analysedByFamily(myTabId ?? "")),
        analysisStopped: jotai.get(preAnalysisStoppedFamily(myTabId ?? "")),
        engineBest: (() => {
          const best = jotai.get(engineBestFamily(myTabId ?? ""));
          return mainlineNodes(root).map((n) => best[n.fen] ?? null);
        })(),
      };
      if (top || !current) {
        jotai.set(upsertRecentGameAtom, {
          key,
          source: current?.source ?? (isDb ? "database" : "played"),
          ...(isDb && origin?.kind === "database"
            ? { database: origin.database, gameId: origin.gameId }
            : {}),
          ...snap,
          lastOpened: Date.now(),
        });
      } else {
        jotai.set(patchRecentGameAtom, key, snap);
      }
    };

    record(true);
    let timer: ReturnType<typeof setTimeout> | null = null;
    const unsubscribe = tree.subscribe(() => {
      if (timer) return;
      timer = setTimeout(() => {
        timer = null;
        record(false);
      }, SAVE_EVERY_MS);
    });
    // Pressing Stop (or a finished run) changes no moves, so save those right away too.
    const unsubStopped = jotai.sub(preAnalysisStoppedFamily(myTabId ?? ""), () => record(false));
    const unsubAnalysedBy = jotai.sub(analysedByFamily(myTabId ?? ""), () => record(false));
    const unsubBest = jotai.sub(engineBestFamily(myTabId ?? ""), () => {
      if (timer) return;
      timer = setTimeout(() => {
        timer = null;
        record(false);
      }, SAVE_EVERY_MS);
    });
    return () => {
      unsubscribe();
      unsubStopped();
      unsubAnalysedBy();
      unsubBest();
      if (timer) clearTimeout(timer);
      record(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, tree, jotai, myTabId]);

  return null;
}
