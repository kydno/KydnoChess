import { Group, Text, UnstyledButton } from "@mantine/core";
import { useAtom, useAtomValue, useSetAtom } from "jotai";
import { useContext, useEffect, useState } from "react";
import { useStore } from "zustand";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { activeTabAtom, enginesAtom } from "@/state/atoms";
import { engineDefaultsAtom } from "@/state/engineDefaults";
import {
  analysedByFamily,
  preAnalysisRunningFamily,
  reanalyseNonceFamily,
} from "@/state/preAnalysis";

const nodesLabel = (n: number) => `${n.toLocaleString()} ${n === 1 ? "node" : "nodes"}`;

/**
 * Under the Game Review title: which engine (and how many nodes) produced the
 * evaluations, then "Analyze again", which re-runs the background analysis with the
 * current default analysis engine — or, if that hasn't changed, says so in red.
 */
export default function AnalysedWith({ scoredMoves }: { scoredMoves: number }) {
  const store = useContext(TreeStateContext)!;
  const result = useStore(store, (s) => s.headers.result);
  const hasGame = useStore(store, (s) => (s.root.children[0]?.children.length ?? 0) > 0);
  const clearMainlineScores = useStore(store, (s) => s.clearMainlineScores);
  const tab = useAtomValue(activeTabAtom) ?? "";
  const [analysedBy, setAnalysedBy] = useAtom(analysedByFamily(tab));
  const running = useAtomValue(preAnalysisRunningFamily(tab));
  const setNonce = useSetAtom(reanalyseNonceFamily(tab));
  const current = useAtomValue(engineDefaultsAtom).analysis;
  const engines = useAtomValue(enginesAtom);
  const currentEngine = (engines ?? []).find((e) => e.id === current.engineId);
  const [error, setError] = useState<string | null>(null);

  // The error clears itself, or as soon as the default changes.
  useEffect(() => {
    if (!error) return;
    const t = setTimeout(() => setError(null), 5000);
    return () => clearTimeout(t);
  }, [error]);
  useEffect(() => setError(null), [current.engineId, current.nodes]);

  // Background analysis only runs on finished games, so only offer it there.
  const canReanalyse = !!result && result !== "*" && hasGame;

  let source: string | null = null;
  if (analysedBy) {
    source = `Analysed with ${analysedBy.engineName} · ${nodesLabel(analysedBy.nodes)}`;
  } else if (running && currentEngine) {
    source = `Analysing with ${currentEngine.name} · ${nodesLabel(current.nodes)}`;
  } else if (scoredMoves > 0) {
    // From the game file, an earlier session or live analysis.
    source = "Evaluations from earlier analysis";
  }
  if (!source) return null;

  function reanalyse() {
    if (!current.engineId || !currentEngine) {
      setError("Choose a default analysis engine in Settings → Engine Defaults first");
      return;
    }
    if (analysedBy && analysedBy.engineId === current.engineId && analysedBy.nodes === current.nodes) {
      setError(
        "Already analysed with your default — change the engine or nodes in Settings → Engine Defaults",
      );
      return;
    }
    setError(null);
    setAnalysedBy(null);
    clearMainlineScores();
    setNonce((n) => n + 1);
  }

  return (
    <Group justify="center" gap={6} mt={-6} wrap="wrap">
      <Text fz="xs" c="dimmed">
        {source}
      </Text>
      {canReanalyse && (
        <>
          <Text fz="xs" c="dimmed">
            ·
          </Text>
          <UnstyledButton
            onClick={reanalyse}
            className={error ? "reanalyse-link reanalyse-error" : "reanalyse-link"}
            fz="xs"
          >
            {error ?? "Analyze again"}
          </UnstyledButton>
        </>
      )}
    </Group>
  );
}
