import { Group, Text, Tooltip, UnstyledButton } from "@mantine/core";
import { useAtom, useAtomValue, useSetAtom } from "jotai";
import { useContext, useEffect, useState } from "react";
import { useStore } from "zustand";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { activeTabAtom, enginesAtom } from "@/state/atoms";
import { engineDefaultsAtom } from "@/state/engineDefaults";
import {
  analysedByFamily,
  engineBestFamily,
  preAnalysisRequestedFamily,
  preAnalysisRunningFamily,
  preAnalysisStoppedFamily,
  reanalyseNonceFamily,
} from "@/state/preAnalysis";
import { suggestedNodes } from "@/utils/lc0Networks";

const SAME_DEFAULT = "Already analysed with your default";

const nodesLabel = (n: number) => `${n.toLocaleString()} ${n === 1 ? "node" : "nodes"}`;

/**
 * Under the Game Review title: which engine (and how many nodes) produced the
 * evaluations, then "Analyze again", which re-runs the background analysis with the
 * current default analysis engine — or, if that hasn't changed, says so in red, and
 * a click on that runs it again anyway (a stopped, unfinished run just resumes).
 * While it runs, "Stop analysis".
 */
export default function AnalysedWith({
  scoredMoves,
  engineChecked,
  totalMoves,
}: {
  scoredMoves: number;
  /** Moves rated with the engine's top move known (older analyses lack it). */
  engineChecked: number;
  totalMoves: number;
}) {
  const store = useContext(TreeStateContext)!;
  const result = useStore(store, (s) => s.headers.result);
  const hasGame = useStore(store, (s) => (s.root.children[0]?.children.length ?? 0) > 0);
  const clearMainlineScores = useStore(store, (s) => s.clearMainlineScores);
  const tab = useAtomValue(activeTabAtom) ?? "";
  const [analysedBy, setAnalysedBy] = useAtom(analysedByFamily(tab));
  const running = useAtomValue(preAnalysisRunningFamily(tab));
  const setNonce = useSetAtom(reanalyseNonceFamily(tab));
  const setEngineBest = useSetAtom(engineBestFamily(tab));
  const [stopped, setStopped] = useAtom(preAnalysisStoppedFamily(tab));
  const setRequested = useSetAtom(preAnalysisRequestedFamily(tab));
  const current = useAtomValue(engineDefaultsAtom).analysis;
  const engines = useAtomValue(enginesAtom);
  const currentEngine = (engines ?? []).find((e) => e.id === current.engineId);
  // The error is tied to the default it was about, so changing the default
  // clears it; otherwise it clears itself after a few seconds.
  const settingsKey = `${current.engineId}|${current.nodes}`;
  const [errorState, setErrorState] = useState<{ text: string; key: string } | null>(null);
  const error = errorState?.key === settingsKey ? errorState.text : null;
  useEffect(() => {
    if (!errorState) return;
    const t = setTimeout(() => setErrorState(null), 5000);
    return () => clearTimeout(t);
  }, [errorState]);
  const setError = (text: string | null) => setErrorState(text ? { text, key: settingsKey } : null);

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
  } else if (canReanalyse) {
    source = "Not analysed yet";
  }
  if (!source) return null;

  // Far fewer nodes than suggested for this network: ratings can be off, so say so.
  const usedEngineId = analysedBy?.engineId ?? (running ? current.engineId : null);
  const usedNodes = analysedBy?.nodes ?? current.nodes;
  const usedEngine = (engines ?? []).find((e) => e.id === usedEngineId);
  const suggestion = usedEngine ? suggestedNodes(usedEngine, "analysis") : null;
  const lowNodes = suggestion != null && usedNodes < suggestion / 4;

  const sameDefault =
    !!analysedBy && analysedBy.engineId === current.engineId && analysedBy.nodes === current.nodes;
  const nothingYet = !analysedBy && scoredMoves === 0;
  const unfinished = scoredMoves < totalMoves || engineChecked < totalMoves;
  const actionLabel = nothingYet
    ? "Analyze game"
    : sameDefault && unfinished && stopped
      ? "Continue analysis"
      : "Analyze again";

  function reanalyse(event: React.MouseEvent) {
    // The red text appears under the pointer: a double click isn't a choice.
    if (error === SAME_DEFAULT && event.detail > 1) return;
    if (!current.engineId || !currentEngine) {
      setError("Choose a default analysis engine in Settings → Engine Defaults first");
      return;
    }
    // Nothing analysed yet, or a stopped/unfinished run with the same
    // settings: (re)start from where it is, keeping what's already done.
    if (nothingYet || (sameDefault && unfinished)) {
      setError(null);
      setStopped(false);
      setRequested(true);
      return;
    }
    if (sameDefault && error !== SAME_DEFAULT) {
      setError(SAME_DEFAULT);
      return;
    }
    setError(null);
    setStopped(false);
    setRequested(true);
    setAnalysedBy(null);
    setEngineBest({});
    clearMainlineScores();
    setNonce((n) => n + 1);
  }

  const stop = () => {
    setError(null);
    setStopped(true);
  };

  return (
    <Group justify="center" gap={6} mt={-6} wrap="wrap">
      <Text fz="xs" c="dimmed">
        {source}
      </Text>
      {lowNodes && (
        <Tooltip
          label={`Fewer nodes than suggested (${suggestion?.toLocaleString()}) — some ratings may be off`}
          openDelay={300}
        >
          <Text fz="xs" c="yellow.7">
            low nodes
          </Text>
        </Tooltip>
      )}
      {canReanalyse && (
        <>
          <Text fz="xs" c="dimmed">
            ·
          </Text>
          <UnstyledButton
            onClick={reanalyse}
            className={error ? "reanalyse-link reanalyse-error" : "reanalyse-link"}
            fz="xs"
            title={error === SAME_DEFAULT ? "Analyze it again anyway" : undefined}
          >
            {error ?? actionLabel}
          </UnstyledButton>
          {running && !error && (
            <>
              <Text fz="xs" c="dimmed">
                ·
              </Text>
              <UnstyledButton onClick={stop} className="reanalyse-link" fz="xs">
                Stop analysis
              </UnstyledButton>
            </>
          )}
        </>
      )}
    </Group>
  );
}
