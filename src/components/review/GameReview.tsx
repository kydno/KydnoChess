import {
  Box,
  Divider,
  Group,
  Paper,
  Progress,
  Stack,
  Text,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import { IconStarFilled, IconThumbUpFilled, IconCheck, IconX } from "@tabler/icons-react";
import { Fragment, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useStore } from "zustand";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { useOpenPlayerInDatabase } from "@/components/databases/useOpenPlayerInDatabase";
import { computeReview, MOVE_CLASSES, type MoveClass } from "@/utils/review";
import AnalysedWith from "./AnalysedWith";
import EvalGraph from "./EvalGraph";
import { useAtomValue } from "jotai";
import { activeTabAtom } from "@/state/atoms";
import { preAnalysisRunningFamily } from "@/state/preAnalysis";

export function ClassBadge({ cls, size = 22 }: { cls: MoveClass; size?: number }) {
  const info = MOVE_CLASSES.find((m) => m.key === cls)!;
  const icon =
    cls === "best" ? (
      <IconStarFilled size={size * 0.6} />
    ) : cls === "excellent" ? (
      <IconThumbUpFilled size={size * 0.6} />
    ) : cls === "good" ? (
      <IconCheck size={size * 0.62} stroke={3} />
    ) : cls === "miss" ? (
      <IconX size={size * 0.62} stroke={3} />
    ) : (
      <span style={{ fontSize: size * 0.48, fontWeight: 800, letterSpacing: -0.5 }}>
        {info.glyph}
      </span>
    );
  return (
    <Box
      w={size}
      h={size}
      style={{
        borderRadius: "50%",
        background: info.color,
        color: "white",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        flexShrink: 0,
      }}
    >
      {icon}
    </Box>
  );
}

function AccuracyBox({ value, light }: { value: number | null; light: boolean }) {
  return (
    <Box
      w={72}
      py={6}
      style={{
        borderRadius: 6,
        textAlign: "center",
        fontWeight: 700,
        fontSize: "1.15rem",
        background: light ? "#f8f8f8" : "#3a3733",
        color: light ? "#262421" : "#f8f8f8",
      }}
    >
      {value == null ? "–" : value.toFixed(1)}
    </Box>
  );
}

/**
 * "~12 seconds left" for the background analysis, from how fast the last few
 * moves were evaluated. Nothing until there's enough to go on.
 */
function formatTimeLeft(secs: number): string {
  if (secs < 60) return `~${secs} ${secs === 1 ? "second" : "seconds"} left`;
  const mins = Math.round(secs / 60);
  if (mins < 60) return `~${mins} ${mins === 1 ? "minute" : "minutes"} left`;
  const hours = Math.round((mins / 60) * 10) / 10;
  return `~${hours} ${hours === 1 ? "hour" : "hours"} left`;
}

// Kept out of render (refs and Date.now are read only in effects and timers),
// so the React Compiler can still optimise the Game Review panel.
function useTimeLeft(scored: number, total: number, analysing: boolean): string | null {
  const samples = useRef<{ t: number; scored: number }[]>([]);
  const progress = useRef({ scored, total });
  const [label, setLabel] = useState<string | null>(null);

  useEffect(() => {
    progress.current = { scored, total };
    const list = samples.current;
    if (!analysing) return;
    // Starting over (new game or "Analyze again") resets the measurement.
    if (list.length && scored < list[list.length - 1].scored) list.length = 0;
    if (!list.length || scored > list[list.length - 1].scored) list.push({ t: Date.now(), scored });
    if (list.length > 12) list.shift();
  }, [scored, total, analysing]);

  // Each run is measured on its own (time spent paused doesn't count), and the
  // estimate counts down once a second between moves.
  useEffect(() => {
    samples.current = [];
    if (!analysing) return;
    const id = setInterval(() => {
      const list = samples.current;
      const { scored, total } = progress.current;
      if (list.length < 3 || scored >= total) return setLabel(null);
      const first = list[0];
      const last = list[list.length - 1];
      const perMove = (last.t - first.t) / (last.scored - first.scored);
      if (!Number.isFinite(perMove) || perMove <= 0) return setLabel(null);
      const left = (total - scored) * perMove - (Date.now() - last.t);
      setLabel(formatTimeLeft(Math.max(1, Math.round(left / 1000))));
    }, 1000);
    return () => {
      clearInterval(id);
      setLabel(null);
    };
  }, [analysing]);

  return analysing && scored < total ? label : null;
}

/** A player's name in the review; click it to see your games against them in the database. */
function PlayerName({
  name,
  fallback,
  style,
}: {
  name: string | null | undefined;
  fallback: string;
  style: React.CSSProperties;
}) {
  const openPlayer = useOpenPlayerInDatabase();
  if (!name) {
    return (
      <Text fw={600} fz="sm" style={style} truncate>
        {fallback}
      </Text>
    );
  }
  return (
    <Tooltip label={`Your games against ${name}`} openDelay={400}>
      <UnstyledButton
        onClick={() => void openPlayer(name)}
        className="review-player-link"
        style={{ ...style, minWidth: 0 }}
      >
        <Text fw={600} fz="sm" truncate inherit>
          {name}
        </Text>
      </UnstyledButton>
    </Tooltip>
  );
}

/** Chess.com-style game review: eval graph, accuracy and move breakdown per player. */
export default function GameReview() {
  const store = useContext(TreeStateContext)!;
  const root = useStore(store, (s) => s.root);
  const headers = useStore(store, (s) => s.headers);
  const review = useMemo(() => computeReview(root), [root]);
  const goToMove = useStore(store, (s) => s.goToMove);
  const activeTab = useAtomValue(activeTabAtom) ?? "";
  const analysing = useAtomValue(preAnalysisRunningFamily(activeTab));
  const timeLeft = useTimeLeft(review.scoredMoves, review.totalMoves, analysing);

  // Jump to the first move of this class played by `side` (odd plies are White's).
  function goToFirst(cls: MoveClass, side: "white" | "black") {
    const p = review.points.find(
      (pt) => pt.cls === cls && (pt.ply % 2 === 1) === (side === "white"),
    );
    if (p) goToMove(p.path);
  }

  if (review.totalMoves === 0) return null;

  const pct = review.totalMoves ? (review.scoredMoves / review.totalMoves) * 100 : 0;
  const white = headers.white || "White";
  const black = headers.black || "Black";

  const col = { width: 72, flexShrink: 0, textAlign: "center" as const };

  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group justify="center" gap={8}>
          <IconStarFilled size="1.1rem" color="var(--mantine-primary-color-filled)" />
          <Text fw={700} fz="lg">
            Game Review
          </Text>
        </Group>
        <AnalysedWith scoredMoves={review.scoredMoves} />

        <EvalGraph height={96} />

        {pct < 100 && (
          <Stack gap={4}>
            <Progress value={pct} size="xs" color="#81b64c" animated={analysing} />
            <Text fz="xs" c="dimmed" ta="center">
              {analysing
                ? `Analysing game · ${review.scoredMoves}/${review.totalMoves} moves${timeLeft ? ` · ${timeLeft}` : ""}`
                : `${review.scoredMoves}/${review.totalMoves} moves analysed`}
            </Text>
          </Stack>
        )}

        <Group wrap="nowrap" gap="xs">
          <Text fw={600} flex={1}>
            Players
          </Text>
          <PlayerName name={headers.white} fallback={white} style={col} />
          <Box w={22} />
          <PlayerName name={headers.black} fallback={black} style={col} />
        </Group>
        <Group wrap="nowrap" gap="xs">
          <Text fw={600} flex={1}>
            Accuracy
          </Text>
          <AccuracyBox value={review.white.accuracy} light />
          <Box w={22} />
          <AccuracyBox value={review.black.accuracy} light={false} />
        </Group>

        <Divider />

        {MOVE_CLASSES.map((m) => (
          <Group key={m.key} wrap="nowrap" gap="xs">
            <Text fw={600} flex={1}>
              {m.label}
            </Text>
            {(["white", "black"] as const).map((side, idx) => {
              const count = review[side].counts[m.key];
              const cell = (
                <Text
                  key={side}
                  fw={700}
                  style={{
                    ...col,
                    color: m.color,
                    cursor: count > 0 ? "pointer" : undefined,
                    textDecoration: "none",
                  }}
                  onClick={count > 0 ? () => goToFirst(m.key, side) : undefined}
                  title={count > 0 ? `Go to ${side}'s first ${m.label.toLowerCase()}` : undefined}
                >
                  {count}
                </Text>
              );
              return idx === 0 ? (
                <Fragment key={side}>
                  {cell}
                  <ClassBadge cls={m.key} />
                </Fragment>
              ) : (
                cell
              );
            })}
          </Group>
        ))}
      </Stack>
    </Paper>
  );
}
