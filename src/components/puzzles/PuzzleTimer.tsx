import { Paper, Text } from "@mantine/core";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { formatTime } from "@/utils/format";
import type { TimerReading } from "./usePuzzleTimer";

/** Shows the running timer, or `storedMs` when it isn't running. Greyed out while paused. */
function PuzzleTimer({
  readTimer,
  storedMs,
}: {
  readTimer: () => TimerReading | null;
  storedMs: number;
}) {
  const { t } = useTranslation();
  const [reading, setReading] = useState<TimerReading | null>(null);

  useEffect(() => {
    const interval = setInterval(() => {
      const next = readTimer();
      // Nothing to redraw while the timer is standing still.
      setReading((shown) =>
        shown?.ms === next?.ms && shown?.paused === next?.paused ? shown : next,
      );
    }, 100);
    return () => clearInterval(interval);
  }, [readTimer]);

  const paused = reading?.paused ?? false;
  return (
    <Paper withBorder p="xs" style={{ opacity: paused ? 0.5 : 1 }}>
      <Text size="xs" c="dimmed">
        {paused ? "Paused" : t("Puzzle.Time")}
      </Text>
      <Text fw={700} size="lg" ff="monospace" c={paused ? "dimmed" : undefined}>
        {formatTime(reading?.ms ?? storedMs)}
      </Text>
    </Paper>
  );
}

export default PuzzleTimer;
