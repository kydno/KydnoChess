import { Badge, Box, Group, Text, Tooltip, UnstyledButton } from "@mantine/core";
import { IconClock, IconDatabase, IconRobot, IconUsers } from "@tabler/icons-react";
import dayjs from "dayjs";
import relativeTime from "dayjs/plugin/relativeTime";
import type { ReactNode } from "react";
import { type AnalysisStatus, analysisStatus, type RecentGame } from "@/state/recentGames";
import classes from "./NewTabHome.module.css";

dayjs.extend(relativeTime);

const STATUS: Record<AnalysisStatus, { label: string; color: string }> = {
  new: { label: "Not analysed", color: "gray" },
  partial: { label: "Analysing", color: "yellow" },
  unreviewed: { label: "Not reviewed", color: "blue" },
  done: { label: "Reviewed", color: "teal" },
};

function statusLabel(g: RecentGame, status: AnalysisStatus) {
  if (status === "partial" && g.totalMoves > 0) {
    return `Analysed ${Math.round((g.scoredMoves / g.totalMoves) * 100)}%`;
  }
  if (status === "unreviewed" && g.furthestPly > 0) {
    return `Reviewed to move ${Math.ceil(g.furthestPly / 2)}`;
  }
  return STATUS[status].label;
}

export function recentGameIcon(g: RecentGame, size = 20) {
  if (g.source === "database") return <IconDatabase size={size} />;
  return /engine/i.test(g.headers.event ?? "") ? (
    <IconRobot size={size} />
  ) : (
    <IconUsers size={size} />
  );
}

/** One row in Home → Recent games and the Suggested panel. */
export function GameRow({
  icon,
  title,
  subtitle,
  badge,
  time,
  onOpen,
}: {
  icon: ReactNode;
  title: string;
  subtitle?: string;
  badge?: { label: string; color: string };
  time?: number;
  onOpen: () => void;
}) {
  return (
    <UnstyledButton
      onClick={onOpen}
      px="sm"
      py={6}
      style={{ borderRadius: "var(--mantine-radius-sm)" }}
      className={classes.recentFileRow}
    >
      <Group justify="space-between" wrap="nowrap">
        <Group gap="xs" wrap="nowrap" style={{ minWidth: 0 }}>
          <Box style={{ flexShrink: 0, color: "var(--mantine-color-dimmed)", display: "flex" }}>
            {icon}
          </Box>
          <Text size="sm" truncate fw={500}>
            {title}
          </Text>
          {subtitle && (
            <Text size="xs" c="dimmed" style={{ flexShrink: 0 }}>
              {subtitle}
            </Text>
          )}
          {badge && (
            <Badge size="sm" variant="light" color={badge.color} style={{ flexShrink: 0 }}>
              {badge.label}
            </Badge>
          )}
        </Group>
        {time !== undefined && (
          <Tooltip label={dayjs(time).format("YYYY-MM-DD HH:mm")}>
            <Group gap={4} wrap="nowrap" style={{ flexShrink: 0 }}>
              <IconClock size={14} style={{ color: "var(--mantine-color-dimmed)" }} />
              <Text size="xs" c="dimmed">
                {dayjs(time).fromNow()}
              </Text>
            </Group>
          </Tooltip>
        )}
      </Group>
    </UnstyledButton>
  );
}

export function RecentGameRow({ game, onOpen }: { game: RecentGame; onOpen: () => void }) {
  const status = analysisStatus(game);
  const { white, black, result } = game.headers;
  return (
    <GameRow
      icon={recentGameIcon(game)}
      title={`${white || "?"} vs ${black || "?"}`}
      subtitle={result && result !== "*" ? result : undefined}
      badge={{ label: statusLabel(game, status), color: STATUS[status].color }}
      time={game.lastOpened}
      onOpen={onOpen}
    />
  );
}
