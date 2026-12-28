import { Badge, Box, Group, Loader, Stack, Text, UnstyledButton } from "@mantine/core";
import { useNavigate } from "@tanstack/react-router";
import { useAtomValue, useSetAtom } from "jotai";
import { useContext } from "react";
import useSWR from "swr";
import { useStore } from "zustand";
import type { NormalizedGame } from "@/bindings";
import { DatabaseViewStateContext } from "@/components/databases/DatabaseViewStateContext";
import { useKeepExplorerTab } from "@/components/databases/useKeepExplorerTab";
import { activeTabAtom, sessionsAtom, tabsAtom } from "@/state/atoms";
import { query_games } from "@/utils/db";
import { createTab } from "@/utils/tabs";
import { getTimeControl } from "@/utils/timeControl";
import TimeControlSelector from "./TimeControlSelector";

type Outcome = "win" | "loss" | "draw" | "unknown";

const OUTCOME_STYLE: Record<Outcome, { label: string; color: string }> = {
  win: { label: "Won", color: "teal" },
  loss: { label: "Lost", color: "red" },
  draw: { label: "Draw", color: "gray" },
  unknown: { label: "*", color: "gray" },
};

/** "2026.07.17" → "07/17/2026" (mm/dd/yyyy). Partial or odd dates are shown as-is. */
function formatDate(date: string | null | undefined): string {
  const m = date?.match(/^(\d{4})[.-](\d{2})[.-](\d{2})$/);
  return m ? `${m[2]}/${m[3]}/${m[1]}` : (date ?? "");
}

/** Result from *your* side: the game's other player (not `opponent`) is you. */
function outcomeFor(game: NormalizedGame, opponent: string): Outcome {
  const youAreWhite = game.black === opponent;
  if (game.result === "1/2-1/2") return "draw";
  if (game.result === "1-0") return youAreWhite ? "win" : "loss";
  if (game.result === "0-1") return youAreWhite ? "loss" : "win";
  return "unknown";
}

/**
 * Database → Players → Overview: every game in this database against
 * `opponent`, newest first. Click one to open it in an analysis board.
 */
export default function PlayerGameHistory({
  opponent,
  timeControl,
  onTimeControlChange,
}: {
  opponent: string;
  timeControl: string | null;
  onTimeControlChange?: (value: string | null) => void;
}) {
  const store = useContext(DatabaseViewStateContext)!;
  // The database of the player row picked in Databases → Players.
  const file = useStore(store, (s) => s.players.selectedPlayerSource);
  const sessions = useAtomValue(sessionsAtom);
  const setTabs = useSetAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);
  const navigate = useNavigate();
  const keepExplorerTab = useKeepExplorerTab();

  // Your account names, so only games between you and this player are listed.
  const myNames = new Set(
    sessions
      .flatMap((s) => [s.player, s.lichess?.username, s.chessCom?.username])
      .filter((n): n is string => !!n)
      .map((n) => n.toLowerCase()),
  );

  const { data, isLoading } = useSWR(file ? ["player-history", file, opponent] : null, () =>
    query_games(file!, {
      player1: opponent,
      sides: "Any",
      options: {
        skipCount: true,
        page: 1,
        pageSize: 500,
        sort: "date",
        direction: "desc",
      },
    }),
  );

  const games = (data?.data ?? [])
    .filter((g) => g.white === opponent || g.black === opponent)
    .filter((g) => {
      if (myNames.size === 0) return true;
      const other = g.white === opponent ? g.black : g.white;
      return myNames.has(other.toLowerCase());
    })
    .filter(
      (g) =>
        !timeControl ||
        timeControl === "any" ||
        (g.time_control && getTimeControl(null, g.time_control) === timeControl),
    );

  function open(game: NormalizedGame) {
    keepExplorerTab();
    void createTab({
      tab: { name: `${game.white} - ${game.black}`, type: "analysis" },
      setTabs,
      setActiveTab,
      pgn: game.moves,
      // Show the board from your side.
      headers: { ...game, orientation: game.black === opponent ? "white" : "black" },
      gameOrigin: { kind: "database", database: file!, gameId: game.id },
    });
    void navigate({ to: "/" });
  }

  if (isLoading) {
    return (
      <Group justify="center" py="lg">
        <Loader size="sm" />
      </Group>
    );
  }

  return (
    <Stack gap={6}>
      <Group justify="space-between" wrap="nowrap" gap="sm">
        <Text c="dimmed" size="xs">
          Your games vs {opponent} · {games.length}
        </Text>
        {onTimeControlChange && (
          <Box w={130} style={{ flexShrink: 0 }}>
            <TimeControlSelector
              website={null}
              onTimeControlChange={onTimeControlChange}
              allowAll={true}
              showLabel={false}
            />
          </Box>
        )}
      </Group>
      {games.length === 0 && (
        <Text c="dimmed" size="sm" py="md" ta="center">
          No games against {opponent} in this database.
        </Text>
      )}
      {games.map((g) => {
        const outcome = OUTCOME_STYLE[outcomeFor(g, opponent)];
        const youAreWhite = g.black === opponent;
        const yourElo = youAreWhite ? g.white_elo : g.black_elo;
        const theirElo = youAreWhite ? g.black_elo : g.white_elo;
        return (
          <UnstyledButton
            key={g.id}
            onClick={() => open(g)}
            px="sm"
            py={8}
            style={{
              borderRadius: 6,
              border: "1px solid var(--mantine-color-default-border)",
            }}
            className="player-history-row"
          >
            <Group wrap="nowrap" gap="sm">
              <Badge color={outcome.color} variant="light" w={66} style={{ flexShrink: 0 }}>
                {outcome.label}
              </Badge>
              <Box
                w={12}
                h={12}
                style={{
                  flexShrink: 0,
                  borderRadius: 2,
                  border: "1px solid var(--mantine-color-gray-6)",
                  background: youAreWhite ? "#f8f8f8" : "#262421",
                }}
                title={youAreWhite ? "You played White" : "You played Black"}
              />
              <Box style={{ minWidth: 0, flex: 1 }}>
                <Text size="sm" fw={500} truncate>
                  {g.white} {g.white_elo ? `(${g.white_elo})` : ""} vs {g.black}{" "}
                  {g.black_elo ? `(${g.black_elo})` : ""}
                </Text>
                <Text size="xs" c="dimmed" truncate>
                  {[g.time_control, g.ply_count ? `${Math.ceil(g.ply_count / 2)} moves` : null]
                    .filter(Boolean)
                    .join(" · ")}
                  {yourElo && theirElo
                    ? ` · rating diff ${yourElo - theirElo > 0 ? "+" : ""}${yourElo - theirElo}`
                    : ""}
                </Text>
              </Box>
              <Text size="sm" fw={600} c="dimmed" style={{ flexShrink: 0 }}>
                {formatDate(g.date)}
              </Text>
            </Group>
          </UnstyledButton>
        );
      })}
    </Stack>
  );
}
