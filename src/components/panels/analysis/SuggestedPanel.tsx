import { Group, Loader, ScrollArea, Stack, Text } from "@mantine/core";
import { IconBulb } from "@tabler/icons-react";
import { useAtomValue, useStore as useJotaiStore } from "jotai";
import { useContext } from "react";
import useSWR from "swr";
import { useStore } from "zustand";
import type { NormalizedGame } from "@/bindings";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { GameRow, RecentGameRow } from "@/components/tabs/RecentGameRow";
import { activeTabAtom, currentTabAtom, sessionsAtom } from "@/state/atoms";
import { analysisStatus, dbGameKey, type RecentGame, recentGamesAtom } from "@/state/recentGames";
import { getDatabases, query_games } from "@/utils/db";
import { openDatabaseGame, openRecentGame } from "@/utils/recentGames";
import { IconDatabase } from "@tabler/icons-react";

const MAX_PER_SECTION = 6;

/** "2026.07.17" → "07/17/2026"; partial dates as-is. */
function formatDate(date: string | null | undefined) {
  const m = date?.match(/^(\d{4})[.-](\d{2})[.-](\d{2})$/);
  return m ? `${m[2]}/${m[3]}/${m[1]}` : (date ?? "");
}

/**
 * Database games you haven't analysed yet, with the players you've been
 * analysing (or, before you've analysed anything, your own accounts).
 */
function useDatabaseSuggestions(recent: RecentGame[], myNames: string[]) {
  const mine = new Set(myNames.map((n) => n.toLowerCase()));
  const dbGames = recent.filter((g) => g.source === "database" && g.database);

  // Account databases are named after the account ("<username>_chesscom.duckdb"),
  // so a player named in the file name is you even without a linked account.
  const isMe = (name: string, db: string) => {
    const lower = name.toLowerCase();
    const file = db.split(/[\\/]/).pop()?.toLowerCase() ?? "";
    return mine.has(lower) || (lower.length >= 3 && file.includes(lower));
  };
  const counts = new Map<string, number>();
  for (const g of dbGames) {
    for (const name of [g.headers.white, g.headers.black]) {
      if (name && !isMe(name, g.database!)) counts.set(name, (counts.get(name) ?? 0) + 1);
    }
  }
  const opponents = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([n]) => n);
  const players = (opponents.length ? opponents : myNames).slice(0, 3);
  const recentDbs = [...new Set(dbGames.map((g) => g.database!))].slice(0, 2);
  const seen = new Set(recent.map((g) => g.key));

  return useSWR(
    players.length
      ? ["suggested-db-games", players.join("|"), recentDbs.join("|"), seen.size]
      : null,
    async () => {
      const dbs = recentDbs.length
        ? recentDbs
        : (await getDatabases())
            .filter((d) => d.type === "success")
            .map((d) => d.file)
            .slice(0, 3);
      const found = new Map<string, { db: string; game: NormalizedGame }>();
      await Promise.all(
        dbs.flatMap((db) =>
          players.map(async (player) => {
            try {
              const res = await query_games(db, {
                player1: player,
                sides: "Any",
                options: {
                  skipCount: true,
                  page: 1,
                  pageSize: 12,
                  sort: "date",
                  direction: "desc",
                },
              });
              for (const game of res.data) {
                const key = dbGameKey(db, game.id);
                if (!seen.has(key) && !found.has(key)) found.set(key, { db, game });
              }
            } catch {
              // A missing or unreadable database just contributes nothing.
            }
          }),
        ),
      );
      return {
        players,
        games: [...found.values()]
          .sort((a, b) => (b.game.date ?? "").localeCompare(a.game.date ?? ""))
          .slice(0, 8),
      };
    },
    { revalidateOnFocus: false },
  );
}

function Section({
  title,
  hint,
  children,
}: {
  title: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <Stack gap={4}>
      <Group gap={6} align="baseline">
        <Text fw={700} size="sm">
          {title}
        </Text>
        {hint && (
          <Text size="xs" c="dimmed">
            {hint}
          </Text>
        )}
      </Group>
      <Stack gap={2}>{children}</Stack>
    </Stack>
  );
}

/**
 * Analysis → Suggested: what to look at next. Shown first on an empty board
 * (e.g. Home → Analysis Board). Picking a game replaces the empty board.
 */
export default function SuggestedPanel() {
  const jotai = useJotaiStore();
  const tree = useContext(TreeStateContext)!;
  const boardEmpty = useStore(tree, (s) => s.root.children.length === 0);
  const activeTab = useAtomValue(activeTabAtom);
  const tab = useAtomValue(currentTabAtom);
  const recent = useAtomValue(recentGamesAtom);
  const sessions = useAtomValue(sessionsAtom);
  const myNames = [
    ...new Set(
      sessions
        .flatMap((s) => [s.player, s.lichess?.username, s.chessCom?.username])
        .filter((n): n is string => !!n),
    ),
  ];

  // Replace this tab only if it's an untouched empty board.
  const replaceId =
    boardEmpty && tab?.gameOrigin.kind === "none" ? (activeTab ?? undefined) : undefined;

  const unfinished = recent
    .filter((g) => ["partial", "unreviewed"].includes(analysisStatus(g)))
    .slice(0, MAX_PER_SECTION);
  const playedNew = recent
    .filter((g) => g.source === "played" && analysisStatus(g) === "new")
    .slice(0, MAX_PER_SECTION);
  const { data: dbSuggestions, isLoading } = useDatabaseSuggestions(recent, myNames);

  const nothing =
    unfinished.length === 0 && playedNew.length === 0 && !isLoading && !dbSuggestions?.games.length;

  return (
    <ScrollArea offsetScrollbars h="100%">
      <Stack gap="lg" mr="xs" mb="lg">
        {unfinished.length > 0 && (
          <Section title="Continue analysing" hint="started but not finished">
            {unfinished.map((g) => (
              <RecentGameRow
                key={g.key}
                game={g}
                onOpen={() => void openRecentGame(jotai, g, replaceId)}
              />
            ))}
          </Section>
        )}

        {playedNew.length > 0 && (
          <Section title="Your games in KydnoChess" hint="played here, not analysed yet">
            {playedNew.map((g) => (
              <RecentGameRow
                key={g.key}
                game={g}
                onOpen={() => void openRecentGame(jotai, g, replaceId)}
              />
            ))}
          </Section>
        )}

        {(isLoading || (dbSuggestions?.games.length ?? 0) > 0) && (
          <Section
            title="Not analysed yet"
            hint={
              dbSuggestions
                ? `from your databases · ${dbSuggestions.players.join(", ")}`
                : undefined
            }
          >
            {isLoading ? (
              <Group justify="center" py="sm">
                <Loader size="sm" />
              </Group>
            ) : (
              dbSuggestions!.games.map(({ db, game }) => (
                <GameRow
                  key={dbGameKey(db, game.id)}
                  icon={<IconDatabase size={20} />}
                  title={`${game.white} vs ${game.black}`}
                  subtitle={[game.result, formatDate(game.date)].filter(Boolean).join(" · ")}
                  badge={{ label: "Not analysed", color: "gray" }}
                  onOpen={() => void openDatabaseGame(jotai, db, game, { replaceTabId: replaceId })}
                />
              ))
            )}
          </Section>
        )}

        {nothing && (
          <Stack align="center" gap="xs" py="xl">
            <IconBulb size={40} style={{ opacity: 0.35 }} />
            <Text c="dimmed" ta="center" size="sm" maw={320}>
              Play a game or open one from your databases, and suggestions for what to analyse next
              show up here.
            </Text>
          </Stack>
        )}
      </Stack>
    </ScrollArea>
  );
}
