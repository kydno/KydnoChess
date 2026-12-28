import {
  Box,
  Button,
  Center,
  Chip,
  Group,
  Loader,
  Stack,
  Tabs,
  Text,
  ThemeIcon,
  Title,
} from "@mantine/core";
import { IconChess, IconDatabase, IconSettings, IconTrophy, IconUser } from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { useTranslation } from "react-i18next";
import GameTable from "@/components/databases/GameTable";
import PlayerTable from "@/components/databases/PlayerTable";
import {
  activeDatabaseViewStore,
  type DatabaseViewStore,
  useActiveDatabaseViewStore,
} from "@/state/store/database";
import type { SuccessDatabaseInfo } from "@/utils/db";
import { formatNumber } from "@/utils/format";
import { PLAYED_GAMES_FILE } from "@/utils/playedGames";
import LichessLogo from "../home/LichessLogo";
import { DatabaseViewStateContext } from "./DatabaseViewStateContext";
import classes from "./DatabaseView.module.css";
import TournamentTable from "./TournamentTable";
import { useExplorerSources } from "./useExplorerSources";

/** Account imports are saved as "<user>_chesscom.duckdb" / "<user>_lichess.duckdb". */
function SourceIcon({ db }: { db: SuccessDatabaseInfo }) {
  const name = db.filename.toLowerCase();
  if (name.endsWith("_chesscom.duckdb")) {
    return <img width={14} height={14} src="/chesscom.png" alt="" />;
  }
  if (name.endsWith("_lichess.duckdb")) {
    return (
      <Box w={14} h={14} style={{ display: "inline-block" }}>
        <Box w={30} h={30} style={{ transform: "scale(0.4667)", transformOrigin: "top left" }}>
          <LichessLogo />
        </Box>
      </Box>
    );
  }
  if (name === PLAYED_GAMES_FILE) {
    return <img width={14} height={14} src="/logo.png" alt="" />;
  }
  return <IconDatabase size={14} />;
}

const chipClasses = { label: classes.source, input: classes.input };

/**
 * One chip per database. Every database is shown unless unticked here, so a
 * new import (Accounts or Files → Databases) simply adds a chip.
 */
function SourceFilter() {
  const { t } = useTranslation();
  const { all } = useExplorerSources();
  const excluded = useActiveDatabaseViewStore((s) => s.excludedSources);
  const setExcluded = useActiveDatabaseViewStore((s) => s.setExcludedSources);
  const allShown = all.every((db) => !excluded.includes(db.file));

  // One database needs no filter, unless it is the one filtered out.
  if (all.length < 2 && allShown) return null;

  return (
    <Group gap={6} wrap="wrap" aria-label={t("Databases.Explorer.Sources")} role="group">
      <Text size="sm" c="dimmed" mr={4}>
        {t("Databases.Explorer.Sources")}
      </Text>
      <Chip
        size="sm"
        variant="outline"
        classNames={chipClasses}
        checked={allShown}
        onChange={() => setExcluded([])}
      >
        {t("Databases.Explorer.AllSources")}
      </Chip>
      {all.map((db) => {
        const shown = !excluded.includes(db.file);
        return (
          <Chip
            key={db.file}
            size="sm"
            variant="outline"
            classNames={chipClasses}
            checked={shown}
            onChange={() =>
              setExcluded(
                shown ? [...excluded, db.file] : excluded.filter((file) => file !== db.file),
              )
            }
          >
            <Group gap={6} wrap="nowrap" component="span">
              <SourceIcon db={db} />
              <span>{db.title}</span>
              <Text span size="xs" c="dimmed">
                {formatNumber(db.game_count)}
              </Text>
            </Group>
          </Chip>
        );
      })}
    </Group>
  );
}

/** Next to the title: which of your databases you're looking at. */
function ExploredSources() {
  const { t } = useTranslation();
  const { all, active } = useExplorerSources();
  if (all.length < 2 || active.length === 0) return null;
  const names =
    active.length === all.length
      ? t("Databases.Explorer.AllSources")
      : active.map((db) => db.title).join(", ");
  return (
    <Text c="dimmed" size="sm" truncate title={names}>
      ({names})
    </Text>
  );
}

/**
 * Databases: every database's games, players and events in one explorer,
 * filtered by source. Adding and managing databases lives in Files → Databases.
 */
function DatabaseView() {
  const { t } = useTranslation();
  const mode = useActiveDatabaseViewStore((s) => s.activeTab);
  const setActiveTab = useActiveDatabaseViewStore((s) => s.setActiveTab);
  const { all, isLoading } = useExplorerSources();
  const navigate = useNavigate();

  return (
    <Box p="sm" h="100%">
      <DatabaseViewStateContext.Provider value={activeDatabaseViewStore}>
        <Stack h="100%" style={{ overflow: "hidden" }}>
          <Group justify="space-between" wrap="nowrap">
            <Group gap="xs" align="baseline" wrap="nowrap" miw={0}>
              <Title>{t("Databases.Title")}</Title>
              <ExploredSources />
            </Group>
            <Button
              onClick={() => void navigate({ to: "/files", search: { filter: "databases" } })}
              variant="default"
              size="xs"
              leftSection={<IconSettings size="1rem" />}
            >
              {t("Databases.Explorer.Manage")}
            </Button>
          </Group>
          <SourceFilter />
          {isLoading && all.length === 0 ? (
            <Center flex={1}>
              <Loader />
            </Center>
          ) : all.length === 0 ? (
            <Center flex={1}>
              <Stack align="center" gap="sm" maw={420}>
                <ThemeIcon size={80} radius="100%" variant="light" color="gray">
                  <IconDatabase size={40} />
                </ThemeIcon>
                <Text c="dimmed" fw={500} ta="center">
                  {t("Databases.Explorer.Empty")}
                </Text>
              </Stack>
            </Center>
          ) : (
            <Tabs
              value={mode}
              onChange={(value) =>
                setActiveTab((value ?? "games") as DatabaseViewStore["activeTab"])
              }
              flex={1}
              style={{
                display: "flex",
                overflow: "hidden",
                flexDirection: "column",
              }}
            >
              <Tabs.List>
                <Tabs.Tab leftSection={<IconChess size="1rem" />} value="games">
                  {t("Common.Games")}
                </Tabs.Tab>
                <Tabs.Tab leftSection={<IconUser size="1rem" />} value="players">
                  {t("Databases.Card.Players")}
                </Tabs.Tab>
                <Tabs.Tab leftSection={<IconTrophy size="1rem" />} value="tournaments">
                  {t("Databases.Settings.Events")}
                </Tabs.Tab>
              </Tabs.List>
              <Tabs.Panel value="games" flex={1} style={{ overflow: "hidden" }} pt="md">
                <GameTable />
              </Tabs.Panel>
              <Tabs.Panel value="players" flex={1} style={{ overflow: "hidden" }} pt="md">
                <PlayerTable />
              </Tabs.Panel>
              <Tabs.Panel value="tournaments" flex={1} style={{ overflow: "hidden" }} pt="md">
                <TournamentTable />
              </Tabs.Panel>
            </Tabs>
          )}
        </Stack>
      </DatabaseViewStateContext.Provider>
    </Box>
  );
}

export default DatabaseView;
