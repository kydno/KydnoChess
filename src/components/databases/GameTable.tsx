import { Center, Text, Tooltip } from "@mantine/core";
import { useDebouncedValue, useHotkeys } from "@mantine/hooks";
import { useNavigate } from "@tanstack/react-router";
import { useAtom, useSetAtom } from "jotai";
import { DataTable } from "mantine-datatable";
import { useContext } from "react";
import { useTranslation } from "react-i18next";
import useSWR from "swr";
import { useStore } from "zustand";
import type { GameSort, NormalizedGame } from "@/bindings";
import { activeTabAtom, tabsAtom } from "@/state/atoms";
import { query_games_multi } from "@/utils/db";
import type { Sourced } from "@/utils/mergeSources";
import { createTab } from "@/utils/tabs";
import { DatabaseViewStateContext } from "./DatabaseViewStateContext";
import GameCard from "./GameCard";
import GridLayout from "./GridLayout";
import { GameFilters } from "./GameFilters";
import classes from "./styles.module.css";
import { useExplorerSources } from "./useExplorerSources";
import { useGameCollection } from "./useGameCollection";
import { useKeepExplorerTab } from "./useKeepExplorerTab";

type Row = Sourced<NormalizedGame>;

function GameTable() {
  const { t } = useTranslation();
  const store = useContext(DatabaseViewStateContext)!;

  // Games from every selected database, sorted and paged as one list.
  const sources = useExplorerSources();
  const files = sources.activeFiles;
  const totalCount = sources.active.reduce((sum, db) => sum + db.game_count, 0);
  // Selecting, exporting, copying and deleting work on one database at a time.
  const collectionFile = files.length === 1 ? files[0] : "";
  const query = useStore(store, (s) => s.games.query);
  const setQuery = useStore(store, (s) => s.setGamesQuery);
  const selectedGame = useStore(store, (s) => s.games.selectedGame);
  const setSelectedGame = useStore(store, (s) => s.setGamesSelectedGame);

  const navigate = useNavigate();
  const keepExplorerTab = useKeepExplorerTab();

  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);

  const [debouncedQuery] = useDebouncedValue(query, 200);
  // Flat key: refresh after collection actions matches "games", and compacting
  // a database matches its file path.
  const { data, error, isLoading, mutate } = useSWR(
    sources.isLoading ? null : ["games", debouncedQuery, sources.version, ...files],
    () => query_games_multi(files, debouncedQuery),
  );

  const games: Row[] = data?.data ?? [];
  const count = data?.count;
  const collection = useGameCollection(
    collectionFile,
    query,
    games,
    isLoading || query !== debouncedQuery,
    () => {
      setSelectedGame(undefined);
      setQuery({ ...query, options: { ...query.options!, page: 1 } });
    },
    count,
  );

  useHotkeys([
    [
      "ArrowUp",
      () => {
        setSelectedGame(
          selectedGame === undefined || selectedGame === null
            ? undefined
            : selectedGame === 0
              ? 0
              : selectedGame - 1,
        );
      },
    ],
    [
      "ArrowDown",
      () => {
        setSelectedGame(
          selectedGame === undefined || selectedGame === null
            ? 0
            : selectedGame === games.length - 1
              ? games.length - 1
              : selectedGame + 1,
        );
      },
    ],
  ]);

  return (
    <GridLayout
      compactSearch
      search={
        <GameFilters
          actions={
            files.length > 1 ? (
              <Tooltip label={t("Databases.Explorer.OneSourceForSelection")} withArrow>
                <Text size="xs" c="dimmed">
                  {t("Databases.Explorer.SelectionHint")}
                </Text>
              </Tooltip>
            ) : (
              collection.toolbar
            )
          }
          query={query}
          setQuery={setQuery}
          file={files}
          totalCount={totalCount}
          matchingCount={count ?? undefined}
          loading={isLoading || query !== debouncedQuery}
        />
      }
      table={
        <DataTable<Row>
          {...collection.selectionProps}
          idAccessor="rowKey"
          withTableBorder
          highlightOnHover
          records={games}
          fetching={isLoading}
          onRowDoubleClick={async ({ record }) => {
            keepExplorerTab();
            await createTab({
              tab: {
                name: `${record.white} - ${record.black}`,
                type: "analysis",
              },
              setTabs,
              setActiveTab,
              pgn: record.moves,
              headers: record,
              gameOrigin: {
                kind: "database",
                database: record.source,
                gameId: record.id,
              },
            });
            void navigate({ to: "/" });
          }}
          columns={[
            {
              accessor: "white",
              noWrap: true,
              render: ({ white, white_elo }) => (
                <div>
                  <Text size="sm" fw={500}>
                    {white}
                  </Text>
                  <Text size="xs" c="dimmed">
                    {white_elo === 0 ? "Unrated" : white_elo}
                  </Text>
                </div>
              ),
            },
            {
              accessor: "black",
              noWrap: true,
              render: ({ black, black_elo }) => (
                <div>
                  <Text size="sm" fw={500}>
                    {black}
                  </Text>
                  <Text size="xs" c="dimmed">
                    {black_elo === 0 ? "Unrated" : black_elo}
                  </Text>
                </div>
              ),
            },
            { accessor: "date", sortable: true },
            {
              accessor: "result",
              render: ({ result }) => result?.replaceAll("1/2", "½"),
            },
            { accessor: "event", noWrap: true },
            { accessor: "ply_count", title: "Plies", sortable: true },
            { accessor: "site", noWrap: true },
            ...(sources.all.length > 1
              ? [
                  {
                    accessor: "source",
                    title: t("Databases.Explorer.Source"),
                    noWrap: true,
                    render: ({ source }: Row) => sources.titleOf(source),
                  },
                ]
              : []),
          ]}
          rowClassName={(_, i) => (i === selectedGame ? classes.selected : "")}
          noRecordsText={
            error
              ? `${t("Common.Error")}: ${error instanceof Error ? error.message : String(error)}`
              : files.length === 0 && !sources.isLoading
                ? t("Databases.Explorer.NoSources")
                : "No games found"
          }
          totalRecords={count!}
          recordsPerPage={query.options?.pageSize ?? 25}
          page={query.options?.page ?? 1}
          onPageChange={(page) =>
            setQuery({
              ...query,
              options: {
                ...query.options!,
                page,
              },
            })
          }
          onRecordsPerPageChange={(value) =>
            setQuery({
              ...query,
              options: { ...query.options!, pageSize: value },
            })
          }
          sortStatus={{
            columnAccessor: query.options?.sort || "date",
            direction: query.options?.direction || "desc",
          }}
          onSortStatusChange={(value) =>
            setQuery({
              ...query,
              options: {
                ...query.options!,
                sort: value.columnAccessor as GameSort,
                direction: value.direction,
              },
            })
          }
          recordsPerPageOptions={[10, 25, 50]}
          onRowClick={({ index }) => {
            setSelectedGame(index);
          }}
        />
      }
      preview={
        selectedGame !== undefined && selectedGame !== null && games[selectedGame] ? (
          <GameCard game={games[selectedGame]} file={games[selectedGame].source} mutate={mutate} />
        ) : (
          <Center h="100%">
            <Text>{t("Databases.Game.NoSelection")}</Text>
          </Center>
        )
      }
    />
  );
}

export default GameTable;
