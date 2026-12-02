import {
  ActionIcon,
  Center,
  Collapse,
  Flex,
  Group,
  NumberInput,
  Text,
  TextInput,
} from "@mantine/core";
import { useDebouncedValue } from "@mantine/hooks";
import { IconDotsVertical, IconSearch } from "@tabler/icons-react";
import { DataTable } from "mantine-datatable";
import { useContext, useState } from "react";
import { useHotkeys } from "react-hotkeys-hook";
import { useTranslation } from "react-i18next";
import useSWR from "swr";
import { useStore } from "zustand";
import type { Player, PlayerSort } from "@/bindings";
import { query_players } from "@/utils/db";
import { compareNullable, queryMergedPage, type Sourced } from "@/utils/mergeSources";
import { DatabaseViewStateContext } from "./DatabaseViewStateContext";
import GridLayout from "./GridLayout";
import PlayerCard from "./PlayerCard";
import classes from "./styles.module.css";
import { useExplorerSources } from "./useExplorerSources";

type Row = Sourced<Player>;

function PlayerTable() {
  const { t } = useTranslation();
  const store = useContext(DatabaseViewStateContext)!;

  // Players of every selected database, one row per database they appear in.
  const sources = useExplorerSources();
  const files = sources.activeFiles;
  const query = useStore(store, (s) => s.players.query);
  const setQuery = useStore(store, (s) => s.setPlayersQuery);

  const selectedPlayer = useStore(store, (s) => s.players.selectedPlayer);
  const selectedSource = useStore(store, (s) => s.players.selectedPlayerSource);
  const selectPlayer = useStore(store, (s) => s.setPlayersSelectedPlayer);
  const setSelectedPlayer = (row?: Row) => selectPlayer(row?.name ?? undefined, row?.source);

  const [debouncedQuery] = useDebouncedValue(query, 200);
  const { data, error, isLoading } = useSWR(
    sources.isLoading ? null : ["players", debouncedQuery, sources.version, ...files],
    () => {
      const desc = debouncedQuery.options.direction === "desc";
      const byElo = debouncedQuery.options.sort === "elo";
      return queryMergedPage<Player>({
        files,
        page: debouncedQuery.options.page ?? 1,
        pageSize: debouncedQuery.options.pageSize ?? 25,
        fetchTop: (file, limit) =>
          query_players(file, {
            ...debouncedQuery,
            options: { ...debouncedQuery.options, page: 1, pageSize: limit },
          }),
        compare: (a, b) =>
          byElo ? compareNullable(a.elo, b.elo, desc) : compareNullable(a.name, b.name, desc),
        keyOf: (p) => p.name ?? "",
      });
    },
  );
  const players: Row[] = data?.data ?? [];
  const count = data?.count;
  const isSelected = (p: Row) =>
    p.name === selectedPlayer && (!selectedSource || p.source === selectedSource);
  const selectedIndex = players.findIndex(isSelected);
  const player = selectedIndex > -1 ? players[selectedIndex] : undefined;

  const [open, setOpen] = useState(false);

  useHotkeys("ArrowUp", () => {
    if (selectedIndex > 0) setSelectedPlayer(players[selectedIndex - 1]);
  });
  useHotkeys("ArrowDown", () => {
    if (selectedIndex > -1 && selectedIndex + 1 < players.length) {
      setSelectedPlayer(players[selectedIndex + 1]);
    }
  });

  return (
    <GridLayout
      search={
        <>
          <Flex style={{ alignItems: "center", gap: 10 }}>
            <TextInput
              style={{ flexGrow: 1 }}
              placeholder={t("Common.Search")}
              leftSection={<IconSearch size="1rem" />}
              value={query.name ?? undefined}
              onChange={(e) =>
                setQuery({
                  ...query,
                  name: e.currentTarget.value,
                  options: {
                    ...query.options,
                    page: 1,
                  },
                })
              }
            />
            <ActionIcon style={{ flexGrow: 0 }} onClick={() => setOpen((prev) => !prev)}>
              <IconDotsVertical size="1rem" />
            </ActionIcon>
          </Flex>

          <Collapse expanded={open}>
            <Group mt="md">
              <NumberInput
                label={t("Databases.Player.MinELO")}
                value={query.range?.[0]}
                onChange={(v) =>
                  setQuery({
                    ...query,
                    range: [(v || 0) as number, query.range?.[1] ?? 3000],
                  })
                }
                min={0}
                max={3000}
                step={100}
              />
              <NumberInput
                label={t("Databases.Player.MaxELO")}
                value={query.range?.[1]}
                min={0}
                max={3000}
                step={100}
                onChange={(v) =>
                  setQuery({
                    ...query,
                    range: [query.range?.[0] ?? 0, (v || 3000) as number],
                  })
                }
              />
            </Group>
          </Collapse>
        </>
      }
      table={
        <DataTable<Row>
          idAccessor="rowKey"
          withTableBorder
          highlightOnHover
          records={players}
          fetching={isLoading}
          columns={[
            { accessor: "name", sortable: true },
            { accessor: "elo", sortable: true },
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
          rowClassName={(r) => (isSelected(r) ? classes.selected : "")}
          noRecordsText={
            error
              ? `${t("Common.Error")}: ${error instanceof Error ? error.message : String(error)}`
              : files.length === 0 && !sources.isLoading
                ? t("Databases.Explorer.NoSources")
                : t("Databases.Player.NoPlayersFound")
          }
          totalRecords={count!}
          recordsPerPage={query.options.pageSize ?? 25}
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
            columnAccessor: query.options?.sort || "name",
            direction: query.options?.direction || "desc",
          }}
          onSortStatusChange={(value) =>
            setQuery({
              ...query,
              options: {
                ...query.options!,
                sort: value.columnAccessor as PlayerSort,
                direction: value.direction,
              },
            })
          }
          recordsPerPageOptions={[10, 25, 50]}
          onRowClick={({ index }) => {
            setSelectedPlayer(players[index]);
          }}
        />
      }
      preview={
        player != null ? (
          <PlayerCard key={player.rowKey} player={player} file={player.source} />
        ) : (
          <Center h="100%">
            <Text>{t("Databases.Player.NoSelection")}</Text>
          </Center>
        )
      }
    />
  );
}

export default PlayerTable;
