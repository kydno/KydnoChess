import { Center, Flex, Text, TextInput } from "@mantine/core";
import { IconSearch } from "@tabler/icons-react";
import { DataTable } from "mantine-datatable";
import { useContext } from "react";
import { useHotkeys } from "react-hotkeys-hook";
import { useTranslation } from "react-i18next";
import useSWR from "swr";
import { useStore } from "zustand";
import type { Event, TournamentSort } from "@/bindings";
import { query_tournaments } from "@/utils/db";
import { compareNullable, queryMergedPage, type Sourced } from "@/utils/mergeSources";
import { DatabaseViewStateContext } from "./DatabaseViewStateContext";
import GridLayout from "./GridLayout";
import classes from "./styles.module.css";
import TournamentCard from "./TournamentCard";
import { useExplorerSources } from "./useExplorerSources";

type Row = Sourced<Event>;

function TournamentTable() {
  const { t } = useTranslation();
  const store = useContext(DatabaseViewStateContext)!;

  // Events of every selected database, one row per database they appear in.
  const sources = useExplorerSources();
  const files = sources.activeFiles;
  const query = useStore(store, (s) => s.tournaments.query);
  const selected = useStore(store, (s) => s.tournaments.selectedTournament);
  const selectedSource = useStore(store, (s) => s.tournaments.selectedTournamentSource);
  const setQuery = useStore(store, (s) => s.setTournamentsQuery);
  const select = useStore(store, (s) => s.setTournamentsSelectedTournament);
  const setSelected = (row?: Row) => select(row?.name ?? undefined, row?.source);

  const { data, error, isLoading } = useSWR(
    sources.isLoading ? null : ["tournaments", query, sources.version, ...files],
    () => {
      const desc = query.options.direction === "desc";
      const byCount = query.options.sort === "games_count";
      return queryMergedPage<Event>({
        files,
        page: query.options.page ?? 1,
        pageSize: query.options.pageSize ?? 25,
        fetchTop: (file, limit) =>
          query_tournaments(file, {
            ...query,
            options: { ...query.options, page: 1, pageSize: limit },
          }),
        compare: (a, b) =>
          byCount
            ? compareNullable(a.games_count, b.games_count, desc)
            : compareNullable(a.name, b.name, desc),
        keyOf: (e) => e.name ?? "",
      });
    },
  );
  const tournaments: Row[] = data?.data ?? [];
  const count = data?.count;
  const isSelected = (e: Row) =>
    e.name === selected && (!selectedSource || e.source === selectedSource);
  const selectedIndex = tournaments.findIndex(isSelected);
  const tournament = selectedIndex > -1 ? tournaments[selectedIndex] : undefined;

  useHotkeys("ArrowUp", () => {
    if (selectedIndex > 0) setSelected(tournaments[selectedIndex - 1]);
  });
  useHotkeys("ArrowDown", () => {
    if (selectedIndex > -1 && selectedIndex + 1 < tournaments.length) {
      setSelected(tournaments[selectedIndex + 1]);
    }
  });

  return (
    <GridLayout
      search={
        <Flex style={{ alignItems: "center", gap: 10 }}>
          <TextInput
            style={{ flexGrow: 1 }}
            placeholder={t("Common.Search")}
            leftSection={<IconSearch size="1rem" />}
            value={query.name ?? ""}
            onChange={(v) =>
              setQuery({
                ...query,
                name: v.currentTarget.value,
                options: { ...query.options, page: 1 },
              })
            }
          />
        </Flex>
      }
      table={
        <DataTable<Row>
          idAccessor="rowKey"
          withTableBorder
          highlightOnHover
          records={tournaments}
          fetching={isLoading}
          columns={[
            { accessor: "name", sortable: true },
            { accessor: "games_count", title: t("Common.Games"), sortable: true },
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
                : t("Databases.Tournament.NoneFound")
          }
          totalRecords={count!}
          recordsPerPage={query.options.pageSize ?? 25}
          page={query.options.page ?? 1}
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
                sort: value.columnAccessor as TournamentSort,
                direction: value.direction,
              },
            })
          }
          recordsPerPageOptions={[10, 25, 50]}
          onRowClick={({ index }) => {
            setSelected(tournaments[index]);
          }}
        />
      }
      preview={
        tournament != null ? (
          <TournamentCard
            tournament={tournament}
            file={tournament.source}
            key={tournament.rowKey}
          />
        ) : (
          <Center h="100%">
            <Text>{t("Databases.Tournament.NoSelection")}</Text>
          </Center>
        )
      }
    />
  );
}

export default TournamentTable;
