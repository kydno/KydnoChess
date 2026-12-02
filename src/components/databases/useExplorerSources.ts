import { useAtomValue } from "jotai";
import { useContext, useEffect, useMemo, useRef } from "react";
import useSWR from "swr";
import { useStore } from "zustand";
import { databaseConversionStateAtom } from "@/state/atoms";
import { activeDatabaseViewStore } from "@/state/store/database";
import { getDatabases, type SuccessDatabaseInfo } from "@/utils/db";
import { DatabaseViewStateContext } from "./DatabaseViewStateContext";

/**
 * The databases the explorer can show (every readable one, minus one that is
 * being imported right now) and the ones currently selected in its filter.
 */
export function useExplorerSources() {
    const store = useContext(DatabaseViewStateContext) ?? activeDatabaseViewStore;
    const excluded = useStore(store, (s) => s.excludedSources);
    const conversion = useAtomValue(databaseConversionStateAtom);
    const { data: databases, isLoading, mutate } = useSWR("databases", getDatabases);

    // An import (Files → Databases, or an account refresh) changes game counts:
    // reload the list when it finishes so every table refetches.
    const wasConverting = useRef(conversion.inProgress);
    useEffect(() => {
        if (wasConverting.current && !conversion.inProgress) void mutate();
        wasConverting.current = conversion.inProgress;
    }, [conversion.inProgress, mutate]);

    const converting = conversion.inProgress ? conversion.targetDatabasePath : null;
    const all = useMemo(
        () =>
            (databases ?? []).filter(
                (db): db is SuccessDatabaseInfo => db.type === "success" && db.file !== converting,
            ),
        [databases, converting],
    );
    const active = useMemo(() => all.filter((db) => !excluded.includes(db.file)), [all, excluded]);
    const activeFiles = useMemo(() => active.map((db) => db.file), [active]);
    const titles = useMemo(() => new Map(all.map((db) => [db.file, db.title])), [all]);

    return {
        all,
        active,
        activeFiles,
        /** Game counts per file, to refetch when a database changes. */
        version: active.map((db) => db.game_count).join(","),
        titleOf: (file: string) => titles.get(file) ?? file.split(/[\\/]/).pop() ?? file,
        isLoading,
    };
}
