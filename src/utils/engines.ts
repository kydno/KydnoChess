import { fetch } from "@tauri-apps/plugin-http";
import { join, resolve } from "@tauri-apps/api/path";
import { exists } from "@tauri-apps/plugin-fs";
import { arch, type Platform } from "@tauri-apps/plugin-os";
import useSWR from "swr";
import { z } from "zod";
import { type BestMoves, commands, type EngineOptions, type GoMode } from "@/bindings";
import { getEnginesDir } from "./directories";
import {
    type DownloadableEngine,
    isStockfishName,
    localEngineCatalog,
    mergeEngineLists,
} from "./engineCatalog";
import { unwrap } from "./unwrap";

export const requiredEngineSettings = ["MultiPV", "Threads", "Hash"];

const goModeSchema: z.ZodSchema<GoMode> = z.union([
    z.object({
        t: z.literal("Depth"),
        c: z.number(),
    }),
    z.object({
        t: z.literal("Time"),
        c: z.number(),
    }),
    z.object({
        t: z.literal("Nodes"),
        c: z.number(),
    }),
    z.object({
        t: z.literal("Infinite"),
    }),
]);

const engineSettingsSchema = z.array(
    z.object({
        name: z.string(),
        value: z.string().or(z.number()).or(z.boolean()).nullable(),
    }),
);

export type EngineSettings = z.infer<typeof engineSettingsSchema>;

const localEngineSchema = z.object({
    type: z.literal("local"),
    id: z.string().default(() => crypto.randomUUID()),
    name: z.string(),
    version: z.string(),
    path: z.string(),
    image: z.string().nullish(),
    elo: z.number().nullish(),
    downloadSize: z.number().nullish(),
    downloadLink: z.string().nullish(),
    loaded: z.boolean().nullish(),
    go: goModeSchema.nullish(),
    enabled: z.boolean().nullish(),
    settings: engineSettingsSchema.nullish(),
});

export type LocalEngine = z.output<typeof localEngineSchema>;

const remoteEngineSchema = z.object({
    type: z.enum(["chessdb", "lichess"]),
    id: z.string().default(() => crypto.randomUUID()),
    name: z.string(),
    url: z.string(),
    image: z.string().nullish(),
    loaded: z.boolean().nullish(),
    enabled: z.boolean().nullish(),
    go: goModeSchema.nullish(),
    settings: engineSettingsSchema.nullish(),
});

export type RemoteEngine = z.output<typeof remoteEngineSchema>;

export const engineSchema = z.discriminatedUnion("type", [localEngineSchema, remoteEngineSchema]);
export type Engine = z.output<typeof engineSchema>;

export function parseEngineJson(value: string): { engine: Engine } | { error: string } {
    let data: unknown;
    try {
        data = JSON.parse(value);
    } catch (error) {
        if (error instanceof SyntaxError) return { error: error.message };
        throw error;
    }

    const result = engineSchema.safeParse(data);
    if (result.success) return { engine: result.data };

    const issue = result.error.issues[0];
    const field = issue.path.join(".");
    return { error: field ? `${field}: ${issue.message}` : issue.message };
}

export function stopEngine(engine: LocalEngine, tab: string): Promise<void> {
    return commands.stopEngine(engine.id, tab).then((r) => {
        unwrap(r);
    });
}

export function killEngine(engine: LocalEngine, tab: string): Promise<void> {
    return commands.killEngine(engine.id, tab).then((r) => {
        unwrap(r);
    });
}

export function getBestMoves(
    engine: LocalEngine,
    tab: string,
    goMode: GoMode,
    options: EngineOptions,
): Promise<[number, BestMoves[]] | null> {
    return commands
        .getBestMoves(engine.id, engine.path, tab, goMode, options)
        .then((r) => unwrap(r));
}

/** Engine id that Stockfish is registered under, so defaults can refer to it. */
export const STOCKFISH_ID = "stockfish";

/** A local engine that is (the official) Stockfish, by name or binary file name. */
export function isStockfishEngine(e: Engine): e is LocalEngine {
    if (e.type !== "local") return false;
    const file = e.path.split(/[\\/]/).pop() ?? "";
    return isStockfishName(e.name) || isStockfishName(file);
}

/**
 * Gives an existing Stockfish the stable id "stockfish" when no engine has that
 * id yet (installs from before the id existed got a random UUID). Pure and
 * idempotent; returns the same array when nothing changes. `onRenamed` gets the
 * old id so stored references to it can be mapped.
 */
export function withStableStockfishId<T extends Engine>(
    engines: T[],
    onRenamed?: (oldId: string) => void,
): T[] {
    if (engines.some((e) => e.id === STOCKFISH_ID)) return engines;
    const i = engines.findIndex((e) => isStockfishEngine(e));
    if (i === -1) return engines;
    const oldId = engines[i].id;
    onRenamed?.(oldId);
    return engines.map((e, j) => (j === i ? { ...e, id: STOCKFISH_ID } : e));
}

/**
 * Downloadable engines for this OS: the encroissant.org list merged with the
 * local catalog (src/utils/engineCatalog.ts). If the remote list can't be
 * fetched the local catalog is still returned, with `remoteError` set.
 */
export async function fetchDownloadableEngines(
    os: Platform,
): Promise<{ engines: DownloadableEngine[]; remoteError: unknown }> {
    const bmi2: boolean = await commands.isBmi2Compatible();
    let machineArch: string | undefined;
    try {
        machineArch = arch();
    } catch {
        machineArch = undefined;
    }
    const local = localEngineCatalog(os, machineArch, bmi2);
    let remote: DownloadableEngine[] = [];
    let remoteError: unknown = null;
    try {
        const data = await fetch(`https://www.encroissant.org/engines?os=${os}&bmi2=${bmi2}`, {
            method: "GET",
        });
        if (!data.ok) {
            throw new Error("Failed to fetch engines");
        }
        remote = ((await data.json()) as DownloadableEngine[]).filter(
            (e) => e.os === os && e.bmi2 === bmi2,
        );
    } catch (e) {
        remoteError = e;
    }
    return { engines: mergeEngineLists(remote, local), remoteError };
}

export function useDefaultEngines(os: Platform | undefined, opened: boolean) {
    const { data, error, isLoading } = useSWR(
        opened && os ? ["downloadable-engines", os] : null,
        ([, os]: [string, Platform]) => fetchDownloadableEngines(os),
    );
    return {
        // Same loose shape the remote list always had (fields of LocalEngine).
        defaultEngines: data?.engines as LocalEngine[] | undefined,
        // Only the remote list can fail; the local catalog is still shown.
        error: error ?? data?.remoteError ?? null,
        isLoading,
    };
}

/**
 * Downloads and unpacks a downloadable engine into the engines folder, marks
 * it executable and reads its UCI options. Returns the entry to add to
 * engines.json (with a fresh id; the caller may replace it). `progressId` is the
 * id download progress events are sent under.
 */
export async function installDownloadableEngine(
    engine: Pick<LocalEngine, "path" | "downloadLink"> & Partial<LocalEngine>,
    progressId: string,
    options?: {
        /** Skip the download when the engine binary is already in the engines folder. */
        reuseExisting?: boolean;
    },
): Promise<LocalEngine> {
    const url = engine.downloadLink;
    if (!url) throw new Error("This engine has no download link");
    const enginesDir = await getEnginesDir();
    let enginesDirPath = enginesDir;
    if (enginesDirPath.endsWith("/") || enginesDirPath.endsWith("\\")) {
        enginesDirPath = enginesDirPath.slice(0, -1);
    }
    const enginePath = await join(enginesDirPath, ...engine.path.split("/"));
    if (!(options?.reuseExisting && (await exists(enginePath)))) {
        let path = await resolve(enginesDir, `${url.slice(url.lastIndexOf("/") + 1)}`);
        if (/\.(?:zip|tar|tar\.gz)(?:[?#]|$)/.test(url)) {
            path = enginesDir;
        }
        unwrap(await commands.downloadFile(progressId, url, path, null, null, null));
    }
    await commands.setFileAsExecutable(enginePath);
    const config = unwrap(await commands.getEngineConfig(enginePath));
    return {
        ...(engine as LocalEngine),
        id: crypto.randomUUID(),
        type: "local",
        path: enginePath,
        loaded: true,
        settings: config.options
            .filter((o) => requiredEngineSettings.includes(o.value.name))
            .map((o) => ({
                name: o.value.name,
                // @ts-expect-error
                value: o.value.default,
            })),
    };
}
