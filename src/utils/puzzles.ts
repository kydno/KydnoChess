import { resolve } from "@tauri-apps/api/path";
import { readDir } from "@tauri-apps/plugin-fs";
import { commands, type PuzzleDatabaseInfo } from "@/bindings";
import { getPuzzlesDir } from "@/utils/directories";
import { unwrap } from "./unwrap";

export type Completion = "correct" | "incorrect" | "incomplete";

export interface Puzzle {
    id: number;
    fen: string;
    moves: string[];
    rating: number;
    rating_deviation: number;
    popularity: number;
    nb_plays: number;
    completion: Completion;
    /**
     * Set when a hint was the first thing to go wrong, which counts as "incorrect": "used" until
     * it's solved without a wrong move ("solved"), or cleared by a wrong move or the solution.
     */
    hint?: "used" | "solved";
    timeSpent?: number;
    themes?: string[];
    /** File of the set it came from. Missing in sessions from before this was recorded. */
    db?: string;
    /** Rating range asked for when it was drawn; a small set may not have a puzzle in it. */
    wantedRange?: [number, number];
    /** When it was drawn (ms). Missing in sessions from before there was a history. */
    startedAt?: number;
    /** Opened again from the history, rather than drawn in this tab. */
    replayed?: boolean;
    /** Tab its analysis was opened in. */
    analysisTab?: string;
}

async function getPuzzleDatabase(name: string): Promise<PuzzleDatabaseInfo | null> {
    const puzzlesDir = await getPuzzlesDir();
    const path = await resolve(puzzlesDir, name);
    return unwrap(await commands.getPuzzleDbInfo(path));
}

export async function getPuzzleDatabases(): Promise<PuzzleDatabaseInfo[]> {
    const puzzlesDir = await getPuzzlesDir();
    const files = await readDir(puzzlesDir);
    const dbs = files.filter((file) => /\.(duckdb|db3)$/i.test(file.name ?? ""));
    return (await Promise.allSettled(dbs.map((db) => getPuzzleDatabase(db.name)))).flatMap((r) =>
        r.status === "fulfilled" && r.value ? [r.value] : [],
    );
}
