import { readDir, stat } from "@tauri-apps/plugin-fs";
import { resolve } from "@tauri-apps/api/path";
import useSWR from "swr";
import type { PuzzleDatabaseInfo } from "@/bindings";
import { getPuzzlesDir } from "@/utils/directories";
import { getPuzzleDatabases } from "@/utils/puzzles";

const PUZZLE_SET_EXT = /\.(duckdb|db3)$/i;

/** How often the puzzles folder is checked for changes while the page is open. */
const FOLDER_CHECK_MS = 4000;

/** A puzzle set's name as shown to the user: its file name without the extension. */
export function puzzleSetName(set: PuzzleDatabaseInfo): string {
    return set.title.replace(PUZZLE_SET_EXT, "");
}

/** Name, size and date of every set in the puzzles folder. Doesn't open the sets. */
async function puzzleFolderSignature(): Promise<string> {
    const dir = await getPuzzlesDir();
    const files = (await readDir(dir)).filter((f) => PUZZLE_SET_EXT.test(f.name));
    const parts = await Promise.all(
        files.map(async ({ name }) => {
            // Deleted between listing and reading: leave it out.
            const info = await stat(await resolve(dir, name)).catch(() => null);
            return info ? `${name}|${info.size}|${info.mtime?.getTime() ?? 0}` : null;
        }),
    );
    return [dir, ...parts.filter((p) => p !== null).sort()].join("\n");
}

/**
 * The installed puzzle sets. Sets get added and removed from the Puzzles tab, by
 * a background download or in Finder, so the folder itself is watched, and the
 * sets are only opened again when something in it changed.
 */
export function usePuzzleSets() {
    const folder = useSWR("puzzle-sets-folder", puzzleFolderSignature, {
        refreshInterval: FOLDER_CHECK_MS,
    });
    const sets = useSWR(
        folder.data === undefined ? null : ["puzzle-sets", folder.data],
        async () =>
            (await getPuzzleDatabases()).sort((a, b) =>
                puzzleSetName(a).localeCompare(puzzleSetName(b)),
            ),
        // Same folder contents, same sets.
        { keepPreviousData: true, revalidateOnFocus: false },
    );
    return { sets: sets.data, refresh: folder.mutate };
}
