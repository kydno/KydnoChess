import { notifications } from "@mantine/notifications";
import { resolve } from "@tauri-apps/api/path";
import { mutate } from "swr";
import { commands } from "@/bindings";
import type { RecentGame } from "@/state/recentGames";
import { getPGN } from "./chess";
import { getDatabasesDir } from "./directories";
import type { GameHeaders, TreeNode } from "./treeReducer";
import { unwrap } from "./unwrap";

/**
 * Games you finish in KydnoChess are kept in a database of their own, listed with
 * the imported ones (Files → Databases). It's made when the first game ends.
 */
export const PLAYED_GAMES_FILE = "kydnochess.duckdb";
const TITLE = "KydnoChess";
const DESCRIPTION = "Games you played in KydnoChess";

/** Whether a game goes in: it reached a result, and a person played in it. */
export function isPlayedGame(headers: Pick<GameHeaders, "result" | "event">): boolean {
    return headers.result !== "*" && !!headers.result && headers.event !== "Engine Match";
}

/** The game with its clock times, but without the eval bar's quick evaluations. */
export function playedGamePgn(root: TreeNode, headers: GameHeaders): string {
    const withoutScores = (node: TreeNode): TreeNode => ({ ...node, score: null, children: [] });
    const start = withoutScores(root);
    let last = start;
    for (let node = root.children[0]; node; node = node.children[0]) {
        const copy = withoutScores(node);
        last.children = [copy];
        last = copy;
    }
    return getPGN(start, {
        headers,
        glyphs: false,
        comments: false,
        variations: false,
        extraMarkups: true,
    });
}

// One at a time, so two games ending together can't both create the database.
let queue: Promise<unknown> = Promise.resolve();

/** Adds games to the database; ones it already has are skipped. */
export function savePlayedGames(pgns: string[]): Promise<void> {
    const run = queue.then(async () => {
        const file = await resolve(await getDatabasesDir(), PLAYED_GAMES_FILE);
        for (const pgn of pgns) {
            unwrap(await commands.addDbGame(file, TITLE, DESCRIPTION, pgn));
        }
        await mutate("databases");
    });
    queue = run.catch(() => {});
    return run;
}

export async function savePlayedGame(root: TreeNode, headers: GameHeaders): Promise<void> {
    if (!isPlayedGame(headers)) return;
    try {
        await savePlayedGames([playedGamePgn(root, headers)]);
    } catch (e) {
        notifications.show({
            title: "Couldn't save the game to your KydnoChess games",
            message: String(e),
            color: "red",
        });
    }
}

const BACKFILLED_KEY = "played-games-backfilled";

/** Once: puts in the games from before this database existed that Recent games still has. */
export async function backfillPlayedGames(recent: RecentGame[]): Promise<void> {
    if (localStorage.getItem(BACKFILLED_KEY)) return;
    const pgns = recent
        .filter((g) => g.source === "played" && g.totalMoves > 0 && isPlayedGame(g.headers))
        .map((g) => g.pgn)
        .reverse(); // oldest first
    if (pgns.length > 0) await savePlayedGames(pgns);
    localStorage.setItem(BACKFILLED_KEY, "true");
}
