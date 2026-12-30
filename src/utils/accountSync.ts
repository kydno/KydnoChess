import { resolve } from "@tauri-apps/api/path";
import { info } from "@tauri-apps/plugin-log";
import type { createStore } from "jotai";
import { commands, type DatabaseInfo, events } from "@/bindings";
import { databaseConversionStateAtom, storedDatabasesDirAtom } from "@/state/atoms";
import { downloadChessCom } from "@/utils/chess.com/api";
import { query_games, refreshDatabaseCaches } from "@/utils/db";
import { downloadLichess } from "@/utils/lichess/api";
import type { Session } from "@/utils/session";
import { unwrap } from "@/utils/unwrap";

type JotaiStore = ReturnType<typeof createStore>;

export type SyncAccount = {
    type: "lichess" | "chesscom";
    username: string;
    token?: string;
    database: DatabaseInfo | null;
    /** Games still to download, for the progress of a Lichess download. */
    missing: number;
};

/** File name of the database an account's games are imported into. */
export const accountDatabase = (type: SyncAccount["type"], username: string) =>
    `${username}_${type}.duckdb`;

/** When the newest game in a database was played (ms), or null without one. */
async function getLastGameDate(database: DatabaseInfo): Promise<number | null> {
    const games = await query_games(database.file, {
        options: { page: 1, pageSize: 1, sort: "date", direction: "desc", skipCount: false },
    });
    if (games.count! > 0 && games.data[0].date && games.data[0].time) {
        const [year, month, day] = games.data[0].date.split(".").map(Number);
        const [hour, minute, second] = games.data[0].time.split(":").map(Number);
        return Date.UTC(year, month - 1, day, hour, minute, second);
    }
    return null;
}

/** Accounts being synced now: the Accounts page and the home screen can both ask. */
const inFlight = new Map<string, Promise<void>>();

/** Downloads the games played since the newest one in the database and imports them. */
export function syncAccountGames(
    store: JotaiStore,
    account: SyncAccount,
    onProgress: (progress: number) => void = () => {},
): Promise<void> {
    const key = accountDatabase(account.type, account.username);
    const running = inFlight.get(key);
    if (running) return running;
    const run = sync(store, account, onProgress).finally(() => inFlight.delete(key));
    inFlight.set(key, run);
    return run;
}

async function sync(
    store: JotaiStore,
    { type, username, token, database, missing }: SyncAccount,
    onProgress: (progress: number) => void,
) {
    const lastGameDate = database ? await getLastGameDate(database) : null;
    if (type === "lichess") {
        await downloadLichess(username, lastGameDate, missing, onProgress, token);
    } else {
        await downloadChessCom(username, lastGameDate);
    }
    const databaseDir = store.get(storedDatabasesDirAtom);
    const sourceFileName = `${username}_${type}.pgn`;
    const pgn = await resolve(databaseDir, sourceFileName);
    const target = await resolve(databaseDir, accountDatabase(type, username));
    const title = username + (type === "lichess" ? " Lichess" : " Chess.com");
    info(`converting ${pgn} ${lastGameDate}`);
    try {
        store.set(databaseConversionStateAtom, (prev) => ({
            ...prev,
            inProgress: true,
            targetDatabasePath: target,
            targetDatabaseTitle: title,
            sourceFileName,
        }));
        const since = lastGameDate ? lastGameDate / 1000 : null;
        unwrap(await commands.convertPgn([pgn], target, since, title, null));
        events.progressEvent.emit({ id: `${type}_${username}`, progress: 100, finished: true });
        await commands.deleteEmptyGames(target);
    } finally {
        store.set(databaseConversionStateAtom, (prev) => ({
            ...prev,
            inProgress: false,
            totalGames: 0,
            elapsedSeconds: 0,
            targetDatabasePath: null,
            targetDatabaseTitle: null,
            sourceFileName: null,
        }));
    }
    // The player panel and database views cache their queries; reload them too.
    await refreshDatabaseCaches();
}

/** Linked accounts whose games have been downloaded before, with their databases. */
export function syncableAccounts(sessions: Session[], databases: DatabaseInfo[]): SyncAccount[] {
    const accounts = sessions.flatMap((s): SyncAccount[] => {
        const found: Omit<SyncAccount, "database" | "missing">[] = [];
        if (s.chessCom) found.push({ type: "chesscom", username: s.chessCom.username });
        if (s.lichess) {
            const { account, username, accessToken } = s.lichess;
            found.push({
                type: "lichess",
                username: account?.username ?? username,
                token: accessToken,
            });
        }
        return found.flatMap((account) => {
            const file = accountDatabase(account.type, account.username);
            const database = databases.find((db) => db.filename === file);
            return database?.type === "success" ? [{ ...account, database, missing: 0 }] : [];
        });
    });
    return [...new Map(accounts.map((a) => [`${a.type} ${a.username}`, a])).values()];
}
