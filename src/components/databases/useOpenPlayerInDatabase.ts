import { notifications } from "@mantine/notifications";
import { useNavigate } from "@tanstack/react-router";
import { useAtomValue } from "jotai";
import { activeTabAtom, tabsAtom } from "@/state/atoms";
import { activeDatabaseViewStore } from "@/state/store/database";
import { getDatabases, query_games, type SuccessDatabaseInfo } from "@/utils/db";

/**
 * Opens Databases → Players → Overview for `name` (your games against them),
 * with that player's row from the chosen database selected.
 * Uses the database the current game came from; for other games (played here,
 * PGN files) the first of your databases that has games with that player.
 * Returns false if no database has them.
 */
export function useOpenPlayerInDatabase() {
    const tabs = useAtomValue(tabsAtom);
    const activeTab = useAtomValue(activeTabAtom);
    const origin = tabs.find((t) => t.value === activeTab)?.gameOrigin;
    const navigate = useNavigate();

    return async function openPlayer(name: string | null | undefined): Promise<boolean> {
        if (!name) return false;
        const dbs = (await getDatabases()).filter(
            (d): d is SuccessDatabaseInfo => d.type === "success",
        );

        let db =
            origin?.kind === "database" ? dbs.find((d) => d.file === origin.database) : undefined;
        if (!db) {
            for (const candidate of dbs) {
                try {
                    const res = await query_games(candidate.file, {
                        player1: name,
                        sides: "Any",
                        options: {
                            skipCount: true,
                            page: 1,
                            pageSize: 1,
                            sort: "date",
                            direction: "desc",
                        },
                    });
                    if (res.data.length > 0) {
                        db = candidate;
                        break;
                    }
                } catch {
                    // unreadable database: try the next one
                }
            }
        }
        if (!db) {
            notifications.show({
                title: name,
                message: "No games with this player in your databases.",
            });
            return false;
        }

        // The explorer keeps showing all selected databases; this one is made
        // visible if it was filtered out, and its row for the player is selected.
        const view = activeDatabaseViewStore.getState();
        view.includeSource(db.file);
        view.setActiveTab("players");
        view.setPlayersQuery({
            ...view.players.query,
            name,
            options: { ...view.players.query.options, page: 1 },
        });
        view.setPlayersSelectedPlayer(name, db.file);
        view.setPlayersActiveTab("overview");
        await navigate({ to: "/databases" });
        return true;
    };
}
