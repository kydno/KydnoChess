import { useAtomValue } from "jotai";
import useSWR from "swr";
import { sessionsAtom } from "@/state/atoms";
import { getDatabases } from "@/utils/db";

/**
 * Your player names, lower-cased: linked accounts, plus the account names in
 * your import databases ("ARealPer7on Chess.com", "someone Lichess"), so it
 * works even without a linked account.
 */
export function useMyNames(): Set<string> {
    const sessions = useAtomValue(sessionsAtom);
    // Same SWR key as the database list, so this shares its cache.
    const { data: databases } = useSWR("databases", () => getDatabases());
    const names = new Set<string>();
    for (const s of sessions) {
        for (const n of [s.player, s.lichess?.username, s.chessCom?.username]) {
            if (n) names.add(n.toLowerCase());
        }
    }
    for (const db of databases ?? []) {
        if (db.type !== "success") continue;
        const m = db.title.match(/^(.+?) (?:Chess\.com|Lichess)$/i);
        if (m) names.add(m[1].trim().toLowerCase());
    }
    return names;
}
