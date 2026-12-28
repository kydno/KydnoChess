import { useAtomValue } from "jotai";
import useSWR from "swr";
import { gamePlayer1SettingsAtom, gamePlayer2SettingsAtom, sessionsAtom } from "@/state/atoms";
import { getDatabases } from "@/utils/db";
import { PLAYED_GAMES_FILE } from "@/utils/playedGames";

/**
 * Your player names, lower-cased: linked accounts, plus the account names in
 * your import databases ("ARealPer7on Chess.com", "someone Lichess"), so it
 * works even without a linked account. With games played in KydnoChess, also the
 * name you play under here.
 */
export function useMyNames(): Set<string> {
    const sessions = useAtomValue(sessionsAtom);
    // Same SWR key as the database list, so this shares its cache.
    const { data: databases } = useSWR("databases", () => getDatabases());
    const here = [useAtomValue(gamePlayer1SettingsAtom), useAtomValue(gamePlayer2SettingsAtom)];
    const names = new Set<string>();
    for (const s of sessions) {
        for (const n of [s.player, s.lichess?.username, s.chessCom?.username]) {
            if (n) names.add(n.toLowerCase());
        }
    }
    for (const db of databases ?? []) {
        if (db.type !== "success") continue;
        if (db.file.endsWith(PLAYED_GAMES_FILE)) {
            for (const p of here) if (p.type === "human" && p.name) names.add(p.name.toLowerCase());
        }
        const m = db.title.match(/^(.+?) (?:Chess\.com|Lichess)$/i);
        if (m) names.add(m[1].trim().toLowerCase());
    }
    return names;
}
