import { useAtomValue } from "jotai";
import { useContext, useMemo } from "react";
import useSWR from "swr";
import { useStore } from "zustand";
import { commands } from "@/bindings";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { activeTabAtom } from "@/state/atoms";
import { engineBestFamily } from "@/state/preAnalysis";
import { mainlineNodes } from "@/utils/recentGames";
import type { ReviewExtras } from "@/utils/review";

/** Opening theory never goes deeper than this; stop looking after it. */
const MAX_BOOK_PLIES = 40;

// Whether a position is a named opening position. Deterministic, so cached
// for the whole session (shared by every board and the review).
const bookCache = new Map<string, boolean>();

async function isBookPosition(fen: string): Promise<boolean> {
    const cached = bookCache.get(fen);
    if (cached !== undefined) return cached;
    const res = await commands.getOpeningFromFen(fen);
    const book = res.status === "ok";
    bookCache.set(fen, book);
    return book;
}

function useBookLookup() {
    const store = useContext(TreeStateContext)!;
    const root = useStore(store, (s) => s.root);
    // Only the moves matter, not scores or comments, so the key stays stable
    // while the analysis fills in evaluations.
    const fens = useMemo(
        () =>
            mainlineNodes(root)
                .slice(1, MAX_BOOK_PLIES + 1)
                .map((n) => n.fen),
        [root],
    );
    return useSWR(
        fens.length ? ["book-plies", fens.join("|")] : null,
        async () => {
            let plies = 0;
            for (const fen of fens) {
                if (!(await isBookPosition(fen))) break;
                plies++;
            }
            return plies;
        },
        { revalidateOnFocus: false },
    );
}

/** How many plies from the start of the game follow known opening theory. */
export function useBookPlies(): number {
    return useBookLookup().data ?? 0;
}

/** False while the opening is still being looked up (`useBookPlies` is 0 until then). */
export function useBookPliesReady(): boolean {
    const { data, error } = useBookLookup();
    return data !== undefined || error !== undefined;
}

/**
 * Book moves, the analysis' engine top moves and the players' ratings, for
 * computeReview / classifyAt.
 */
export function useReviewExtras(): ReviewExtras {
    const tab = useAtomValue(activeTabAtom) ?? "";
    const engineBest = useAtomValue(engineBestFamily(tab));
    const bookPlies = useBookPlies();
    const store = useContext(TreeStateContext)!;
    const whiteElo = useStore(store, (s) => s.headers.white_elo ?? null);
    const blackElo = useStore(store, (s) => s.headers.black_elo ?? null);
    return useMemo(
        () => ({ bookPlies, engineBest, ratings: { white: whiteElo, black: blackElo } }),
        [bookPlies, engineBest, whiteElo, blackElo],
    );
}
