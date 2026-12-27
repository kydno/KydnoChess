import { atom } from "jotai";
import { atomFamily, atomWithStorage } from "jotai/utils";
import type { EngineBest } from "@/utils/review";
import type { RatingScaleName } from "@/utils/playedElo";

/** Per board tab: true while the background game pre-analysis is working through moves. */
export const preAnalysisRunningFamily = atomFamily((_tab: string) => atom(false));

/** The engine and node budget the background pre-analysis used for a game. */
export type AnalysedBy = { engineId: string; engineName: string; nodes: number };

/** Per board tab: what produced the game's evaluations (null = unknown / none yet). */
export const analysedByFamily = atomFamily((_tab: string) => atom<AnalysedBy | null>(null));

/**
 * Settings → Engine Defaults: analyse every move of a finished game as soon as
 * it's opened. Off by default: the Game Review's "Analyze game" starts it.
 */
export const autoAnalyseGamesAtom = atomWithStorage<boolean>("auto-analyse-games", false);

/** Settings → Engine Defaults: a game you lose against an engine goes straight to its review. */
export const reviewLossesAtom = atomWithStorage<boolean>("review-losses", true, undefined, {
    getOnInit: true,
});

/** Settings → Engine Defaults: which site's ratings the review's "Played like" is on. */
export const playedLikeScaleAtom = atomWithStorage<RatingScaleName>(
    "played-like-scale",
    "chess.com",
    undefined,
    { getOnInit: true },
);

/** Per board tab: how many moves were on the board when the game played there started. */
export const gameStartPlyFamily = atomFamily((_tab: string) => atom(0));

/** Per board tab: the user asked for this game to be analysed (Analyze game / again). */
export const preAnalysisRequestedFamily = atomFamily((_tab: string) => atom(false));

/** Per board tab: true after "Stop analysis", until "Analyze again" resumes it. */
export const preAnalysisStoppedFamily = atomFamily((_tab: string) => atom(false));

/** Per board tab: the analysis engine's top move and runner-up per position FEN. */
export const engineBestFamily = atomFamily((_tab: string) => atom<Record<string, EngineBest>>({}));

/** Per board tab: bumped by "Reanalyze" to restart the pre-analysis from scratch. */
export const reanalyseNonceFamily = atomFamily((_tab: string) => atom(0));
