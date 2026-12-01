import { atom } from "jotai";
import { atomFamily } from "jotai/utils";

/** Per board tab: true while the background game pre-analysis is working through moves. */
export const preAnalysisRunningFamily = atomFamily((_tab: string) => atom(false));

/** The engine and node budget the background pre-analysis used for a game. */
export type AnalysedBy = { engineId: string; engineName: string; nodes: number };

/** Per board tab: what produced the game's evaluations (null = unknown / none yet). */
export const analysedByFamily = atomFamily((_tab: string) => atom<AnalysedBy | null>(null));

/** Per board tab: bumped by "Reanalyze" to restart the pre-analysis from scratch. */
export const reanalyseNonceFamily = atomFamily((_tab: string) => atom(0));
