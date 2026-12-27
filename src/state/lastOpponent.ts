import { atomWithStorage } from "jotai/utils";
import type { LastOpponent } from "@/utils/lastOpponent";

/** Set when a game against an engine starts; the next one is set up the same way. */
export const lastOpponentAtom = atomWithStorage<LastOpponent | null>(
    "last-engine-opponent",
    null,
    undefined,
    { getOnInit: true },
);
