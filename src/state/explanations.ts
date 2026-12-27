import { atom } from "jotai";
import { atomWithStorage, createJSONStorage } from "jotai/utils";
import { type SavedExplanation, saveExplanation } from "@/utils/explanations";

const localJson = createJSONStorage<SavedExplanation[]>(() => localStorage);

/** Every "Explain why" answer, oldest first, for whenever its game is opened again. */
export const explanationsAtom = atomWithStorage<SavedExplanation[]>(
    "explanations",
    [],
    {
        ...localJson,
        setItem: (key, explanations) => {
            try {
                localJson.setItem(key, explanations);
            } catch {
                // Storage is full: keep the latest answers rather than none.
                localJson.setItem(key, explanations.slice(-20));
            }
        },
    },
    { getOnInit: true },
);

export const saveExplanationAtom = atom(null, (get, set, explanation: SavedExplanation) =>
    set(explanationsAtom, saveExplanation(get(explanationsAtom), explanation)),
);
