import { useStore } from "jotai";
import { useContext } from "react";
import { keepExplorerTabAtom, tabsAtom } from "@/state/atoms";
import { withExplorerTab } from "@/utils/tabs";
import { DatabaseViewStateContext } from "./DatabaseViewStateContext";

/**
 * Call before opening something from the explorer in a new tab: the explorer then stays as
 * a tab beside it, as you left it (unless that is turned off in the settings).
 */
export function useKeepExplorerTab(): () => void {
    const store = useStore();
    const inExplorer = useContext(DatabaseViewStateContext) !== null;
    return () => {
        if (inExplorer && store.get(keepExplorerTabAtom)) store.set(tabsAtom, withExplorerTab);
    };
}
