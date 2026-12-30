import { DragDropContext, Draggable, Droppable } from "@hello-pangea/dnd";
import { ActionIcon, Box, ScrollArea, Tabs } from "@mantine/core";
import { useElementSize, useHotkeys } from "@mantine/hooks";
import { IconPlus } from "@tabler/icons-react";
import { useAtom, useAtomValue, useSetAtom, useStore } from "jotai";
import { type ReactNode, startTransition, useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Mosaic, type MosaicNode } from "react-mosaic-component";
import { match } from "ts-pattern";
import { commands } from "@/bindings";
import {
  activeTabAtom,
  gameStateFamily,
  isCompactLayoutAtom,
  showTabBarAtom,
  tabsAtom,
} from "@/state/atoms";
import { keyMapAtom } from "@/state/keybinds";
import { createDebouncedSessionStorage } from "@/state/store/debouncedStorage";
import { createTreeStore } from "@/state/store/tree";
import { createTab, genID, isPersistentGameOrigin, type Tab } from "@/utils/tabs";
import type { TreeState } from "@/utils/treeReducer";
import { unwrap } from "@/utils/unwrap";
import BoardAnalysis from "../boards/BoardAnalysis";
import BoardGame from "../boards/BoardGame";
import { TreeStateProvider } from "../common/TreeStateContext";
import DatabaseView from "../databases/DatabaseView";
import Puzzles from "../puzzles/Puzzles";
import Practice from "../today/Practice";
import { BoardTab } from "./BoardTab";
import ConfirmChangesModal from "./ConfirmChangesModal";
import NewTabHome from "./NewTabHome";

import "react-mosaic-component/react-mosaic-component.css";

import "@/styles/react-mosaic.css";
import { platform } from "@tauri-apps/plugin-os";
import { atomWithStorage } from "jotai/utils";
import classes from "./BoardsPage.module.css";

const treeStorage = createDebouncedSessionStorage<TreeState>();

export default function BoardsPage() {
  const { t } = useTranslation();

  const [tabs, setTabs] = useAtom(tabsAtom);
  const [activeTab, setActiveTab] = useAtom(activeTabAtom);
  const atomStore = useStore();
  const [pendingClose, setPendingClose] = useState<string | null>(null);
  const pendingTab = tabs.find((tab) => tab.value === pendingClose);

  useEffect(() => {
    if (tabs.length === 0) {
      createTab({
        tab: { name: t("Tab.NewTab"), type: "new" },
        setTabs,
        setActiveTab,
      });
    }
  }, [tabs, setActiveTab, setTabs, t]);

  // After a page reload the restored tabs may not include the (randomly
  // generated, unpersisted) default active tab id — select the first tab.
  useEffect(() => {
    if (tabs.length > 0 && !tabs.some((tab) => tab.value === activeTab)) {
      setActiveTab(tabs[0].value);
    }
  }, [tabs, activeTab, setActiveTab]);

  const closeTab = useCallback(
    async (value: string | null, forced?: boolean) => {
      if (pendingClose && !forced) return;
      if (value !== null) {
        const tabs = atomStore.get(tabsAtom);
        const activeTab = atomStore.get(activeTabAtom);
        const closedTab = tabs.find((tab) => tab.value === value);
        if (!closedTab) return;
        if (!forced && closedTab.type === "analysis" && isPersistentGameOrigin(closedTab)) {
          if (treeStorage.getItem(value)?.state?.dirty) {
            setPendingClose(value);
            return;
          }
        }
        if (value === activeTab) {
          const index = tabs.findIndex((tab) => tab.value === value);
          if (tabs.length > 1) {
            if (index === tabs.length - 1) {
              startTransition(() => setActiveTab(tabs[index - 1].value));
            } else {
              startTransition(() => setActiveTab(tabs[index + 1].value));
            }
          } else {
            startTransition(() => setActiveTab(null));
          }
        }
        startTransition(() => setTabs((prev) => prev.filter((tab) => tab.value !== value)));
        unwrap(await commands.killEngines(value));
        await commands.abortGame(`${value}-game`);
      }
    },
    [atomStore, pendingClose, setTabs, setActiveTab],
  );

  function selectTab(index: number) {
    setActiveTab(tabs[Math.min(index, tabs.length - 1)].value);
  }

  function cycleTabs(reverse = false) {
    const index = tabs.findIndex((tab) => tab.value === activeTab);
    if (reverse) {
      if (index === 0) {
        setActiveTab(tabs[tabs.length - 1].value);
      } else {
        setActiveTab(tabs[index - 1].value);
      }
    } else {
      if (index === tabs.length - 1) {
        setActiveTab(tabs[0].value);
      } else {
        setActiveTab(tabs[index + 1].value);
      }
    }
  }

  const renameTab = useCallback(
    (value: string, name: string) => {
      setTabs((prev) =>
        prev.map((tab) => {
          if (tab.value === value) {
            return { ...tab, name };
          }
          return tab;
        }),
      );
    },
    [setTabs],
  );

  const duplicateTab = useCallback(
    (value: string) => {
      const id = genID();
      const tab = tabs.find((tab) => tab.value === value);
      if (sessionStorage.getItem(value)) {
        sessionStorage.setItem(id, sessionStorage.getItem(value) || "");
      }

      if (tab) {
        setTabs((prev) => [
          ...prev,
          {
            name: tab.name,
            value: id,
            type: tab.type,
            gameOrigin: tab.gameOrigin,
          },
        ]);
        startTransition(() => setActiveTab(id));
      }
    },
    [tabs, setTabs, setActiveTab],
  );

  useEffect(() => {
    if (platform() !== "macos") return;

    const handler = (e: KeyboardEvent) => {
      if (e.metaKey && e.key.toLowerCase() === "w") {
        e.preventDefault();
        e.stopPropagation();
        closeTab(activeTab);
      }
    };

    window.addEventListener("keydown", handler, { capture: true });

    return () => window.removeEventListener("keydown", handler, { capture: true });
  }, [activeTab, closeTab]);

  const keyMap = useAtomValue(keyMapAtom);
  const showTabBar = useAtomValue(showTabBarAtom);

  const handleSetActiveTab = useCallback(
    (v: string) => {
      startTransition(() => setActiveTab(v));
    },
    [setActiveTab],
  );
  useHotkeys([
    [keyMap.CLOSE_TAB.keys, () => closeTab(activeTab)],
    [keyMap.CYCLE_TABS.keys, () => cycleTabs()],
    [keyMap.REVERSE_CYCLE_TABS.keys, () => cycleTabs(true)],
    ["alt+1", () => selectTab(0)],
    ["ctrl+1", () => selectTab(0)],
    ["alt+2", () => selectTab(1)],
    ["ctrl+2", () => selectTab(1)],
    ["alt+3", () => selectTab(2)],
    ["ctrl+3", () => selectTab(2)],
    ["alt+4", () => selectTab(3)],
    ["ctrl+4", () => selectTab(3)],
    ["alt+5", () => selectTab(4)],
    ["ctrl+5", () => selectTab(4)],
    ["alt+6", () => selectTab(5)],
    ["ctrl+6", () => selectTab(5)],
    ["alt+7", () => selectTab(6)],
    ["ctrl+7", () => selectTab(6)],
    ["alt+8", () => selectTab(7)],
    ["ctrl+8", () => selectTab(7)],
    ["alt+9", () => selectTab(tabs.length - 1)],
    ["ctrl+9", () => selectTab(tabs.length - 1)],
  ]);

  return (
    <Tabs
      value={activeTab}
      onChange={(v) => setActiveTab(v)}
      keepMounted={false}
      className={classes.tabsContainer}
    >
      {pendingTab && (
        <ConfirmChangesModal
          opened
          tab={pendingTab}
          getStore={() => {
            const state = treeStorage.getItem(pendingTab.value)?.state;
            return state && createTreeStore(undefined, state);
          }}
          onClose={() => setPendingClose(null)}
          onConfirm={() => closeTab(pendingTab.value, true)}
        />
      )}
      {showTabBar && (
        <ScrollArea scrollbarSize={6} className={classes.tabsHeader}>
          <DragDropContext
            onDragEnd={({ destination, source }) =>
              destination?.index !== undefined &&
              setTabs((prev) => {
                const result = Array.from(prev);
                const [removed] = result.splice(source.index, 1);
                result.splice(destination.index, 0, removed);
                return result;
              })
            }
          >
            <Droppable droppableId="droppable" direction="horizontal">
              {(provided) => (
                <div
                  ref={provided.innerRef}
                  {...provided.droppableProps}
                  style={{ display: "flex" }}
                >
                  {tabs.map((tab, i) => (
                    <Draggable key={tab.value} draggableId={tab.value} index={i}>
                      {(provided) => (
                        <div
                          ref={provided.innerRef}
                          {...provided.draggableProps}
                          {...provided.dragHandleProps}
                        >
                          <BoardTab
                            tab={tab}
                            tabType={tab.type}
                            setActiveTab={handleSetActiveTab}
                            closeTab={closeTab}
                            renameTab={renameTab}
                            duplicateTab={duplicateTab}
                            selected={activeTab === tab.value}
                          />
                        </div>
                      )}
                    </Draggable>
                  ))}
                  {provided.placeholder}
                  <ActionIcon
                    variant="default"
                    radius={0}
                    onClick={() =>
                      createTab({
                        tab: {
                          name: t("Tab.NewTab"),
                          type: "new",
                        },
                        setTabs,
                        setActiveTab,
                      })
                    }
                    classNames={{
                      root: classes.newTab,
                    }}
                  >
                    <IconPlus />
                  </ActionIcon>
                  <div className={classes.tabsFiller} />
                </div>
              )}
            </Droppable>
          </DragDropContext>
        </ScrollArea>
      )}
      {tabs.map((tab) => (
        <Tabs.Panel
          key={tab.value}
          value={tab.value}
          h="100%"
          w="100%"
          // The explorer has its own scrolling, so it must fit under the tab bar.
          {...(tab.type === "databases" ? { mih: 0 } : { pb: "sm", px: "xs" })}
        >
          <TabSwitch tab={tab} />
        </Tabs.Panel>
      ))}
    </Tabs>
  );
}

type ViewId = "left" | "topRight" | "bottomRight";

const fullLayout: { [viewId: string]: ReactNode } = {
  left: <div id="left" />,
  topRight: <div id="topRight" />,
  bottomRight: <div id="bottomRight" />,
};

interface WindowsState {
  currentNode: MosaicNode<ViewId> | null;
}

const defaultWideNode: MosaicNode<ViewId> = {
  direction: "row",
  first: "left",
  second: {
    direction: "column",
    first: "topRight",
    second: "bottomRight",
  },
};

const defaultCompactNode: MosaicNode<ViewId> = {
  direction: "column",
  first: "left",
  second: "topRight",
  splitPercentage: 50,
};

const windowsStateAtom = atomWithStorage<WindowsState>("windowsState", {
  currentNode: defaultWideNode,
});

const compactWindowsStateAtom = atomWithStorage<WindowsState>("compactWindowsState", {
  currentNode: defaultCompactNode,
});

/** Gives the top-right pane (game setup) most of the right column, wherever it sits. */
function withTallTopRight(node: MosaicNode<ViewId>): MosaicNode<ViewId> {
  if (typeof node === "string") return node;
  if (node.direction === "column" && node.first === "topRight" && node.second === "bottomRight") {
    // Leaves the bottom pane just enough height for its tool column (edit position etc.).
    return { ...node, splitPercentage: 72 };
  }
  return {
    ...node,
    first: withTallTopRight(node.first),
    second: withTallTopRight(node.second),
  };
}

function isRightColumn(node: MosaicNode<ViewId>): boolean {
  return (
    typeof node !== "string" &&
    node.direction === "column" &&
    node.first === "topRight" &&
    node.second === "bottomRight"
  );
}

function findRightColumn(node: MosaicNode<ViewId>): MosaicNode<ViewId> | null {
  if (typeof node === "string") return null;
  if (isRightColumn(node)) return node;
  return findRightColumn(node.first) ?? findRightColumn(node.second);
}

/** Turns the right column into one pane, so puzzles can size its boxes to their contents. */
function mergeRightColumn(node: MosaicNode<ViewId>): MosaicNode<ViewId> {
  if (typeof node === "string") return node;
  if (isRightColumn(node)) return "topRight";
  return {
    ...node,
    first: mergeRightColumn(node.first),
    second: mergeRightColumn(node.second),
  };
}

/** Undoes `mergeRightColumn`, putting the saved right column back. */
function restoreRightColumn(
  node: MosaicNode<ViewId>,
  rightColumn: MosaicNode<ViewId>,
): MosaicNode<ViewId> {
  if (node === "topRight") return rightColumn;
  if (typeof node === "string") return node;
  return {
    ...node,
    first: restoreRightColumn(node.first, rightColumn),
    second: restoreRightColumn(node.second, rightColumn),
  };
}

function TabSwitch({ tab }: { tab: Tab }) {
  const { ref: containerRef, width } = useElementSize();
  const setIsCompactLayout = useSetAtom(isCompactLayoutAtom);
  const isCompact = width > 0 && width < 850;

  useEffect(() => {
    setIsCompactLayout(isCompact);
  }, [isCompact, setIsCompactLayout]);

  const [windowsState, setWindowsState] = useAtom(windowsStateAtom);
  const [compactWindowsState, setCompactWindowsState] = useAtom(compactWindowsStateAtom);

  const savedLayoutNode = isCompact
    ? (compactWindowsState.currentNode ?? defaultCompactNode)
    : (windowsState.currentNode ?? defaultWideNode);

  // Before a game starts the move list is empty, so the game setup form (players,
  // time, hints, engine strength) gets most of the right column instead of
  // scrolling inside half of it. The saved layout comes back once the game starts.
  const gameState = useAtomValue(gameStateFamily(tab.value));
  const settingUp = tab.type === "play" && gameState === "settingUp";
  const isPuzzles = tab.type === "puzzles";
  const currentLayoutNode = settingUp
    ? withTallTopRight(savedLayoutNode)
    : isPuzzles
      ? mergeRightColumn(savedLayoutNode)
      : savedLayoutNode;

  const handleLayoutChange = useCallback(
    (node: MosaicNode<ViewId> | null) => {
      // Layout tweaks made during game setup are temporary; don't save them.
      if (settingUp) return;
      // The saved layout is shared with the other tabs, which need both right panes.
      const rightColumn = isPuzzles ? findRightColumn(savedLayoutNode) : null;
      const currentNode = node && rightColumn ? restoreRightColumn(node, rightColumn) : node;
      if (isCompact) {
        setCompactWindowsState({ currentNode });
      } else {
        setWindowsState({ currentNode });
      }
    },
    [isCompact, isPuzzles, savedLayoutNode, settingUp, setCompactWindowsState, setWindowsState],
  );

  return (
    <Box ref={containerRef} w="100%" h="100%">
      {match(tab.type)
        .with("new", () => <NewTabHome id={tab.value} />)
        .with("databases", () => <DatabaseView />)
        .with("today", () => <Practice id={tab.value} />)
        .with("play", () => (
          <TreeStateProvider id={tab.value}>
            <Mosaic<ViewId>
              renderTile={(id) => fullLayout[id]}
              value={currentLayoutNode}
              onChange={handleLayoutChange}
              resize={{ minimumPaneSizePercentage: 0 }}
            />
            <BoardGame />
          </TreeStateProvider>
        ))
        .with("analysis", () => (
          <TreeStateProvider id={tab.value}>
            <Mosaic<ViewId>
              renderTile={(id) => fullLayout[id]}
              value={currentLayoutNode}
              onChange={handleLayoutChange}
              resize={{ minimumPaneSizePercentage: 0 }}
            />
            <BoardAnalysis />
          </TreeStateProvider>
        ))
        .with("puzzles", () => (
          <TreeStateProvider id={tab.value}>
            <Mosaic<ViewId>
              renderTile={(id) => fullLayout[id]}
              value={currentLayoutNode}
              onChange={handleLayoutChange}
              resize={{ minimumPaneSizePercentage: 0 }}
            />
            <Puzzles id={tab.value} />
          </TreeStateProvider>
        ))
        .exhaustive()}
    </Box>
  );
}
