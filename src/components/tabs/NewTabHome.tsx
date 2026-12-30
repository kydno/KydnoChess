import {
  Badge,
  Box,
  Button,
  Card,
  Group,
  Popover,
  ScrollArea,
  SimpleGrid,
  Stack,
  Text,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import { useAtom, useAtomValue, useSetAtom, useStore } from "jotai";
import { useCallback, useEffect, useState } from "react";
import {
  activeTabAtom,
  addRecentFileAtom,
  deckAtomFamily,
  type RecentFile,
  recentFilesAtom,
  tabFamily,
  tabsAtom,
} from "@/state/atoms";
import type { Tab } from "@/utils/tabs";
import { createTab } from "@/utils/tabs";
import { unwrap } from "@/utils/unwrap";
import { recentGamesAtom } from "@/state/recentGames";
import { openRecentGame } from "@/utils/recentGames";
import TodaySection from "../today/TodaySection";
import { RecentGameRow } from "./RecentGameRow";
import ImportModal from "./ImportModal";
import ScreenshotAnalysisModal from "./ScreenshotAnalysisModal";
import classes from "./NewTabHome.module.css";
import {
  IconChess,
  IconClock,
  IconFileImport,
  IconPhotoScan,
  IconPuzzle,
  IconTarget,
} from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { join, tempDir } from "@tauri-apps/api/path";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { writeFile } from "@tauri-apps/plugin-fs";
import dayjs from "dayjs";
import relativeTime from "dayjs/plugin/relativeTime";
import { useTranslation } from "react-i18next";
import { commands } from "@/bindings";
import { getStats } from "@/components/files/opening";
import Chessboard from "../icons/Chessboard";
import { FileIcon } from "@/components/files/FileIcon";

dayjs.extend(relativeTime);

function RecentFileDuePositions({ file }: { file: string }) {
  const [deck] = useAtom(
    deckAtomFamily({
      file,
      game: 0,
    }),
  );

  const stats = getStats(deck.positions);

  if (stats.due + stats.unseen === 0) return null;

  return (
    <Badge size="sm" variant="light" color="orange" leftSection={<IconTarget size="0.75rem" />}>
      {stats.due + stats.unseen} due
    </Badge>
  );
}

function RecentFileRow({ file, onOpen }: { file: RecentFile; onOpen: (file: RecentFile) => void }) {
  const displayName = file.name.replace(/\.pgn$/i, "");

  return (
    <UnstyledButton
      onClick={() => onOpen(file)}
      px="sm"
      py={6}
      style={{
        borderRadius: "var(--mantine-radius-sm)",
      }}
      className={classes.recentFileRow}
    >
      <Group justify="space-between" wrap="nowrap">
        <Group gap="xs" wrap="nowrap" style={{ minWidth: 0 }}>
          <Box style={{ flexShrink: 0, color: "var(--mantine-color-dimmed)" }}>
            <FileIcon type={file.type} size={20} />
          </Box>
          <Text size="sm" truncate fw={500}>
            {displayName}
          </Text>
          {file.type === "repertoire" && <RecentFileDuePositions file={file.path} />}
        </Group>
        <Group gap="xs" wrap="nowrap" style={{ flexShrink: 0 }}>
          <Tooltip label={dayjs(file.lastOpened).format("YYYY-MM-DD HH:mm")}>
            <Group gap={4} wrap="nowrap">
              <IconClock size={14} style={{ color: "var(--mantine-color-dimmed)" }} />
              <Text size="xs" c="dimmed">
                {dayjs(file.lastOpened).fromNow()}
              </Text>
            </Group>
          </Tooltip>
        </Group>
      </Group>
    </UnstyledButton>
  );
}

export default function NewTabHome({ id }: { id: string }) {
  const { t } = useTranslation();

  const [openModal, setOpenModal] = useState(false);
  const [screenshotPlacement, setScreenshotPlacement] = useState<string | null>(null);
  const [screenshotLoading, setScreenshotLoading] = useState(false);
  const [screenshotError, setScreenshotError] = useState("");
  const activeTab = useAtomValue(activeTabAtom);

  // Runs the bundled board recogniser on an image file, or on pasted image bytes
  // (saved to a temp file first, since the recogniser reads from disk).
  const recognizeScreenshot = useCallback(
    async (source: () => Promise<string | null>) => {
      if (screenshotLoading) return;
      setScreenshotError("");
      setScreenshotLoading(true);
      try {
        const path = await source();
        if (!path) return;
        const result = await commands.recognizeChessImage(path);
        if (result.status === "error") throw new Error(result.error);
        setScreenshotPlacement(result.data.split(" ")[0]);
      } catch (e) {
        setScreenshotError(e instanceof Error ? e.message : String(e));
      } finally {
        setScreenshotLoading(false);
      }
    },
    [screenshotLoading],
  );

  const recognizeImageBlob = useCallback(
    (blob: Blob) =>
      recognizeScreenshot(async () => {
        const ext = blob.type.split("/")[1]?.replace("jpeg", "jpg") || "png";
        const path = await join(await tempDir(), `kydnochess-screenshot.${ext}`);
        await writeFile(path, new Uint8Array(await blob.arrayBuffer()));
        return path;
      }),
    [recognizeScreenshot],
  );

  const chooseScreenshotFile = useCallback(
    () =>
      recognizeScreenshot(async () => {
        const selected = await openDialog({
          multiple: false,
          filters: [{ name: t("Import.Image"), extensions: ["png", "jpg", "jpeg", "webp", "bmp"] }],
        });
        return typeof selected === "string" ? selected : null;
      }),
    [recognizeScreenshot, t],
  );

  const pasteScreenshot = useCallback(async () => {
    try {
      for (const item of await navigator.clipboard.read()) {
        const type = item.types.find((ty) => ty.startsWith("image/"));
        if (type) return recognizeImageBlob(await item.getType(type));
      }
      setScreenshotError(t("Home.Card.Screenshot.NoImage"));
    } catch {
      // Clipboard read was blocked: the ⌘V / Ctrl+V handler below still works.
      setScreenshotError(t("Home.Card.Screenshot.PasteHint"));
    }
  }, [recognizeImageBlob, t]);

  // ⌘V / Ctrl+V with an image on the clipboard anywhere on this home screen.
  useEffect(() => {
    if (activeTab !== id) return;
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest("input, textarea, [contenteditable='true']")) return;
      const file = [...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/"));
      if (!file) return;
      e.preventDefault();
      void recognizeImageBlob(file);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [activeTab, id, recognizeImageBlob]);
  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);

  const [recentFiles, setRecentFiles] = useAtom(recentFilesAtom);
  const recentGames = useAtomValue(recentGamesAtom);
  // Recent games: PGN files plus games analysed from a database or played here, newest first.
  const recentItems = [
    ...recentFiles.map((file) => ({ kind: "file" as const, file, at: file.lastOpened })),
    ...recentGames.map((game) => ({ kind: "game" as const, game, at: game.lastOpened })),
  ].sort((a, b) => b.at - a.at);
  const store = useStore();
  const navigate = useNavigate();

  useEffect(() => {
    const checkFiles = async () => {
      const newRecentFiles = await Promise.all(
        recentFiles.map(async (file) => {
          const exists = await commands.fileExists(file.path);
          if (exists.status === "error" || !exists.data) {
            return null;
          }
          return file;
        }),
      );
      const filtered = newRecentFiles.filter((f) => f !== null) as RecentFile[];
      if (filtered.length !== recentFiles.length) {
        setRecentFiles(filtered);
      }
    };
    checkFiles();
  }, []);

  const openRecentFile = useCallback(
    async (file: RecentFile) => {
      const [pgnResult, countResult] = await Promise.all([
        commands.readGames(file.path, 0, 0),
        commands.countPgnGames(file.path),
      ]);
      const pgn = unwrap(pgnResult);
      const numGames = unwrap(countResult);
      const tabId = await createTab({
        tab: {
          name: file.name,
          type: "analysis",
        },
        setTabs,
        setActiveTab,
        pgn: pgn[0] || "",
        gameOrigin: {
          kind: "file",
          gameNumber: 0,
          file: {
            type: "file",
            name: file.name,
            path: file.path,
            numGames,
            metadata: { type: file.type, tags: [] },
            lastModified: Math.floor(Date.now() / 1000),
          },
        },
      });
      if (file.type === "repertoire") {
        store.set(tabFamily(tabId), "practice");
      }
      store.set(addRecentFileAtom, {
        name: file.name,
        path: file.path,
        type: file.type,
      });
      navigate({ to: "/" });
    },
    [setTabs, setActiveTab, store, navigate],
  );

  const cards = [
    {
      icon: <IconChess size={60} />,
      title: t("Home.Card.PlayChess.Title"),
      description: t("Home.Card.PlayChess.Desc"),
      label: t("Home.Card.PlayChess.Button"),
      onClick: () => {
        setTabs((prev: Tab[]) => {
          const tab = prev.find((t) => t.value === id);
          if (!tab) return prev;
          tab.name = t("Home.NewGame");
          tab.type = "play";
          return [...prev];
        });
      },
    },
    {
      icon: <Chessboard size={60} />,
      title: t("Home.Card.AnalysisBoard.Title"),
      description: t("Home.Card.AnalysisBoard.Desc"),
      label: t("Home.Card.AnalysisBoard.Button"),
      onClick: () => {
        setTabs((prev: Tab[]) => {
          const tab = prev.find((t) => t.value === id);
          if (!tab) return prev;
          tab.name = t("Home.Card.AnalysisBoard.Title");
          tab.type = "analysis";
          return [...prev];
        });
      },
    },
    {
      icon: <IconPhotoScan size={60} />,
      title: t("Home.Card.Screenshot.Title"),
      description: t("Home.Card.Screenshot.Desc"),
      label: t("Home.Card.Screenshot.Button"),
      loading: screenshotLoading,
      error: screenshotError,
      onClick: pasteScreenshot,
      secondary: {
        label: t("Home.Card.Screenshot.ChooseFile"),
        onClick: chooseScreenshotFile,
      },
    },
    {
      icon: <IconFileImport size={60} />,
      title: t("Home.Card.ImportGame.Title"),
      description: t("Home.Card.ImportGame.Desc"),
      label: t("Home.Card.ImportGame.Button"),
      onClick: () => {
        setOpenModal(true);
      },
    },
    {
      icon: <IconPuzzle size={60} />,
      title: t("Home.Card.Puzzle.Title"),
      description: t("Home.Card.Puzzle.Desc"),
      label: t("Home.Card.Puzzle.Button"),
      onClick: () => {
        setTabs((prev) => {
          const tab = prev.find((t) => t.value === id);
          if (!tab) return prev;
          tab.name = t("Home.PuzzleTraining");
          tab.type = "puzzles";
          return [...prev];
        });
      },
    },
  ];

  return (
    <>
      <ImportModal
        openModal={openModal}
        setOpenModal={setOpenModal}
        setTabs={setTabs}
        setActiveTab={setActiveTab}
      />
      <ScreenshotAnalysisModal
        tabId={id}
        placement={screenshotPlacement}
        onClose={() => setScreenshotPlacement(null)}
      />
      <Stack gap="lg" pt="sm">
        <SimpleGrid cols={{ base: 1, sm: 2, lg: 5 }}>
          {cards.map((card) => (
            <Card shadow="sm" p="lg" radius="md" withBorder key={card.title}>
              <Stack align="center" h="100%" justify="space-between">
                {card.icon}

                <Box style={{ textAlign: "center" }}>
                  <Text fw={500}>{card.title}</Text>
                  <Text size="sm" c="dimmed">
                    {card.description}
                  </Text>
                </Box>

                <Popover
                  opened={Boolean(card.error)}
                  onClose={() => setScreenshotError("")}
                  position="bottom"
                  width={260}
                  withinPortal
                >
                  <Popover.Target>
                    <Button
                      variant="light"
                      fullWidth
                      mt="md"
                      radius="md"
                      loading={card.loading}
                      onClick={card.onClick}
                    >
                      {card.label}
                    </Button>
                  </Popover.Target>
                  <Popover.Dropdown>
                    <Text c="red" size="sm" role="alert">
                      {card.error}
                    </Text>
                  </Popover.Dropdown>
                </Popover>
                {card.secondary && (
                  <Button
                    variant="subtle"
                    size="compact-xs"
                    mt={-8}
                    disabled={card.loading}
                    onClick={card.secondary.onClick}
                  >
                    {card.secondary.label}
                  </Button>
                )}
              </Stack>
            </Card>
          ))}
        </SimpleGrid>

        <TodaySection tabId={id} />

        <Card shadow="sm" p="md" radius="md" withBorder>
          <Text fw={600} size="lg" mb="xs">
            {t("Home.RecentFiles.Title")}
          </Text>
          {recentItems.length === 0 ? (
            <Stack align="center" justify="center" h={200} gap="xs">
              <IconClock size={48} style={{ opacity: 0.3 }} />
              <Text c="dimmed">{t("Home.RecentFiles.NoRecentFiles")}</Text>
            </Stack>
          ) : (
            <ScrollArea.Autosize mah={300}>
              <Stack gap={2}>
                {recentItems.map((item) =>
                  item.kind === "file" ? (
                    <RecentFileRow key={item.file.path} file={item.file} onOpen={openRecentFile} />
                  ) : (
                    <RecentGameRow
                      key={item.game.key}
                      game={item.game}
                      onOpen={() => {
                        void openRecentGame(store, item.game, id);
                        navigate({ to: "/" });
                      }}
                    />
                  ),
                )}
              </Stack>
            </ScrollArea.Autosize>
          )}
        </Card>
      </Stack>
    </>
  );
}
