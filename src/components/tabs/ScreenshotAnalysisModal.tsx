import { Box, Button, Checkbox, Group, Modal, SegmentedControl, Stack, Text } from "@mantine/core";
import { parseFen } from "chessops/fen";
import { useAtom, useSetAtom, useStore } from "jotai";
import { useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Chessground } from "@/chessground/Chessground";
import {
  boardEditingFamily,
  currentAnalysisTabAtom,
  tabsAtom,
} from "@/state/atoms";
import { markBoardDefaulted } from "@/components/boards/BoardAnalysis";
import { chessopsError } from "@/utils/chessops";
import { defaultTree } from "@/utils/treeReducer";

/** Reverses a FEN piece placement: the screenshot had Black at the bottom. */
function flipPlacement(placement: string): string {
  const squares = placement
    .split("/")
    .map((rank) => rank.replace(/\d/g, (n) => ".".repeat(Number(n))))
    .join("");
  const reversed = [...squares].reverse().join("");
  const ranks: string[] = [];
  for (let i = 0; i < 8; i++) {
    ranks.push(reversed.slice(i * 8, i * 8 + 8).replace(/\.+/g, (dots) => String(dots.length)));
  }
  return ranks.join("/");
}

/** Castling rights for kings and rooks still on their starting squares. */
function guessCastling(placement: string): string {
  const ranks = placement
    .split("/")
    .map((rank) => rank.replace(/\d/g, (n) => ".".repeat(Number(n))));
  const [r8, r1] = [ranks[0] ?? "", ranks[7] ?? ""];
  let rights = "";
  if (r1[4] === "K") {
    if (r1[7] === "R") rights += "K";
    if (r1[0] === "R") rights += "Q";
  }
  if (r8[4] === "k") {
    if (r8[7] === "r") rights += "k";
    if (r8[0] === "r") rights += "q";
  }
  return rights || "-";
}

export default function ScreenshotAnalysisModal({
  tabId,
  placement,
  onClose,
}: {
  tabId: string;
  /** Piece placement recognised from the screenshot, as seen with the bottom of the image at rank 1. */
  placement: string | null;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const store = useStore();
  const [, setTabs] = useAtom(tabsAtom);
  const setAnalysisTab = useSetAtom(currentAnalysisTabAtom);
  const [turn, setTurn] = useState<"w" | "b">("w");
  const [flipped, setFlipped] = useState(false);

  // Keep showing the last position while the modal fades out.
  const lastPlacement = useRef(placement);
  if (placement) lastPlacement.current = placement;
  const shown = lastPlacement.current;

  const fen = useMemo(() => {
    if (!shown) return null;
    const board = flipped ? flipPlacement(shown) : shown;
    return `${board} ${turn} ${guessCastling(board)} - 0 1`;
  }, [shown, flipped, turn]);

  const error = useMemo(() => {
    if (!fen) return null;
    const res = parseFen(fen);
    return res.isErr ? chessopsError(res.error) : null;
  }, [fen]);

  function open(editing: boolean) {
    if (!fen) return;
    const tree = defaultTree(fen);
    tree.headers.fen = fen;
    tree.headers.orientation = flipped ? "black" : "white";
    sessionStorage.setItem(tabId, JSON.stringify({ version: 0, state: tree }));
    store.set(boardEditingFamily(tabId), editing);
    // Open straight on the Engines panel instead of the empty-board default.
    markBoardDefaulted(tabId);
    setTabs((tabs) =>
      tabs.map((tab) =>
        tab.value === tabId
          ? {
              ...tab,
              name: t("Home.Card.Screenshot.TabName"),
              gameOrigin: { kind: "none" },
              type: "analysis",
            }
          : tab,
      ),
    );
    // The default analysis engine (Settings → Engine Defaults) starts on its own.
    setAnalysisTab("engines");
    onClose();
  }

  return (
    <Modal
      opened={placement !== null}
      onClose={onClose}
      title={t("Home.Card.Screenshot.Title")}
      centered
      size="md"
    >
      {fen && (
        <Stack>
          <Box w="100%" style={{ aspectRatio: "1 / 1" }}>
            <Chessground
              fen={fen}
              coordinates={false}
              viewOnly
              orientation={flipped ? "black" : "white"}
            />
          </Box>
          <Text size="sm" c="dimmed">
            {t("Home.Card.Screenshot.Check")}
          </Text>
          <SegmentedControl
            fullWidth
            value={turn}
            onChange={(v) => setTurn(v as "w" | "b")}
            data={[
              { value: "w", label: t("Fen.WhiteToMove") },
              { value: "b", label: t("Fen.BlackToMove") },
            ]}
          />
          <Checkbox
            checked={flipped}
            onChange={(e) => setFlipped(e.currentTarget.checked)}
            label={t("Home.Card.Screenshot.Flipped")}
          />
          {error && (
            <Text size="sm" c="red" role="alert">
              {t("Home.Card.Screenshot.Invalid", { error })}
            </Text>
          )}
          <Group justify="flex-end">
            <Button variant="default" onClick={() => open(true)}>
              {t("Board.Action.EditPosition")}
            </Button>
            <Button onClick={() => open(false)} disabled={Boolean(error)}>
              {t("Home.Card.Screenshot.Analyze")}
            </Button>
          </Group>
        </Stack>
      )}
    </Modal>
  );
}
