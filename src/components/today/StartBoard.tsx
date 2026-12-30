import type { Key } from "@lichess-org/chessground/types";
import { Box } from "@mantine/core";
import { Chessground } from "@/chessground/Chessground";
import type { Shown } from "@/utils/practice";

/** A small picture of the position practice starts with. */
export default function StartBoard({
  shown,
  me,
  size,
}: {
  shown: Shown;
  me: "white" | "black";
  size: number;
}) {
  return (
    <Box
      w={size}
      h={size}
      style={{ flexShrink: 0, borderRadius: 4, overflow: "hidden", pointerEvents: "none" }}
      aria-hidden
    >
      <Chessground
        fen={shown.fen}
        orientation={me}
        turnColor={me}
        lastMove={shown.lastMove as Key[] | undefined}
        coordinates={false}
        animation={{ enabled: false }}
        viewOnly
      />
    </Box>
  );
}
