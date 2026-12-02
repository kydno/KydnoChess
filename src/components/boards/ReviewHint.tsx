import { Box } from "@mantine/core";
import {
  IconBook2,
  IconCheck,
  IconStarFilled,
  IconThumbUpFilled,
  IconX,
} from "@tabler/icons-react";
import type { Color, Square } from "chessops";
import { squareToCoordinates } from "@/utils/chessops";
import { MOVE_CLASSES, type MoveClass } from "@/utils/review";

/**
 * Game Review badge (Best / Excellent / … / Blunder) in the top-right corner
 * of the square the current move landed on, chess.com style.
 */
export default function ReviewHint({
  square,
  cls,
  orientation,
}: {
  square: Square;
  cls: MoveClass;
  orientation: Color;
}) {
  const { file, rank } = squareToCoordinates(square, orientation);
  const info = MOVE_CLASSES.find((m) => m.key === cls)!;

  const icon =
    cls === "best" ? (
      <IconStarFilled size="62%" />
    ) : cls === "excellent" ? (
      <IconThumbUpFilled size="60%" />
    ) : cls === "good" ? (
      <IconCheck size="66%" stroke={3.2} />
    ) : cls === "miss" ? (
      <IconX size="66%" stroke={3.2} />
    ) : cls === "book" ? (
      <IconBook2 size="62%" stroke={2.4} />
    ) : (
      <svg viewBox="0 0 100 100" width="100%" height="100%" aria-hidden>
        <text
          x="50"
          y="54"
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize={info.glyph.length > 1 ? 46 : 58}
          fontWeight={800}
          fill="#fff"
          fontFamily="system-ui, sans-serif"
        >
          {info.glyph}
        </text>
      </svg>
    );

  return (
    <Box
      style={{
        position: "absolute",
        width: "12.5%",
        height: "12.5%",
        left: `${(file - 1) * 12.5}%`,
        bottom: `${(rank - 1) * 12.5}%`,
        pointerEvents: "none",
        zIndex: 100,
      }}
    >
      <Box
        title={info.label}
        style={{
          position: "absolute",
          right: 0,
          top: 0,
          width: "42%",
          height: "42%",
          // Overhang the corner like chess.com, but stay on the board at its edges.
          transform: `translate(${file === 8 ? 0 : 35}%, ${rank === 8 ? 0 : -35}%)`,
          borderRadius: "50%",
          background: info.color,
          color: "#fff",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          boxShadow: "0 1px 2px rgba(0,0,0,0.35)",
        }}
      >
        {icon}
      </Box>
    </Box>
  );
}
