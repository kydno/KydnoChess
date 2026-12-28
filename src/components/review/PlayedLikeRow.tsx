import { Box, Group, Stack, Text, Tooltip } from "@mantine/core";
import { IconInfoCircle } from "@tabler/icons-react";
import type { ReactNode } from "react";
import type { PlayedElo, PlayedEloContext, RatingScaleName } from "@/utils/playedElo";
import type { ReviewExtras } from "@/utils/review";
import type { GameHeaders } from "@/utils/treeReducer";

const SCALE_LABEL: Record<RatingScaleName, string> = {
  "chess.com": "Chess.com",
  lichess: "Lichess",
};

/** A white or black result box (accuracy, played like), in that player's colour. */
export function ScoreBox({ light, children }: { light: boolean; children: ReactNode }) {
  return (
    <Box
      w={72}
      py={6}
      style={{
        flexShrink: 0,
        borderRadius: 6,
        textAlign: "center",
        fontWeight: 700,
        fontSize: "1.15rem",
        background: light ? "#f8f8f8" : "#3a3733",
        color: light ? "#262421" : "#f8f8f8",
      }}
    >
      {children}
    </Box>
  );
}

const known = (tc: string | null | undefined) => (tc && tc !== "-" && tc !== "?" ? tc : null);

/** What the estimate may know about the game: never the players' real ratings. */
export function playedEloContext(
  headers: GameHeaders,
  extras: ReviewExtras,
  color: "white" | "black",
): PlayedEloContext {
  // The two sides can have their own time controls (games against the computer).
  // Read back from a PGN, those tags end up among the "other" headers.
  const own =
    color === "white"
      ? (headers.white_time_control ?? headers.other?.WhiteTimeControl)
      : (headers.black_time_control ?? headers.other?.BlackTimeControl);
  return {
    engineBest: extras.engineBest,
    bookPlies: extras.bookPlies,
    timeControl: known(headers.time_control) ?? known(own) ?? headers.time_control ?? null,
  };
}

function Estimate({
  value,
  light,
  tooFewMoves,
}: {
  value: PlayedElo | null;
  light: boolean;
  tooFewMoves: boolean;
}) {
  const below = value ? `${value.low}–${value.high}` : tooFewMoves ? "Too few moves" : null;
  return (
    <Stack gap={2} w={72} style={{ flexShrink: 0 }}>
      <ScoreBox light={light}>{value ? value.elo : "–"}</ScoreBox>
      {below && (
        <Text fz={11} lh={1.2} c="dimmed" ta="center">
          {below}
        </Text>
      )}
    </Stack>
  );
}

/** Last row of the Game Review: the rating each player performed like in this game. */
export default function PlayedLikeRow({
  estimates,
  analysed,
  failed = false,
}: {
  /** `null` until there is a finished analysis to estimate from. */
  estimates: Record<"white" | "black", PlayedElo | null> | null;
  /** Whether every move has been analysed (and no analysis is running). */
  analysed: boolean;
  /** The estimate's own quick analysis didn't work. */
  failed?: boolean;
}) {
  const tooFewMoves = estimates !== null;
  const scale = estimates?.white?.scale ?? estimates?.black?.scale;
  const caption = !analysed
    ? "Needs the full analysis"
    : failed
      ? "Couldn't run Stockfish"
      : !estimates
        ? "Estimating…"
        : scale
          ? `${SCALE_LABEL[scale]} rating estimate`
          : null;

  return (
    <Group wrap="nowrap" gap="xs" align="flex-start">
      <Box flex={1} miw={0}>
        <Tooltip
          multiline
          w={260}
          events={{ hover: true, focus: true, touch: true }}
          label={`The rating each player performed like, estimated from the engine's view of this one game's moves${
            scale ? `, on the ${SCALE_LABEL[scale]} scale` : ""
          }. One game says little: the likely range is below each number, and strong players often come out too low. The players' actual ratings aren't used.`}
        >
          <Group gap={4} wrap="nowrap" w="fit-content" maw="100%" tabIndex={0}>
            <Text fw={600}>Played like</Text>
            <IconInfoCircle
              size="0.76rem"
              color="var(--mantine-color-dimmed)"
              style={{ flexShrink: 0, transform: "translate(0.5px, -2.5px)" }}
            />
          </Group>
        </Tooltip>
        {caption && (
          <Text fz="xs" lh={1.3} c="dimmed">
            {caption}
          </Text>
        )}
      </Box>
      <Estimate value={estimates?.white ?? null} light tooFewMoves={tooFewMoves} />
      <Box w={22} style={{ flexShrink: 0 }} />
      <Estimate value={estimates?.black ?? null} light={false} tooFewMoves={tooFewMoves} />
    </Group>
  );
}
