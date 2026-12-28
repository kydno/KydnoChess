import { ActionIcon, Button, Group, Stack, Text } from "@mantine/core";
import { IconBulb, IconCheck, IconDots, IconX } from "@tabler/icons-react";
import { useAtomValue } from "jotai";
import { useState } from "react";
import { hidePuzzleRatingAtom } from "@/state/atoms";
import type { Completion, Puzzle } from "@/utils/puzzles";
import classes from "./ChallengeHistory.module.css";

type Challenge = {
  key: string;
  completion: Completion;
  hint?: Puzzle["hint"];
  label: string;
  isCurrent: boolean;
  onSelect: () => void;
};

const LOOK = {
  correct: { color: "green", Icon: IconCheck },
  incorrect: { color: "red", Icon: IconX },
  incomplete: { color: "yellow", Icon: IconDots },
  hinted: { color: "orange", Icon: IconBulb },
};

function lookOf({ completion, hint, isCurrent }: Challenge): keyof typeof LOOK {
  if (hint === "solved") return "hinted";
  // Hinted but still being solved: no verdict yet.
  if (hint === "used" && isCurrent) return "incomplete";
  return completion;
}

/** Most results to add per press of "+N", to keep a long history quick to draw. */
const REVEAL_STEP = 300;

/** Results, latest first. Those after the first `shown` are behind a "+N" button. */
function ChallengeHistory({
  challenges,
  shown,
  onClear,
}: {
  challenges: Challenge[];
  shown: number;
  onClear: () => void;
}) {
  const hideRating = useAtomValue(hidePuzzleRatingAtom);
  const [revealed, setRevealed] = useState(0);

  const limit = shown + revealed;
  // The open puzzle stays in view, even one from further back.
  const visible = challenges.filter((c, i) => i < limit || c.isCurrent);
  const hidden = challenges.length - visible.length;

  return (
    <Group align="flex-start">
      {visible.map((c, i) => {
        const look = lookOf(c);
        const { color, Icon } = LOOK[look];
        const order = i - shown;
        return (
          <Stack
            key={c.key}
            gap={0}
            data-current={c.isCurrent || undefined}
            className={revealed > 0 && order >= 0 ? classes.revealed : undefined}
            style={{ "--order": order % REVEAL_STEP }}
          >
            <ActionIcon
              onClick={c.onSelect}
              variant="light"
              color={color}
              aria-label={`${look === "hinted" ? "solved with a hint" : look}, ${c.label}`}
              style={{ border: c.isCurrent ? `2px solid ${color}` : "none" }}
            >
              <Icon color={color} />
            </ActionIcon>
            <Text ta="center" fz="xs" c={color} opacity={c.isCurrent ? 1 : 0.55}>
              {hideRating && c.completion === "incomplete" ? "?" : c.label}
            </Text>
          </Stack>
        );
      })}
      {hidden > 0 && (
        <Button
          size="compact-sm"
          h={28}
          variant="light"
          color="gray"
          aria-label={`Show ${hidden} earlier puzzles`}
          onClick={() => setRevealed((n) => n + REVEAL_STEP)}
        >
          +{hidden}
        </Button>
      )}
      {revealed > 0 && (
        <Group gap={4}>
          <Button size="compact-sm" h={28} variant="subtle" onClick={() => setRevealed(0)}>
            Show less
          </Button>
          <Button size="compact-sm" h={28} variant="subtle" color="red" onClick={onClear}>
            Clear history
          </Button>
        </Group>
      )}
    </Group>
  );
}

export default ChallengeHistory;
