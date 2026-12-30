import { Button, Group, Loader, Text } from "@mantine/core";
import { IconCheck, IconEye, IconHistory, IconX } from "@tabler/icons-react";
import { type Color, opposite } from "chessops";
import { useEffect, useRef } from "react";
import { type LogEntry, nameOf } from "@/utils/practice";
import type { PracticeCard } from "@/utils/today";
import MoveLinks from "./MoveLinks";
import classes from "./PracticePanel.module.css";

/** Beside the practice board: the question with its buttons, and a log of what you did. */
export default function PracticePanel({
  item,
  me,
  phase,
  inCheck,
  wrongMove,
  missed,
  notice,
  checking,
  log,
  isLast,
  onNothing,
  onShowThreat,
  onTryAgain,
  onShowSolution,
  onNext,
  onShowLine,
}: {
  item: PracticeCard;
  me: Color;
  phase: "threat" | "move" | "done";
  /** You start in check, so there was no threat to look for. */
  inCheck: boolean;
  /** The wrong move that is on the board, as written in a move list. */
  wrongMove: string | null;
  /** The first try failed or the answer was shown. */
  missed: boolean;
  /** Something to say instead of what to do, e.g. that a move is being checked. */
  notice: string;
  checking: boolean;
  log: LogEntry[];
  isLast: boolean;
  onNothing: () => void;
  onShowThreat: () => void;
  onTryAgain: () => void;
  onShowSolution: () => void;
  onNext: () => void;
  onShowLine: (line: string[]) => void;
}) {
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    list.current?.scrollTo({ top: list.current.scrollHeight });
  }, [log]);

  const own = item.type === "own";
  const [title, text] =
    phase === "threat"
      ? [
          `What is ${nameOf(opposite(me))} threatening?`,
          "Click your piece that is in danger on the board.",
        ]
      : phase === "done"
        ? missed
          ? ["This one comes back tomorrow", "You'll get another go at the same position."]
          : ["Right the first time", "You found it by yourself."]
        : wrongMove
          ? [`${wrongMove} doesn't work`, "Take it back and look for something else."]
          : inCheck
            ? ["Find a good move", "You are in check. Play your move on the board."]
            : ["Now find a good move", "Play it on the board."];

  return (
    <div className={classes.frame}>
      <section className={classes.panel}>
        <div className={classes.ask}>
          <Text fw={600} size="xl" lh={1.3}>
            {title}
          </Text>
          <Group gap="xs" mt={4} mb="lg" aria-live="polite">
            {checking && <Loader size="xs" />}
            <Text c={notice ? undefined : "dimmed"}>{notice || text}</Text>
          </Group>
          <Group gap="xs" grow mt="auto">
            {phase === "threat" && (
              <Button variant="default" onClick={onNothing}>
                Nothing is in danger
              </Button>
            )}
            {phase === "threat" && log.length > 0 && (
              <Button variant="default" onClick={onShowThreat}>
                Show me
              </Button>
            )}
            {phase === "move" && wrongMove && <Button onClick={onTryAgain}>Try again</Button>}
            {phase === "move" && (
              <Button variant="default" disabled={checking} onClick={onShowSolution}>
                Show a good move
              </Button>
            )}
            {phase === "done" && (
              <Button onClick={onNext} autoFocus>
                {isLast ? "Finish" : "Next position"}
              </Button>
            )}
          </Group>
        </div>
        <ol className={classes.log} ref={list} aria-live="polite">
          <Line
            tone="game"
            title={
              own
                ? `Your game vs ${item.opponent}, move ${Math.ceil(item.ply / 2)}`
                : "A puzzle you missed"
            }
            text={`You are ${nameOf(me)}, and it's your move.`}
            onShow={onShowLine}
          />
          {log.map((entry, i) => (
            <Line key={i} {...entry} onShow={onShowLine} />
          ))}
          {own && phase !== "done" && (
            <Line
              tone="later"
              title="What you played in the game shows here at the end"
              onShow={onShowLine}
            />
          )}
        </ol>
      </section>
    </div>
  );
}

const ICONS = { good: IconCheck, bad: IconX, shown: IconEye, game: IconHistory, later: null };

function Line({
  tone,
  title,
  text,
  titleLinks = [],
  textLinks = [],
  onShow,
}: Omit<LogEntry, "tone"> & {
  tone: LogEntry["tone"] | "later";
  onShow: (line: string[]) => void;
}) {
  const Icon = ICONS[tone];
  return (
    <li className={classes.entry}>
      <span className={classes.dot} data-tone={tone}>
        {Icon && <Icon size="1rem" />}
      </span>
      <div style={{ paddingTop: 2 }}>
        <Text c={tone === "later" ? "dimmed" : undefined} fw={tone === "later" ? 400 : 500}>
          <MoveLinks text={title} links={titleLinks} onShow={onShow} />
        </Text>
        {text && (
          <Text size="sm" c={textLinks.length > 0 ? undefined : "dimmed"}>
            <MoveLinks text={text} links={textLinks} onShow={onShow} />
          </Text>
        )}
      </div>
    </li>
  );
}
