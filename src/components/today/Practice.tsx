import type { DrawShape } from "@lichess-org/chessground/draw";
import { Box, Button, Group, Progress, SimpleGrid, Stack, Text } from "@mantine/core";
import {
  type Color,
  makeUci,
  type NormalMove,
  parseSquare,
  parseUci,
  type SquareName,
} from "chessops";
import { chessgroundDests } from "chessops/compat";
import { makeSan } from "chessops/san";
import { useAtomValue, useSetAtom, useStore } from "jotai";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { commands } from "@/bindings";
import { Chessground } from "@/chessground/Chessground";
import { showCoordinatesAtom, showDestsAtom, tabsAtom } from "@/state/atoms";
import {
  lastPracticeAtom,
  practiceCardsAtom,
  reviewedGamesAtom,
  threatAnswersAtom,
} from "@/state/today";
import classes from "@/styles/Chessboard.module.css";
import { REVIEW_NODES, reviewEngine } from "@/utils/backgroundReview";
import { positionFromFen } from "@/utils/chessops";
import { whyGood, whyNoThreat, whySafe } from "@/utils/explainPractice";
import { evaluatePosition } from "@/utils/evaluatePosition";
import { opponentThreats } from "@/utils/mistakes";
import {
  describeReply,
  describeThreat,
  gameEntry,
  isThreatened,
  keepsPosition,
  type LogEntry,
  playMove,
  type Shown,
  sideToMove,
  startOf,
} from "@/utils/practice";
import { playSound } from "@/utils/sound";
import {
  findPattern,
  duePositions,
  gradeCard,
  planSession,
  type PracticeCard,
} from "@/utils/today";
import PromotionModal from "../boards/PromotionModal";
import { usePendingPromotion } from "../boards/usePendingPromotion";
import PracticePanel from "./PracticePanel";

/** Answers kept: well over a week of practice. */
const MAX_ANSWERS = 300;
/** Pause before the opponent's answer in a puzzle. */
const REPLY_MS = 400;
/** Pause before each move of a line that is played out on the board. */
const SHOW_MS = 600;

/** The tab "Start practice" opens: up to ten of your own mistakes and missed puzzles. */
export default function Practice({ id }: { id: string }) {
  const { t } = useTranslation();
  const store = useStore();
  const setTabs = useSetAtom(tabsAtom);
  // Fixed when it starts, so answers don't reshuffle what is left.
  const [session] = useState(() =>
    planSession(
      store.get(practiceCardsAtom),
      findPattern(store.get(reviewedGamesAtom))?.kind ?? null,
      new Date(),
    ),
  );
  const [index, setIndex] = useState(0);
  const [right, setRight] = useState(0);
  const card = session[index];

  function finish(card: PracticeCard, wasRight: boolean) {
    const now = new Date();
    store.set(practiceCardsAtom, (cards) =>
      cards.map((c) => (c.id === card.id ? { ...c, card: gradeCard(c.card, wasRight, now) } : c)),
    );
    if (wasRight) setRight((n) => n + 1);
    store.set(lastPracticeAtom, (last) => {
      const today = last && new Date(last.at).toDateString() === now.toDateString() ? last : null;
      return {
        at: now.getTime(),
        done: (today?.done ?? 0) + 1,
        right: (today?.right ?? 0) + (wasRight ? 1 : 0),
      };
    });
  }

  /** On to the next position, past any done in another tab since this session began. */
  function next() {
    const due = new Set(duePositions(store.get(practiceCardsAtom), new Date()).map((c) => c.id));
    const following = session.findIndex((c, i) => i > index && due.has(c.id));
    setIndex(following < 0 ? session.length : following);
  }

  function goHome() {
    setTabs((tabs) =>
      tabs.map((tab) =>
        tab.value === id ? { ...tab, name: t("Tab.NewTab"), type: "new" as const } : tab,
      ),
    );
  }

  if (!card) {
    return (
      <Stack align="center" justify="center" h="100%" gap="sm">
        <Text fw={600} size="xl">
          Done for today
        </Text>
        <Text>
          {session.length > 0
            ? `You got ${right} of ${session.length} right the first time.`
            : "Nothing is due right now."}
        </Text>
        {right < session.length && (
          <Text c="dimmed" size="sm">
            The ones you missed come back tomorrow.
          </Text>
        )}
        <Button onClick={goHome}>Back to home</Button>
      </Stack>
    );
  }
  return (
    <Stack h="100%" p="sm" gap="sm">
      <Group wrap="nowrap">
        <Progress value={(index / session.length) * 100} flex={1} aria-label="Practice progress" />
        <Text size="sm" c="dimmed">
          {index + 1} of {session.length}
        </Text>
        <Button variant="subtle" size="compact-sm" onClick={goHome}>
          Stop
        </Button>
      </Group>
      <Exercise
        key={card.id}
        tab={`${id}-practice`}
        item={card}
        onFinished={(wasRight) => finish(card, wasRight)}
        isLast={index + 1 === session.length}
        onNext={next}
      />
    </Stack>
  );
}

function arrow(uci: string, brush: string): DrawShape {
  return { orig: uci.slice(0, 2) as SquareName, dest: uci.slice(2, 4) as SquareName, brush };
}

function Exercise({
  tab,
  item,
  onFinished,
  isLast,
  onNext,
}: {
  tab: string;
  item: PracticeCard;
  /** Called once, with whether the first move was right. */
  onFinished: (right: boolean) => void;
  isLast: boolean;
  onNext: () => void;
}) {
  const store = useStore();
  const setAnswers = useSetAtom(threatAnswersAtom);
  const showDests = useAtomValue(showDestsAtom);
  const showCoordinates = useAtomValue(showCoordinatesAtom);

  const [start] = useState(() => startOf(item));
  const [me] = useState<Color>(() => sideToMove(start.fen));
  const [threats] = useState(() => opponentThreats(start.fen));
  // In check there is only the check to deal with, so that question is skipped.
  const [phase, setPhase] = useState<"threat" | "move" | "done">(threats ? "threat" : "move");
  const [current, setCurrent] = useState<Shown>(start);
  /** A wrong move, shown until "Try again". */
  const [wrong, setWrong] = useState<(Shown & { san: string }) | null>(null);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [notice, setNotice] = useState("");
  /** A clicked line being played out, over whatever is on the board. */
  const [demo, setDemo] = useState<Shown | null>(null);
  const demoRun = useRef(0);
  const [shapes, setShapes] = useState<DrawShape[]>([]);
  const [checking, setChecking] = useState(false);
  const answered = useRef(false);
  const missed = useRef(false);
  /** Moves of the puzzle on the board so far, the opponent's first one included. */
  const played = useRef(1);
  const abort = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      demoRun.current++;
      abort.current?.abort();
      void commands.killEngines(tab);
    },
    [tab],
  );

  const [pos] = positionFromFen(current.fen);
  const [pendingMove, setPendingMove] = usePendingPromotion(current.fen);
  const canMove = phase === "move" && !wrong && !checking && pos?.turn === me;

  function addToLog(...entries: (LogEntry | null)[]) {
    setLog((all) => [
      ...all,
      // Clicking wrong twice in a row says it once.
      ...entries.filter((e) => e !== null && e.title !== all[all.length - 1]?.title).map((e) => e!),
    ]);
  }

  // ---- What is your opponent threatening? ----

  function answerThreat(right: boolean, entry: LogEntry) {
    if (!answered.current) {
      answered.current = true;
      setAnswers((all) => [...all, { at: Date.now(), right }].slice(-MAX_ANSWERS));
    }
    addToLog(entry);
    if (right) showThreat();
  }

  function showThreat() {
    if (threats?.[0]) setShapes([arrow(threats[0].move, "red")]);
    setPhase("move");
  }

  function sayNothing() {
    if (threats?.length) {
      answerThreat(false, {
        tone: "bad",
        title: "You said nothing is in danger",
        text: "Look again: something is.",
      });
    } else {
      answerThreat(true, {
        tone: "good",
        title: "Right, nothing big is threatened",
        text: whyNoThreat(start.fen),
      });
    }
  }

  function revealThreat() {
    addToLog(
      threats?.[0]
        ? { tone: "shown", title: "The threat", text: describeThreat(threats[0], start.fen) }
        : {
            tone: "shown",
            title: "Nothing big is threatened here",
            text: whyNoThreat(start.fen),
          },
    );
    showThreat();
  }

  function clickSquare(square: SquareName) {
    if (phase !== "threat" || !threats) return;
    const clicked = parseSquare(square);
    const right = isThreatened(threats, clicked, start.fen);
    if (!right && pos?.board.get(clicked)?.color !== me) return;
    if (right) {
      const hit = threats.find((x) => x.type === "capture" && x.square === clicked) ?? threats[0];
      answerThreat(true, {
        tone: "good",
        title: "You spotted the threat",
        text: describeThreat(hit, start.fen),
      });
    } else {
      answerThreat(false, {
        tone: "bad",
        title: `Not the ${pos?.board.get(clicked)?.role} on ${square}`,
        text: whySafe(start.fen, clicked),
      });
    }
  }

  // ---- Your move ----

  function complete(entry: LogEntry) {
    addToLog(entry, gameEntry(item));
    setPhase("done");
    onFinished(!missed.current);
  }

  /** Back to the start of the exercise, then the line one move at a time. */
  async function showLine(line: string[]) {
    const run = ++demoRun.current;
    let shown = start;
    setDemo(shown);
    for (const uci of line) {
      await new Promise((r) => setTimeout(r, SHOW_MS));
      if (run !== demoRun.current) return;
      const [before] = positionFromFen(shown.fen);
      const move = parseUci(uci);
      const next = playMove(shown.fen, uci);
      if (!before || !move || !next) return;
      const san = makeSan(before, move);
      playSound(san.includes("x"), san.includes("+"));
      shown = next;
      setDemo(shown);
    }
  }

  function stopDemo() {
    demoRun.current++;
    setDemo(null);
  }

  function fail(shown: Shown & { san: string }, why: Partial<LogEntry>, reply?: string) {
    missed.current = true;
    setWrong(shown);
    addToLog({ tone: "bad", title: `You tried ${shown.san}`, ...why });
    setShapes(reply ? [arrow(reply, "red")] : []);
  }

  async function tryMove(move: NormalMove) {
    if (!pos) return;
    const uci = makeUci(move);
    const san = makeSan(pos, move);
    const after = playMove(current.fen, uci);
    if (!after) return;
    setNotice("");
    playSound(san.includes("x"), san.includes("+"));
    setShapes([]);
    if (item.type === "own") await tryOwn(uci, san, after);
    else await tryPuzzle(item.moves, uci, san, after);
  }

  async function tryPuzzle(moves: string[], uci: string, san: string, after: Shown) {
    const isMate = positionFromFen(after.fen)[0]?.isCheckmate();
    const titleLinks = [{ san, line: [...moves.slice(1, played.current), uci] }];
    if (moves[played.current] !== uci && !isMate) {
      fail({ ...after, san }, { text: "It isn't the move to find.", titleLinks });
      return;
    }
    setCurrent(after);
    played.current += 1;
    const reply = moves[played.current];
    const why = whyGood(item, current.fen, uci);
    const found: LogEntry = { tone: "good", title: `You found ${san}`, text: why, titleLinks };
    if (isMate || !reply) {
      complete(found);
      return;
    }
    addToLog({ ...found, text: `${why} There is more to find.`.trim() });
    await new Promise((r) => setTimeout(r, REPLY_MS));
    played.current += 1;
    setCurrent(playMove(after.fen, reply) ?? after);
  }

  async function tryOwn(uci: string, san: string, after: Shown) {
    if (item.type !== "own") return;
    const titleLinks = [{ san, line: [uci] }];
    const text = whyGood(item, item.fen, uci);
    const found: LogEntry = { tone: "good", title: `You found ${san}`, text, titleLinks };
    const [end] = positionFromFen(after.fen);
    const engine = reviewEngine(store);
    const isBest = uci === makeUci(parseUci(item.best)!) || end?.isCheckmate();
    if (isBest || !engine || end?.isEnd()) {
      if (isBest) {
        setCurrent(after);
        complete(found);
      } else {
        const why = end?.isStalemate() ? "It's stalemate." : "It isn't the best move.";
        fail({ ...after, san }, { text: why, titleLinks });
      }
      return;
    }
    setCurrent(after);
    setChecking(true);
    setNotice(`Checking ${san}`);
    abort.current = new AbortController();
    const result = await evaluatePosition({
      engine,
      tab,
      nodes: REVIEW_NODES,
      fen: item.fen,
      moves: [uci],
      signal: abort.current.signal,
    });
    if (abort.current.signal.aborted) return;
    setChecking(false);
    setNotice("");
    if (!result || result === "retry") {
      setCurrent(start);
      setNotice("The engine didn't answer. Try that move again.");
    } else if (keepsPosition(item.before, result.score, me)) {
      complete(found);
    } else {
      setCurrent(start);
      const reply = result.line[0];
      fail(
        { ...after, san },
        {
          text: "It isn't good enough.",
          ...(reply && describeReply(item.fen, uci, reply, "now")),
          titleLinks,
        },
        reply,
      );
    }
  }

  function tryAgain() {
    stopDemo();
    setWrong(null);
    setShapes([]);
  }

  function showSolution() {
    missed.current = true;
    stopDemo();
    const best = item.type === "own" ? item.best : item.moves[played.current];
    const move = parseUci(best);
    const san = pos && move ? makeSan(pos, move) : best;
    setWrong(null);
    setShapes([arrow(best, "green")]);
    setCurrent(current);
    const line = item.type === "own" ? [best] : [...item.moves.slice(1, played.current), best];
    setNotice("");
    complete({
      tone: "shown",
      title: item.type === "own" ? `A good move was ${san}` : `The move was ${san}`,
      text: whyGood(item, current.fen, best),
      titleLinks: [{ san, line }],
    });
  }

  const board = demo ?? wrong ?? current;
  const [shownPos] = positionFromFen(board.fen);

  return (
    <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="lg" flex={1} mih={0}>
      <Box
        className={classes.chessboard}
        w="100%"
        maw="calc(100vh - 9rem)"
        style={{ flex: "none" }}
      >
        <PromotionModal
          pendingMove={pendingMove}
          cancelMove={() => setPendingMove(null)}
          confirmMove={(promotion) => {
            if (!pendingMove) return;
            setPendingMove(null);
            void tryMove({ ...pendingMove, promotion });
          }}
          turn={me}
          orientation={me}
        />
        <Chessground
          animation={{ enabled: true }}
          coordinates={showCoordinates !== "no"}
          coordinatesOnSquares={showCoordinates === "all"}
          orientation={me}
          fen={board.fen}
          lastMove={board.lastMove}
          turnColor={shownPos?.turn ?? me}
          check={shownPos?.isCheck()}
          drawable={{ enabled: true, visible: true, autoShapes: demo ? [] : shapes }}
          events={{ select: (key) => clickSquare(key as SquareName) }}
          movable={{
            free: false,
            color: canMove ? me : undefined,
            dests: canMove && pos ? chessgroundDests(pos) : new Map(),
            showDests,
            events: {
              after: (orig, dest) => {
                const move: NormalMove = {
                  from: parseSquare(orig as SquareName),
                  to: parseSquare(dest as SquareName),
                };
                const isPawn = pos?.board.get(move.from)?.role === "pawn";
                if (isPawn && (dest[1] === "8" || dest[1] === "1")) setPendingMove(move);
                else void tryMove(move);
              },
            },
          }}
        />
      </Box>
      <PracticePanel
        item={item}
        me={me}
        phase={phase}
        inCheck={threats === null}
        wrongMove={wrong?.san ?? null}
        missed={missed.current}
        notice={notice}
        checking={checking}
        log={log}
        isLast={isLast}
        onNothing={sayNothing}
        onShowThreat={revealThreat}
        onTryAgain={tryAgain}
        onShowSolution={showSolution}
        onNext={onNext}
        onShowLine={showLine}
      />
    </SimpleGrid>
  );
}
