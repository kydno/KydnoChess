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
import { chessgroundDests, chessgroundMove } from "chessops/compat";
import { makeFen } from "chessops/fen";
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
import { evaluatePosition } from "@/utils/evaluatePosition";
import { opponentThreats } from "@/utils/mistakes";
import { describeThreat, isThreatened, keepsPosition } from "@/utils/practice";
import { playSound } from "@/utils/sound";
import { findPattern, gradeCard, planSession, type PracticeCard } from "@/utils/today";
import PromotionModal from "../boards/PromotionModal";
import { usePendingPromotion } from "../boards/usePendingPromotion";

/** Answers kept: well over a week of practice. */
const MAX_ANSWERS = 300;
/** Pause before the opponent's answer in a puzzle. */
const REPLY_MS = 400;

/** The tab "Start practice" opens: about ten minutes of your own mistakes and missed puzzles. */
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
        onNext={() => setIndex(index + 1)}
      />
    </Stack>
  );
}

type Shown = { fen: string; lastMove?: [SquareName, SquareName] };

/** Where an exercise starts; puzzles begin with the opponent's move. */
function startOf(item: PracticeCard): Shown {
  if (item.type === "own") return { fen: item.fen };
  return play(item.fen, item.moves[0]) ?? { fen: item.fen };
}

function play(fen: string, uci: string): Shown | null {
  const [pos] = positionFromFen(fen);
  const move = parseUci(uci);
  if (!pos || !move || !pos.isLegal(move)) return null;
  pos.play(move);
  const [from, to] = chessgroundMove(move) as [SquareName, SquareName];
  return { fen: makeFen(pos.toSetup()), lastMove: [from, to] };
}

const other = (color: Color): Color => (color === "white" ? "black" : "white");
const nameOf = (color: Color) => (color === "white" ? "White" : "Black");

function arrow(uci: string, brush: string): DrawShape {
  return { orig: uci.slice(0, 2) as SquareName, dest: uci.slice(2, 4) as SquareName, brush };
}

function Exercise({
  tab,
  item,
  onFinished,
  onNext,
}: {
  tab: string;
  item: PracticeCard;
  /** Called once, with whether the first move was right. */
  onFinished: (right: boolean) => void;
  onNext: () => void;
}) {
  const store = useStore();
  const setAnswers = useSetAtom(threatAnswersAtom);
  const showDests = useAtomValue(showDestsAtom);
  const showCoordinates = useAtomValue(showCoordinatesAtom);

  const [start] = useState(() => startOf(item));
  const [me] = useState<Color>(() => positionFromFen(start.fen)[0]?.turn ?? "white");
  const [threats] = useState(() => opponentThreats(start.fen));
  // In check there is only the check to deal with, so that question is skipped.
  const [phase, setPhase] = useState<"threat" | "move" | "done">(threats ? "threat" : "move");
  const [current, setCurrent] = useState<Shown>(start);
  /** A wrong move, shown until "Try again". */
  const [wrong, setWrong] = useState<Shown | null>(null);
  const [message, setMessage] = useState("");
  const [shapes, setShapes] = useState<DrawShape[]>([]);
  const [checking, setChecking] = useState(false);
  const answered = useRef(false);
  const missed = useRef(false);
  /** Moves of the puzzle on the board so far, the opponent's first one included. */
  const played = useRef(1);
  const abort = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      abort.current?.abort();
      void commands.killEngines(tab);
    },
    [tab],
  );

  const [pos] = positionFromFen(current.fen);
  const [pendingMove, setPendingMove] = usePendingPromotion(current.fen);
  const canMove = phase === "move" && !wrong && !checking && pos?.turn === me;

  // ---- What is your opponent threatening? ----

  function answerThreat(right: boolean, text: string) {
    if (!answered.current) {
      answered.current = true;
      setAnswers((all) => [...all, { at: Date.now(), right }].slice(-MAX_ANSWERS));
    }
    setMessage(text);
    if (right) showThreat(text);
  }

  function showThreat(text: string) {
    setMessage(text);
    if (threats?.[0]) setShapes([arrow(threats[0].move, "red")]);
    setPhase("move");
  }

  function clickSquare(square: SquareName) {
    if (phase !== "threat" || !threats) return;
    const clicked = parseSquare(square);
    if (pos?.board.get(clicked)?.color !== me && !isThreatened(threats, clicked, start.fen)) {
      return;
    }
    if (isThreatened(threats, clicked, start.fen)) {
      const hit = threats.find((x) => x.type === "capture" && x.square === clicked) ?? threats[0];
      answerThreat(true, `Yes. ${describeThreat(hit, start.fen)}`);
    } else {
      answerThreat(false, "Not that one. What could your opponent take, or check, next move?");
    }
  }

  // ---- Your move ----

  function complete(text: string) {
    setMessage(text);
    setPhase("done");
    onFinished(!missed.current);
  }

  function fail(shown: Shown, text: string, reply?: string) {
    missed.current = true;
    setWrong(shown);
    setMessage(text);
    setShapes(reply ? [arrow(reply, "red")] : []);
  }

  async function tryMove(move: NormalMove) {
    if (!pos) return;
    const uci = makeUci(move);
    const san = makeSan(pos, move);
    const after = play(current.fen, uci);
    if (!after) return;
    playSound(san.includes("x"), san.includes("+"));
    setShapes([]);
    if (item.type === "own") await tryOwn(uci, san, after);
    else await tryPuzzle(item.moves, uci, san, after);
  }

  async function tryPuzzle(moves: string[], uci: string, san: string, after: Shown) {
    const isMate = positionFromFen(after.fen)[0]?.isCheckmate();
    if (moves[played.current] !== uci && !isMate) {
      fail(after, `${san} isn't it.`);
      return;
    }
    setCurrent(after);
    played.current += 1;
    const reply = moves[played.current];
    if (isMate || !reply) {
      complete(`${san} is right.`);
      return;
    }
    setMessage(`${san} is right. Keep going.`);
    await new Promise((r) => setTimeout(r, REPLY_MS));
    played.current += 1;
    setCurrent(play(after.fen, reply) ?? after);
  }

  async function tryOwn(uci: string, san: string, after: Shown) {
    if (item.type !== "own") return;
    const inGame = item.replySan
      ? `In the game you played ${item.san}, and the answer was ${item.replySan}.`
      : `In the game you played ${item.san}.`;
    const [end] = positionFromFen(after.fen);
    const engine = reviewEngine(store);
    const isBest = uci === makeUci(parseUci(item.best)!) || end?.isCheckmate();
    if (isBest || !engine || end?.isEnd()) {
      if (isBest) {
        setCurrent(after);
        complete(`${san} is a good move. ${inGame}`);
      } else {
        fail(after, end?.isStalemate() ? `${san} is stalemate.` : `${san} isn't the best move.`);
      }
      return;
    }
    setCurrent(after);
    setChecking(true);
    setMessage(`Checking ${san}`);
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
    if (!result || result === "retry") {
      setCurrent(start);
      setMessage("The engine didn't answer. Try that move again.");
    } else if (keepsPosition(item.before, result.score, me)) {
      complete(`${san} is a good move. ${inGame}`);
    } else {
      setCurrent(start);
      const reply = result.line[0];
      const [next] = positionFromFen(after.fen);
      const move = reply ? parseUci(reply) : undefined;
      const replySan = next && move ? makeSan(next, move) : null;
      fail(
        after,
        replySan
          ? `${san} doesn't work: ${nameOf(other(me))} answers ${replySan}.`
          : `${san} doesn't work.`,
        reply,
      );
    }
  }

  function tryAgain() {
    setWrong(null);
    setShapes([]);
    setMessage("");
  }

  function showSolution() {
    missed.current = true;
    const best = item.type === "own" ? item.best : item.moves[played.current];
    const move = parseUci(best);
    const san = pos && move ? makeSan(pos, move) : best;
    setWrong(null);
    setShapes([arrow(best, "green")]);
    setCurrent(current);
    complete(`${san} was the move to find.`);
  }

  const board = wrong ?? current;
  const [shownPos] = positionFromFen(board.fen);
  const opponent = nameOf(other(me));
  const title =
    phase === "threat"
      ? `What is ${opponent} threatening?`
      : phase === "move"
        ? "Now find a good move."
        : missed.current
          ? "This one comes back tomorrow."
          : "Right the first time.";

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
          drawable={{ enabled: true, visible: true, autoShapes: shapes }}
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
      <Stack gap="sm" align="flex-start">
        <Text size="sm" c="dimmed">
          {item.type === "own"
            ? `From your game vs ${item.opponent}, move ${Math.ceil(item.ply / 2)}. You are ${nameOf(me)}.`
            : `A puzzle you missed. You are ${nameOf(me)}.`}
        </Text>
        <Text fw={600} size="xl" lh={1.3}>
          {title}
        </Text>
        {phase === "threat" && <Text>Click the piece of yours that is in danger.</Text>}
        <Text mih="3em" aria-live="polite">
          {message}
        </Text>
        <Group gap="xs">
          {phase === "threat" && (
            <>
              <Button
                variant="default"
                onClick={() =>
                  threats?.length
                    ? answerThreat(false, "Look again: something is in danger.")
                    : answerThreat(true, "Right, nothing big is threatened.")
                }
              >
                Nothing is in danger
              </Button>
              {message && (
                <Button
                  variant="subtle"
                  onClick={() => showThreat(describeThreat(threats?.[0], start.fen))}
                >
                  Show me
                </Button>
              )}
            </>
          )}
          {phase === "move" && (
            <>
              {wrong && <Button onClick={tryAgain}>Try again</Button>}
              <Button
                variant={wrong ? "default" : "subtle"}
                disabled={checking}
                onClick={showSolution}
              >
                Show a good move
              </Button>
            </>
          )}
          {phase === "done" && (
            <Button onClick={onNext} autoFocus>
              Next
            </Button>
          )}
        </Group>
      </Stack>
    </SimpleGrid>
  );
}
