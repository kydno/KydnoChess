import { Box } from "@mantine/core";
import { useElementSize, useForceUpdate } from "@mantine/hooks";
import {
  isNormal,
  kingCastlesTo,
  type Move,
  makeSquare,
  makeUci,
  type NormalMove,
  parseSquare,
  parseUci,
  type Square,
} from "chessops";
import { castlingSide } from "chessops/chess";
import { chessgroundDests, chessgroundMove } from "chessops/compat";
import { makeFen, parseFen } from "chessops/fen";
import equal from "fast-deep-equal";
import { useAtomValue } from "jotai";
import { useContext, useEffect, useState } from "react";
import { useStore } from "zustand";
import { Chessground } from "@/chessground/Chessground";
import {
  jumpToNextPuzzleAtom,
  moveHighlightAtom,
  showCoordinatesAtom,
  showDestsAtom,
} from "@/state/atoms";
import classes from "@/styles/Chessboard.module.css";
import { positionFromFen } from "@/utils/chessops";
import type { Completion, Puzzle } from "@/utils/puzzles";
import { countPlayedMoves, type PuzzleFailure } from "@/utils/puzzleDifficulty";
import { getNodeAtPath } from "@/utils/treeReducer";
import AnnotationHint from "../boards/AnnotationHint";
import PromotionModal from "../boards/PromotionModal";
import { useClearDrawingsOnClick } from "../boards/useClearDrawingsOnClick";
import { usePendingPromotion } from "../boards/usePendingPromotion";
import { TreeStateContext } from "../common/TreeStateContext";
import { type Hint, hintShapes } from "./hint";

/** How long a wrong move stays on the board before the piece slides back. */
const WRONG_MOVE_MS = 800;
/** How long the solving move stays on the board before jumping to the next puzzle. */
const SOLVED_MS = 500;

interface WrongMove {
  /** Position the move was played from. */
  fromFen: string;
  /** Position to show while the move is on the board. */
  fen: string;
  from: Square;
  to: Square;
  /** Square of the piece that should have moved, if another piece was moved. */
  hint: Square | null;
}

function PuzzleBoard({
  puzzles,
  currentPuzzle,
  changeCompletion,
  generatePuzzle,
  hint,
  setHint,
}: {
  puzzles: Puzzle[];
  currentPuzzle: number;
  changeCompletion: (completion: Completion, failure?: PuzzleFailure) => Promise<void>;
  /** Moves on to the next puzzle; false if there is none. */
  generatePuzzle: () => Promise<boolean>;
  hint: Hint | null;
  setHint: (hint: Hint) => void;
}) {
  const store = useContext(TreeStateContext)!;
  const root = useStore(store, (s) => s.root);
  const position = useStore(store, (s) => s.position);
  const moveHighlight = useAtomValue(moveHighlightAtom);
  const showDests = useAtomValue(showDestsAtom);
  const boardShapes = useStore(store, (s) => s.currentNode().shapes);
  const setShapes = useStore(store, (s) => s.setShapes);
  const clearShapes = useStore(store, (s) => s.clearShapes);
  useClearDrawingsOnClick(clearShapes);
  const makeMove = useStore(store, (s) => s.makeMove);
  const makeMoves = useStore(store, (s) => s.makeMoves);
  const reset = useForceUpdate();
  const jumpToNextPuzzleImmediately = useAtomValue(jumpToNextPuzzleAtom);

  const currentNode = getNodeAtPath(root, position);

  let puzzle: Puzzle | null = null;
  if (puzzles.length > 0) {
    puzzle = puzzles[currentPuzzle];
  }

  const [pos] = positionFromFen(currentNode.fen);

  const currentMove = puzzle ? countPlayedMoves(root, puzzle.moves) : 0;
  const orientation = puzzle?.fen
    ? parseFen(puzzle.fen).unwrap().turn === "white"
      ? "black"
      : "white"
    : "white";
  const [pendingMove, setPendingMove] = usePendingPromotion(currentNode.fen);

  const [lastWrongMove, setLastWrongMove] = useState<WrongMove | null>(null);
  // Navigating away (arrows, View Solution) drops the wrong move right away.
  const wrongMove = lastWrongMove?.fromFen === currentNode.fen ? lastWrongMove : null;

  useEffect(() => {
    if (!lastWrongMove) return;
    const timeout = setTimeout(() => {
      setLastWrongMove(null);
      const node = store.getState().currentNode();
      if (lastWrongMove.hint === null || node.fen !== lastWrongMove.fromFen) return;
      // Same circle as the first "Get a Hint" click, so the next click shows the arrow.
      setHint({ fen: node.fen, from: makeSquare(lastWrongMove.hint) });
    }, WRONG_MOVE_MS);
    return () => clearTimeout(timeout);
  }, [lastWrongMove, store, setHint]);

  const dests = pos ? chessgroundDests(pos) : new Map();
  const turn = pos?.turn || "white";
  const showCoordinates = useAtomValue(showCoordinatesAtom);

  async function checkMove(move: Move) {
    if (!pos) return;
    if (!puzzle) return;

    const newPos = pos.clone();
    const uci = makeUci(move);
    newPos.play(move);

    const isSolutionMove = puzzle.moves[currentMove] === uci;
    // Any checkmate solves the puzzle, even if the solution lists another one.
    if (isSolutionMove || newPos.isCheckmate()) {
      // Play the move first: until it's in the tree, any render puts the piece back where it
      // came from, which showed as the piece turning round halfway.
      makeMoves({
        payload: isSolutionMove ? puzzle.moves.slice(currentMove, currentMove + 2) : [uci],
        mainline: true,
        changeHeaders: false,
      });
      const isSolved = !isSolutionMove || currentMove === puzzle.moves.length - 1;
      if (isSolved) {
        if (puzzle.completion !== "incorrect" || puzzle.hint === "used") {
          await changeCompletion("correct");
        }

        if (jumpToNextPuzzleImmediately) {
          // Let the last move land before the next puzzle replaces it.
          await new Promise((resolve) => setTimeout(resolve, SOLVED_MS));
          const { root } = store.getState();
          if (root.fen === puzzle.fen) await generatePuzzle();
        }
      }
    } else {
      const solution = parseUci(puzzle.moves[currentMove] ?? "");
      const isRightPiece =
        isNormal(move) && !!solution && isNormal(solution) && solution.from === move.from;
      if (isNormal(move)) {
        const side = castlingSide(pos, move);
        setLastWrongMove({
          fromFen: currentNode.fen,
          fen: makeFen(newPos.toSetup()),
          from: move.from,
          to: side ? kingCastlesTo(pos.turn, side) : move.to,
          hint: solution && isNormal(solution) && !isRightPiece ? solution.from : null,
        });
      }
      makeMove({
        payload: move,
        changePosition: false,
        changeHeaders: false,
      });
      await changeCompletion("incorrect", isRightPiece ? "wrongSquare" : "wrongPiece");
    }
    reset();
  }

  const { ref: parentRef, height: parentHeight } = useElementSize();

  return (
    <Box w="100%" h="100%" ref={parentRef}>
      <Box
        className={classes.chessboard}
        style={{
          maxWidth: parentHeight,
        }}
      >
        <PromotionModal
          pendingMove={pendingMove}
          cancelMove={() => setPendingMove(null)}
          confirmMove={async (p) => {
            if (pendingMove) {
              setPendingMove(null);
              await checkMove({ ...pendingMove, promotion: p });
            }
          }}
          turn={turn}
          orientation={orientation}
        />
        <Chessground
          animation={{
            enabled: true,
          }}
          coordinates={showCoordinates !== "no"}
          coordinatesOnSquares={showCoordinates === "all"}
          orientation={orientation}
          drawable={{
            enabled: true,
            visible: true,
            autoShapes: [...boardShapes, ...hintShapes(hint, currentNode.fen)],
            onChange: (shapes) => {
              setShapes(shapes);
            },
          }}
          movable={{
            free: false,
            color:
              puzzle &&
              !wrongMove &&
              equal(position, Array(currentMove).fill(0)) &&
              (puzzle.completion === "incomplete" || puzzle.completion === "incorrect")
                ? turn
                : undefined,
            dests,
            showDests,
            events: {
              after: (orig, dest) => {
                const from = parseSquare(orig)!;
                const to = parseSquare(dest)!;
                const move: NormalMove = { from, to };
                if (
                  pos?.board.get(from)?.role === "pawn" &&
                  ((dest[1] === "8" && turn === "white") || (dest[1] === "1" && turn === "black"))
                ) {
                  setPendingMove(move);
                } else {
                  checkMove(move);
                }
              },
            },
          }}
          lastMove={
            !moveHighlight
              ? undefined
              : wrongMove
                ? [makeSquare(wrongMove.from), makeSquare(wrongMove.to)]
                : currentNode.move
                  ? chessgroundMove(currentNode.move)
                  : undefined
          }
          turnColor={turn}
          fen={wrongMove?.fen ?? currentNode.fen}
          check={moveHighlight && !wrongMove && pos?.isCheck()}
        />
        {wrongMove && (
          <Box pos="absolute" inset={0} style={{ pointerEvents: "none" }}>
            <AnnotationHint
              square={wrongMove.to}
              annotation="⊗"
              orientation={orientation}
              corner="left"
            />
          </Box>
        )}
      </Box>
    </Box>
  );
}

export default PuzzleBoard;
