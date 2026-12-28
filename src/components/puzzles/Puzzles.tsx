import {
  Accordion,
  ActionIcon,
  Alert,
  Badge,
  Box,
  Button,
  Divider,
  Group,
  Paper,
  Portal,
  RangeSlider,
  ScrollArea,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Text,
  Tooltip,
} from "@mantine/core";
import { notifications } from "@mantine/notifications";
import {
  IconAlertTriangle,
  IconArrowRight,
  IconFlame,
  IconPuzzle,
  IconSettings,
  IconX,
} from "@tabler/icons-react";
import { isNormal, makeSquare, makeUci, parseUci } from "chessops";
import { parseFen } from "chessops/fen";
import { useAtom, useAtomValue, useSetAtom, useStore as useAtomStore } from "jotai";
import { useContext, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import useSWRImmutable from "swr/immutable";
import { useStore } from "zustand";
import { commands, type PuzzleDatabaseInfo } from "@/bindings";
import {
  activeTabAtom,
  currentAnalysisTabAtom,
  currentPuzzleAtom,
  hidePuzzleRatingAtom,
  isCompactLayoutAtom,
  jumpToNextPuzzleAtom,
  progressivePuzzlesAtom,
  puzzleRatingRangeAtom,
  puzzleThemeAtom,
  selectedPuzzleDbsAtom,
  tabsAtom,
  trackPuzzleTimeAtom,
} from "@/state/atoms";
import { puzzleHistoryAtom } from "@/state/puzzleHistory";
import { positionFromFen } from "@/utils/chessops";
import { formatThemeLabel, formatTime } from "@/utils/format";
import {
  countPlayedMoves,
  countStreak,
  MAX_PUZZLE_RATING,
  medianSolveMs,
  MIN_PUZZLE_RATING,
  nextRatingRange,
  type PuzzleFailure,
  ratingRangeFromHistory,
} from "@/utils/puzzleDifficulty";
import { type Completion, getPuzzleDatabases, type Puzzle } from "@/utils/puzzles";
import { findPuzzleGame, openPuzzleGame } from "@/utils/puzzleGames";
import { drawPuzzle, puzzleSetName } from "@/utils/puzzleSets";
import { puzzleKey, shownCount, withHistory } from "@/utils/puzzleHistory";
import { userPuzzleRating } from "@/utils/puzzleRating";
import { createTab } from "@/utils/tabs";
import { defaultTree } from "@/utils/treeReducer";
import { markBoardDefaulted } from "../boards/BoardAnalysis";
import ChallengeHistory from "../common/ChallengeHistory";
import ConfirmModal from "../common/ConfirmModal";
import GameNotation from "../common/GameNotation";
import MoveControls from "../common/MoveControls";
import { TreeStateContext } from "../common/TreeStateContext";
import AddPuzzle from "./AddPuzzle";
import GeneratePuzzles from "./GeneratePuzzles";
import { type Hint, nextHint } from "./hint";
import PuzzleBoard from "./PuzzleBoard";
import PuzzleSetPicker from "./PuzzleSetPicker";
import PuzzleTimer from "./PuzzleTimer";
import { usePuzzleSession } from "./usePuzzleSession";
import { usePuzzleTimer } from "./usePuzzleTimer";
import UserRating from "./UserRating";

function Puzzles({ id }: { id: string }) {
  const { t } = useTranslation();
  const isCompact = useAtomValue(isCompactLayoutAtom);
  const store = useContext(TreeStateContext)!;
  const atomStore = useAtomStore();
  const setFen = useStore(store, (s) => s.setFen);
  const goToStart = useStore(store, (s) => s.goToStart);
  const reset = useStore(store, (s) => s.reset);
  const makeMove = useStore(store, (s) => s.makeMove);
  const currentMove = useStore(store, (s) => s.currentNode().move);
  const { puzzles, getPuzzles, updatePuzzles } = usePuzzleSession(id);
  const [currentPuzzle, setCurrentPuzzle] = useAtom(currentPuzzleAtom);

  const [history, setHistory] = useAtom(puzzleHistoryAtom);
  const [clearingHistory, setClearingHistory] = useState(false);
  /** Everything done so far plus this tab's open puzzles, oldest first. */
  const allPuzzles = useMemo(() => withHistory(history, puzzles), [history, puzzles]);

  const historyViewport = useRef<HTMLDivElement>(null);
  useEffect(() => {
    historyViewport.current?.querySelector("[data-current]")?.scrollIntoView({ block: "nearest" });
  }, [currentPuzzle, puzzles.length]);

  const [puzzleDbs, setPuzzleDbs] = useState<PuzzleDatabaseInfo[]>([]);
  const [tickedDbs, setTickedDbs] = useAtom(selectedPuzzleDbsAtom);
  /** The ticked sets that exist. A set that can't be read for now stays ticked for later. */
  const selectedDbs = useMemo(
    () => tickedDbs.filter((path) => puzzleDbs.some((db) => db.path === path)),
    [tickedDbs, puzzleDbs],
  );

  const [settingsOpened, setSettingsOpened] = useState(false);

  useEffect(() => {
    void getPuzzleDatabases().then(setPuzzleDbs);
  }, []);

  const [ratingRange, setRatingRange] = useAtom(puzzleRatingRangeAtom);

  const [selectedTheme, setSelectedTheme] = useAtom(puzzleThemeAtom);
  /** Themes of each selected set; null for sets too old to have any. */
  const [themesBySet, setThemesBySet] = useState<Record<string, string[] | null>>({});
  useEffect(() => {
    let outdated = false;
    void Promise.all(
      selectedDbs.map(async (db) => {
        const res = await commands.getPuzzleThemes(db);
        if (res.status === "ok") return [db, res.data] as const;
        const tableMissing = typeof res.error === "string" && res.error.includes("no such table");
        return [db, tableMissing ? null : []] as const;
      }),
    ).then((entries) => {
      if (!outdated) setThemesBySet(Object.fromEntries(entries));
    });
    return () => {
      outdated = true;
    };
  }, [selectedDbs]);

  const availableThemes = [
    ...new Set(selectedDbs.flatMap((db) => themesBySet[db] ?? [])),
  ].toSorted();
  const setsWithoutThemes = selectedDbs.filter((db) => themesBySet[db] === null);
  const effectiveSelectedTheme =
    selectedTheme && availableThemes.includes(selectedTheme) ? selectedTheme : null;
  const setsWithTheme = effectiveSelectedTheme
    ? selectedDbs.filter((db) => themesBySet[db]?.includes(effectiveSelectedTheme))
    : selectedDbs;
  const setsLackingTheme = selectedDbs.filter((db) => !setsWithTheme.includes(db));

  const [jumpToNextPuzzleImmediately, setJumpToNextPuzzleImmediately] =
    useAtom(jumpToNextPuzzleAtom);

  const wonPuzzles = allPuzzles.filter((p) => p.completion === "correct");
  const lostPuzzles = allPuzzles.filter((p) => p.completion === "incorrect");

  const totalCompleted = wonPuzzles.length + lostPuzzles.length;
  const accuracy =
    totalCompleted > 0 ? Math.round((wonPuzzles.length / totalCompleted) * 100) : null;

  let currentStreak = 0;
  for (const { completion } of allPuzzles.toReversed()) {
    if (completion === "correct") currentStreak++;
    else if (completion === "incorrect") break;
  }

  const medianMs = medianSolveMs(allPuzzles);

  const openKey = puzzles[currentPuzzle] && puzzleKey(puzzles[currentPuzzle]);
  const userRating = useMemo(
    () =>
      // Hinted but still being solved: no result yet.
      userPuzzleRating(allPuzzles.filter((p) => p.hint !== "used" || puzzleKey(p) !== openKey)),
    [allPuzzles, openKey],
  );

  const [hint, setHint] = useState<Hint | null>(null);

  function setPuzzle(puzzle: { fen: string; moves: string[] }) {
    setHint(null);
    setFen(puzzle.fen);
    makeMove({ payload: parseUci(puzzle.moves[0])! });
  }

  // The board and the session are restored separately, so after a reload they can disagree
  // on which puzzle is open (sessions from older versions didn't store it). The board wins.
  const checkedRestore = useRef(false);
  useEffect(() => {
    if (checkedRestore.current) return;
    checkedRestore.current = true;
    if (puzzles.length === 0) return;
    const boardFen = store.getState().root.fen;
    if (puzzles[currentPuzzle]?.fen === boardFen) return;
    const onBoard = puzzles.findLastIndex((p) => p.fen === boardFen);
    const index = onBoard !== -1 ? onBoard : Math.min(currentPuzzle, puzzles.length - 1);
    setCurrentPuzzle(index);
    if (onBoard === -1) setPuzzle(puzzles[index]);
  });

  const solutionAbortRef = useRef<AbortController | null>(null);

  // Goes up when a puzzle still being drawn is no longer wanted.
  const drawId = useRef(0);
  const [drawing, setDrawing] = useState(false);
  useEffect(
    () => () => {
      drawId.current++;
    },
    [],
  );

  /** Shows the next unfinished puzzle, or a new one. Returns false if there is none to show. */
  async function generatePuzzle(force: boolean = false): Promise<boolean> {
    const session = getPuzzles();
    let nextIndex = session.findIndex((p, i) => i > currentPuzzle && p.completion === "incomplete");
    if (nextIndex === -1) {
      nextIndex = session.findIndex((p, i) => i < currentPuzzle && p.completion === "incomplete");
    }

    if (nextIndex !== -1 && !force) {
      solutionAbortRef.current?.abort();
      setIsPlayingSolution(false);
      setCurrentPuzzle(nextIndex);
      setPuzzle(session[nextIndex]);
      return true;
    }

    if (drawing || setsWithTheme.length === 0) return false;

    solutionAbortRef.current?.abort();
    setIsPlayingSolution(false);

    // A new session starts at the level the history shows; from there each result moves it.
    if (progressive && !session.some((p) => !p.replayed)) startFromHistory();
    // Read from the store: the last result may have moved it since this render.
    const range = atomStore.get(puzzleRatingRangeAtom);
    const draw = ++drawId.current;
    setDrawing(true);
    const drawn = await drawPuzzle({
      sets: setsWithTheme,
      puzzles: withHistory(atomStore.get(puzzleHistoryAtom), session),
      range,
      fetch: (db, exclude) =>
        commands.getPuzzle(db, range[0], range[1], effectiveSelectedTheme, exclude),
    });
    // The session was cleared or the tab left in the meantime.
    if (draw !== drawId.current) return false;
    setDrawing(false);

    if ("error" in drawn) {
      notifications.show({ title: "Couldn't get a puzzle", message: drawn.error, color: "red" });
      return false;
    }
    const newPuzzle: Puzzle = {
      ...drawn.puzzle,
      moves: drawn.puzzle.moves.split(" "),
      completion: "incomplete",
      db: drawn.db,
      wantedRange: range,
      startedAt: Date.now(),
    };
    updatePuzzles((puzzles) => [...puzzles, newPuzzle]);
    setCurrentPuzzle(getPuzzles().length - 1);
    setPuzzle(newPuzzle);
    return true;
  }

  function startFromHistory() {
    const range = ratingRangeFromHistory(atomStore.get(puzzleHistoryAtom));
    if (range) setRatingRange(range);
  }

  /** Shows a puzzle from the strip, which may be from an earlier session. */
  function openPuzzle(puzzle: Puzzle) {
    const isPuzzle = (p: Puzzle) => puzzleKey(p) === puzzleKey(puzzle);
    let index = getPuzzles().findIndex(isPuzzle);
    if (index !== -1 && index === currentPuzzle) return;
    if (index === -1) {
      updatePuzzles((puzzles) => [...puzzles, { ...puzzle, replayed: true }]);
      index = getPuzzles().length - 1;
    }
    solutionAbortRef.current?.abort();
    setIsPlayingSolution(false);
    setCurrentPuzzle(index);
    setPuzzle(puzzle);
  }

  function clearSession() {
    drawId.current++;
    setDrawing(false);
    solutionAbortRef.current?.abort();
    updatePuzzles(() => []);
    setCurrentPuzzle(0);
    setHint(null);
    reset();
    setIsPlayingSolution(false);
  }

  function updatePuzzle(index: number, changes: Partial<Puzzle>) {
    updatePuzzles((puzzles) => puzzles.map((p, i) => (i === index ? { ...p, ...changes } : p)));
  }

  async function changeCompletion(completion: Completion, failure: PuzzleFailure = "wrongPiece") {
    const puzzle = puzzles[currentPuzzle];
    if (!puzzle) return;
    const timeSpent = readTimer()?.ms ?? 0;
    // Only the first result counts, not replaying a finished puzzle.
    if (puzzle.completion === "incomplete" && completion !== "incomplete") {
      if (progressive) {
        const streak = countStreak(
          allPuzzles,
          allPuzzles.findIndex((p) => puzzleKey(p) === puzzleKey(puzzle)),
          completion,
        );
        setRatingRange(
          nextRatingRange(
            puzzle,
            completion === "correct"
              ? { solved: true, timeSpentMs: timeSpent, streak }
              : {
                  solved: false,
                  failure,
                  movesFound: Math.floor(countPlayedMoves(store.getState().root, puzzle.moves) / 2),
                  streak,
                },
          ),
        );
      }
      const hint = completion === "incorrect" && failure === "hint" ? "used" : undefined;
      updatePuzzle(currentPuzzle, { completion, timeSpent, hint });
    } else if (puzzle.hint === "used") {
      updatePuzzle(currentPuzzle, { hint: completion === "correct" ? "solved" : undefined });
    }

    // Older entries don't say which set they came from; with one set there is no doubt.
    const db = puzzle.db ?? (puzzleDbs.length === 1 ? puzzleDbs[0].path : null);
    if (!db || puzzle.themes) return;
    const res = await commands.getThemesForPuzzle(db, puzzle.id);
    // The session may have been cleared in the meantime.
    if (res.status === "ok" && getPuzzles()[currentPuzzle]?.id === puzzle.id) {
      updatePuzzle(currentPuzzle, { themes: res.data });
    }
  }

  const [addOpened, setAddOpened] = useState(false);
  const [generateOpened, setGenerateOpened] = useState(false);
  const [deletingDb, setDeletingDb] = useState<PuzzleDatabaseInfo | null>(null);
  const [isPlayingSolution, setIsPlayingSolution] = useState(false);

  const [progressive, setProgressive] = useAtom(progressivePuzzlesAtom);
  const [hideRating, setHideRating] = useAtom(hidePuzzleRatingAtom);
  const [trackTime, setTrackTime] = useAtom(trackPuzzleTimeAtom);

  const puzzle: Puzzle | undefined = puzzles[currentPuzzle];
  const isPuzzleIncomplete = puzzle?.completion === "incomplete";
  // Only once it's done: the game would give the solution away.
  const { data: puzzleGame } = useSWRImmutable(
    puzzle?.db && !isPuzzleIncomplete ? (["puzzle-game", puzzle.db, puzzle.id] as const) : null,
    // From the key, not from `puzzle`: there may be none, and the compiler reads its fields early.
    ([, db, id]) => findPuzzleGame(db, id),
    { shouldRetryOnError: false },
  );
  const readTimer = usePuzzleTimer({
    index: currentPuzzle,
    running: trackTime && isPuzzleIncomplete,
    getPuzzles,
    updatePuzzles,
  });

  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);
  const setAnalysisTab = useSetAtom(currentAnalysisTabAtom);

  /** Opens the puzzle position with the whole solution, or goes to where it is already open. */
  async function analyzePuzzle(index: number) {
    const puzzle = puzzles[index];
    const openTab = atomStore
      .get(tabsAtom)
      .find((tab) => tab.value === puzzle.analysisTab && tab.type === "analysis");
    if (openTab) {
      setActiveTab(openTab.value);
      return;
    }
    const tabId = await createTab({
      tab: { name: "Puzzle Analysis", type: "analysis" },
      setTabs,
      setActiveTab,
      pgn: puzzle.moves.join(" "),
      headers: {
        ...defaultTree().headers,
        fen: puzzle.fen,
        orientation: parseFen(puzzle.fen).unwrap().turn === "white" ? "black" : "white",
      },
      // After the opponent's move, where the puzzle starts.
      position: [0],
    });
    // Show the engine's lines, not the Game Review a board with moves would open on.
    // createTab has already made it the active tab, which is the one this sets.
    markBoardDefaulted(tabId);
    setAnalysisTab("engines");
    updatePuzzle(index, { analysisTab: tabId });
  }

  const turnToMove = puzzle !== undefined ? positionFromFen(puzzle.fen)[0]?.turn : null;

  const currentlyOnLastMoveOrNoLastMove = (): boolean => {
    if (!currentMove) return true;

    const moves = puzzles[currentPuzzle]?.moves;
    if (!moves) return true;

    const lastMoveIndex = moves.indexOf(makeUci(currentMove));
    return lastMoveIndex + 1 === moves.length;
  };

  const nextMoveUci = () => {
    const curPuzzle = puzzles[currentPuzzle];
    if (!curPuzzle || !currentMove) return;

    const indexOfNextMoveToPlay = curPuzzle.moves.indexOf(makeUci(currentMove)) + 1;
    const nextMoveUci = curPuzzle.moves[indexOfNextMoveToPlay];
    if (!nextMoveUci) return;

    const nextMove = parseUci(nextMoveUci);
    if (!nextMove || !isNormal(nextMove)) return;

    return nextMove;
  };

  return (
    <>
      <Portal target="#left" style={{ height: "100%" }}>
        <PuzzleBoard
          key={currentPuzzle}
          puzzles={puzzles}
          currentPuzzle={currentPuzzle}
          changeCompletion={changeCompletion}
          generatePuzzle={generatePuzzle}
          hint={hint}
          setHint={setHint}
        />
      </Portal>
      <Portal target="#topRight" style={{ height: "100%" }}>
        <Stack h="100%" gap="xs">
          {/* As tall as its contents; scrolls only when the window is too short. */}
          <Paper
            withBorder
            p="md"
            style={{
              flex: "0 1 auto",
              minHeight: 0,
              overflowX: "hidden",
              overflowY: "auto",
            }}
          >
            <AddPuzzle
              puzzleDbs={puzzleDbs}
              opened={addOpened}
              setOpened={setAddOpened}
              setPuzzleDbs={setPuzzleDbs}
            />
            <GeneratePuzzles
              opened={generateOpened}
              onClose={() => setGenerateOpened(false)}
              onCreated={async (path) => {
                setPuzzleDbs(await getPuzzleDatabases());
                setTickedDbs((ticked) => (ticked.includes(path) ? ticked : [...ticked, path]));
              }}
            />
            <ConfirmModal
              title="Clear puzzle history?"
              description={`This deletes the results of all ${history.length} puzzles you've done, and your puzzle rating starts over.`}
              opened={clearingHistory}
              onClose={() => setClearingHistory(false)}
              onConfirm={() => {
                setClearingHistory(false);
                clearSession();
                setHistory([]);
              }}
              confirmLabel="Clear history"
            />
            <ConfirmModal
              title={`Delete "${deletingDb ? puzzleSetName(deletingDb.path) : ""}"?`}
              description="This deletes the whole puzzle set from your computer. Puzzles you already did stay in your history."
              opened={deletingDb !== null}
              onClose={() => setDeletingDb(null)}
              onConfirm={async () => {
                if (!deletingDb) return;
                const { path } = deletingDb;
                setDeletingDb(null);
                const res = await commands.deletePuzzleDatabase(path);
                if (res.status === "error") {
                  notifications.show({
                    title: "Couldn't delete the puzzle set",
                    message: res.error,
                    color: "red",
                  });
                  return;
                }
                setPuzzleDbs((dbs) => dbs.filter((db) => db.path !== path));
                setTickedDbs((ticked) => ticked.filter((db) => db !== path));
              }}
            />
            <Group gap="xs" wrap="nowrap" pb="sm">
              <PuzzleSetPicker
                sets={puzzleDbs}
                selected={selectedDbs}
                onToggle={(path, ticked) =>
                  setTickedDbs((dbs) => (ticked ? [...dbs, path] : dbs.filter((db) => db !== path)))
                }
                onDelete={setDeletingDb}
                onAddDataset={() => setAddOpened(true)}
                onAddFromGames={() => setGenerateOpened(true)}
              />
              <Tooltip label={t("SideBar.Settings")}>
                <ActionIcon onClick={() => setSettingsOpened((o) => !o)}>
                  <IconSettings size={20} />
                </ActionIcon>
              </Tooltip>
            </Group>
            <Accordion
              value={settingsOpened ? "settings" : null}
              onChange={(v) => setSettingsOpened(v === "settings")}
              mb="sm"
            >
              <Accordion.Item value="settings">
                <Accordion.Panel>
                  <Stack gap="md">
                    {setsWithoutThemes.length > 0 && (
                      <Alert
                        icon={<IconAlertTriangle />}
                        title="Puzzle database outdated"
                        color="yellow"
                      >
                        {setsWithoutThemes.map(puzzleSetName).join(", ")} does not support themes.
                        Update to the latest puzzle DB.
                      </Alert>
                    )}
                    <div>
                      <Text size="sm" fw={500} mb={4}>
                        {t("Puzzle.RatingRange")}
                      </Text>
                      <RangeSlider
                        min={MIN_PUZZLE_RATING}
                        my="md"
                        max={MAX_PUZZLE_RATING}
                        value={ratingRange}
                        onChange={setRatingRange}
                        disabled={progressive}
                        marks={[
                          { value: 600, label: "600" },
                          { value: 1700, label: "1700" },
                          { value: 2800, label: "2800" },
                        ]}
                      />
                    </div>
                    <Select
                      label="Theme"
                      placeholder="All themes"
                      data={availableThemes.map((theme) => ({
                        label: formatThemeLabel(theme),
                        value: theme,
                      }))}
                      value={effectiveSelectedTheme}
                      onChange={setSelectedTheme}
                      description={
                        setsLackingTheme.length > 0
                          ? `Not in ${setsLackingTheme.map(puzzleSetName).join(", ")}`
                          : undefined
                      }
                      clearable
                      searchable
                    />
                    <SimpleGrid cols={2} spacing="sm">
                      <Switch
                        label={t("Puzzle.Progressive")}
                        description={t("Puzzle.Progressive.Desc")}
                        checked={progressive}
                        onChange={(event) => {
                          setProgressive(event.currentTarget.checked);
                          if (event.currentTarget.checked) startFromHistory();
                        }}
                      />
                      <Switch
                        label={t("Puzzle.HideRating")}
                        description={t("Puzzle.HideRating.Desc")}
                        checked={hideRating}
                        onChange={(event) => setHideRating(event.currentTarget.checked)}
                      />
                      <Switch
                        label={t("Puzzle.JumpToNextPuzzleImmediately")}
                        description={t("Puzzle.JumpToNextPuzzleImmediately.Desc")}
                        checked={jumpToNextPuzzleImmediately}
                        onChange={(event) =>
                          setJumpToNextPuzzleImmediately(event.currentTarget.checked)
                        }
                      />
                      <Switch
                        label={t("Puzzle.TrackPuzzleTime")}
                        description={t("Puzzle.TrackPuzzleTime.Desc")}
                        checked={trackTime}
                        onChange={(event) => setTrackTime(event.currentTarget.checked)}
                      />
                    </SimpleGrid>
                  </Stack>
                </Accordion.Panel>
              </Accordion.Item>
            </Accordion>
            <Group grow>
              <UserRating {...userRating} />

              {trackTime && <PuzzleTimer readTimer={readTimer} storedMs={puzzle?.timeSpent ?? 0} />}

              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  {t("Puzzle.Accuracy")}
                </Text>
                <Text
                  fw={700}
                  size="lg"
                  c={accuracy === null ? "dimmed" : accuracy >= 50 ? "teal" : "orange"}
                >
                  {accuracy !== null ? `${accuracy}%` : "-"}
                </Text>
              </Paper>

              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  {t("Puzzle.Streak")}
                </Text>
                <Group gap={2}>
                  <Text fw={700} size="lg">
                    {currentStreak}
                  </Text>
                  <IconFlame size={20} color="orange" />
                </Group>
              </Paper>

              {trackTime && medianMs !== null && (
                <Paper withBorder p="xs">
                  <Text size="xs" c="dimmed">
                    Typical
                  </Text>
                  <Text fw={700} size="lg">
                    {formatTime(medianMs)}
                  </Text>
                </Paper>
              )}
            </Group>
            <Divider my="sm" />
            {!isPuzzleIncomplete && ((puzzle?.themes?.length ?? 0) > 0 || puzzleGame) && (
              <Group gap="xs" mb="sm">
                {puzzle?.themes?.map((theme) => (
                  <Badge key={theme} variant="light" size="sm">
                    {formatThemeLabel(theme)}
                  </Badge>
                ))}
                {puzzleGame && (
                  <Badge
                    component="button"
                    variant="outline"
                    size="sm"
                    style={{ cursor: "pointer" }}
                    title={`${puzzleGame.game.white} - ${puzzleGame.game.black}`}
                    rightSection={<IconArrowRight size={12} style={{ display: "block" }} />}
                    onClick={() => void openPuzzleGame(atomStore, puzzleGame)}
                  >
                    View game
                  </Badge>
                )}
              </Group>
            )}
            <Group justify="space-between">
              <Group gap="xs" wrap="nowrap">
                {turnToMove && (
                  <Box
                    aria-hidden="true"
                    w="1.25rem"
                    h="1.25rem"
                    style={{
                      flexShrink: 0,
                      backgroundColor: turnToMove === "white" ? "#000" : "#fff",
                      border: "1px solid var(--mantine-color-gray-6)",
                      borderRadius: "2px",
                    }}
                  />
                )}
                <div>
                  <Text fz="1.75rem" fw={500} lh={1.2}>
                    {!turnToMove
                      ? ""
                      : turnToMove === "white"
                        ? t("Fen.BlackToMove")
                        : t("Fen.WhiteToMove")}
                  </Text>
                  {puzzle?.db && (
                    <Text size="xs" c="dimmed" style={{ overflowWrap: "anywhere" }}>
                      {puzzleSetName(puzzle.db)}
                      {/* The history below, with the puzzles' ratings, has no room here. */}
                      {isCompact && !(hideRating && isPuzzleIncomplete) && ` · ${puzzle.rating}`}
                    </Text>
                  )}
                </div>
              </Group>
              <Tooltip label={t("Puzzle.ClearSession")}>
                <ActionIcon onClick={clearSession}>
                  <IconX />
                </ActionIcon>
              </Tooltip>
            </Group>
            <Group mt="sm" gap="xs">
              {/* A solved puzzle has nothing left to hint at. */}
              {puzzle?.completion !== "correct" && puzzle?.hint !== "solved" && (
                <Button
                  flex="1 1 auto"
                  px="xs"
                  variant="light"
                  onClick={() => {
                    if (isPuzzleIncomplete) {
                      void changeCompletion("incorrect", "hint");
                    }
                    const nextMove = nextMoveUci();
                    if (!nextMove) return;
                    setHint(
                      nextHint(hint, store.getState().currentNode().fen, {
                        from: makeSquare(nextMove.from),
                        to: makeSquare(nextMove.to),
                      }),
                    );
                  }}
                  disabled={!puzzle || currentlyOnLastMoveOrNoLastMove() || isPlayingSolution}
                >
                  {t("Puzzle.GetAHint")}
                </Button>
              )}
              <Button
                flex="1 1 auto"
                px="xs"
                variant="light"
                onClick={async () => {
                  if (!puzzle) return;
                  solutionAbortRef.current?.abort();
                  const abortController = new AbortController();
                  solutionAbortRef.current = abortController;

                  if (isPuzzleIncomplete || puzzle.hint === "used") {
                    void changeCompletion("incorrect", "solution");
                  }
                  setIsPlayingSolution(true);
                  goToStart();
                  for (const move of puzzle.moves) {
                    makeMove({ payload: parseUci(move)!, mainline: true });
                    await new Promise((r) => setTimeout(r, 500));
                    // Another puzzle, or another run of the solution, has taken over.
                    if (abortController.signal.aborted) return;
                  }
                  setIsPlayingSolution(false);
                }}
                disabled={!puzzle}
              >
                {t("Puzzle.ViewSolution")}
              </Button>
              {puzzle && !isPuzzleIncomplete && (
                <Button
                  flex="1 1 auto"
                  px="xs"
                  variant="light"
                  onClick={() => void analyzePuzzle(currentPuzzle)}
                >
                  Analyze this puzzle
                </Button>
              )}
            </Group>
            <Button
              mt="sm"
              variant="light"
              fullWidth
              h={54}
              leftSection={<IconPuzzle size="1.25rem" />}
              disabled={selectedDbs.length === 0}
              loading={drawing}
              onClick={() => void generatePuzzle(true)}
            >
              {t("Puzzle.NewPuzzle")}
            </Button>
          </Paper>
          {!isCompact && (
            <>
              {/* In a short window this gives up height (down to one row) before the panel does. */}
              <Paper
                withBorder
                p="md"
                mih="5.25rem"
                style={{ flex: "1 1000 6rem", display: "flex", flexDirection: "column" }}
              >
                <ScrollArea flex={1} mih={0} offsetScrollbars viewportRef={historyViewport}>
                  <ChallengeHistory
                    challenges={allPuzzles.toReversed().map((p) => ({
                      key: puzzleKey(p),
                      completion: p.completion,
                      hint: p.hint,
                      label: p.rating?.toString() ?? "-",
                      isCurrent: puzzle !== undefined && puzzleKey(p) === puzzleKey(puzzle),
                      onSelect: () => openPuzzle(p),
                    }))}
                    shown={shownCount(allPuzzles, puzzles)}
                    onClear={() => setClearingHistory(true)}
                  />
                </ScrollArea>
              </Paper>
              {/* Puzzles are short: a quarter of the room left goes to the history instead. */}
              <Stack gap={0} mih="5rem" style={{ flex: "3 0 0" }}>
                <GameNotation />
              </Stack>
            </>
          )}
          <Box style={{ flexShrink: 0 }}>
            <MoveControls readOnly />
          </Box>
        </Stack>
      </Portal>
    </>
  );
}

export default Puzzles;
