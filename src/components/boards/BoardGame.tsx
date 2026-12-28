import {
  ActionIcon,
  Box,
  Button,
  Checkbox,
  Divider,
  Group,
  NumberInput,
  Paper,
  Portal,
  ScrollArea,
  SegmentedControl,
  Stack,
  Text,
  Tooltip,
} from "@mantine/core";
import { useToggle } from "@mantine/hooks";
import type { DrawShape } from "@lichess-org/chessground/draw";
import { IconArrowsExchange, IconBulb, IconPlus, IconX, IconZoomCheck } from "@tabler/icons-react";
import { open } from "@tauri-apps/plugin-dialog";
import type { Piece } from "chessops";
import { makeSquare, makeUci, parseUci } from "chessops";
import equal from "fast-deep-equal";
import { INITIAL_FEN } from "chessops/fen";
import { useAtom, useAtomValue, useStore as useJotaiStore } from "jotai";
import {
  useCallback,
  useContext,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react";
import { useTranslation } from "react-i18next";
import { match } from "ts-pattern";
import { useStore } from "zustand";
import type { Outcome, Score } from "@/bindings";
import {
  linkTabToRecentGameAtom,
  recentGamesAtom,
  upsertRecentGameAtom,
} from "@/state/recentGames";
import { mainlineNodes, snapshotGame } from "@/utils/recentGames";
import {
  commands,
  type EngineLog,
  events,
  type GameConfig,
  type GameResult,
  type PlayerConfig,
} from "@/bindings";
import type { ChessgroundRef } from "@/chessground/Chessground";
import {
  activeTabAtom,
  flipBoardAfterMoveAtom,
  currentGameIdAtom,
  currentGameStateAtom,
  currentPlayersAtom,
  enginesAtom,
  gameInputColorAtom,
  gameEvalBarAtom,
  gameOpeningBookEnabledAtom,
  gameOpeningBookMaxPlyAtom,
  gameOpeningBookPathAtom,
  gamePlayer1SettingsAtom,
  gamePlayer2SettingsAtom,
  gameSameTimeControlAtom,
  gameStateFamily,
  tabsAtom,
} from "@/state/atoms";
import { engineDefaultsAtom } from "@/state/engineDefaults";
import {
  analysedByFamily,
  engineBestFamily,
  gameStartPlyFamily,
  preAnalysisRequestedFamily,
  preAnalysisStoppedFamily,
  reviewLossesAtom,
} from "@/state/preAnalysis";
import { lastOpponentAtom } from "@/state/lastOpponent";
import { shouldReviewLoss } from "@/utils/autoReview";
import { positionFromFen } from "@/utils/chessops";
import type { LocalEngine } from "@/utils/engines";
import { savePlayedGame } from "@/utils/playedGames";
import type { GameHeaders } from "@/utils/treeReducer";
import { unwrap } from "@/utils/unwrap";
import EngineLogsView from "../common/EngineLogsView";
import FileInput from "../common/FileInput";
import GameInfo from "../common/GameInfo";
import GameNotation from "../common/GameNotation";
import MoveControls from "../common/MoveControls";
import { TreeStateContext } from "../common/TreeStateContext";
import Board from "./Board";
import BoardControls from "./BoardControls";
import EditingCard from "./EditingCard";
import { OpponentForm, type OpponentSettings } from "./OpponentForm";

function gameResultToOutcome(result: GameResult): Outcome {
  if (result.type === "whiteWins") return "1-0";
  if (result.type === "blackWins") return "0-1";
  return "1/2-1/2";
}

/** How long the final position stays up before the review of a lost game opens. */
const REVIEW_DELAY_MS = 2000;

type BackendMove = { uci: string; clock: number | null };

function mapBackendMoves(moves: { uci: string; clock: bigint | null }[]): BackendMove[] {
  return moves.map((m) => ({
    uci: m.uci,
    clock: m.clock !== null ? Number(m.clock) : null,
  }));
}

function BoardGame() {
  const { t } = useTranslation();
  const activeTab = useAtomValue(activeTabAtom);

  const [editingMode, toggleEditingMode] = useToggle();
  const [selectedPiece, setSelectedPiece] = useState<Piece | null>(null);

  const [inputColor, setInputColor] = useAtom(gameInputColorAtom);
  function cycleColor() {
    setInputColor((prev) =>
      match(prev)
        .with("white", () => "black" as const)
        .with("black", () => "random" as const)
        .with("random", () => "white" as const)
        .exhaustive(),
    );
  }

  const [player1Settings, setPlayer1Settings] = useAtom(gamePlayer1SettingsAtom);
  const [player2Settings, setPlayer2Settings] = useAtom(gamePlayer2SettingsAtom);

  function getPlayers() {
    let isPlayer1White = inputColor === "white";

    if (inputColor === "random") {
      isPlayer1White = Math.random() > 0.5;
    }

    return {
      white: isPlayer1White ? player1Settings : player2Settings,
      black: isPlayer1White ? player2Settings : player1Settings,
    };
  }

  const store = useContext(TreeStateContext)!;
  const root = useStore(store, (s) => s.root);
  const headers = useStore(store, (s) => s.headers);
  const setFen = useStore(store, (s) => s.setFen);
  const setHeaders = useStore(store, (s) => s.setHeaders);
  const setResult = useStore(store, (s) => s.setResult);
  const appendMove = useStore(store, (s) => s.appendMove);
  const resetTree = useStore(store, (s) => s.reset);

  const [, setTabs] = useAtom(tabsAtom);
  const autoFlipBoard = useAtomValue(flipBoardAfterMoveAtom);

  const boardRef = useRef(null);
  const cgRef = useRef<ChessgroundRef>(null);
  const [gameState, setGameState] = useAtom(currentGameStateAtom);
  const [players, setPlayers] = useAtom(currentPlayersAtom);

  const [whiteTime, setWhiteTime] = useState<number | null>(null);
  const [blackTime, setBlackTime] = useState<number | null>(null);
  const [gameId, setGameId] = useAtom(currentGameIdAtom);

  const [logsOpened, toggleLogsOpened] = useToggle();
  const [logsColor, setLogsColor] = useState<"white" | "black">("white");
  const [engineLogs, setEngineLogs] = useState<EngineLog[]>([]);
  const [openingBookPath, setOpeningBookPath] = useAtom(gameOpeningBookPathAtom);
  const [openingBookEnabled, setOpeningBookEnabled] = useAtom(gameOpeningBookEnabledAtom);
  const [openingBookMaxPly, setOpeningBookMaxPly] = useAtom(gameOpeningBookMaxPlyAtom);

  const hasEngine = players.white.type === "engine" || players.black.type === "engine";

  const isPlayerVsEngine =
    (players.white.type === "human" && players.black.type === "engine") ||
    (players.black.type === "human" && players.white.type === "engine");

  const isHumanVsHuman = players.white.type === "human" && players.black.type === "human";

  // ---- Hint (Settings → Engine Defaults → Default hint engine) ----
  const hintDefault = useAtomValue(engineDefaultsAtom).hint;
  const allEngines = useAtomValue(enginesAtom);
  const hintEngine = (allEngines ?? []).find(
    (e): e is LocalEngine => e.type === "local" && e.id === hintDefault.engineId,
  );
  const hintTab = `${activeTab}-hint`;
  const hintRequestRef = useRef<{ fen: string; moves: string[] } | null>(null);
  const [hint, setHint] = useState<{ key: string; uci: string } | null>(null);
  const [hintLoading, setHintLoading] = useState(false);
  // ---- Live eval bar (Play setup toggle; Settings → Engine Defaults → eval bar engine) ----
  const [showEvalBar, setShowEvalBar] = useAtom(gameEvalBarAtom);
  // Eval bar during games: Settings → Engine Defaults → Default eval bar engine.
  const evalBarDefault = useAtomValue(engineDefaultsAtom).evalBar;
  const evalEngine = (allEngines ?? []).find(
    (e): e is LocalEngine => e.type === "local" && e.id === evalBarDefault.engineId,
  );
  const evalTab = `${activeTab}-evalbar`;
  const evalRequestRef = useRef<{ fen: string; moves: string[] } | null>(null);
  const [evalScore, setEvalScore] = useState<Score | null>(null);
  // Which position (moves played) the shown score belongs to.
  const [evalScoreMoves, setEvalScoreMoves] = useState<string | null>(null);

  useEffect(() => {
    const unlisten = events.bestMovesPayload.listen(({ payload }) => {
      const req = evalRequestRef.current;
      if (payload.tab !== evalTab || !req) return;
      if (payload.fen !== req.fen || !equal(payload.moves, req.moves)) return;
      const score = payload.bestLines[0]?.score;
      if (score) {
        setEvalScore(score as Score);
        setEvalScoreMoves(req.moves.join(","));
      }
    });
    return () => {
      unlisten.then((f) => f());
      void commands.killEngines(evalTab);
    };
  }, [evalTab]);

  // Hints used this game per color, checked against each human's hint allowance.
  const [hintsUsed, setHintsUsed] = useState({ white: 0, black: 0 });

  useEffect(() => {
    const unlisten = events.bestMovesPayload.listen(({ payload }) => {
      const req = hintRequestRef.current;
      if (payload.tab !== hintTab || !req || payload.progress < 100) return;
      if (payload.fen !== req.fen || !equal(payload.moves, req.moves)) return;
      const uci = payload.bestLines[0]?.uciMoves[0];
      if (uci) setHint({ key: `${req.fen}|${req.moves.join(",")}`, uci });
      setHintLoading(false);
      hintRequestRef.current = null;
    });
    return () => {
      unlisten.then((f) => f());
      void commands.killEngines(hintTab);
    };
  }, [hintTab]);

  const fetchEngineLogs = useCallback(async () => {
    if (!gameId || !hasEngine) return;
    let color = logsColor;
    if (players.white.type === "human" && players.black.type === "engine") {
      color = "black";
    } else if (players.black.type === "human" && players.white.type === "engine") {
      color = "white";
    }
    const result = await commands.getGameEngineLogs(gameId, color);
    if (result.status === "ok") {
      setEngineLogs(result.data);
    }
  }, [gameId, logsColor, hasEngine, players.white.type, players.black.type]);

  useEffect(() => {
    if (logsOpened) {
      fetchEngineLogs();
    }
  }, [logsOpened, fetchEngineLogs]);

  const syncTreeWithMoves = useCallback(
    (backendMoves: BackendMove[]) => {
      const treeMoves: string[] = [];
      let node = root;
      while (node.children.length > 0) {
        node = node.children[0];
        if (node.move) {
          treeMoves.push(makeUci(node.move));
        }
      }

      let needsReset = false;
      for (let i = 0; i < treeMoves.length; i++) {
        if (i >= backendMoves.length || treeMoves[i] !== backendMoves[i].uci) {
          needsReset = true;
          break;
        }
      }

      if (needsReset) {
        setFen(root.fen);
        for (const move of backendMoves) {
          const parsed = parseUci(move.uci);
          if (parsed) {
            appendMove({
              payload: parsed,
              clock: move.clock !== null ? Number(move.clock) : undefined,
            });
          }
        }
        return true;
      }

      if (backendMoves.length > treeMoves.length) {
        for (let i = treeMoves.length; i < backendMoves.length; i++) {
          const move = backendMoves[i];
          const parsed = parseUci(move.uci);
          if (parsed) {
            appendMove({
              payload: parsed,
              clock: move.clock !== null ? Number(move.clock) : undefined,
            });
          }
        }
        return true;
      }

      return false;
    },
    [root, setFen, appendMove],
  );

  // A finished game goes into Home → Recent games (and stays linked to this tab,
  // so analysing it afterwards updates the same entry).
  const jotai = useJotaiStore();
  useEffect(() => {
    if (gameState !== "gameOver" || !gameId || !activeTab) return;
    const { root, headers } = store.getState();
    if (root.children.length === 0) return;
    const key = `played:${gameId}`;
    const sanLine = mainlineNodes(root)
      .map((n) => n.san ?? "")
      .join(" ");
    const existing = jotai.get(recentGamesAtom).find((g) => g.key === key);
    // Reopening or reloading a finished game's tab mustn't record it again
    // (that would bump it to the top of Recent games every time).
    if (!existing || existing.sanLine !== sanLine) {
      jotai.set(upsertRecentGameAtom, {
        key,
        source: "played",
        ...snapshotGame(root, headers),
        sanLine,
        furthestPly: existing?.furthestPly ?? 0,
        lastOpened: existing?.lastOpened ?? Date.now(),
      });
      void savePlayedGame(root, headers);
    }
    jotai.set(linkTabToRecentGameAtom, activeTab, key);
  }, [gameState, gameId, activeTab, store, jotai]);

  const openAnalysis = useCallback(
    (tabId: string | null) => {
      // One click: a finished game goes straight into its Game Review (the same as
      // pressing "Analyze game" there). A game still in progress just opens analysis.
      if (!jotai.get(tabsAtom).some((tab) => tab.value === tabId && tab.type === "play")) return;
      if (tabId && jotai.get(gameStateFamily(tabId)) === "gameOver") {
        // Every position is evaluated by the analysis engine, whatever was used in the game.
        store.getState().clearMainlineScores();
        jotai.set(engineBestFamily(tabId), {});
        jotai.set(analysedByFamily(tabId), null);
        jotai.set(preAnalysisStoppedFamily(tabId), false);
        jotai.set(preAnalysisRequestedFamily(tabId), true);
      }
      setTabs((prev) =>
        prev.map((tab) =>
          tab.value === tabId && tab.type === "play" ? { ...tab, type: "analysis" } : tab,
        ),
      );
    },
    [jotai, setTabs, store],
  );

  const [reviewPending, setReviewPending] = useState(false);

  /** Call as the game ends: opens the review by itself if you lost (Settings → Engine Defaults). */
  const reviewLoss = useEffectEvent((result: GameResult, moves: unknown[]) => {
    if (!activeTab || !isPlayerVsEngine || !jotai.get(reviewLossesAtom)) return;
    const isLoss = shouldReviewLoss({
      result,
      player: players.white.type === "human" ? "white" : "black",
      firstTurn: positionFromFen(root.fen)[0]?.turn ?? "white",
      startPly: jotai.get(gameStartPlyFamily(activeTab)),
      plies: moves.length,
    });
    if (!isLoss) return;
    setReviewPending(true);
    // Not cancelled by looking at another tab: the review is then ready on coming back.
    setTimeout(() => {
      setReviewPending(false);
      // A new game may have been started in the meantime.
      if (jotai.get(gameStateFamily(activeTab)) === "gameOver") openAnalysis(activeTab);
    }, REVIEW_DELAY_MS);
  });

  const [pos, error] = useMemo(() => {
    let node = root;
    while (node.children.length > 0) {
      node = node.children[0];
    }
    return positionFromFen(node.fen);
  }, [root]);

  useEffect(() => {
    if (gameState !== "playing" || !isHumanVsHuman || !autoFlipBoard || !pos) return;

    const { headers, setHeaders } = store.getState();
    if (headers.orientation !== pos.turn) {
      setHeaders({ ...headers, orientation: pos.turn });
    }
  }, [gameState, isHumanVsHuman, autoFlipBoard, pos, headers.orientation, store]);

  function toPlayerConfig(settings: OpponentSettings): PlayerConfig {
    if (settings.type === "human") {
      return {
        type: "human",
        name: settings.name ?? "Player",
      };
    }
    return {
      type: "engine",
      name: settings.engine?.name ?? "Engine",
      path: settings.engine?.path ?? "",
      options: (settings.engineSettings ?? settings.engine?.settings ?? [])
        .filter((s) => s.name !== "MultiPV")
        .map((s) => ({
          name: s.name,
          value: s.value?.toString() ?? "",
        })),
      // With a clock the engine manages its own time, but a node budget still caps it.
      go: settings.timeControl ? (settings.go?.t === "Nodes" ? settings.go : null) : settings.go,
    };
  }

  function getTreeMoves(): string[] {
    const moves: string[] = [];
    let node = root;
    while (node.children.length > 0) {
      node = node.children[0];
      if (node.move) {
        moves.push(makeUci(node.move));
      }
    }
    return moves;
  }

  async function requestHint() {
    if (!hintEngine) return;
    const moves = getTreeMoves();
    hintRequestRef.current = { fen: root.fen, moves };
    setHint(null);
    setHintLoading(true);
    const extraOptions = (hintEngine.settings ?? [])
      .filter((s) => s.name !== "MultiPV")
      .map((s) => ({ name: s.name, value: s.value?.toString() ?? "" }));
    extraOptions.push({ name: "MultiPV", value: "1" });
    // Like the analysis panel, the first call stays pending while the engine
    // process lives; results arrive as best-moves events.
    commands
      .getBestMoves(
        hintEngine.id,
        hintEngine.path,
        hintTab,
        { t: "Nodes", c: hintDefault.nodes },
        { fen: root.fen, moves, extraOptions },
      )
      .then((r) => {
        if (r.status === "error") {
          console.error("Hint failed:", r.error);
          setHintLoading(false);
        }
      });
  }

  async function startGame() {
    const playerSettings = getPlayers();
    setPlayers(playerSettings);

    const boardOrientation =
      playerSettings.black.type === "human" && playerSettings.white.type === "engine"
        ? "black"
        : "white";

    const newGameId = `${activeTab}-game`;
    setGameId(newGameId);

    const initialMoves = getTreeMoves();

    const config: GameConfig = {
      white: toPlayerConfig(playerSettings.white),
      black: toPlayerConfig(playerSettings.black),
      whiteTimeControl: playerSettings.white.timeControl
        ? {
            initialTime: playerSettings.white.timeControl.seconds,
            increment: playerSettings.white.timeControl.increment ?? 0,
          }
        : null,
      blackTimeControl: playerSettings.black.timeControl
        ? {
            initialTime: playerSettings.black.timeControl.seconds,
            increment: playerSettings.black.timeControl.increment ?? 0,
          }
        : null,
      initialFen: root.fen === INITIAL_FEN ? null : root.fen,
      initialMoves,
      openingBook:
        openingBookEnabled && openingBookPath
          ? { path: openingBookPath, maxPly: Math.max(1, openingBookMaxPly) }
          : null,
    } as GameConfig;

    try {
      const result = await commands.startGame(newGameId, config);
      const state = unwrap(result);
      if (activeTab) jotai.set(gameStartPlyFamily(activeTab), state.moves.length);
      for (const p of [player1Settings, player2Settings]) {
        if (p.type !== "engine" || !p.engine) continue;
        jotai.set(lastOpponentAtom, {
          engineId: p.engine.id,
          go: p.go,
          settings: p.engineSettings,
        });
      }

      setWhiteTime(state.whiteTime !== null ? Number(state.whiteTime) : null);
      setBlackTime(state.blackTime !== null ? Number(state.blackTime) : null);

      setGameState("playing");
      setHintsUsed({ white: 0, black: 0 });
      setHint(null);
      setEvalScore(null);

      setFen(state.initialFen);
      for (const move of mapBackendMoves(state.moves)) {
        const parsed = parseUci(move.uci);
        if (parsed) {
          appendMove({
            payload: parsed,
            clock: move.clock ?? undefined,
          });
        }
      }

      const now = new Date();
      const dateStr = now.toISOString().slice(0, 10).replace(/-/g, ".");
      const timeStr = now.toISOString().slice(11, 19);

      const whiteIsEngine = playerSettings.white.type === "engine";
      const blackIsEngine = playerSettings.black.type === "engine";
      let eventStr = "Casual Game";
      if (whiteIsEngine && blackIsEngine) {
        eventStr = "Engine Match";
      } else if (whiteIsEngine || blackIsEngine) {
        eventStr = "Player vs Engine";
      } else {
        eventStr = "Player Match";
      }

      const formatTimeControl = (settings: OpponentSettings): string => {
        if (!settings.timeControl) return "-";
        const seconds = settings.timeControl.seconds / 1000;
        const increment = (settings.timeControl.increment ?? 0) / 1000;
        return increment ? `${seconds}+${increment}` : `${seconds}`;
      };

      const whiteTimeControl = formatTimeControl(playerSettings.white);
      const blackTimeControl = formatTimeControl(playerSettings.black);
      const sameTimeControl = whiteTimeControl === blackTimeControl;

      const newHeaders: Partial<GameHeaders> = {
        white: state.whitePlayer,
        black: state.blackPlayer,
        event: eventStr,
        site: "KydnoChess",
        date: dateStr,
        time: timeStr,
        time_control: undefined,
        orientation: boardOrientation,
      };

      if (sameTimeControl) {
        if (whiteTimeControl !== "-") {
          newHeaders.time_control = whiteTimeControl;
        }
      } else {
        newHeaders.white_time_control = whiteTimeControl;
        newHeaders.black_time_control = blackTimeControl;
      }

      if (playerSettings.white.type === "engine") {
        newHeaders.white_elo = playerSettings.white.engine?.elo ?? undefined;
      }

      if (playerSettings.black.type === "engine") {
        newHeaders.black_elo = playerSettings.black.engine?.elo ?? undefined;
      }

      setHeaders({
        ...headers,
        ...newHeaders,
        fen: state.initialFen,
      });

      setTabs((prev) =>
        prev.map((tab) =>
          tab.value === activeTab
            ? { ...tab, name: `${state.whitePlayer} vs. ${state.blackPlayer}` }
            : tab,
        ),
      );
    } catch (err) {
      console.error("Failed to start game:", err);
    }
  }

  const handleHumanMove = useCallback(
    async (uci: string) => {
      if (!gameId || gameState !== "playing") return;
      try {
        await commands.makeGameMove(gameId, uci);
      } catch (err) {
        console.error("Failed to make move:", err);
      }
    },
    [gameId, gameState],
  );

  const pendingMovesRef = useRef<{ uci: string; clock: number | null }[] | null>(null);
  const pendingTimesRef = useRef<{
    white: number | null;
    black: number | null;
  } | null>(null);
  const throttleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const THROTTLE_MS = 150;

  const syncTreeWithMovesRef = useRef(syncTreeWithMoves);
  syncTreeWithMovesRef.current = syncTreeWithMoves;

  const applyPendingUpdates = useCallback(() => {
    if (pendingMovesRef.current) {
      syncTreeWithMovesRef.current(pendingMovesRef.current);
      pendingMovesRef.current = null;
    }
    if (pendingTimesRef.current) {
      setWhiteTime(pendingTimesRef.current.white);
      setBlackTime(pendingTimesRef.current.black);
      pendingTimesRef.current = null;
    }
    throttleTimerRef.current = null;

    setTimeout(() => {
      cgRef.current?.playPremove();
    }, 0);
  }, []);

  const scheduleUpdate = useCallback(() => {
    if (!throttleTimerRef.current) {
      throttleTimerRef.current = setTimeout(applyPendingUpdates, THROTTLE_MS);
    }
  }, [applyPendingUpdates]);

  const onTakeBack = useCallback(async () => {
    if (!gameId || gameState !== "playing") return;
    const result = await commands.takeBackGameMove(gameId, null);
  }, [gameId, gameState]);

  useEffect(() => {
    if (gameState !== "playing" || !gameId) return;

    const currentGameId = gameId;

    const unlistenMove = events.gameMoveEvent.listen(({ payload }) => {
      if (payload.gameId !== currentGameId) return;

      pendingMovesRef.current = mapBackendMoves(payload.moves);
      pendingTimesRef.current = {
        white: payload.whiteTime !== null ? Number(payload.whiteTime) : null,
        black: payload.blackTime !== null ? Number(payload.blackTime) : null,
      };
      scheduleUpdate();
    });

    const unlistenClock = events.clockUpdateEvent.listen(({ payload }) => {
      if (payload.gameId !== currentGameId) return;
      setWhiteTime(payload.whiteTime !== null ? Number(payload.whiteTime) : null);
      setBlackTime(payload.blackTime !== null ? Number(payload.blackTime) : null);
    });

    const unlistenGameOver = events.gameOverEvent.listen(({ payload }) => {
      if (payload.gameId !== currentGameId) return;

      if (throttleTimerRef.current) {
        clearTimeout(throttleTimerRef.current);
        throttleTimerRef.current = null;
      }
      pendingMovesRef.current = null;
      pendingTimesRef.current = null;

      syncTreeWithMovesRef.current(mapBackendMoves(payload.moves));

      setGameState("gameOver");
      setResult(gameResultToOutcome(payload.result));
      reviewLoss(payload.result, payload.moves);
    });

    return () => {
      if (throttleTimerRef.current) {
        clearTimeout(throttleTimerRef.current);
        throttleTimerRef.current = null;
      }
      unlistenMove.then((f) => f());
      unlistenClock.then((f) => f());
      unlistenGameOver.then((f) => f());
    };
  }, [gameId, gameState, scheduleUpdate, setGameState, setResult]);

  useEffect(() => {
    if (gameState === "playing" && gameId) {
      commands.getGameState(gameId).then((result) => {
        if (result.status === "ok") {
          const state = result.data;

          syncTreeWithMovesRef.current(mapBackendMoves(state.moves));

          setWhiteTime(state.whiteTime !== null ? Number(state.whiteTime) : null);
          setBlackTime(state.blackTime !== null ? Number(state.blackTime) : null);

          if (state.status !== "playing") {
            setGameState("gameOver");
            if (typeof state.status === "object" && "finished" in state.status) {
              setResult(gameResultToOutcome(state.status.finished.result));
              reviewLoss(state.status.finished.result, state.moves);
            }
          }
        }
      });
    }
  }, [gameId, gameState, setGameState, setResult]);

  const currentKey = `${root.fen}|${getTreeMoves().join(",")}`;

  // Re-evaluate whenever the game position changes.
  const gameMovesKey = getTreeMoves().join(",");
  useEffect(() => {
    const active =
      showEvalBar && !!evalEngine && (gameState === "playing" || gameState === "gameOver");
    if (!active || !evalEngine) {
      evalRequestRef.current = null;
      void commands.killEngines(evalTab);
      return;
    }
    if (gameState !== "playing") {
      // Game over: keep the last score on screen but stop thinking.
      void commands.stopEngine(evalEngine.id, evalTab);
      return;
    }
    const moves = gameMovesKey ? gameMovesKey.split(",") : [];
    evalRequestRef.current = { fen: root.fen, moves };
    const extraOptions = (evalEngine.settings ?? [])
      .filter((o) => o.name !== "MultiPV")
      .map((o) => ({ name: o.name, value: o.value?.toString() ?? "" }));
    extraOptions.push({ name: "MultiPV", value: "1" });
    void commands.getBestMoves(
      evalEngine.id,
      evalEngine.path,
      evalTab,
      { t: "Nodes", c: evalBarDefault.nodes },
      { fen: root.fen, moves, extraOptions },
    );
  }, [showEvalBar, evalEngine, gameState, gameMovesKey, root.fen, evalTab, evalBarDefault.nodes]);

  // Hint allowance (set per human player in the game setup).
  const sideToMove = pos?.turn ?? "white";
  const mover = players[sideToMove];
  const limitOf = (p: OpponentSettings) => (p.type === "human" ? (p.hintLimit ?? null) : 0);
  const moverLimit = limitOf(mover);
  const hintsLeft = moverLimit == null ? null : Math.max(0, moverLimit - hintsUsed[sideToMove]);
  const anyHintsAllowed = [players.white, players.black].some(
    (p) => p.type === "human" && limitOf(p) !== 0,
  );
  const hintShownHere = hint?.key === currentKey;
  const hintBlockedReason = !hintEngine
    ? "Choose a default hint engine in Settings → Engine Defaults"
    : mover.type !== "human"
      ? "Wait for your turn"
      : hintsLeft === 0
        ? "No hints left this game"
        : null;

  function takeHint() {
    if (hintBlockedReason || hintShownHere || hintLoading) return;
    setHintsUsed((prev) => ({ ...prev, [sideToMove]: prev[sideToMove] + 1 }));
    void requestHint();
  }
  const hintShapes: DrawShape[] = [];
  if (hint && hint.key === currentKey && gameState === "playing") {
    const m = parseUci(hint.uci);
    if (m && "from" in m) {
      hintShapes.push({
        orig: makeSquare(m.from),
        dest: makeSquare(m.to),
        brush: "green",
      });
    }
  }

  const movable = useMemo(() => {
    if (players.white.type === "human" && players.black.type === "human") {
      return "turn";
    }
    if (players.white.type === "human") {
      return "white";
    }
    if (players.black.type === "human") {
      return "black";
    }
    return "none";
  }, [players]);

  const [sameTimeControl, setSameTimeControl] = useAtom(gameSameTimeControlAtom);

  const onePlayerIsEngine = players.white.type !== players.black.type;
  const isEngineVsEngine = players.white.type === "engine" && players.black.type === "engine";

  function getResignationLosingColor(): "white" | "black" {
    if (isPlayerVsEngine) {
      return players.white.type === "human" ? "white" : "black";
    }
    return pos?.turn === "white" ? "white" : "black";
  }

  async function handleAbort() {
    if (!gameId) return;
    await commands.abortGame(gameId);
    setGameState("gameOver");
    setResult("*");
  }

  async function handleResign() {
    if (!gameId) return;
    const losingColor = getResignationLosingColor();
    await commands.resignGame(gameId, losingColor);
  }

  async function handleNewGame() {
    setHintsUsed({ white: 0, black: 0 });
    setHint(null);
    setGameId(null);
    setGameState("settingUp");
    setWhiteTime(null);
    setBlackTime(null);
    resetTree();
  }

  async function handleSelectOpeningBook() {
    const selected = await open({
      multiple: false,
      filters: [
        {
          name: "Opening Book",
          extensions: ["pgn", "epd", "bin", "zip"],
        },
      ],
    });

    if (typeof selected === "string") {
      setOpeningBookPath(selected);
    }
  }

  return (
    <>
      <Portal target="#left" style={{ height: "100%" }}>
        <Board
          editingMode={gameState === "settingUp" && editingMode}
          viewOnly={gameState !== "playing" && !editingMode}
          disableVariations
          boardRef={boardRef}
          movable={gameState === "settingUp" && editingMode ? "none" : movable}
          whiteTime={gameState === "playing" ? (whiteTime ?? undefined) : undefined}
          blackTime={gameState === "playing" ? (blackTime ?? undefined) : undefined}
          onMove={handleHumanMove}
          selectedPiece={selectedPiece}
          cgRef={cgRef}
          enablePremoves={isPlayerVsEngine && gameState === "playing"}
          extraShapes={hintShapes}
          gameEval={showEvalBar && evalEngine && gameState !== "settingUp" ? evalScore : "hidden"}
          gameEvalStale={
            gameState === "playing" && evalScore !== null && evalScoreMoves !== gameMovesKey
          }
        />
      </Portal>
      <Portal target="#topRight" style={{ height: "100%", overflow: "hidden" }}>
        <Paper withBorder shadow="sm" p="md" h="100%">
          {logsOpened ? (
            <EngineLogsView
              logs={engineLogs}
              onRefresh={fetchEngineLogs}
              additionalControls={
                <>
                  {players.white.type === "engine" && players.black.type === "engine" ? (
                    <SegmentedControl
                      value={logsColor}
                      onChange={(value) => setLogsColor(value as "white" | "black")}
                      data={[
                        { value: "white", label: "White" },
                        { value: "black", label: "Black" },
                      ]}
                    />
                  ) : (
                    <div />
                  )}
                  <ActionIcon flex={0} onClick={() => toggleLogsOpened()}>
                    <IconX size="1.2rem" />
                  </ActionIcon>
                </>
              }
            />
          ) : (
            <>
              {gameState === "settingUp" && (
                <Stack h="100%" gap={0}>
                  <ScrollArea style={{ flex: 1 }} offsetScrollbars>
                    <Stack>
                      <Group>
                        <Text flex={1} ta="center" fz="lg" fw="bold">
                          {match(inputColor)
                            .with("white", () => "White")
                            .with("random", () => "Random")
                            .with("black", () => "Black")
                            .exhaustive()}
                        </Text>
                        <ActionIcon onClick={cycleColor}>
                          <IconArrowsExchange />
                        </ActionIcon>
                        <Text flex={1} ta="center" fz="lg" fw="bold">
                          {match(inputColor)
                            .with("white", () => "Black")
                            .with("random", () => "Random")
                            .with("black", () => "White")
                            .exhaustive()}
                        </Text>
                      </Group>
                      <Box flex={1}>
                        <Group style={{ alignItems: "start" }}>
                          <OpponentForm
                            sameTimeControl={sameTimeControl}
                            opponent={player1Settings}
                            setOpponent={setPlayer1Settings}
                            setOtherOpponent={setPlayer2Settings}
                          />
                          <Divider orientation="vertical" />
                          <OpponentForm
                            sameTimeControl={sameTimeControl}
                            opponent={player2Settings}
                            setOpponent={setPlayer2Settings}
                            setOtherOpponent={setPlayer1Settings}
                          />
                        </Group>
                      </Box>

                      <Paper withBorder p="sm">
                        <Stack>
                          <Checkbox
                            label={t("Board.Opponent.SameTimeControl")}
                            checked={sameTimeControl}
                            onChange={(e) => {
                              const checked = e.target.checked;
                              setSameTimeControl(checked);
                              if (checked) {
                                setPlayer2Settings((prev) => ({
                                  ...prev,
                                  timeControl: player1Settings.timeControl,
                                  timeUnit: player1Settings.timeUnit,
                                  incrementUnit: player1Settings.incrementUnit,
                                }));
                              }
                            }}
                          />

                          <Divider variant="dashed" />

                          <Checkbox
                            label={t("Board.Opponent.EnableOpeningBook")}
                            checked={openingBookEnabled}
                            onChange={(e) => setOpeningBookEnabled(e.currentTarget.checked)}
                          />

                          {openingBookEnabled && (
                            <>
                              <FileInput
                                label="Opening book (.pgn/.epd/.bin/.zip)"
                                description={t("Import.PGN.ClickToSelect")}
                                filename={openingBookPath}
                                onClick={handleSelectOpeningBook}
                              />
                              {openingBookPath?.includes(".bin") && (
                                <NumberInput
                                  label="Polyglot max plies"
                                  description="Maximum number of plies from the starting position that the opening book will be used for."
                                  min={1}
                                  value={openingBookMaxPly}
                                  onChange={(value) => {
                                    if (typeof value === "number" && Number.isFinite(value)) {
                                      setOpeningBookMaxPly(Math.max(1, Math.trunc(value)));
                                    }
                                  }}
                                />
                              )}
                            </>
                          )}

                          <Divider variant="dashed" />

                          <Checkbox
                            label="Show eval bar"
                            description={
                              evalEngine
                                ? `Live evaluation by ${evalEngine.name} (${evalBarDefault.nodes.toLocaleString()} nodes)`
                                : "Choose a default eval bar engine in Settings → Engine Defaults"
                            }
                            checked={showEvalBar}
                            onChange={(e) => setShowEvalBar(e.currentTarget.checked)}
                          />
                        </Stack>
                      </Paper>
                    </Stack>
                  </ScrollArea>

                  <Divider pb="sm" />
                  <Button onClick={startGame} fullWidth variant="light" disabled={error !== null}>
                    {t("Board.Opponent.StartGame")}
                  </Button>
                </Stack>
              )}
              {(gameState === "playing" || gameState === "gameOver") && (
                <Stack h="100%">
                  <Box flex={1}>
                    <GameInfo headers={headers} />
                  </Box>
                  <Group grow>
                    {gameState === "playing" && (
                      <Button
                        variant="default"
                        color="red"
                        onClick={isEngineVsEngine ? handleAbort : handleResign}
                        leftSection={<IconX />}
                      >
                        {isEngineVsEngine ? "Abort" : "Resign"}
                      </Button>
                    )}
                    {gameState === "gameOver" && (
                      <Button variant="default" onClick={handleNewGame} leftSection={<IconPlus />}>
                        New Game
                      </Button>
                    )}
                    {gameState === "playing" && !isEngineVsEngine && anyHintsAllowed && (
                      <Tooltip label={hintBlockedReason} disabled={!hintBlockedReason}>
                        <Button
                          variant="default"
                          onClick={takeHint}
                          loading={hintLoading}
                          disabled={!!hintBlockedReason}
                          leftSection={<IconBulb />}
                        >
                          {hintsLeft == null ? "Hint" : `Hint (${hintsLeft})`}
                        </Button>
                      </Tooltip>
                    )}
                    <Button
                      variant="default"
                      onClick={() => openAnalysis(activeTab)}
                      leftSection={<IconZoomCheck />}
                    >
                      {reviewPending && gameState === "gameOver" ? "Opening review…" : "Analyze"}
                    </Button>
                  </Group>
                </Stack>
              )}
            </>
          )}
        </Paper>
      </Portal>
      <Portal target="#bottomRight" style={{ height: "100%" }}>
        {gameState === "settingUp" && editingMode ? (
          <EditingCard
            boardRef={boardRef}
            setEditingMode={toggleEditingMode}
            selectedPiece={selectedPiece}
            setSelectedPiece={setSelectedPiece}
          />
        ) : (
          <Stack h="100%" gap="xs">
            <GameNotation
              topBar
              controls={
                <BoardControls
                  editingMode={gameState === "settingUp" && editingMode}
                  toggleEditingMode={toggleEditingMode}
                  dirty={false}
                  canTakeBack={onePlayerIsEngine}
                  onTakeBack={onTakeBack}
                  disableVariations
                  allowEditing={gameState === "settingUp"}
                />
              }
            />
            <MoveControls />
          </Stack>
        )}
      </Portal>
    </>
  );
}

export default BoardGame;
