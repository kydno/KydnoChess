import {
  Alert,
  Button,
  Center,
  Group,
  Loader,
  Modal,
  Progress,
  Select,
  Slider,
  Stack,
  Text,
  TextInput,
} from "@mantine/core";
import { useDebouncedValue } from "@mantine/hooks";
import { resolve } from "@tauri-apps/api/path";
import { exists } from "@tauri-apps/plugin-fs";
import { useNavigate } from "@tanstack/react-router";
import { useAtomValue } from "jotai";
import { useEffect, useState } from "react";
import useSWR from "swr";
import useSWRImmutable from "swr/immutable";
import { commands, type PuzzleGenerationEstimate } from "@/bindings";
import { useMyNames } from "@/components/databases/useMyNames";
import { engineSelectOptions } from "@/components/engines/engineSelectOptions";
import PlayerSelect from "@/components/puzzles/PlayerSelect";
import { enginesAtom, referenceDbAtom } from "@/state/atoms";
import { engineDefaultsAtom } from "@/state/engineDefaults";
import { getDatabases, query_games, query_players, type SuccessDatabaseInfo } from "@/utils/db";
import { getPuzzlesDir } from "@/utils/directories";
import { isStockfishEngine, type LocalEngine } from "@/utils/engines";
import { formatNumber } from "@/utils/format";
import {
  canMakePuzzles,
  databaseOwner,
  DEFAULT_PUZZLE_COUNT,
  DEFAULT_PUZZLE_NODES,
  estimateSeconds,
  expectedPuzzles,
  finishTime,
  likelyPlayer,
  nodesHint,
  nodesToSlider,
  playersByGames,
  playersLabel,
  puzzleCountStep,
  puzzleSetFileName,
  roughDuration,
  sliderToNodes,
} from "@/utils/generatePuzzles";
import {
  claimPuzzleRunDelivery,
  dismissPuzzleRun,
  type PuzzleRun,
  puzzleErrorText,
  puzzleRunAtom,
  puzzleRunSummary,
  startPuzzleRun,
  stopPuzzleRun,
} from "@/utils/puzzleGenerationRun";

/** The last stop of the "how many" slider. */
const AS_MANY = "As many as possible";
/** Recent games looked at to work out whose database it is. */
const SAMPLE_GAMES = 200;

const NODE_MARKS = [
  { value: nodesToSlider(10_000), label: "10k" },
  { value: nodesToSlider(100_000), label: "100k" },
  { value: nodesToSlider(1_000_000), label: "1M" },
  { value: 670, label: "5M" },
];

const count = (n: number, unit: string) => `${formatNumber(n)} ${unit}${n === 1 ? "" : "s"}`;

/** Setup window for making a puzzle set from your own games. */
export default function GeneratePuzzles({
  opened,
  onClose,
  onCreated,
}: {
  opened: boolean;
  onClose: () => void;
  /** Called with the new set's file path once it has been created. */
  onCreated: (path: string) => void;
}) {
  const run = useAtomValue(puzzleRunAtom);
  // Keeps engines.json loaded, so opening the window doesn't flash "no engine".
  useAtomValue(enginesAtom);

  // Runs also finish while the window is closed or this page isn't showing.
  useEffect(() => {
    if (run?.state !== "finished" || run.delivered) return;
    if (!run.status?.puzzlesFound || !claimPuzzleRunDelivery(run.id)) return;
    void exists(run.output)
      .catch(() => false)
      .then((created) => {
        if (created) onCreated(run.output);
      });
  }, [run, onCreated]);

  return (
    <Modal
      opened={opened}
      onClose={onClose}
      title="Puzzles from your own games"
      // Only once the window is gone, so its content doesn't change while it fades.
      onExitTransitionEnd={dismissPuzzleRun}
    >
      {!run ? (
        <Setup onClose={onClose} />
      ) : run.state === "running" ? (
        <RunProgress run={run} />
      ) : (
        <RunResult run={run} onClose={onClose} />
      )}
    </Modal>
  );
}

function RunProgress({ run }: { run: PuzzleRun }) {
  const { status } = run;
  // A run ends when it has enough puzzles or has seen every position.
  const progress = status
    ? Math.min(
        100,
        100 *
          Math.max(
            status.positionsTotal > 0 ? status.positionsDone / status.positionsTotal : 0,
            run.target ? status.puzzlesFound / run.target : 0,
          ),
      )
    : 0;

  let timeLeft = "Starting…";
  if (run.stopping) timeLeft = "Stopping…";
  else if (status?.secondsLeft != null) {
    timeLeft = `About ${roughDuration(status.secondsLeft)} left`;
  } else if (status) timeLeft = "Working out the time left…";

  return (
    <Stack gap="sm">
      <Group justify="space-between" gap="xs">
        <Text fw={500}>{count(status?.puzzlesFound ?? 0, "puzzle")} found</Text>
        <Text size="sm" c="dimmed">
          {timeLeft}
        </Text>
      </Group>
      <Progress value={progress} animated size="lg" aria-label="Progress" />
      {!!status?.positionsTotal && (
        <Text size="sm" c="dimmed">
          {formatNumber(status.positionsDone)} of {count(status.positionsTotal, "position")} checked
        </Text>
      )}
      <Text size="sm" c="dimmed">
        You can close this window. "{run.name}" keeps going in the background.
      </Text>
      <Group justify="flex-end">
        <Button variant="default" loading={run.stopping} onClick={() => void stopPuzzleRun(run.id)}>
          Stop and keep puzzles
        </Button>
      </Group>
    </Stack>
  );
}

function RunResult({ run, onClose }: { run: PuzzleRun; onClose: () => void }) {
  const summary = puzzleRunSummary(run);
  const succeeded = run.state === "finished" && !!run.status?.puzzlesFound;
  return (
    <Stack>
      <Alert color={summary.color} title={summary.title}>
        {summary.message}
      </Alert>
      <Group justify="flex-end">
        {succeeded ? (
          <>
            <Button variant="default" onClick={dismissPuzzleRun}>
              Make more
            </Button>
            <Button onClick={onClose}>Done</Button>
          </>
        ) : (
          <Button onClick={dismissPuzzleRun}>Back to setup</Button>
        )}
      </Group>
    </Stack>
  );
}

/** What has to be there first, with the way to get it. */
function Missing({
  title,
  message,
  action,
  onAction,
}: {
  title: string;
  message: string;
  action: string;
  onAction: () => void;
}) {
  return (
    <Alert title={title}>
      <Stack gap="sm" align="flex-start">
        <Text size="sm">{message}</Text>
        <Button size="xs" onClick={onAction}>
          {action}
        </Button>
      </Stack>
    </Alert>
  );
}

function Setup({ onClose }: { onClose: () => void }) {
  const navigate = useNavigate();
  const engines = useAtomValue(enginesAtom);
  const {
    data: databases,
    error,
    mutate: reloadDatabases,
  } = useSWR("databases", () => getDatabases());

  if (error && !databases) {
    return (
      <Alert color="red" title="Couldn't read your game databases">
        <Stack gap="sm" align="flex-start">
          <Text size="sm">{puzzleErrorText(error)}</Text>
          <Button size="xs" variant="default" onClick={() => void reloadDatabases()}>
            Try again
          </Button>
        </Stack>
      </Alert>
    );
  }
  if (!databases || !engines) {
    return (
      <Center py="xl">
        <Loader />
      </Center>
    );
  }

  const usable = databases.filter(
    (db): db is SuccessDatabaseInfo => db.type === "success" && db.game_count > 0,
  );
  const localEngines = engines.filter((e): e is LocalEngine => e.type === "local");
  const suitable = localEngines.filter(canMakePuzzles);

  if (usable.length === 0 || suitable.length === 0) {
    return (
      <Stack>
        {usable.length === 0 && (
          <Missing
            title="No games yet"
            message={
              databases.some((db) => db.type === "legacy")
                ? "Your game database needs converting first. Open it under Databases."
                : "Import your games, or connect your Chess.com or Lichess account, and their puzzles can be made here."
            }
            action="Open databases"
            onAction={() => {
              onClose();
              void navigate({ to: "/files", search: { filter: "databases" } });
            }}
          />
        )}
        {suitable.length === 0 && (
          <Missing
            title="Stockfish isn't installed"
            message={
              localEngines.length > 0
                ? "Lc0 and Maia search too few positions for this. Install Stockfish to make puzzles."
                : "An engine finds the puzzles in your games. Install Stockfish to get started."
            }
            action="Open engines"
            onAction={() => {
              onClose();
              void navigate({ to: "/files", search: { filter: "engines" } });
            }}
          />
        )}
      </Stack>
    );
  }

  return <SetupForm databases={usable} engines={suitable} />;
}

/** The database's own spelling of a player's name, or null if they don't play in it. */
async function findPlayer(file: string, name: string): Promise<string | null> {
  const players = await query_players(file, {
    name,
    options: { page: 1, pageSize: 25, skipCount: true, sort: "name", direction: "asc" },
  });
  return players.data.find((p) => p.name?.toLowerCase() === name.toLowerCase())?.name ?? null;
}

/** The database's most active players, and whose games it most likely holds. */
async function loadPlayers(
  db: SuccessDatabaseInfo,
  myNames: string[],
): Promise<{ names: string[]; likely: string | null }> {
  const sample = await query_games(db.file, {
    options: { page: 1, pageSize: SAMPLE_GAMES, skipCount: true, sort: "id", direction: "desc" },
  });
  const ranked = playersByGames(sample.data);
  const owner = databaseOwner(db.title, db.filename);
  let likely = owner ? await findPlayer(db.file, owner) : null;
  for (const name of likely ? [] : myNames) {
    likely = await findPlayer(db.file, name);
    if (likely) break;
  }
  likely ??= likelyPlayer(ranked, sample.data.length, new Set(myNames));
  return { names: ranked.slice(0, 20).map((p) => p.name), likely };
}

async function puzzleSetPath(fileName: string): Promise<string> {
  return resolve(await getPuzzlesDir(), `${fileName}.duckdb`);
}

function SetupForm({
  databases,
  engines,
}: {
  databases: SuccessDatabaseInfo[];
  engines: LocalEngine[];
}) {
  const referenceDb = useAtomValue(referenceDbAtom);
  const analysisEngineId = useAtomValue(engineDefaultsAtom).analysis.engineId;
  const myNames = [...useMyNames()].sort();

  // Each choice is null until made, so the defaults can follow what's loaded.
  const [chosenDb, setChosenDb] = useState<string | null>(null);
  const [chosenPlayers, setChosenPlayers] = useState<string[] | null>(null);
  const [chosenEngine, setChosenEngine] = useState<string | null>(null);
  const [chosenCount, setChosenCount] = useState<number | null>(null);
  const [chosenName, setChosenName] = useState<string | null>(null);
  const [nodes, setNodes] = useState(DEFAULT_PUZZLE_NODES);
  const [startError, setStartError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  // Your own account's games first, then the reference database.
  const db =
    databases.find((d) => d.file === chosenDb) ??
    databases.find((d) =>
      myNames.includes(databaseOwner(d.title, d.filename)?.toLowerCase() ?? ""),
    ) ??
    databases.find((d) => d.file === referenceDb) ??
    databases[0];
  const engine =
    engines.find((e) => e.id === chosenEngine) ??
    engines.find(isStockfishEngine) ??
    engines.find((e) => e.id === analysisEngineId) ??
    engines[0];

  const { data: players, isLoading: playersLoading } = useSWRImmutable(
    ["puzzle-players", db.file, db.game_count, myNames.join("\n")],
    () => loadPlayers(db, myNames),
    { shouldRetryOnError: false },
  );
  // Empty for everyone.
  const picked = chosenPlayers ?? (players?.likely ? [players.likely] : []);
  const pickedKey = [...picked].sort().join("\n");
  // Several are picked one click at a time; only time the engine once that's over.
  const [settledKey] = useDebouncedValue(pickedKey, 600);
  const picking = picked.length > 1 && pickedKey !== settledKey;

  const defaultName = playersLoading
    ? ""
    : picked.length > 0
      ? playersLabel(picked)
      : `${db.title} puzzles`;
  const name = chosenName ?? defaultName;
  const fileName = puzzleSetFileName(name);
  const [checkedName] = useDebouncedValue(fileName, 200);
  const { data: alreadyExists } = useSWR(
    checkedName ? ["puzzle-set-exists", checkedName] : null,
    async () => exists(await puzzleSetPath(checkedName)),
  );
  const nameTaken = alreadyExists === true && checkedName === fileName;
  // Mixing your games into the downloaded set couldn't be undone.
  const isLichessSet = nameTaken && /^lichess/i.test(fileName);
  let nameError: string | null = null;
  if (chosenName !== null && !fileName) nameError = "Enter a name";
  else if (isLichessSet) nameError = "That's a Lichess set. Pick another name.";

  // Tries out some of the games (up to 7 s), so once per choice; dragging only does arithmetic.
  const {
    data: estimate,
    error: estimateError,
    isValidating: estimating,
    mutate: retryEstimate,
  } = useSWRImmutable<PuzzleGenerationEstimate, unknown>(
    playersLoading || picking
      ? null
      : ["puzzle-estimate", db.file, db.game_count, pickedKey, engine.path],
    async () => {
      const result = await commands.estimatePuzzleGeneration({
        database: db.file,
        players: picked,
        engine: engine.path,
        nodes: DEFAULT_PUZZLE_NODES,
        maxPuzzles: DEFAULT_PUZZLE_COUNT,
        output: await puzzleSetPath(fileName || "puzzles"),
      });
      if (result.status === "error") throw result.error;
      return result.data;
    },
    { shouldRetryOnError: false },
  );

  const maxPuzzles = estimate ? expectedPuzzles(estimate) : 0;
  const step = puzzleCountStep(maxPuzzles);
  const puzzles = Math.min(Math.max(chosenCount ?? DEFAULT_PUZZLE_COUNT, 1), maxPuzzles);
  // `maxPuzzles` is a careful guess, so the end of the slider means no limit at all.
  const asManyAsPossible = puzzles === maxPuzzles;
  const seconds = estimate
    ? estimateSeconds(estimate, nodes, asManyAsPossible ? Infinity : puzzles)
    : null;
  const finish = seconds === null ? null : finishTime(seconds);

  async function start() {
    setStarting(true);
    setStartError(null);
    try {
      startPuzzleRun(fileName, {
        database: db.file,
        players: picked,
        engine: engine.path,
        nodes,
        maxPuzzles: asManyAsPossible ? null : puzzles,
        output: await puzzleSetPath(fileName),
      });
    } catch (e) {
      setStartError(puzzleErrorText(e));
      setStarting(false);
    }
  }

  let yieldText = "Counting your games…";
  if (estimate) {
    yieldText = `${count(estimate.games, "game")}, ${count(estimate.positions, "move")}, ${
      maxPuzzles > 1
        ? `likely ${formatNumber(maxPuzzles)} or more puzzles`
        : maxPuzzles === 1
          ? "maybe a puzzle or two"
          : "too few to make puzzles from"
    }`;
  } else if (estimateError && !estimating) yieldText = count(db.game_count, "game");

  return (
    <Stack gap="md">
      <Select
        label="Games from"
        allowDeselect={false}
        data={databases.map((d) => ({ value: d.file, label: d.title || d.filename }))}
        value={db.file}
        onChange={(file) => {
          setChosenDb(file);
          setChosenPlayers(null);
        }}
      />
      <PlayerSelect
        key={db.file}
        file={db.file}
        loading={playersLoading}
        common={players?.names ?? []}
        value={picked}
        onChange={setChosenPlayers}
      />
      <Select
        label="Engine"
        allowDeselect={false}
        {...engineSelectOptions(engines)}
        value={engine.id}
        onChange={setChosenEngine}
      />

      <div>
        <Group justify="space-between" gap="xs">
          <Text size="sm" fw={500}>
            How many puzzles
          </Text>
          {maxPuzzles > 0 && (
            <Text size="sm">{asManyAsPossible ? AS_MANY : formatNumber(puzzles)}</Text>
          )}
        </Group>
        <Slider
          my={6}
          min={Math.min(step, maxPuzzles)}
          max={Math.max(maxPuzzles, 1)}
          step={step}
          value={puzzles}
          // Stays at the end when other games are picked.
          onChange={(v) => setChosenCount(v >= maxPuzzles ? Infinity : v)}
          disabled={maxPuzzles <= 1}
          label={(v) => (v >= maxPuzzles ? AS_MANY : formatNumber(v))}
          thumbLabel="How many puzzles"
        />
        <Text size="xs" c="dimmed">
          {yieldText}
        </Text>
      </div>

      <div>
        <Group justify="space-between" gap="xs">
          <Text size="sm" fw={500}>
            {engine.name} nodes per position
          </Text>
          <Text size="sm">{formatNumber(nodes)}</Text>
        </Group>
        <Slider
          mt={6}
          mb="xl"
          min={nodesToSlider(10_000)}
          max={670}
          step={1}
          marks={NODE_MARKS}
          value={nodesToSlider(nodes)}
          scale={sliderToNodes}
          label={(v) => `${formatNumber(v)} nodes`}
          onChange={(v) => setNodes(sliderToNodes(v))}
          thumbLabel="Nodes per position"
        />
        <Text size="xs" c="dimmed">
          {nodesHint(nodes)}
        </Text>
      </div>

      <TextInput
        label="Name of the set"
        value={name}
        onChange={(e) => setChosenName(e.currentTarget.value)}
        // Left empty, it goes back to the suggested name.
        onBlur={() => {
          if (!name.trim()) setChosenName(null);
        }}
        error={nameError}
        description={
          nameTaken && !isLichessSet
            ? "You already have this set. New puzzles will be added to it."
            : undefined
        }
        inputWrapperOrder={["label", "input", "description", "error"]}
      />

      {!!estimateError && !estimating && (
        <Alert color="red" title="Couldn't time the engine">
          <Stack gap="sm" align="flex-start">
            <Text size="sm">{puzzleErrorText(estimateError)}</Text>
            <Button size="xs" variant="default" onClick={() => void retryEstimate()}>
              Try again
            </Button>
          </Stack>
        </Alert>
      )}
      {startError && (
        <Alert color="red" title="Couldn't start">
          {startError}
        </Alert>
      )}

      <Group justify="space-between" gap="sm">
        <div aria-live="polite">
          {estimating || playersLoading || picking ? (
            <Group gap="xs">
              <Loader size="xs" />
              <Text size="sm" c="dimmed">
                Trying out your games…
              </Text>
            </Group>
          ) : (
            seconds !== null &&
            maxPuzzles > 0 && (
              <>
                <Text fw={500}>About {roughDuration(seconds)}</Text>
                {finish && (
                  <Text size="xs" c="dimmed">
                    Done around {finish}
                  </Text>
                )}
              </>
            )
          )}
        </div>
        <Button
          ml="auto"
          loading={starting}
          disabled={!estimate || maxPuzzles === 0 || !fileName || isLichessSet}
          onClick={() => void start()}
        >
          Make puzzles
        </Button>
      </Group>
    </Stack>
  );
}
