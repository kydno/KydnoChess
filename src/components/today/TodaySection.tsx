import {
  Anchor,
  Box,
  Button,
  Card,
  Divider,
  Group,
  Loader,
  SimpleGrid,
  Skeleton,
  Stack,
  Text,
} from "@mantine/core";
import { notifications } from "@mantine/notifications";
import dayjs from "dayjs";
import relativeTime from "dayjs/plugin/relativeTime";
import { useAtomValue, useSetAtom, useStore } from "jotai";
import { useEffect, useMemo, useState } from "react";
import { tabsAtom } from "@/state/atoms";
import {
  lastPracticeAtom,
  practiceCardsAtom,
  reviewedGamesAtom,
  reviewRequestAtom,
  threatAnswersAtom,
  todayStatusAtom,
} from "@/state/today";
import { fetchNewGames, refreshCards, showMistake } from "@/utils/backgroundReview";
import type { MistakeKind } from "@/utils/mistakes";
import { nameOf, sideToMove, startOf } from "@/utils/practice";
import {
  describeMistake,
  type Finding,
  findingHeadline,
  findPattern,
  mistakeTrend,
  pendingBuckets,
  planSession,
  type PracticeCard,
  PRACTICE_LABELS,
  threatsThisWeek,
  type Trend,
  trendCaption,
} from "@/utils/today";
import StartBoard from "./StartBoard";
import classes from "./TodaySection.module.css";

dayjs.extend(relativeTime);

const SHOWN_GAMES = 3;
/** With this many games reviewed, newest first, the finding and the trend are known. */
const GAMES_TO_DECIDE = 20;

/** Home, between the cards and Recent games: one thing to fix, and practice for it. */
export default function TodaySection({ tabId }: { tabId: string }) {
  const store = useStore();
  const reviewed = useAtomValue(reviewedGamesAtom);
  const cards = useAtomValue(practiceCardsAtom);
  const answers = useAtomValue(threatAnswersAtom);
  const lastPractice = useAtomValue(lastPracticeAtom);
  const { syncing, syncFailed, reviewing } = useAtomValue(todayStatusAtom);
  const setTabs = useSetAtom(tabsAtom);

  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const update = () => {
      if (document.visibilityState !== "visible") return;
      setNow(new Date());
      refreshCards(store);
      void fetchNewGames(store).then((fetched) => {
        // A review already running made its list before these games came in.
        if (fetched || store.get(todayStatusAtom).reviewing === null) {
          store.set(reviewRequestAtom, (n) => n + 1);
        }
      });
    };
    update();
    // Also when you come back to a page left open, perhaps since yesterday.
    document.addEventListener("visibilitychange", update);
    return () => document.removeEventListener("visibilitychange", update);
  }, [store]);

  const finding = useMemo(() => findPattern(reviewed), [reviewed]);
  const trend = useMemo(
    () => (finding ? mistakeTrend(reviewed, finding.kind) : null),
    [reviewed, finding],
  );
  const session = planSession(cards, finding?.kind ?? null, now);

  const status = syncing
    ? "Checking for new games"
    : reviewing
      ? `Reviewing ${reviewing} ${reviewing === 1 ? "game" : "games"} in the background`
      : syncFailed
        ? "Couldn't check for new games"
        : null;
  const practisedToday =
    lastPractice !== null && dayjs(lastPractice.at).isSame(now, "day") ? lastPractice : null;
  // What the review may still turn up keeps its place, so the page doesn't jump when it does.
  const waiting = reviewing !== null;
  const findingPending = waiting && !finding && reviewed.length < GAMES_TO_DECIDE;
  const trendPending = waiting && !trend && reviewed.length < GAMES_TO_DECIDE;
  const hasPractice = session.length > 0 || practisedToday !== null;
  const practicePending = waiting && !hasPractice;
  const showFinding = finding !== null || findingPending;
  const showTrend = trend !== null || (trendPending && showFinding);
  if (!showFinding && !hasPractice && !waiting) return null;

  const main = session.filter((c) => c.type === "own" && c.kind === finding?.kind).length;
  const puzzles = session.filter((c) => c.type === "puzzle").length;
  const others = session.length - main - puzzles;
  const threats = threatsThisWeek(answers, now.getTime());

  function startPractice() {
    setTabs((prev) =>
      prev.map((tab) =>
        tab.value === tabId ? { ...tab, name: "Today's practice", type: "today" as const } : tab,
      ),
    );
  }

  return (
    <Card component="section" aria-label="Today" shadow="sm" p="md" radius="md" withBorder>
      <Group justify="space-between" mb={showFinding || hasPractice || practicePending ? "sm" : 0}>
        <Text fw={600} size="lg">
          Today
        </Text>
        {status && (
          <Group gap="xs">
            {!syncFailed && <Loader size="xs" />}
            <Text size="sm" c="dimmed">
              {status}
            </Text>
          </Group>
        )}
      </Group>
      <SimpleGrid cols={{ base: 1, lg: showFinding ? (showTrend ? 3 : 2) : 1 }} spacing="xl">
        {finding ? <FindingPanel finding={finding} /> : findingPending && <FindingSkeleton />}
        {finding && trend ? (
          <TrendPanel
            kind={finding.kind}
            trend={trend}
            pending={pendingBuckets(trend, reviewed.length, reviewing)}
          />
        ) : (
          showTrend && <TrendSkeleton />
        )}
        {practicePending && <PracticeSkeleton />}
        {hasPractice && (
          <Stack gap="xs" maw={showFinding ? undefined : 480}>
            <PanelHeader
              label="Today's practice"
              title={
                practisedToday
                  ? `Done: ${practisedToday.right} of ${practisedToday.done} right first time`
                  : `About ${session.length} ${session.length === 1 ? "minute" : "minutes"}`
              }
              text={
                session.length > 0
                  ? "Before every move, ask: what is my opponent threatening?"
                  : "Nothing else is due today."
              }
            />
            {session.length > 0 && (
              <PracticeStart
                first={session[0]}
                counts={[
                  [finding ? PRACTICE_LABELS[finding.kind] : "", main],
                  ["Puzzles you missed", puzzles],
                  [finding ? "Your other mistakes" : "Mistakes from your games", others],
                ]}
                again={practisedToday !== null}
                onStart={startPractice}
              />
            )}
            {threats.total > 0 && (
              <Text size="xs" c="dimmed">
                You spotted {threats.right} of {threats.total} threats this week.
              </Text>
            )}
          </Stack>
        )}
      </SimpleGrid>
    </Card>
  );
}

/** The top of each column. The text keeps room for two lines, so what follows lines up. */
function PanelHeader({ label, title, text }: { label: string; title: string; text?: string }) {
  return (
    <>
      <Text size="sm" c="dimmed" fw={500}>
        {label}
      </Text>
      <Text fw={600} size="lg" lh={1.3}>
        {title}
      </Text>
      <Text size="sm" mih={{ lg: "2lh" }}>
        {text}
      </Text>
    </>
  );
}

const START_BOARD = 136;

/** The first position, what else is in the session, and the button. */
function PracticeStart({
  first,
  counts,
  again,
  onStart,
}: {
  first: PracticeCard;
  counts: [label: string, value: number][];
  again: boolean;
  onStart: () => void;
}) {
  const shown = useMemo(() => startOf(first), [first]);
  const me = sideToMove(shown.fen);
  return (
    <Stack gap="sm">
      <Divider />
      <Group gap="md" wrap="nowrap" align="stretch">
        <StartBoard shown={shown} me={me} size={START_BOARD} />
        <Stack gap={0} flex={1} miw={0}>
          <Text size="sm" truncate>
            First up: {first.type === "own" ? `vs ${first.opponent}` : "a puzzle you missed"}
          </Text>
          <Text size="xs" c="dimmed">
            {first.type === "own" && `Move ${Math.ceil(first.ply / 2)}. `}You are {nameOf(me)}.
          </Text>
          <Stack gap={2} my={8}>
            {counts.map(
              ([label, value]) =>
                value > 0 && (
                  <Group key={label} justify="space-between" wrap="nowrap" gap="xs">
                    <Text size="xs" c="dimmed" truncate>
                      {label}
                    </Text>
                    <Text size="xs" fw={600}>
                      {value}
                    </Text>
                  </Group>
                ),
            )}
          </Stack>
          <Button
            fullWidth
            mt="auto"
            style={{ flexShrink: 0 }}
            onClick={onStart}
            variant={again ? "light" : "filled"}
          >
            {again ? "Practise more" : "Start practice"}
          </Button>
        </Stack>
      </Group>
    </Stack>
  );
}

/** A PanelHeader whose words aren't known yet. */
function HeaderSkeleton({ label }: { label: string }) {
  return (
    <>
      <Text size="sm" c="dimmed" fw={500}>
        {label}
      </Text>
      <Text component="div" size="lg" lh={1.3}>
        <Skeleton h="0.8lh" my="0.1lh" w="75%" />
      </Text>
      <Text component="div" size="sm" mih={{ lg: "2lh" }}>
        <Skeleton h="0.6lh" my="0.2lh" />
        <Skeleton h="0.6lh" my="0.2lh" w="55%" />
      </Text>
    </>
  );
}

function FindingSkeleton() {
  return (
    <Stack gap="xs" aria-hidden>
      <HeaderSkeleton label="One thing to fix" />
      <div>
        {Array.from({ length: SHOWN_GAMES }, (_, i) => (
          <div key={i}>
            <Divider />
            <Group justify="space-between" wrap="nowrap" py={6}>
              <Box flex={1}>
                <Text component="div" size="sm">
                  <Skeleton h="0.6lh" my="0.2lh" w="60%" />
                </Text>
                <Text component="div" size="xs">
                  <Skeleton h="0.6lh" my="0.2lh" w="45%" />
                </Text>
              </Box>
              <Skeleton h="0.75rem" w="3.5rem" />
            </Group>
          </div>
        ))}
      </div>
    </Stack>
  );
}

/** Bar heights that look like a chart, not like a result. */
const SKELETON_BARS = [0.75, 0.6, 0.7, 0.5, 0.65, 0.55];

function SkeletonBar({ height }: { height: number }) {
  return (
    <div className={classes.bar} aria-hidden>
      <div style={{ flexGrow: 1 - height }} />
      <Skeleton h="auto" radius="2px 2px 0 0" my="0.25rem" style={{ flexGrow: height }} />
      <Text component="div" size="xs">
        <Skeleton h="0.6lh" my="0.2lh" mx="auto" w="70%" />
      </Text>
    </div>
  );
}

function TrendSkeleton() {
  return (
    <Stack gap="xs" aria-hidden>
      <HeaderSkeleton label="Is it getting rarer?" />
      <div className={classes.bars}>
        {SKELETON_BARS.map((height, i) => (
          <SkeletonBar key={i} height={height} />
        ))}
      </div>
    </Stack>
  );
}

function PracticeSkeleton() {
  return (
    <Stack gap="xs" aria-hidden>
      <HeaderSkeleton label="Today's practice" />
      <Stack gap="sm">
        <Divider />
        <Group gap="md" wrap="nowrap" align="stretch">
          <Skeleton w={START_BOARD} h={START_BOARD} style={{ flexShrink: 0 }} />
          <Stack gap={0} flex={1}>
            <Text component="div" size="sm">
              <Skeleton h="0.6lh" my="0.2lh" w="70%" />
            </Text>
            <Text component="div" size="xs">
              <Skeleton h="0.6lh" my="0.2lh" w="50%" />
            </Text>
            <Skeleton h={36} mt="auto" />
          </Stack>
        </Group>
      </Stack>
    </Stack>
  );
}

function FindingPanel({ finding }: { finding: Finding }) {
  const store = useStore();
  const [showAll, setShowAll] = useState(false);
  const { kind, games, threatened } = finding;
  const hidden = games.length - SHOWN_GAMES;

  return (
    <Stack gap="xs">
      <PanelHeader
        label="One thing to fix"
        title={findingHeadline(finding)}
        text={
          kind === "hanging" && threatened > 0
            ? `In ${threatened} of those ${games.length}, the piece was already under attack and you left it there.`
            : undefined
        }
      />
      <div>
        {(showAll ? games : games.slice(0, SHOWN_GAMES)).map((game) => {
          const mistake = game.mistakes.find((m) => m.kind === kind)!;
          return (
            <div key={game.key}>
              <Divider />
              <Group justify="space-between" wrap="nowrap" py={6}>
                <Box miw={0}>
                  <Text size="sm" truncate>
                    vs {game.opponent}{" "}
                    <Text span size="xs" c="dimmed">
                      {dayjs(game.playedAt).fromNow()}, {game.result}
                    </Text>
                  </Text>
                  <Text size="xs" c="dimmed">
                    {describeMistake(mistake)}
                  </Text>
                </Box>
                <Anchor
                  component="button"
                  type="button"
                  size="sm"
                  aria-label={`Show me the game vs ${game.opponent}`}
                  style={{ flexShrink: 0 }}
                  onClick={() => {
                    showMistake(store, game, mistake.ply).catch((e) =>
                      notifications.show({
                        title: "Couldn't open the game",
                        message: e instanceof Error ? e.message : String(e),
                        color: "red",
                      }),
                    );
                  }}
                >
                  Show me
                </Anchor>
              </Group>
            </div>
          );
        })}
        {hidden > 0 && (
          <Anchor component="button" type="button" size="sm" onClick={() => setShowAll(!showAll)}>
            {showAll ? "Show fewer" : `Show ${hidden} more`}
          </Anchor>
        )}
      </div>
    </Stack>
  );
}

const VERDICTS: Record<Trend["verdict"], string> = {
  rarer: "Yes, it is.",
  same: "No clear change yet.",
  more: "Not yet: it's happening more often.",
};

function TrendPanel({
  kind,
  trend,
  pending,
}: {
  kind: MistakeKind;
  trend: Trend;
  /** Older bars the review is still working on. */
  pending: number;
}) {
  const rates = trend.buckets.map((b) => b.mistakes / b.moves);
  const highest = Math.max(...rates);
  return (
    <Stack gap="xs">
      <PanelHeader
        label="Is it getting rarer?"
        title={VERDICTS[trend.verdict]}
        text={trendCaption(kind, trend)}
      />
      <div className={classes.bars}>
        {SKELETON_BARS.slice(0, pending).map((height, i) => (
          <SkeletonBar key={i} height={height} />
        ))}
        {trend.buckets.map((b, i) => {
          const latest = i === trend.buckets.length - 1;
          const height = highest > 0 ? rates[i] / highest : 0;
          return (
            <div key={b.to} className={classes.bar}>
              <div style={{ flexGrow: 1 - height }} />
              <Text size="sm" fw={600}>
                {(rates[i] * 100).toFixed(1)}%
              </Text>
              <div
                className={classes.fill}
                data-latest={latest || undefined}
                style={{ flexGrow: height }}
              />
              <Text size="xs" c="dimmed" truncate>
                {latest ? "Latest" : dayjs(b.to).format("MMM YYYY")}
              </Text>
            </div>
          );
        })}
      </div>
    </Stack>
  );
}
