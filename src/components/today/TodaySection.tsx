import {
  Anchor,
  Box,
  Button,
  Card,
  Divider,
  Group,
  Loader,
  SimpleGrid,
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
import {
  describeMistake,
  type Finding,
  findingHeadline,
  findPattern,
  mistakeTrend,
  planSession,
  PRACTICE_LABELS,
  threatsThisWeek,
  type Trend,
  trendCaption,
} from "@/utils/today";
import classes from "./TodaySection.module.css";

dayjs.extend(relativeTime);

const SHOWN_GAMES = 3;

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
  if (!finding && session.length === 0 && !practisedToday && !reviewing) return null;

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
      <Group justify="space-between" mb={finding || session.length > 0 ? "sm" : 0}>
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
      <SimpleGrid cols={{ base: 1, lg: finding ? (trend ? 3 : 2) : 1 }} spacing="xl">
        {finding && <FindingPanel finding={finding} />}
        {finding && trend && <TrendPanel kind={finding.kind} trend={trend} />}
        {(session.length > 0 || practisedToday) && (
          <Stack gap="xs" maw={finding ? undefined : 420}>
            <PanelHeader
              label="Today's practice"
              title={
                practisedToday
                  ? `Done: ${practisedToday.right} of ${practisedToday.done} right first time`
                  : `About ${session.length} ${session.length === 1 ? "minute" : "minutes"}`
              }
              text="Before every move, ask: what is my opponent threatening?"
            />
            <div>
              {finding && <Count label={PRACTICE_LABELS[finding.kind]} value={main} />}
              <Count label="Puzzles you missed, due again" value={puzzles} />
              <Count
                label={finding ? "Your other mistakes" : "Mistakes from your games"}
                value={others}
              />
              {threats.total > 0 && (
                <Count
                  label="Threats you spotted this week"
                  value={`${threats.right} of ${threats.total}`}
                />
              )}
            </div>
            {session.length > 0 && (
              <Button
                fullWidth
                mt="auto"
                onClick={startPractice}
                variant={practisedToday ? "light" : "filled"}
              >
                {practisedToday ? "Practise more" : "Start practice"}
              </Button>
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

function Count({ label, value }: { label: string; value: number | string }) {
  if (value === 0) return null;
  return (
    <>
      <Divider />
      <Group justify="space-between" wrap="nowrap" py="sm">
        <Text size="sm">{label}</Text>
        <Text size="sm" fw={600} style={{ flexShrink: 0 }}>
          {value}
        </Text>
      </Group>
    </>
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

function TrendPanel({ kind, trend }: { kind: MistakeKind; trend: Trend }) {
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
