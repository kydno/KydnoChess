import {
  Anchor,
  Badge,
  Box,
  Combobox,
  Group,
  Loader,
  PasswordInput,
  Select,
  Stack,
  Text,
  Tooltip,
} from "@mantine/core";
import { useAtom } from "jotai";
import { atomWithStorage } from "jotai/utils";
import { useEffect, useRef, useState } from "react";
import useSWR from "swr";
import { detectProvider, type LlmEffort, llmSettingsAtom, PROVIDER_LABEL } from "@/state/llm";
import { type EffortLevel, type LlmModel, listModels } from "@/utils/llm";
import { type EloRow, fetchLeaderboard, findElo, LEADERBOARD_URL } from "@/utils/llmElo";

const WIDTH = 340;
/** Room for "~1861 Elo" and the arrow. */
const ELO_WIDTH = 104;

/** Model list for the saved key (shared cache between the rows and the Explain panel). */
export function useLlmModels() {
  const [settings] = useAtom(llmSettingsAtom);
  const key = settings.apiKey.trim();
  const provider = detectProvider(key);
  return useSWR(provider ? ["llm-models", key] : null, () => listModels(key), {
    revalidateOnFocus: false,
    shouldRetryOnError: false,
  });
}

export function LlmKeyControl() {
  const [settings, setSettings] = useAtom(llmSettingsAtom);
  const provider = detectProvider(settings.apiKey);
  const { error, isLoading } = useLlmModels();

  return (
    <Group w={WIDTH} gap="xs" wrap="nowrap" style={{ flexShrink: 0 }}>
      <PasswordInput
        flex={1}
        placeholder="sk-… (OpenAI, Anthropic or OpenRouter)"
        value={settings.apiKey}
        onChange={(e) => {
          const apiKey = e.currentTarget.value;
          // A different provider's key means a different model list.
          const changedProvider = detectProvider(apiKey) !== detectProvider(settings.apiKey);
          setSettings({ ...settings, apiKey, model: changedProvider ? null : settings.model });
        }}
        error={
          settings.apiKey && !provider
            ? "Unrecognised key"
            : error
              ? (error as Error).message
              : undefined
        }
        autoComplete="off"
      />
      {provider &&
        (isLoading ? (
          <Loader size="xs" />
        ) : (
          <Badge variant="light" color={error ? "red" : undefined} style={{ flexShrink: 0 }}>
            {PROVIDER_LABEL[provider]}
          </Badge>
        ))}
    </Group>
  );
}

const EFFORT_LABEL: Record<EffortLevel, string> = {
  none: "None",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
  max: "Max",
};

/** Model picker showing the chosen model's chess Elo, with its effort level below. */
export function LlmModelControl() {
  const [settings, setSettings] = useAtom(llmSettingsAtom);
  const { data, isLoading } = useLlmModels();
  const models = data?.models ?? [];
  const selected = models.find((m) => m.id === settings.model) ?? null;

  if (!detectProvider(settings.apiKey)) {
    return (
      <Text size="sm" c="dimmed" w={WIDTH} ta="right">
        Add an API key first
      </Text>
    );
  }
  return (
    <Stack w={WIDTH} gap={6} style={{ flexShrink: 0 }}>
      <Select
        aria-label="Model"
        searchable
        placeholder={isLoading ? "Loading models…" : "Choose a model"}
        data={models.map((m) => ({ value: m.id, label: m.label }))}
        value={selected?.id ?? null}
        onChange={(id) => {
          const model = models.find((m) => m.id === id);
          // Not every model has every level.
          const keepsEffort = model?.efforts.some((e) => e === settings.effort);
          setSettings({
            ...settings,
            model: id,
            effort: keepsEffort ? settings.effort : "default",
          });
        }}
        nothingFoundMessage="No matching model"
        maxDropdownHeight={320}
        rightSection={
          isLoading ? (
            <Loader size="xs" />
          ) : selected ? (
            <Group gap={6} wrap="nowrap" justify="flex-end" w="100%" pr={9}>
              <ModelElo model={selected} effort={settings.effort} />
              <Combobox.Chevron size="sm" />
            </Group>
          ) : undefined
        }
        rightSectionWidth={selected && !isLoading ? ELO_WIDTH : undefined}
        rightSectionPointerEvents="none"
      />
      {selected && selected.efforts.length > 0 && (
        <EffortSelect
          model={selected}
          value={settings.effort}
          onChange={(effort) => setSettings({ ...settings, effort })}
        />
      )}
    </Stack>
  );
}

function EffortSelect({
  model,
  value,
  onChange,
}: {
  model: LlmModel;
  value: LlmEffort;
  onChange: (effort: LlmEffort) => void;
}) {
  const [opened, setOpened] = useState(false);
  const room = useRef<HTMLDivElement>(null);
  // This is the last setting on the page: while the list is open, `.item` makes room below
  // it, and this scrolls there, so the list can open downwards.
  useEffect(() => {
    if (opened) room.current?.scrollIntoView({ block: "nearest" });
  }, [opened]);

  const options = [
    {
      value: "default",
      label: model.defaultEffort ? `Default (${EFFORT_LABEL[model.defaultEffort]})` : "Default",
    },
    ...model.efforts.map((e) => ({ value: e, label: EFFORT_LABEL[e] })),
  ];
  return (
    <Box pos="relative" data-menu-below={opened || undefined}>
      <Select
        aria-label="Effort"
        leftSection={
          <Text size="sm" c="dimmed">
            Effort
          </Text>
        }
        leftSectionWidth={64}
        leftSectionPointerEvents="none"
        allowDeselect={false}
        data={options}
        value={options.some((o) => o.value === value) ? value : "default"}
        onChange={(v) => onChange((v as LlmEffort) ?? "default")}
        onDropdownOpen={() => setOpened(true)}
        onDropdownClose={() => setOpened(false)}
        maxDropdownHeight={300}
        comboboxProps={{ position: "bottom", middlewares: { flip: false, shift: false } }}
      />
      {opened && (
        <div
          ref={room}
          style={{ position: "absolute", top: "100%", height: options.length * 36 + 24 }}
        />
      )}
    </Box>
  );
}

const DAY = 24 * 60 * 60 * 1000;

/** The last leaderboard fetched, so the Elo shows at once and without a connection. */
const leaderboardAtom = atomWithStorage<{ at: number; rows: EloRow[] } | null>(
  "llm-chess-leaderboard",
  null,
  undefined,
  { getOnInit: true },
);

function ModelElo({ model, effort }: { model: LlmModel; effort: LlmEffort }) {
  const [saved, setSaved] = useAtom(leaderboardAtom);
  const [fresh] = useState(() => saved !== null && Date.now() - saved.at < DAY);
  const { error } = useSWR(fresh ? null : "llm-chess-leaderboard", fetchLeaderboard, {
    revalidateOnFocus: false,
    onSuccess: (rows) => setSaved({ at: Date.now(), rows }),
  });

  if (!saved) {
    return (
      <Text size="xs" c="dimmed">
        {error ? "No Elo" : "Elo…"}
      </Text>
    );
  }
  const level = effort === "default" ? model.defaultEffort : effort;
  const elo = findElo(saved.rows, model.id, model.efforts.length ? (level ?? "medium") : null);
  if (!elo) {
    return (
      <Tooltip label="This model isn't on the LLM Chess Benchmark leaderboard yet.">
        <Text size="xs" c="dimmed" style={{ pointerEvents: "auto" }}>
          No Elo yet
        </Text>
      </Tooltip>
    );
  }
  const testedAt =
    elo.effort === null
      ? ""
      : elo.effort === "thinking"
        ? " with thinking on"
        : elo.effort === "none"
          ? " without thinking"
          : ` at ${EFFORT_LABEL[elo.effort].toLowerCase()} effort`;
  return (
    <Tooltip
      multiline
      w={270}
      label={`${elo.rating} ± ${elo.margin}, from ${elo.games} games${testedAt}${
        elo.otherEffort ? " (the level you picked hasn't been tested)" : ""
      }. This is the model playing alone, on the Lichess Classical scale. Source: LLM Chess Benchmark.`}
    >
      <Anchor
        href={LEADERBOARD_URL}
        target="_blank"
        rel="noreferrer"
        size="xs"
        c="dimmed"
        style={{ pointerEvents: "auto", whiteSpace: "nowrap" }}
      >
        {elo.otherEffort ? "~" : ""}
        {elo.rating} Elo
      </Anchor>
    </Tooltip>
  );
}
