import {
  Anchor,
  Badge,
  Box,
  CheckIcon,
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
import { type ReactNode, type Ref, useEffect, useLayoutEffect, useRef, useState } from "react";
import useSWR from "swr";
import { detectProvider, type LlmEffort, llmSettingsAtom, PROVIDER_LABEL } from "@/state/llm";
import { type EffortLevel, type LlmModel, listModels } from "@/utils/llm";
import {
  type EloRow,
  fetchLeaderboard,
  findElo,
  findExactElo,
  LEADERBOARD_URL,
} from "@/utils/llmElo";

const WIDTH = 340;
/** Room for "No Elo yet" and the arrow. */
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
            ? "Unrecognized key"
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

/** A list row: the name, with its Elo in brackets behind it. */
function EloOption({
  checked,
  note,
  children,
}: {
  checked?: boolean;
  /** What goes in the brackets. */
  note: string | null;
  children: ReactNode;
}) {
  return (
    <>
      {checked && <CheckIcon size="0.8em" style={{ opacity: 0.4, flexShrink: 0 }} />}
      <span>{children}</span>
      {note && (
        <Text span size="xs" c="dimmed" style={{ whiteSpace: "nowrap" }}>
          ({note})
        </Text>
      )}
    </>
  );
}

/** Where a text input's text ends on screen when it says `text`. */
function textEnd(input: HTMLInputElement, text: string): number {
  const style = getComputedStyle(input);
  const pen = document.createElement("canvas").getContext("2d");
  if (!pen) return Number.POSITIVE_INFINITY;
  pen.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
  return (
    input.getBoundingClientRect().left +
    Number.parseFloat(style.paddingLeft) +
    pen.measureText(text).width
  );
}

/** Model picker showing the chosen model's chess Elo, with its effort level below. */
export function LlmModelControl() {
  const [settings, setSettings] = useAtom(llmSettingsAtom);
  const { data, isLoading } = useLlmModels();
  const { rows, error } = useLeaderboard(detectProvider(settings.apiKey) !== null);
  // After a pick, the Elo starts behind the model's name, as in the list, and slides right.
  const inputRef = useRef<HTMLInputElement>(null);
  const eloRef = useRef<HTMLElement>(null);
  const [picked, setPicked] = useState<{ name: string } | null>(null);
  useLayoutEffect(() => {
    const elo = eloRef.current;
    if (!elo || !inputRef.current || !picked) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const dx = textEnd(inputRef.current, picked.name) + 8 - elo.getBoundingClientRect().left;
    if (dx >= 0) return;
    elo.animate([{ transform: `translateX(${dx}px)` }, { transform: "none" }], {
      duration: 450,
      easing: "cubic-bezier(0.3, 0.7, 0.2, 1)",
    });
  }, [picked]);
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
        ref={inputRef}
        aria-label="Model"
        searchable
        placeholder={isLoading ? "Loading models…" : "Choose a model"}
        data={models.map((m) => ({ value: m.id, label: m.label }))}
        renderOption={({ option, checked }) => {
          const model = models.find((m) => m.id === option.value);
          const elo = model && rows && findElo(rows, model.id, levelOf(model, "medium"));
          return (
            <EloOption checked={checked} note={elo ? `${elo.rating}` : null}>
              {option.label}
            </EloOption>
          );
        }}
        value={selected?.id ?? null}
        onChange={(id) => {
          const model = models.find((m) => m.id === id);
          setPicked(model ? { name: model.label } : null);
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
              <ModelElo
                model={selected}
                effort={settings.effort}
                rows={rows}
                failed={error !== undefined}
                eloRef={eloRef}
              />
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
          rows={rows}
          value={settings.effort}
          onChange={(effort) => {
            setPicked({ name: selected.label });
            setSettings({ ...settings, effort });
          }}
        />
      )}
    </Stack>
  );
}

function EffortSelect({
  model,
  rows,
  value,
  onChange,
}: {
  model: LlmModel;
  rows: EloRow[] | null;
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
        renderOption={({ option, checked }) => {
          const isDefault = option.value === "default";
          const level = isDefault ? model.defaultEffort : (option.value as EffortLevel);
          const elo = level && rows && findExactElo(rows, model.id, level);
          // "Default (Medium, 1788)" rather than two pairs of brackets.
          const parts = [isDefault && level && EFFORT_LABEL[level], elo && elo.rating];
          return (
            <EloOption checked={checked} note={parts.filter(Boolean).join(", ") || null}>
              {isDefault ? "Default" : option.label}
            </EloOption>
          );
        }}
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

/** Saved ratings (null: none yet), fetched again once a day. */
function useLeaderboard(enabled: boolean) {
  const [saved, setSaved] = useAtom(leaderboardAtom);
  const [fresh] = useState(() => saved !== null && Date.now() - saved.at < DAY);
  const { error } = useSWR(enabled && !fresh ? "llm-chess-leaderboard" : null, fetchLeaderboard, {
    revalidateOnFocus: false,
    onSuccess: (rows) => setSaved({ at: Date.now(), rows }),
  });
  return { rows: saved?.rows ?? null, error };
}

/** The level to look a model up at; null when it has no effort levels. */
const levelOf = (model: LlmModel, level: EffortLevel) => (model.efforts.length ? level : null);

function ModelElo({
  model,
  effort,
  rows,
  failed,
  eloRef,
}: {
  model: LlmModel;
  effort: LlmEffort;
  rows: EloRow[] | null;
  failed: boolean;
  eloRef: Ref<HTMLElement>;
}) {
  if (!rows) {
    return (
      <Text size="xs" c="dimmed">
        {failed ? "No Elo" : "Elo…"}
      </Text>
    );
  }
  const level = effort === "default" ? model.defaultEffort : effort;
  const elo = findElo(rows, model.id, levelOf(model, level ?? "medium"));
  if (!elo) {
    return (
      <Tooltip label="The LLM Chess Benchmark hasn't tested this model at this effort yet.">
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
      label={`${elo.rating} ± ${elo.margin}, from ${elo.games} games${testedAt}. This is the model playing alone, on the Lichess Classical scale. Source: LLM Chess Benchmark.`}
    >
      <Anchor
        ref={eloRef as Ref<HTMLAnchorElement>}
        href={LEADERBOARD_URL}
        target="_blank"
        rel="noreferrer"
        size="xs"
        c="dimmed"
        style={{ pointerEvents: "auto", whiteSpace: "nowrap", textUnderlineOffset: 4 }}
      >
        {elo.rating} Elo
      </Anchor>
    </Tooltip>
  );
}
