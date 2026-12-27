import {
  ActionIcon,
  Alert,
  Box,
  Button,
  Group,
  Loader,
  Paper,
  Stack,
  Text,
  Textarea,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import { IconPlayerStop, IconSend, IconSettings, IconSparkles, IconX } from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import equal from "fast-deep-equal";
import { atom, useAtomValue, useStore as useJotaiStore } from "jotai";
import { atomFamily } from "jotai/utils";
import { useContext, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useStore } from "zustand";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { activeTabAtom, enginesAtom, sessionsAtom } from "@/state/atoms";
import { explanationsAtom, saveExplanationAtom } from "@/state/explanations";
import { analysedByFamily } from "@/state/preAnalysis";
import { engineDefaultsAtom } from "@/state/engineDefaults";
import { detectProvider, llmSettingsAtom, PROVIDER_LABEL } from "@/state/llm";
import type { LocalEngine } from "@/utils/engines";
import { buildExplainRequest, moveNumber, SYSTEM_PROMPT } from "@/utils/explainContext";
import { gameLine, isAboutGame, isAnswered, type SavedExplanation } from "@/utils/explanations";
import { mentionsMove, type MoveRef } from "@/utils/explainRelevance";
import { type ChatMessage, streamChat } from "@/utils/llm";
import type { TreeNode } from "@/utils/treeReducer";
import { ClassBadge } from "./GameReview";
import { useReviewExtras } from "./useReviewExtras";

/** An explanation, perhaps still being written. */
type Explanation = SavedExplanation & {
  status: string | null;
  error: string | null;
  busy: boolean;
};

const settled = (e: SavedExplanation): Explanation => ({
  ...e,
  status: null,
  error: null,
  busy: false,
});

/**
 * Explanations asked for or continued in a board tab since the app was opened. They
 * never replace each other; the panel shows the ones relevant to the current move.
 * Answers are also saved (`explanationsAtom`) as soon as they're complete.
 */
const explainFamily = atomFamily((_tab: string) => atom<Explanation[]>([]));
const controllers = new Map<string, AbortController>();

const newId = () => Math.random().toString(36).slice(2, 10);

/** Node at `path`, or null if the path no longer exists. */
function nodeAt(root: TreeNode, path: number[]): TreeNode | null {
  let n = root;
  for (const i of path) {
    if (!n.children[i]) return null;
    n = n.children[i];
  }
  return n;
}

const bareSan = (san: string) => san.replace(/[+#!?]+$/g, "");

export default function ExplainPanel() {
  const store = useContext(TreeStateContext)!;
  const root = useStore(store, (s) => s.root);
  const position = useStore(store, (s) => s.position);
  const goToMove = useStore(store, (s) => s.goToMove);
  const activeTab = useAtomValue(activeTabAtom) ?? "";
  const jotai = useJotaiStore();
  const liveAtom = explainFamily(activeTab);
  const live = useAtomValue(liveAtom);
  const saved = useAtomValue(explanationsAtom);
  const items = useMemo(() => {
    const game = gameLine(root);
    const inTab = new Set(live.map((e) => e.id));
    return [
      ...saved.filter((e) => !inTab.has(e.id) && isAboutGame(e, game, false)).map(settled),
      ...live.filter((e) => isAboutGame(e, game, true)),
    ];
  }, [root, live, saved]);
  const llm = useAtomValue(llmSettingsAtom);
  const analysis = useAtomValue(engineDefaultsAtom).analysis;
  const engines = useAtomValue(enginesAtom);
  const sessions = useAtomValue(sessionsAtom);
  const navigate = useNavigate();
  const [needsSetup, setNeedsSetup] = useState(false);

  const provider = detectProvider(llm.apiKey);
  const ready = !!provider && !!llm.model;
  const hasMoves = root.children.length > 0;

  const analysedBy = useAtomValue(analysedByFamily(activeTab));
  const extras = useReviewExtras();
  const localEngine = (id: string | null | undefined) =>
    (engines ?? []).find((e): e is LocalEngine => e.type === "local" && e.id === id);
  // Prefer the engine and nodes the review was made with, so the lines agree with it.
  const reviewEngine = localEngine(analysedBy?.engineId);
  const engine = reviewEngine ?? localEngine(analysis.engineId);
  const engineNodes = reviewEngine && analysedBy ? analysedBy.nodes : analysis.nodes;

  const patch = (id: string, fn: (e: Explanation) => Explanation) =>
    jotai.set(liveAtom, (list) => {
      // A follow-up on a saved explanation: go on with it in this tab.
      const earlier = list.some((e) => e.id === id)
        ? undefined
        : jotai.get(explanationsAtom).find((e) => e.id === id);
      return (earlier ? [...list, settled(earlier)] : list).map((e) => (e.id === id ? fn(e) : e));
    });

  function save(id: string) {
    const done = jotai.get(liveAtom).find((e) => e.id === id);
    if (!done || !isAnswered(done.messages)) return;
    const { status: _status, error: _error, busy: _busy, ...explanation } = done;
    jotai.set(saveExplanationAtom, explanation);
  }

  function remove(id: string) {
    controllers.get(id)?.abort();
    jotai.set(liveAtom, (list) => list.filter((e) => e.id !== id));
    jotai.set(explanationsAtom, (list) => list.filter((e) => e.id !== id));
  }

  async function ask(id: string, messages: ChatMessage[]) {
    controllers.get(id)?.abort();
    const controller = new AbortController();
    controllers.set(id, controller);
    patch(id, (e) => ({
      ...e,
      messages: [...messages, { role: "assistant", content: "" }],
      answeredBy: `${provider ? PROVIDER_LABEL[provider] : ""} · ${llm.model ?? ""}`,
      busy: true,
      error: null,
      status: `Asking ${llm.model}…`,
    }));
    try {
      await streamChat({
        apiKey: llm.apiKey,
        model: llm.model!,
        effort: llm.effort,
        system: SYSTEM_PROMPT,
        messages,
        signal: controller.signal,
        onText: (delta) =>
          patch(id, (e) => {
            const msgs = [...e.messages];
            const last = msgs[msgs.length - 1];
            msgs[msgs.length - 1] = { ...last, content: last.content + delta };
            return { ...e, messages: msgs, status: null };
          }),
      });
      patch(id, (e) => ({ ...e, busy: false, status: null }));
    } catch (err) {
      const aborted = controller.signal.aborted;
      patch(id, (e) => ({
        ...e,
        busy: false,
        status: null,
        error: aborted ? null : err instanceof Error ? err.message : String(err),
        // Drop an empty assistant turn so follow-ups stay well-formed.
        messages:
          e.messages[e.messages.length - 1]?.content === "" ? e.messages.slice(0, -1) : e.messages,
      }));
    } finally {
      if (controllers.get(id) === controller) controllers.delete(id);
      save(id);
    }
  }

  async function explain() {
    if (!ready) {
      setNeedsSetup(true);
      return;
    }
    setNeedsSetup(false);
    const { position, headers } = store.getState();
    const node = nodeAt(store.getState().root, position);
    const id = newId();
    jotai.set(liveAtom, (list) => [
      ...list,
      {
        ...gameLine(store.getState().root),
        id,
        createdAt: Date.now(),
        focus: {
          label:
            node?.move && node.san ? `${moveNumber(node.halfMoves)} ${node.san}` : "the whole game",
          cls: null,
          path: node?.move ? [...position] : null,
        },
        messages: [],
        answeredBy: "",
        status: "Gathering the analysis…",
        error: null,
        busy: true,
      },
    ]);
    try {
      const myNames = sessions
        .flatMap((s) => [s.player, s.lichess?.username, s.chessCom?.username])
        .filter((n): n is string => !!n);
      const { focus, message } = await buildExplainRequest({
        root: store.getState().root,
        position,
        headers,
        myNames,
        engine,
        engineTab: `${activeTab}-explain-${id}`,
        nodes: engineNodes,
        extras,
        onStatus: (status) => patch(id, (e) => ({ ...e, status })),
      });
      patch(id, (e) => ({ ...e, focus }));
      await ask(id, [{ role: "user", content: message }]);
    } catch (err) {
      patch(id, (e) => ({
        ...e,
        busy: false,
        status: null,
        error: err instanceof Error ? err.message : String(err),
      }));
    }
  }

  // Which explanations belong to the move you're on: the one(s) asked about it,
  // and any whose answer mentions it. Newest on top.
  const current = nodeAt(root, position);
  const visible = useMemo(() => {
    let ref: MoveRef | null = null;
    if (current?.move && current.san) {
      const parent = nodeAt(root, position.slice(0, -1));
      const onMainline = position.every((i) => i === 0);
      let count = 0;
      if (onMainline) {
        for (let n = root; n.children.length > 0;) {
          n = n.children[0];
          if (n.san && bareSan(n.san) === bareSan(current.san)) count++;
        }
      }
      ref = {
        san: current.san,
        ply: current.halfMoves,
        whiteSanBefore: current.halfMoves % 2 === 0 ? (parent?.san ?? null) : null,
        uniqueInGame: count === 1,
      };
    }
    return items
      .filter((e) => {
        if (ref === null) return e.focus.path === null; // start position: whole-game ones
        if (e.focus.path && equal(e.focus.path, position)) return true;
        const said = e.messages
          .slice(1)
          .map((m) => m.content)
          .join("\n");
        return mentionsMove(said, ref);
      })
      .sort((a, b) => b.createdAt - a.createdAt);
  }, [items, root, position, current]);

  const gatheringHere = items.some(
    (e) => e.busy && e.messages.length === 0 && equal(e.focus.path ?? [], position),
  );

  return (
    <Stack gap="sm">
      <Button
        size="lg"
        radius="md"
        fullWidth
        leftSection={<IconSparkles size="1.2rem" />}
        styles={{ label: { fontWeight: 700, fontSize: "1.1rem" } }}
        onClick={explain}
        loading={gatheringHere}
        disabled={!hasMoves}
      >
        Explain why
      </Button>

      {needsSetup && !ready && (
        <Alert variant="light" title="Set up AI explanations">
          <Stack gap="xs">
            <Text size="sm">
              Add an OpenAI, Anthropic or OpenRouter API key and pick a model in Settings → Engine
              Defaults.
            </Text>
            <Button
              size="xs"
              variant="light"
              leftSection={<IconSettings size="0.9rem" />}
              onClick={() => navigate({ to: "/settings" })}
              w="fit-content"
            >
              Open settings
            </Button>
          </Stack>
        </Alert>
      )}

      {visible.map((e) => (
        <ExplanationCard
          key={e.id}
          item={e}
          canGoTo={!!e.focus.path && !!nodeAt(root, e.focus.path) && !equal(e.focus.path, position)}
          onGoTo={() => e.focus.path && goToMove(e.focus.path)}
          onFollowUp={(text) => void ask(e.id, [...e.messages, { role: "user", content: text }])}
          onStop={() => controllers.get(e.id)?.abort()}
          onRemove={() => remove(e.id)}
        />
      ))}
    </Stack>
  );
}

function ExplanationCard({
  item,
  canGoTo,
  onGoTo,
  onFollowUp,
  onStop,
  onRemove,
}: {
  item: Explanation;
  canGoTo: boolean;
  onGoTo: () => void;
  onFollowUp: (text: string) => void;
  onStop: () => void;
  onRemove: () => void;
}) {
  const [draft, setDraft] = useState("");
  // The first user message is the (long) analysis context: don't show it.
  const shown = item.messages.slice(1);

  function send() {
    const text = draft.trim();
    if (!text || item.busy || item.messages.length === 0) return;
    setDraft("");
    onFollowUp(text);
  }

  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group gap="xs" justify="space-between" wrap="nowrap">
          <Tooltip label="Go to this move" disabled={!canGoTo} openDelay={400}>
            <UnstyledButton
              disabled={!canGoTo}
              onClick={onGoTo}
              className="explain-focus"
              style={{ cursor: canGoTo ? "pointer" : "default", borderRadius: 6 }}
              px={6}
              py={2}
              ml={-6}
            >
              <Group gap="xs" wrap="nowrap">
                {item.focus.cls && <ClassBadge cls={item.focus.cls} size={20} />}
                <Text fw={700}>{item.focus.label}</Text>
              </Group>
            </UnstyledButton>
          </Tooltip>
          <Group gap={4} wrap="nowrap" miw={0}>
            <Text size="xs" c="dimmed" truncate>
              {item.answeredBy}
            </Text>
            <Tooltip label="Delete this explanation" openDelay={400}>
              <ActionIcon
                size="sm"
                variant="subtle"
                color="gray"
                aria-label="Delete this explanation"
                onClick={onRemove}
              >
                <IconX size="0.9rem" />
              </ActionIcon>
            </Tooltip>
          </Group>
        </Group>

        <Box>
          {shown.map((m, i) =>
            m.role === "user" ? (
              <Paper key={i} p="xs" mb="sm" radius="md" bg="var(--mantine-color-default-hover)">
                <Text size="sm">{m.content}</Text>
              </Paper>
            ) : (
              <Box key={i} mb="sm" fz="sm" className="explain-markdown">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content || "…"}</ReactMarkdown>
              </Box>
            ),
          )}
        </Box>

        {item.status && (
          <Group gap="xs">
            <Loader size="xs" />
            <Text size="sm" c="dimmed">
              {item.status}
            </Text>
          </Group>
        )}
        {item.error && (
          <Alert color="red" variant="light" title="Couldn't get an explanation">
            {item.error}
          </Alert>
        )}

        {item.messages.length > 0 && (
          <Group gap="xs" align="flex-end" wrap="nowrap">
            <Textarea
              flex={1}
              autosize
              minRows={1}
              maxRows={5}
              placeholder="Ask a follow-up…"
              value={draft}
              onChange={(e) => setDraft(e.currentTarget.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            {item.busy ? (
              <ActionIcon size="lg" variant="light" color="red" aria-label="Stop" onClick={onStop}>
                <IconPlayerStop size="1.1rem" />
              </ActionIcon>
            ) : (
              <ActionIcon
                size="lg"
                variant="filled"
                aria-label="Send"
                onClick={send}
                disabled={!draft.trim()}
              >
                <IconSend size="1.1rem" />
              </ActionIcon>
            )}
          </Group>
        )}
      </Stack>
    </Paper>
  );
}
