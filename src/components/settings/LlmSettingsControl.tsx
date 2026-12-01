import { Badge, Group, Loader, PasswordInput, Select, Text } from "@mantine/core";
import { useAtom } from "jotai";
import useSWR from "swr";
import { detectProvider, type LlmEffort, llmSettingsAtom, PROVIDER_LABEL } from "@/state/llm";
import { listModels } from "@/utils/llm";

const WIDTH = 340;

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

export function LlmModelControl() {
  const [settings, setSettings] = useAtom(llmSettingsAtom);
  const { data, isLoading } = useLlmModels();
  const models = data?.models ?? [];

  if (!detectProvider(settings.apiKey)) {
    return (
      <Text size="sm" c="dimmed" w={WIDTH} ta="right">
        Add an API key first
      </Text>
    );
  }
  return (
    <Select
      w={WIDTH}
      searchable
      placeholder={isLoading ? "Loading models…" : "Choose a model"}
      data={models.map((m) => ({ value: m.id, label: m.label }))}
      value={models.some((m) => m.id === settings.model) ? settings.model : null}
      onChange={(model) => setSettings({ ...settings, model })}
      nothingFoundMessage="No matching model"
      maxDropdownHeight={320}
      rightSection={isLoading ? <Loader size="xs" /> : undefined}
    />
  );
}

const EFFORTS: { value: LlmEffort; label: string }[] = [
  { value: "default", label: "Model default" },
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
];

export function LlmEffortControl() {
  const [settings, setSettings] = useAtom(llmSettingsAtom);
  return (
    <Select
      w={WIDTH}
      allowDeselect={false}
      data={EFFORTS}
      value={settings.effort}
      onChange={(v) => setSettings({ ...settings, effort: (v as LlmEffort) ?? "default" })}
    />
  );
}
