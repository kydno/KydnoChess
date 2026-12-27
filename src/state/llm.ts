import { atomWithStorage } from "jotai/utils";

export type LlmProvider = "openai" | "anthropic" | "openrouter";
export type LlmEffort =
    | "default"
    | "none"
    | "minimal"
    | "low"
    | "medium"
    | "high"
    | "xhigh"
    | "max";

export type LlmSettings = {
    /** Stored only in this browser's local storage; sent only to the chosen provider. */
    apiKey: string;
    model: string | null;
    effort: LlmEffort;
};

export const llmSettingsAtom = atomWithStorage<LlmSettings>(
    "llm-settings",
    { apiKey: "", model: null, effort: "default" },
    undefined,
    { getOnInit: true },
);

/** Provider from the key's prefix (Anthropic `sk-ant-`, OpenRouter `sk-or-`, OpenAI `sk-`). */
export function detectProvider(apiKey: string): LlmProvider | null {
    const key = apiKey.trim();
    if (key.startsWith("sk-ant-")) return "anthropic";
    if (key.startsWith("sk-or-")) return "openrouter";
    if (key.startsWith("sk-")) return "openai";
    return null;
}

export const PROVIDER_LABEL: Record<LlmProvider, string> = {
    openai: "OpenAI",
    anthropic: "Anthropic",
    openrouter: "OpenRouter",
};
