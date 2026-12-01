// LLM access for "Explain why". Every request goes through @tauri-apps/plugin-http's
// fetch, which in the browser port is the local backend's proxy (no CORS issues);
// the key is only ever sent to the provider it belongs to.
import Anthropic from "@anthropic-ai/sdk";
import { fetch as proxyFetch } from "@tauri-apps/plugin-http";
import { detectProvider, type LlmEffort, type LlmProvider } from "@/state/llm";

export type ChatMessage = { role: "user" | "assistant"; content: string };

export type LlmModel = { id: string; label: string; created: number };

// ---------------------------------------------------------------------------
// Anthropic (official SDK, pointed at the proxy fetch)
// ---------------------------------------------------------------------------

function anthropicClient(apiKey: string) {
    return new Anthropic({
        apiKey: apiKey.trim(),
        dangerouslyAllowBrowser: true,
        fetch: proxyFetch as unknown as typeof globalThis.fetch,
        maxRetries: 1,
    });
}

/** Models that accept the server-side refusal fallback (`fallbacks: "default"`). */
const FALLBACK_MODELS = new Set([
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
]);

async function streamAnthropic(opts: StreamOptions): Promise<void> {
    const client = anthropicClient(opts.apiKey);
    const useEffort = opts.effort !== "default";

    const run = async (withEffort: boolean) => {
        const params = {
            model: opts.model,
            max_tokens: 16000,
            system: opts.system,
            messages: opts.messages,
            ...(withEffort
                ? { output_config: { effort: opts.effort as "low" | "medium" | "high" } }
                : {}),
        };
        let stopReason: string | null;
        if (FALLBACK_MODELS.has(opts.model)) {
            // Server-side refusal fallback: a declined turn is re-run on a fallback model.
            const stream = client.beta.messages.stream(
                {
                    ...params,
                    betas: ["server-side-fallback-2026-07-01"],
                    fallbacks: "default",
                } as Parameters<typeof client.beta.messages.stream>[0],
                { signal: opts.signal },
            );
            stream.on("text", (delta: string) => opts.onText(delta));
            stopReason = (await stream.finalMessage()).stop_reason;
        } else {
            const stream = client.messages.stream(
                params as Parameters<typeof client.messages.stream>[0],
                { signal: opts.signal },
            );
            stream.on("text", (delta: string) => opts.onText(delta));
            stopReason = (await stream.finalMessage()).stop_reason;
        }
        if (stopReason === "refusal") {
            opts.onText("\n\n_The model declined to answer this one._");
        } else if (stopReason === "max_tokens") {
            opts.onText("\n\n_(cut off — answer hit the length limit)_");
        }
    };

    try {
        await run(useEffort);
    } catch (err) {
        // Older models don't accept an effort level: retry once without it.
        if (
            useEffort &&
            err instanceof Anthropic.BadRequestError &&
            /effort|output_config/i.test(err.message)
        ) {
            await run(false);
            return;
        }
        if (err instanceof Anthropic.AuthenticationError)
            throw new Error("Anthropic rejected the API key.");
        if (err instanceof Anthropic.RateLimitError)
            throw new Error("Anthropic rate limit hit — try again shortly.");
        if (err instanceof Anthropic.APIError)
            throw new Error(`Anthropic error ${err.status}: ${err.message}`);
        throw err;
    }
}

// ---------------------------------------------------------------------------
// OpenAI / OpenRouter (OpenAI-compatible chat completions over SSE)
// ---------------------------------------------------------------------------

const OPENAI_COMPAT = {
    openai: { base: "https://api.openai.com/v1", extraHeaders: {} as Record<string, string> },
    openrouter: {
        base: "https://openrouter.ai/api/v1",
        extraHeaders: { "X-Title": "KydnoChess" } as Record<string, string>,
    },
};

async function readError(res: Response): Promise<string> {
    const text = await res.text();
    try {
        const j = JSON.parse(text);
        return j?.error?.message ?? j?.message ?? text;
    } catch {
        return text || res.statusText;
    }
}

async function streamOpenAICompatible(provider: "openai" | "openrouter", opts: StreamOptions) {
    const { base, extraHeaders } = OPENAI_COMPAT[provider];
    const send = async (withEffort: boolean) => {
        const body: Record<string, unknown> = {
            model: opts.model,
            stream: true,
            messages: [{ role: "system", content: opts.system }, ...opts.messages],
        };
        if (withEffort) {
            if (provider === "openai") body.reasoning_effort = opts.effort;
            else body.reasoning = { effort: opts.effort };
        }
        return proxyFetch(`${base}/chat/completions`, {
            method: "POST",
            headers: {
                Authorization: `Bearer ${opts.apiKey.trim()}`,
                "Content-Type": "application/json",
                ...extraHeaders,
            },
            body: JSON.stringify(body),
            signal: opts.signal,
        });
    };

    const useEffort = opts.effort !== "default";
    let res = await send(useEffort);
    if (!res.ok && useEffort && res.status === 400) {
        const msg = await readError(res);
        // Non-reasoning models reject the effort setting: retry once without it.
        if (/reasoning/i.test(msg)) res = await send(false);
        else
            throw new Error(`${provider === "openai" ? "OpenAI" : "OpenRouter"} error 400: ${msg}`);
    }
    if (!res.ok) {
        const label = provider === "openai" ? "OpenAI" : "OpenRouter";
        if (res.status === 401) throw new Error(`${label} rejected the API key.`);
        throw new Error(`${label} error ${res.status}: ${await readError(res)}`);
    }
    if (!res.body) throw new Error("No response body.");

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl: number;
        while ((nl = buffer.indexOf("\n")) >= 0) {
            const line = buffer.slice(0, nl).trim();
            buffer = buffer.slice(nl + 1);
            if (!line.startsWith("data:")) continue; // SSE comments / keep-alives
            const data = line.slice(5).trim();
            if (data === "[DONE]") return;
            try {
                const j = JSON.parse(data);
                if (j.error) throw new Error(j.error.message ?? "Stream error");
                const delta = j.choices?.[0]?.delta?.content;
                if (delta) opts.onText(delta);
            } catch (e) {
                if (e instanceof SyntaxError) continue;
                throw e;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

export type StreamOptions = {
    apiKey: string;
    model: string;
    effort: LlmEffort;
    system: string;
    messages: ChatMessage[];
    onText: (delta: string) => void;
    signal?: AbortSignal;
};

export async function streamChat(opts: StreamOptions): Promise<void> {
    const provider = detectProvider(opts.apiKey);
    if (!provider)
        throw new Error("Unrecognised API key — use an OpenAI, Anthropic or OpenRouter key.");
    if (provider === "anthropic") return streamAnthropic(opts);
    return streamOpenAICompatible(provider, opts);
}

const OPENAI_EXCLUDE =
    /(audio|realtime|tts|transcribe|whisper|dall-e|image|embedding|moderation|search|instruct|babbage|davinci|computer-use)/i;

/** Chat models available to this key, newest first. */
export async function listModels(
    apiKey: string,
): Promise<{ provider: LlmProvider; models: LlmModel[] }> {
    const provider = detectProvider(apiKey);
    if (!provider)
        throw new Error("Unrecognised API key — use an OpenAI, Anthropic or OpenRouter key.");
    let models: LlmModel[] = [];

    if (provider === "anthropic") {
        const client = anthropicClient(apiKey);
        try {
            for await (const m of client.models.list()) {
                models.push({
                    id: m.id,
                    label: m.display_name || m.id,
                    created: Date.parse(m.created_at) || 0,
                });
            }
        } catch (err) {
            if (err instanceof Anthropic.AuthenticationError)
                throw new Error("Anthropic rejected the API key.");
            throw err;
        }
    } else if (provider === "openai") {
        const res = await proxyFetch("https://api.openai.com/v1/models", {
            headers: { Authorization: `Bearer ${apiKey.trim()}` },
        });
        if (!res.ok) {
            throw new Error(
                res.status === 401 ? "OpenAI rejected the API key." : await readError(res),
            );
        }
        const j = (await res.json()) as { data: { id: string; created: number }[] };
        models = j.data
            .filter((m) => /^(gpt-|o\d|chatgpt-)/.test(m.id) && !OPENAI_EXCLUDE.test(m.id))
            .map((m) => ({ id: m.id, label: m.id, created: m.created * 1000 }));
    } else {
        const res = await proxyFetch("https://openrouter.ai/api/v1/models", {
            headers: { Authorization: `Bearer ${apiKey.trim()}` },
        });
        if (!res.ok) throw new Error(await readError(res));
        const j = (await res.json()) as { data: { id: string; name?: string; created: number }[] };
        models = j.data.map((m) => ({
            id: m.id,
            label: m.name || m.id,
            created: m.created * 1000,
        }));
    }

    models.sort((a, b) => b.created - a.created);
    return { provider, models };
}
