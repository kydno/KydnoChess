import { fetch } from "@tauri-apps/plugin-http";
import { beforeEach, expect, test, vi } from "vitest";
import { listModels, streamChat } from "../llm";

vi.mock("@tauri-apps/plugin-http", () => ({ fetch: vi.fn() }));
const yes = { supported: true };
const no = { supported: false };
const effort = (xhigh: object | null) => ({
    ...yes,
    low: yes,
    medium: yes,
    high: yes,
    xhigh,
    max: yes,
});
const reply: Record<string, unknown> = {
    "api.anthropic.com": {
        data: [
            {
                id: "claude-opus-5-6",
                display_name: "Opus",
                created_at: "2026-12-10T00:00:00Z",
                capabilities: { effort: effort(yes) },
            },
            {
                id: "claude-opus-4-6",
                display_name: "Old",
                created_at: "2026-02-05T00:00:00Z",
                capabilities: { effort: effort(null) },
            },
            {
                id: "claude-haiku-4-5",
                display_name: "Haiku",
                created_at: "2025-10-01T00:00:00Z",
                capabilities: {
                    effort: { ...effort(no), ...no, low: no, medium: no, high: no, max: no },
                },
            },
        ],
        has_more: false,
    },
    "api.openai.com": {
        data: [
            { id: "gpt-6.3-astra", created: 3 },
            { id: "gpt-9-new", created: 2 },
            { id: "gpt-4o", created: 1 },
        ],
    },
    "openrouter.ai": {
        data: [
            {
                id: "anthropic/claude-opus-5.6",
                created: 1,
                reasoning: { supported_efforts: ["max", "low"], default_effort: "medium" },
            },
            {
                id: "openai/gpt-6.3-astra",
                created: 1,
                reasoning: {
                    supported_efforts: ["max", "xhigh", "high", "medium", "low"],
                    default_effort: "medium",
                },
            },
        ],
    },
};
const calls: { url: string; init?: RequestInit }[] = [];
beforeEach(() => {
    calls.length = 0;
    vi.mocked(fetch).mockImplementation(async (input, init) => {
        const url = String(input instanceof Request ? input.url : input);
        calls.push({ url, init });
        const host = Object.keys(reply).find((h) => new URL(url).hostname === h)!;
        return new Response(JSON.stringify(reply[host]), {
            headers: { "content-type": "application/json" },
        });
    });
});

test("every effort level an Anthropic model has, and its default", async () => {
    const { models } = await listModels("sk-ant-test");
    expect(models.map((m) => [m.id, m.efforts, m.defaultEffort])).toEqual([
        ["claude-opus-5-6", ["low", "medium", "high", "xhigh", "max"], "medium"],
        ["claude-opus-4-6", ["low", "medium", "high", "max"], null],
        ["claude-haiku-4-5", [], null],
    ]);
});

test("OpenAI models take their levels from the public list, without the key", async () => {
    const { models } = await listModels("sk-test");
    expect(models.map((m) => [m.id, m.efforts])).toEqual([
        ["gpt-6.3-astra", ["low", "medium", "high", "xhigh", "max"]],
        ["gpt-9-new", ["low", "medium", "high"]],
        ["gpt-4o", []],
    ]);
    const open = calls.find((c) => c.url.includes("openrouter.ai"))!;
    expect(JSON.stringify(open.init ?? {})).not.toContain("sk-test");
});

test("sends the chosen level, with room to think", async () => {
    const body = async (model: string, level: "low" | "max") => {
        calls.length = 0;
        await streamChat({
            apiKey: "sk-ant-test",
            model,
            effort: level,
            system: "s",
            messages: [{ role: "user", content: "hi" }],
            onText: () => {},
        }).catch(() => {});
        return JSON.parse(String(calls[0].init?.body));
    };
    const max = await body("claude-opus-5-6", "max");
    expect(max).toMatchObject({ output_config: { effort: "max" }, max_tokens: 64000 });
    expect(max.thinking).toBeUndefined();
    expect(await body("claude-opus-4-6", "low")).toMatchObject({
        thinking: { type: "adaptive" },
        max_tokens: 16000,
    });
});
