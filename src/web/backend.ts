import { RECONNECTED_EVENT } from "./reconnect";
// Browser port: shared helpers that talk to the local Rust backend (src-tauri/src/web.rs).

export const API = "/api";
const HEADERS = { "content-type": "application/json", "x-kydnochess": "1" };

export type BackendEnv = {
    appData: string;
    appLocalData: string;
    appConfig: string;
    appCache: string;
    appLog: string;
    document: string | null;
    download: string | null;
    home: string;
    temp: string;
    resource: string;
    platform: string;
    arch: string;
    family: string;
    sep: string;
    version: string;
    tauriVersion: string;
};

async function loadEnv(): Promise<BackendEnv> {
    for (let attempt = 0; ; attempt++) {
        try {
            const res = await fetch(`${API}/env`);
            if (res.ok) return (await res.json()) as BackendEnv;
        } catch {
            // backend not up yet
        }
        if (attempt === 0) {
            console.warn("[kydnochess] waiting for local backend on /api …");
        }
        await new Promise((r) => setTimeout(r, 500));
    }
}

// Top-level await: plugin-os & friends are synchronous in Tauri, so the
// environment must be known before any app module runs.
export const env: BackendEnv = await loadEnv();

export async function post<T = unknown>(path: string, body: unknown): Promise<T> {
    const res = await fetch(`${API}${path}`, {
        method: "POST",
        headers: HEADERS,
        body: JSON.stringify(body ?? {}),
    });
    const text = await res.text();
    const data = text ? JSON.parse(text) : null;
    if (!res.ok) {
        // Tauri rejects invoke() with the serialized error value (usually a
        // string), NOT an Error instance — the generated bindings rely on that.
        throw data;
    }
    return data as T;
}

export async function postRaw(path: string, body: BodyInit): Promise<void> {
    const res = await fetch(`${API}${path}`, {
        method: "POST",
        headers: { "x-kydnochess": "1" },
        body,
    });
    if (!res.ok) throw await res.text();
}

export const rawFileUrl = (path: string) => `${API}/fs/raw?path=${encodeURIComponent(path)}`;

// ---------------------------------------------------------------------------
// One WebSocket carries both backend events and command invocations.
// ---------------------------------------------------------------------------

type ServerEventHandler = (event: string, payload: unknown) => void;
type Pending = { resolve: (v: unknown) => void; reject: (e: unknown) => void };

let socket: WebSocket | null = null;
let socketReady: Promise<WebSocket> | null = null;
let nextInvokeId = 1;
const pending = new Map<number, Pending>();
const eventHandlers = new Set<ServerEventHandler>();

export function onServerEvent(handler: ServerEventHandler): () => void {
    eventHandlers.add(handler);
    return () => eventHandlers.delete(handler);
}

let everConnected = false;

function connect(): Promise<WebSocket> {
    if (socketReady) return socketReady;
    socketReady = new Promise((resolveReady) => {
        const proto = location.protocol === "https:" ? "wss" : "ws";
        const ws = new WebSocket(`${proto}://${location.host}${API}/ws`);
        let opened = false;
        ws.onopen = () => {
            opened = true;
            socket = ws;
            resolveReady(ws);
            // Anything waiting on engine results from before the drop won't get them.
            if (everConnected) window.dispatchEvent(new Event(RECONNECTED_EVENT));
            everConnected = true;
        };
        ws.onmessage = (msg) => {
            let data: { type: string; [k: string]: unknown };
            try {
                data = JSON.parse(msg.data as string);
            } catch (e) {
                console.error("[kydnochess] bad message from backend", e);
                return;
            }
            if (data.type === "result") {
                const p = pending.get(data.id as number);
                if (!p) return;
                pending.delete(data.id as number);
                if (data.ok) p.resolve(data.data);
                else p.reject(data.error);
            } else if (data.type === "event") {
                for (const h of [...eventHandlers]) {
                    try {
                        h(data.event as string, data.payload);
                    } catch (e) {
                        console.error(`[kydnochess] handler for ${data.event} failed`, e);
                    }
                }
            }
        };
        ws.onclose = () => {
            socket = null;
            socketReady = null;
            for (const [id, p] of pending) {
                p.reject("Lost connection to the KydnoChess backend");
                pending.delete(id);
            }
            if (opened) {
                setTimeout(() => void connect(), 1000);
            } else {
                // Never connected (backend down/restarting): hand anyone waiting
                // on this attempt over to the next one instead of hanging.
                resolveReady(new Promise((r) => setTimeout(() => r(connect()), 1000)));
            }
        };
    });
    return socketReady;
}
void connect();

/** Invoke a backend command over the WebSocket (no HTTP connection held open). */
export async function wsInvoke<T>(cmd: string, args: Record<string, unknown>): Promise<T> {
    const ws = socket && socket.readyState === WebSocket.OPEN ? socket : await connect();
    const id = nextInvokeId++;
    return new Promise<T>((resolve, reject) => {
        pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
        ws.send(JSON.stringify({ id, cmd, args }));
    });
}
