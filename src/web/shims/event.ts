import { onServerEvent } from "../backend";

// Backend events arrive over a single WebSocket and are fanned out locally.

export type EventName = string;
export interface Event<T> {
    event: EventName;
    id: number;
    payload: T;
}
export type EventCallback<T> = (event: Event<T>) => void;
export type UnlistenFn = () => void;

export enum TauriEvent {
    WINDOW_RESIZED = "tauri://resize",
    WINDOW_MOVED = "tauri://move",
    WINDOW_CLOSE_REQUESTED = "tauri://close-requested",
    WINDOW_DESTROYED = "tauri://destroyed",
    WINDOW_FOCUS = "tauri://focus",
    WINDOW_BLUR = "tauri://blur",
    WINDOW_SCALE_FACTOR_CHANGED = "tauri://scale-change",
    WINDOW_THEME_CHANGED = "tauri://theme-changed",
    WINDOW_CREATED = "tauri://window-created",
    WEBVIEW_CREATED = "tauri://webview-created",
    DRAG_ENTER = "tauri://drag-enter",
    DRAG_OVER = "tauri://drag-over",
    DRAG_DROP = "tauri://drag-drop",
    DRAG_LEAVE = "tauri://drag-leave",
}

const listeners = new Map<string, Set<EventCallback<unknown>>>();
let nextId = 1;

function dispatch(event: string, payload: unknown) {
    const set = listeners.get(event);
    if (!set) return;
    for (const cb of [...set]) {
        try {
            cb({ event, id: nextId++, payload });
        } catch (e) {
            console.error(`[kydnochess] listener for ${event} failed`, e);
        }
    }
}

onServerEvent(dispatch);

export async function listen<T>(event: EventName, handler: EventCallback<T>): Promise<UnlistenFn> {
    let set = listeners.get(event);
    if (!set) {
        set = new Set();
        listeners.set(event, set);
    }
    const cb = handler as EventCallback<unknown>;
    set.add(cb);
    return () => {
        set!.delete(cb);
    };
}

export async function once<T>(event: EventName, handler: EventCallback<T>): Promise<UnlistenFn> {
    const unlisten = await listen<T>(event, (e) => {
        unlisten();
        handler(e);
    });
    return unlisten;
}

export async function emit(event: string, payload?: unknown): Promise<void> {
    dispatch(event, payload);
}

export async function emitTo(_target: unknown, event: string, payload?: unknown): Promise<void> {
    dispatch(event, payload);
}
