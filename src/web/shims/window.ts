// The browser tab stands in for the native window.
import { type EventCallback, listen, type UnlistenFn } from "./event";

class BrowserWindow {
    label = "main";
    async isFullscreen() {
        return !!document.fullscreenElement;
    }
    async setFullscreen(on: boolean) {
        if (on && !document.fullscreenElement) await document.documentElement.requestFullscreen();
        if (!on && document.fullscreenElement) await document.exitFullscreen();
    }
    async isMaximized() {
        return false;
    }
    async minimize() {}
    async maximize() {}
    async unmaximize() {}
    async toggleMaximize() {
        await this.setFullscreen(!document.fullscreenElement);
    }
    async close() {
        window.close();
    }
    async show() {}
    async hide() {}
    async setFocus() {
        window.focus();
    }
    async setDecorations(_d: boolean) {}
    async setTitle(title: string) {
        document.title = title;
    }
    async onResized(cb: () => void): Promise<UnlistenFn> {
        window.addEventListener("resize", cb);
        return () => window.removeEventListener("resize", cb);
    }
    async listen<T>(event: string, cb: EventCallback<T>): Promise<UnlistenFn> {
        return listen<T>(event, cb);
    }
    async once<T>(event: string, cb: EventCallback<T>): Promise<UnlistenFn> {
        const un = await listen<T>(event, (e) => {
            un();
            cb(e);
        });
        return un;
    }
    async emit(_event: string, _payload?: unknown) {}
}

const current = new BrowserWindow();
export type Window = BrowserWindow;
export { BrowserWindow as WebviewWindow };
export function getCurrentWindow() {
    return current;
}
export function getCurrentWebviewWindow() {
    return current;
}
export function getCurrentWebview() {
    return current;
}
