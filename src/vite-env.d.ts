/// <reference types="vite/client" />

interface ImportMetaEnv {
    /** Set by vite.config.ts: true in the browser build, false in Tauri and Vitest. */
    readonly VITE_IS_WEB: boolean;
}
