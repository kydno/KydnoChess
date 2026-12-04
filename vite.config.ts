/// <reference types="vitest/config" />
import { resolve } from "node:path";
import react from "@vitejs/plugin-react";
import { tanstackRouter } from "@tanstack/router-plugin/vite";
import { defineConfig } from "vite";
import * as os from "node:os";

const isDebug = !!process.env.TAURI_ENV_DEBUG;

// Browser port: unless running under the Tauri CLI, swap every @tauri-apps/*
// import for a shim that talks to the local Rust backend (src-tauri/src/web.rs).
// (Vitest keeps the real modules: tests mock Tauri and have no backend to talk to.)
const isWeb = !process.env.TAURI_ENV_PLATFORM && !process.env.VITEST;
const backendPort = process.env.EN_CROISSANT_WEB_PORT || "1422";
const shim = (name: string) => resolve(import.meta.dirname, `./src/web/shims/${name}.ts`);
const tauriShims: Record<string, string> = {
    "@tauri-apps/api/core": shim("core"),
    "@tauri-apps/api/event": shim("event"),
    "@tauri-apps/api/path": shim("path"),
    "@tauri-apps/api/app": shim("app"),
    "@tauri-apps/api/menu": shim("menu"),
    "@tauri-apps/api/window": shim("window"),
    "@tauri-apps/api/webviewWindow": shim("window"),
    "@tauri-apps/plugin-fs": shim("fs"),
    "@tauri-apps/plugin-dialog": shim("dialog"),
    "@tauri-apps/plugin-os": shim("os"),
    "@tauri-apps/plugin-log": shim("log"),
    "@tauri-apps/plugin-http": shim("http"),
    "@tauri-apps/plugin-opener": shim("opener"),
    "@tauri-apps/plugin-updater": shim("misc"),
    "@tauri-apps/plugin-process": shim("misc"),
    "@tauri-apps/plugin-deep-link": shim("misc"),
    "@tauri-apps/plugin-cli": shim("misc"),
};
const host = process.env.TAURI_DEV_HOST;

// https://vitejs.dev/config/
export default defineConfig({
    plugins: [
        tanstackRouter({
            target: "react",
        }),
        react({ compiler: true }),
    ],
    server: {
        port: 1420,
        strictPort: true,
        host: host || false,
        hmr: host
            ? {
                  protocol: "ws",
                  host,
                  port: 1421,
              }
            : undefined,
        watch: {
            ignored: ["**/src-tauri/**"],
        },
        proxy: isWeb
            ? {
                  "/api": {
                      target: `http://127.0.0.1:${backendPort}`,
                      ws: true,
                  },
              }
            : undefined,
    },
    preview: {
        port: 1420,
        strictPort: true,
        proxy: isWeb
            ? {
                  "/api": {
                      target: `http://127.0.0.1:${backendPort}`,
                      ws: true,
                  },
              }
            : undefined,
    },
    build: {
        minify: isDebug ? false : "esbuild",
        sourcemap: isDebug ? "inline" : false,
        target: isWeb
            ? "esnext"
            : process.env.TAURI_ENV_PLATFORM == "windows"
              ? "chrome105"
              : "safari13",
    },
    resolve: {
        alias: [
            ...(isWeb
                ? Object.entries(tauriShims).map(([find, replacement]) => ({
                      find: new RegExp(`^${find.replace(/[/.]/g, "\\$&")}$`),
                      replacement,
                  }))
                : []),
            { find: "@", replacement: resolve(import.meta.dirname, "./src") },
        ],
    },
    test: {
        environment: "jsdom",
    },
    define: {
        // In the browser there is no native menu bar, so present as "linux" to
        // get the in-page title/menu bar. Real OS checks use plugin-os (shimmed).
        "import.meta.env.VITE_PLATFORM": JSON.stringify(isWeb ? "linux" : os.platform()),
        // True in the browser build (shimmed Tauri APIs), false under the Tauri CLI and Vitest.
        "import.meta.env.VITE_IS_WEB": JSON.stringify(isWeb),
    },
});
