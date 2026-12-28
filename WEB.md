# KydnoChess in the browser

This fork runs KydnoChess as a normal web page served from your own machine.
The original Rust backend is unchanged (DuckDB databases, PGN, UCI engines, puzzles).
It now runs as a small local server instead of inside a Tauri window.

```
browser ──► Vite (http://localhost:1420) ──/api──► Rust backend (127.0.0.1:1422)
```

## Run

Requirements: Node + pnpm, and Rust (`brew install rustup && rustup-init -y`).

```sh
pnpm install
pnpm web          # builds and starts the backend, then serves http://localhost:1420
```

Or in two terminals: `pnpm web:backend` and `pnpm web:frontend`.

## How it works

- `src-tauri/src/web.rs` is an axum server started from the Tauri `setup` hook.
  It runs with no windows and no dock icon on macOS.
  - Every backend command is callable by its Tauri name, with camelCase args.
  - Backend events go out over one WebSocket (`/api/ws`).
  - Command calls also go over that WebSocket. Long-running commands such as an
    engine search stay pending as long as the engine runs, so plain HTTP requests
    would use up the browser's per-host connection limit.
  - It also provides filesystem, path, native file dialog (macOS `osascript`),
    "open with OS", and a CORS-free HTTP proxy for Lichess, Chess.com and others.
- `src/web/shims/*` replace each `@tauri-apps/*` import through Vite aliases
  (`vite.config.ts`). Application code is untouched apart from one reload fix in
  `BoardsPage.tsx`. The desktop window is disabled (`"windows": []` in
  `tauri.conf.json`), so `pnpm dev` no longer opens a desktop app.

## Security

The backend can read and write any file your user can, so it is locked down:

- It binds to `127.0.0.1` only.
- It rejects requests whose `Host` isn't localhost, which blocks DNS rebinding, and
  whose `Origin` isn't the app itself (ports 1420 and 1422, or
  `EN_CROISSANT_FRONTEND_PORT` and `EN_CROISSANT_WEB_PORT`).
- Non-GET requests, and everything sent through the proxy, must carry an
  `x-kydnochess` header. That forces a CORS preflight, which the server never approves.
- It refuses to be opened as a page (`Sec-Fetch-Mode: navigate`) and sends
  `Content-Security-Policy: sandbox`. Otherwise a link in somebody else's PGN could
  show a website through the proxy with the app's own rights.
- It rejects anything the browser marks `Sec-Fetch-Site: cross-site`, so other
  websites can't load files or use the proxy through image or script tags.
- AI API keys (Explain why) are stored only in your browser's local storage and
  are sent only to the provider they belong to, through the local proxy.
- The AI model picker also reads two public lists, without a key or anything about you:
  OpenRouter's models and the LLM Chess Benchmark leaderboard (once a day).
- Idle engine processes are shut down automatically. Large networks such as
  Lc0 BT4 use several GB each.

Don't expose port 1422 or 1420 to a network.

## Differences from the desktop app

- File and folder pickers are native macOS dialogs opened by the backend. They can
  appear behind the browser window. On other OSes the app asks you to type a path.
- Drag-and-drop of PGN files from Finder isn't supported, because browsers don't
  expose real file paths. Use File → Open instead.
- No native menu bar. The in-page title bar menu is used instead.
- Auto-updater, deep links (`encroissant://`), and command-line file opening are no-ops.
- There are no window minimize/maximize/close buttons, no Hide/Quit/Exit or
  "Check for updates" menu items, and no title bar setting.
- Shortcuts the browser keeps for itself are remapped: New tab ⌃T, Close tab ⌃W,
  Toggle tab bar ⌃⇧T, Settings ⌃, on macOS (Alt+T, Alt+W, Alt+Shift+T, Alt+, elsewhere).
- Closing every KydnoChess tab stops all running analysis engines, just as
  quitting the desktop app does.
- Requests to Lichess, Chess.com and similar sites go through the backend with the
  app's own `KydnoChess/<version>` User-Agent, as on desktop.
  The browser's identity is never forwarded.
