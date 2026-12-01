# KydnoChess — notes for agents

KydnoChess is a fork of En Croissant (Tauri chess GUI) that also runs in the browser
with a local Rust server. See [WEB.md](./WEB.md) for how the browser port works and how
to run it.

## Versioning (required on every commit)

- KydnoChess started at **v1.0.0** (the rebrand from En Croissant).
- **Every git commit bumps the patch version by exactly one**: 1.0.0 → 1.0.1 → 1.0.2 …
  Do it as part of the commit itself, not in a follow-up commit, and only once per commit
  (amending a commit does not bump again).
- The version lives in three places that must always match:
  - `package.json` → `"version"`
  - `src-tauri/Cargo.toml` → `[package] version` (the app reads its version from here;
    `tauri.conf.json` has no version of its own)
  - `src-tauri/Cargo.lock` → the `kydnochess` package entry
- Bump all three with: `node scripts/bump-version.mjs` (or `node scripts/bump-version.mjs X.Y.Z`
  to set a specific version, e.g. for a minor or major release the user asks for).
- Use the new version in the commit message, e.g. `v1.0.3: <summary>`.

## Branding

- The product name is **KydnoChess** everywhere users can see it.
- Kept on purpose (renaming them would lose user data or break features):
  - `org.encroissant.app` identifier (decides where settings, engines and logs are stored)
  - the `Documents/EnCroissant` data folder (`src/utils/directories.ts`)
  - `encroissant.org` URLs (engine/database download lists, upstream services)
  - the `encroissant://` deep-link scheme
  - the "Forced En Croissant" anarchy setting (an en-passant pun)
- Keep the GPL-3.0 licence and the credit to En Croissant (README, About dialog).

## Working rules

- Ask the user before removing large existing UI; additive changes are fine.
