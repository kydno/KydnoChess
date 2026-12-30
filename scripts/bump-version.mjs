#!/usr/bin/env node
// Bumps the KydnoChess version by one. The last two parts stay single digits, so 1.1.9 is
// followed by 1.2.0 and 1.9.9 by 2.0.0. Changes it everywhere it lives:
// package.json, src-tauri/Cargo.toml and the kydnochess entry in src-tauri/Cargo.lock.
// Run from the app folder before every commit: `node scripts/bump-version.mjs`.
// Pass an explicit version to set it instead: `node scripts/bump-version.mjs 1.2.0`.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const pkgPath = join(root, "package.json");
const cargoPath = join(root, "src-tauri", "Cargo.toml");
const lockPath = join(root, "src-tauri", "Cargo.lock");

const pkg = readFileSync(pkgPath, "utf8");
const current = pkg.match(/"version":\s*"(\d+)\.(\d+)\.(\d+)"/);
if (!current) throw new Error("No version found in package.json");
const [, major, minor, patch] = current.map(Number);
// Counted as one number, which also carries over older versions such as 1.0.13 (now 1.1.3).
const count = major * 100 + minor * 10 + patch + 1;
const next =
  process.argv[2] ?? `${Math.floor(count / 100)}.${Math.floor(count / 10) % 10}.${count % 10}`;
if (!/^\d+\.\d\.\d$/.test(next)) {
  throw new Error(`Not a version with single digits after the first dot: ${next}`);
}

const replaceOnce = (path, text, pattern, replacement) => {
  if (!pattern.test(text)) throw new Error(`Version not found in ${path}`);
  writeFileSync(path, text.replace(pattern, replacement));
};

replaceOnce(pkgPath, pkg, /"version":\s*"[^"]+"/, `"version": "${next}"`);
replaceOnce(
  cargoPath,
  readFileSync(cargoPath, "utf8"),
  /(\[package\]\nname = "kydnochess"\nversion = )"[^"]+"/,
  `$1"${next}"`,
);
replaceOnce(
  lockPath,
  readFileSync(lockPath, "utf8"),
  /(name = "kydnochess"\nversion = )"[^"]+"/,
  `$1"${next}"`,
);
console.log(`KydnoChess version ${current[0].match(/[\d.]+/)[0]} → ${next}`);
