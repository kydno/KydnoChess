#!/usr/bin/env node
// Bumps the KydnoChess patch version (x.y.z → x.y.z+1) everywhere it lives:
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
const next = process.argv[2] ?? `${major}.${minor}.${patch + 1}`;
if (!/^\d+\.\d+\.\d+$/.test(next)) throw new Error(`Not a version: ${next}`);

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
