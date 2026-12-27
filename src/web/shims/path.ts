import { env } from "../backend";

export enum BaseDirectory {
    Audio = 1,
    Cache = 2,
    Config = 3,
    Data = 4,
    LocalData = 5,
    Document = 6,
    Download = 7,
    Picture = 8,
    Public = 9,
    Video = 10,
    Resource = 11,
    Temp = 12,
    AppConfig = 13,
    AppData = 14,
    AppLocalData = 15,
    AppCache = 16,
    AppLog = 17,
    Desktop = 18,
    Executable = 19,
    Font = 20,
    Home = 21,
    Runtime = 22,
    Template = 23,
}

export function baseDirPath(dir: BaseDirectory): string {
    switch (dir) {
        case BaseDirectory.AppData:
            return env.appData;
        case BaseDirectory.AppLocalData:
            return env.appLocalData;
        case BaseDirectory.AppConfig:
            return env.appConfig;
        case BaseDirectory.AppCache:
            return env.appCache;
        case BaseDirectory.AppLog:
            return env.appLog;
        case BaseDirectory.Document:
            return env.document ?? env.home;
        case BaseDirectory.Download:
            return env.download ?? env.home;
        case BaseDirectory.Home:
            return env.home;
        case BaseDirectory.Temp:
            return env.temp;
        case BaseDirectory.Resource:
            return env.resource;
        default:
            throw new Error(
                `BaseDirectory ${BaseDirectory[dir]} is not supported in the browser port`,
            );
    }
}

const SEP = env.sep || "/";

function normalizeParts(path: string): string {
    const abs = path.startsWith("/");
    const out: string[] = [];
    for (const part of path.split("/")) {
        if (!part || part === ".") continue;
        if (part === "..") {
            if (out.length && out[out.length - 1] !== "..") out.pop();
            else if (!abs) out.push("..");
        } else out.push(part);
    }
    const joined = out.join("/");
    return abs ? `/${joined}` : joined || ".";
}

export function sep(): string {
    return SEP;
}
export function delimiter(): string {
    return ":";
}

export async function appDataDir() {
    return env.appData;
}
export async function appLocalDataDir() {
    return env.appLocalData;
}
export async function appConfigDir() {
    return env.appConfig;
}
export async function appCacheDir() {
    return env.appCache;
}
export async function appLogDir() {
    return env.appLog;
}
export async function documentDir() {
    return env.document ?? env.home;
}
export async function downloadDir() {
    return env.download ?? env.home;
}
export async function homeDir() {
    return env.home;
}
export async function tempDir() {
    return env.temp;
}
export async function resourceDir() {
    return env.resource;
}
export async function resolveResource(resourcePath: string) {
    return normalizeParts(`${env.resource}/${resourcePath}`);
}

export async function normalize(path: string) {
    return normalizeParts(path);
}
export async function join(...paths: string[]) {
    return normalizeParts(paths.filter(Boolean).join("/"));
}
export async function resolve(...paths: string[]) {
    let acc = "";
    for (const p of paths) {
        if (!p) continue;
        acc = p.startsWith("/") ? p : acc ? `${acc}/${p}` : p;
    }
    if (!acc.startsWith("/")) acc = `${env.home}/${acc}`;
    return normalizeParts(acc);
}
export async function dirname(path: string) {
    const n = normalizeParts(path);
    const i = n.lastIndexOf("/");
    if (i < 0) return ".";
    if (i === 0) return "/";
    return n.slice(0, i);
}
export async function basename(path: string, ext?: string) {
    const trimmed = path.replace(/\/+$/, "");
    let base = trimmed.slice(trimmed.lastIndexOf("/") + 1);
    if (ext && base.endsWith(ext)) base = base.slice(0, -ext.length);
    return base;
}
export async function extname(path: string) {
    const base = await basename(path);
    const i = base.lastIndexOf(".");
    return i > 0 ? base.slice(i + 1) : "";
}
export async function isAbsolute(path: string) {
    return path.startsWith("/");
}
