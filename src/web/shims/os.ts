import { env } from "../backend";

export type Platform =
    | "linux"
    | "macos"
    | "ios"
    | "freebsd"
    | "dragonfly"
    | "netbsd"
    | "openbsd"
    | "solaris"
    | "android"
    | "windows";
export type OsType = "linux" | "windows" | "macos" | "ios" | "android";
export type Arch = string;
export type Family = "unix" | "windows";

export function platform(): Platform {
    return env.platform as Platform;
}
export function type(): OsType {
    return env.platform as OsType;
}
export function arch(): Arch {
    return env.arch === "aarch64" ? "aarch64" : env.arch;
}
export function family(): Family {
    return env.family as Family;
}
export function version(): string {
    const m = navigator.userAgent.match(/Mac OS X ([\d_]+)/);
    return m ? m[1].replace(/_/g, ".") : "unknown";
}
export function eol(): string {
    return env.platform === "windows" ? "\r\n" : "\n";
}
export function exeExtension(): string {
    return env.platform === "windows" ? "exe" : "";
}
export async function locale(): Promise<string | null> {
    return navigator.language ?? null;
}
export async function hostname(): Promise<string | null> {
    return location.hostname;
}
