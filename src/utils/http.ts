import { getVersion } from "@tauri-apps/api/app";

const APP_NAME = "KydnoChess";
// The contact link sites like lichess and chess.com see in the User-Agent.
const APP_REPO = "https://github.com/kydno/KydnoChess";

let userAgent = APP_NAME;

export async function initUserAgent(): Promise<void> {
    try {
        const version = await getVersion();
        userAgent = `${APP_NAME}/${version} (${APP_REPO})`;
    } catch {
        userAgent = `${APP_NAME} (${APP_REPO})`;
    }
}

export function apiHeaders(extra?: Record<string, string>): Record<string, string> {
    return {
        "User-Agent": userAgent,
        ...extra,
    };
}
