import { post } from "../backend";

export async function openUrl(url: string | URL, _openWith?: string) {
    window.open(String(url), "_blank", "noopener");
}
export async function openPath(path: string, _openWith?: string) {
    await post("/open", { target: path });
}
export async function revealItemInDir(path: string) {
    await post("/open", { target: path.replace(/\/[^/]*$/, "") || "/" });
}
