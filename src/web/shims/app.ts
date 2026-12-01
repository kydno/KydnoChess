import { env } from "../backend";

export async function getVersion() {
    return env.version;
}
export async function getTauriVersion() {
    return `${env.tauriVersion} (browser port)`;
}
export async function getName() {
    return "KydnoChess";
}
export async function getIdentifier() {
    return "org.encroissant.app";
}
