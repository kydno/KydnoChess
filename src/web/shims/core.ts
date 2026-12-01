import { rawFileUrl, wsInvoke } from "../backend";

export async function invoke<T>(cmd: string, args: Record<string, unknown> = {}): Promise<T> {
    return wsInvoke<T>(cmd, args ?? {});
}

export function convertFileSrc(filePath: string, _protocol = "asset"): string {
    return rawFileUrl(filePath);
}

export function isTauri(): boolean {
    return false;
}

export class Channel<T = unknown> {
    id = 0;
    onmessage: (response: T) => void = () => {};
    constructor(onmessage?: (response: T) => void) {
        if (onmessage) this.onmessage = onmessage;
    }
    toJSON() {
        return "__CHANNEL__:0";
    }
}
