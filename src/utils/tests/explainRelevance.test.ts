import { describe, expect, it } from "vitest";
import { mentionsMove } from "../explainRelevance";

const dxe4 = { san: "dxe4", ply: 26, whiteSanBefore: "e4", uniqueInGame: false };
const qd4 = { san: "Qd4+", ply: 27, whiteSanBefore: null, uniqueInGame: false };

describe("mentionsMove", () => {
    it("matches Black moves written with a move number", () => {
        expect(mentionsMove("After 13... dxe4 the knight hangs", dxe4)).toBe(true);
        expect(mentionsMove("13...dxe4 was a mistake", dxe4)).toBe(true);
        expect(mentionsMove("13…dxe4", dxe4)).toBe(true);
        expect(mentionsMove("13. e4 dxe4 opens the d-file", dxe4)).toBe(true);
    });

    it("matches White moves and ignores check signs", () => {
        expect(mentionsMove("14. Qd4 attacks the rook", qd4)).toBe(true);
        expect(mentionsMove("14.Qd4+! wins", qd4)).toBe(true);
    });

    it("doesn't match other move numbers, sides or longer SANs", () => {
        expect(mentionsMove("3... dxe4", dxe4)).toBe(false);
        expect(mentionsMove("113... dxe4", dxe4)).toBe(false);
        expect(mentionsMove("13. dxe4", dxe4)).toBe(false);
        expect(mentionsMove("14... Qd4", qd4)).toBe(false);
        expect(mentionsMove("14. Qd4xd5", qd4)).toBe(false);
    });

    it("only matches a bare SAN when it's unique in the game", () => {
        expect(mentionsMove("taking with dxe4 was bad", dxe4)).toBe(false);
        expect(mentionsMove("taking with dxe4 was bad", { ...dxe4, uniqueInGame: true })).toBe(
            true,
        );
        expect(mentionsMove("Nxe4 instead", { ...dxe4, uniqueInGame: true })).toBe(false);
        expect(mentionsMove("**dxe4** was bad", { ...dxe4, uniqueInGame: true })).toBe(true);
    });
});
