// Native app menus don't exist in a browser; the in-page top bar is used instead.
class Item {
    async setAsAppMenu() {
        return null;
    }
    async setAsWindowMenu() {
        return null;
    }
    async popup() {}
    async append() {}
}
export class Menu extends Item {
    static async new(_opts?: unknown) {
        return new Menu();
    }
}
export class Submenu extends Item {
    static async new(_opts?: unknown) {
        return new Submenu();
    }
}
export class MenuItem extends Item {
    static async new(_opts?: unknown) {
        return new MenuItem();
    }
}
export class PredefinedMenuItem extends Item {
    static async new(_opts?: unknown) {
        return new PredefinedMenuItem();
    }
}
