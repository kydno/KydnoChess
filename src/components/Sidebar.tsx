"use no memo";
import { AppShellSection, Stack, Tooltip } from "@mantine/core";
import {
  type Icon,
  IconChess,
  IconCpu,
  IconDatabase,
  IconFiles,
  IconSettings,
  IconUser,
} from "@tabler/icons-react";
import { Link, useMatchRoute } from "@tanstack/react-router";
import cx from "clsx";
import { useStore } from "jotai";
import { useTranslation } from "react-i18next";
import { activeTabAtom, tabsAtom } from "@/state/atoms";
import { createTab } from "@/utils/tabs";
import StockfishSetup from "./engines/StockfishSetup";
import classes from "./Sidebar.module.css";

interface NavbarLinkProps {
  icon: Icon;
  label: string;
  url: string;
  active?: boolean;
  onClick?: () => void;
}

function NavbarLink({ url, icon: Icon, label, onClick }: NavbarLinkProps) {
  const match = useMatchRoute();
  return (
    <Tooltip label={label} position="right">
      <Link
        to={url}
        onClick={onClick}
        className={cx(classes.link, {
          [classes.active]: match({ to: url, fuzzy: true }) !== false,
        })}
      >
        <Icon size="1.5rem" stroke={1.5} />
      </Link>
    </Tooltip>
  );
}

const linksdata = [
  { icon: IconChess, label: "Board", url: "/" },
  { icon: IconUser, label: "User", url: "/accounts" },
  { icon: IconFiles, label: "Files", url: "/files" },
  {
    icon: IconDatabase,
    label: "Databases",
    url: "/databases",
  },
  { icon: IconCpu, label: "Engines", url: "/engines" },
];

export function SideBar() {
  const { t } = useTranslation();
  const store = useStore();

  // Board always lands on a home (New Tab) screen: an empty one you already
  // have, or a fresh one.
  function openHomeTab() {
    const tabs = store.get(tabsAtom);
    const active = tabs.find((tab) => tab.value === store.get(activeTabAtom));
    if (active?.type === "new") return;
    const home = tabs.find((tab) => tab.type === "new");
    if (home) {
      store.set(activeTabAtom, home.value);
      return;
    }
    void createTab({
      tab: { name: t("Tab.NewTab"), type: "new" },
      setTabs: (u) => store.set(tabsAtom, u),
      setActiveTab: (u) => store.set(activeTabAtom, u),
    });
  }

  const links = linksdata.map((link) => (
    <NavbarLink
      {...link}
      label={t(`SideBar.${link.label}`)}
      key={link.label}
      onClick={link.url === "/" ? openHomeTab : undefined}
    />
  ));

  return (
    <>
      {/* Installs Stockfish when none is registered (renders nothing). */}
      <StockfishSetup />
      <AppShellSection grow>
        <Stack justify="center" gap={0}>
          {links}
        </Stack>
      </AppShellSection>
      <AppShellSection>
        <Stack justify="center" gap={0}>
          <NavbarLink icon={IconSettings} label={t("SideBar.Settings")} url="/settings" />
        </Stack>
      </AppShellSection>
    </>
  );
}
