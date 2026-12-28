import { type Draft, produce } from "immer";
import { createStore, useStore } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { GameQuery, PlayerQuery, TournamentQuery } from "@/bindings";
export interface DatabaseViewStore {
    /**
     * Databases hidden in the explorer (file paths). Everything else is shown,
     * so a newly imported database appears without any extra step.
     */
    excludedSources: string[];
    activeTab: "games" | "players" | "tournaments";
    games: {
        isFilterExpanded: boolean;
        query: GameQuery;
        selectedGame?: number;
    };
    players: {
        query: PlayerQuery;
        selectedPlayer?: string;
        /** Database the selected player row comes from. */
        selectedPlayerSource?: string;
        activeTab: "overview" | "ratings" | "openings";
    };
    tournaments: {
        query: TournamentQuery;
        selectedTournament?: string;
        /** Database the selected event row comes from. */
        selectedTournamentSource?: string;
        activeTab: "games" | "leaderboard";
    };

    /** Open one database: only `file` among `allFiles`, from its first game, unfiltered. */
    showOnlySource: (file: string, allFiles: string[]) => void;
    /** Make sure `file` is shown, keeping the other choices. */
    includeSource: (file: string) => void;
    setExcludedSources: (files: string[]) => void;
    setActiveTab: (mode: DatabaseViewStore["activeTab"]) => void;

    setGamesQuery: (filter: GameQuery) => void;
    setGamesSelectedGame: (game?: number) => void;
    toggleGamesOpenedSettings: () => void;

    setPlayersQuery: (filter: PlayerQuery) => void;
    setPlayersSelectedPlayer: (player?: string, source?: string) => void;
    setPlayersActiveTab: (value: DatabaseViewStore["players"]["activeTab"]) => void;

    setTournamentsQuery: (query: TournamentQuery) => void;
    setTournamentsSelectedTournament: (tournament?: string, source?: string) => void;
    setTournamentsActiveTab: (value: DatabaseViewStore["tournaments"]["activeTab"]) => void;
}

const defaultGamesState: DatabaseViewStore["games"] = {
    isFilterExpanded: false,
    selectedGame: undefined,
    query: {
        player1: undefined,
        range1: [0, 3000],
        player2: undefined,
        range2: [0, 3000],
        sides: "WhiteBlack",
        outcome: undefined,
        position: undefined,
        options: {
            sort: "date",
            direction: "desc",
            pageSize: 25,
            page: 1,
            skipCount: false,
        },
    },
};

const defaultPlayersState: DatabaseViewStore["players"] = {
    activeTab: "overview",
    query: {
        name: undefined,
        range: undefined,
        options: {
            page: 1,
            pageSize: 25,
            sort: "name",
            direction: "desc",
            skipCount: false,
        },
    },
};

function resetPage(games: DatabaseViewStore["games"]): DatabaseViewStore["games"] {
    return {
        ...games,
        query: {
            ...games.query,
            options: games.query.options
                ? { ...games.query.options, page: 1 }
                : games.query.options,
        },
    };
}

const defaultTournamentState: DatabaseViewStore["tournaments"] = {
    activeTab: "games",
    query: {
        name: "",
        options: {
            page: 1,
            pageSize: 25,
            sort: "name",
            direction: "desc",
            skipCount: false,
        },
    },
};

export const activeDatabaseViewStore = createStore<DatabaseViewStore>()(
    persist(
        (set) => ({
            excludedSources: [],
            activeTab: "games",
            games: defaultGamesState,
            players: defaultPlayersState,
            tournaments: defaultTournamentState,

            showOnlySource: (file, allFiles) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.excludedSources = allFiles.filter((f) => f !== file);
                        // Filters and picks left from another database would hide this one's games.
                        state.activeTab = "games";
                        state.games.query = defaultGamesState.query;
                        state.games.selectedGame = undefined;
                        state.players = defaultPlayersState;
                        state.tournaments = defaultTournamentState;
                    }),
                );
            },
            includeSource: (file) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        if (!state.excludedSources.includes(file)) return;
                        state.excludedSources = state.excludedSources.filter((f) => f !== file);
                        state.games = resetPage(state.games);
                        state.games.selectedGame = undefined;
                    }),
                );
            },
            setExcludedSources: (files) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.excludedSources = files;
                        state.games = resetPage(state.games);
                        state.games.selectedGame = undefined;
                        state.players.query.options.page = 1;
                        state.tournaments.query.options.page = 1;
                    }),
                );
            },

            setActiveTab: (mode: DatabaseViewStore["activeTab"]) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.activeTab = mode;
                    }),
                );
            },
            setGamesQuery: (query) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.games.query = query;
                    }),
                );
            },
            setGamesSelectedGame: (game) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.games.selectedGame = game;
                    }),
                );
            },
            toggleGamesOpenedSettings: () => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.games.isFilterExpanded = !state.games.isFilterExpanded;
                    }),
                );
            },

            setPlayersQuery: (query: PlayerQuery) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.players.query = query;
                    }),
                );
            },
            setPlayersActiveTab: (value: DatabaseViewStore["players"]["activeTab"]) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.players.activeTab = value;
                    }),
                );
            },
            setPlayersSelectedPlayer: (player?: string, source?: string) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.players.selectedPlayer = player;
                        state.players.selectedPlayerSource =
                            player === undefined ? undefined : source;
                    }),
                );
            },

            setTournamentsQuery: (query: TournamentQuery) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.tournaments.query = query;
                    }),
                );
            },
            setTournamentsSelectedTournament: (tournament?: string, source?: string) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.tournaments.selectedTournament = tournament;
                        state.tournaments.selectedTournamentSource =
                            tournament === undefined ? undefined : source;
                    }),
                );
            },
            setTournamentsActiveTab: (value: DatabaseViewStore["tournaments"]["activeTab"]) => {
                set(
                    produce((state: Draft<DatabaseViewStore>) => {
                        state.tournaments.activeTab = value;
                    }),
                );
            },
        }),
        {
            name: "database-view",
            storage: createJSONStorage(() => sessionStorage),
            // v0 held one opened database; the explorer now shows them all.
            version: 1,
            migrate: (persisted) => {
                const { database: _database, ...rest } = (persisted ?? {}) as Record<
                    string,
                    unknown
                >;
                return { excludedSources: [], ...rest } as unknown as DatabaseViewStore;
            },
        },
    ),
);

export function useActiveDatabaseViewStore(): DatabaseViewStore;
export function useActiveDatabaseViewStore<T>(selector: (state: DatabaseViewStore) => T): T;
export function useActiveDatabaseViewStore<T>(selector?: (state: DatabaseViewStore) => T) {
    return useStore(activeDatabaseViewStore, selector!);
}
