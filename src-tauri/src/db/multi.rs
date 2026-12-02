//! Querying several game databases as one list ("Databases" explorer).
//!
//! Each database is queried on its own pool, so nothing is attached or copied
//! and game ids stay those of their own file. A page is built like this:
//! 1. every source returns the ids and sort keys of its first `page * pageSize`
//!    matching games, in a total order (sort key, then id);
//! 2. those sorted lists are merged, keeping each source's own order, and the
//!    requested page is sliced out;
//! 3. only the games on that page are read in full.

use super::*;
use std::cmp::Ordering;

#[derive(Clone, Serialize, Type)]
pub struct MultiGamesResponse {
    pub data: Vec<NormalizedGame>,
    /// `sources[i]` is the database file `data[i]` comes from.
    pub sources: Vec<String>,
    pub count: Option<i32>,
}

/// One game's position in its source's ordering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SortEntry {
    pub key: Option<f64>,
    pub id: i32,
}

fn sort_key_expr(sort: &GameSort) -> &'static str {
    match sort {
        GameSort::Id => "id::DOUBLE",
        GameSort::Date => "epoch_ms(utc_timestamp)::DOUBLE",
        GameSort::WhiteElo => "white_rating::DOUBLE",
        GameSort::BlackElo => "black_rating::DOUBLE",
        GameSort::AverageElo => {
            "((COALESCE(white_rating::INTEGER, 0) + COALESCE(black_rating::INTEGER, 0)) / 2.0)::DOUBLE"
        }
        GameSort::PlyCount => "ply_count::DOUBLE",
    }
}

/// Order of two sort keys: missing keys last in both directions.
fn compare_keys(a: Option<f64>, b: Option<f64>, desc: bool) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(x), Some(y)) => {
            let ordering = x.partial_cmp(&y).unwrap_or(Ordering::Equal);
            if desc {
                ordering.reverse()
            } else {
                ordering
            }
        }
    }
}

/// Order of two entries of the same source: by key, then by id in the same
/// direction. Matches the SQL used per source.
#[cfg(test)]
fn compare_entries(a: &SortEntry, b: &SortEntry, desc: bool) -> Ordering {
    compare_keys(a.key, b.key, desc).then_with(|| {
        let by_id = a.id.cmp(&b.id);
        if desc {
            by_id.reverse()
        } else {
            by_id
        }
    })
}

/// Merges per-source lists that are each already sorted and returns the
/// `(source index, id)` pairs of the merged positions `offset..offset + size`.
/// Each source's own order is kept; between sources the earlier one wins ties.
pub(crate) fn merge_page(
    lists: &[Vec<SortEntry>],
    desc: bool,
    offset: usize,
    size: usize,
) -> Vec<(usize, i32)> {
    let mut heads = vec![0usize; lists.len()];
    let mut page = Vec::with_capacity(size);
    let mut position = 0usize;
    while page.len() < size {
        let mut best: Option<usize> = None;
        for (source, list) in lists.iter().enumerate() {
            let Some(entry) = list.get(heads[source]) else {
                continue;
            };
            best = match best {
                Some(current)
                    if compare_keys(entry.key, lists[current][heads[current]].key, desc)
                        != Ordering::Less =>
                {
                    Some(current)
                }
                _ => Some(source),
            };
        }
        let Some(source) = best else { break };
        if position >= offset {
            page.push((source, lists[source][heads[source]].id));
        }
        heads[source] += 1;
        position += 1;
    }
    page
}

fn where_sql(query: &GameQuery) -> String {
    let clauses = build_game_where_clauses(query);
    if clauses.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", clauses.join(" AND "))
    }
}

fn read_sort_entries(
    db: &Connection,
    query: &GameQuery,
    options: &QueryOptions<GameSort>,
    limit: usize,
) -> Result<Vec<SortEntry>, Error> {
    let dir = match options.direction {
        SortDirection::Asc => "ASC",
        SortDirection::Desc => "DESC",
    };
    let sql = format!(
        "SELECT id, {key} AS sort_key FROM games {where_sql}
         ORDER BY sort_key {dir} NULLS LAST, id {dir}
         LIMIT {limit};",
        key = sort_key_expr(&options.sort),
        where_sql = where_sql(query),
    );
    let entries = db
        .prepare(&sql)?
        .query_map([], |row| {
            Ok(SortEntry {
                id: row.get(0)?,
                key: row.get(1)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(entries)
}

fn read_games_by_id(db: &Connection, ids: &[i32]) -> Result<HashMap<i32, NormalizedGame>, Error> {
    if ids.is_empty() {
        return Ok(HashMap::new());
    }
    let list = ids
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!("SELECT {NORMALIZED_GAME_COLUMNS} FROM games WHERE id IN ({list});");
    let games = db
        .prepare(&sql)?
        .query_map([], parse_normalized_game)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(games.into_iter().map(|game| (game.id, game)).collect())
}

/// Games matching `query` from all `files`, sorted and paged as one list.
/// `count` is the total number of matches across all files.
#[tauri::command]
#[specta::specta]
pub async fn get_games_multi(
    files: Vec<PathBuf>,
    query: GameQuery,
    state: tauri::State<'_, AppState>,
) -> Result<MultiGamesResponse, Error> {
    let mut unique: Vec<PathBuf> = Vec::new();
    for file in files {
        if !unique.contains(&file) {
            unique.push(file);
        }
    }

    let options = query.options.clone().unwrap_or_default();
    let page = options.page.unwrap_or(1).max(1) as usize;
    let size = options.page_size.unwrap_or(25).clamp(1, 1000) as usize;
    let offset = (page - 1) * size;
    let desc = options.direction == SortDirection::Desc;
    let where_sql = where_sql(&query);

    let mut connections = Vec::with_capacity(unique.len());
    let mut lists = Vec::with_capacity(unique.len());
    let mut count = if options.skip_count { None } else { Some(0i32) };
    for file in &unique {
        let pool = get_duckdb_pool(&state, file)?;
        let db = pool.get()?;
        lists.push(read_sort_entries(&db, &query, &options, offset + size)?);
        if let Some(total) = count.as_mut() {
            let sql = format!("SELECT COUNT(*) FROM games {where_sql};");
            *total += db.query_row(&sql, [], |row| row.get::<_, i32>(0))?;
        }
        connections.push(db);
    }

    let page_entries = merge_page(&lists, desc, offset, size);

    let mut by_source: Vec<HashMap<i32, NormalizedGame>> = Vec::with_capacity(unique.len());
    for (source, db) in connections.iter().enumerate() {
        let ids: Vec<i32> = page_entries
            .iter()
            .filter(|(s, _)| *s == source)
            .map(|(_, id)| *id)
            .collect();
        by_source.push(read_games_by_id(db, &ids)?);
    }

    let mut data = Vec::with_capacity(page_entries.len());
    let mut sources = Vec::with_capacity(page_entries.len());
    for (source, id) in page_entries {
        // A game deleted between the two reads is simply left out.
        if let Some(game) = by_source[source].remove(&id) {
            data.push(game);
            sources.push(unique[source].to_string_lossy().into_owned());
        }
    }

    Ok(MultiGamesResponse {
        data,
        sources,
        count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(key: Option<f64>, id: i32) -> SortEntry {
        SortEntry { key, id }
    }

    /// Sorts every source the way SQL does, then checks that paging through
    /// the merge visits every game exactly once, in globally sorted order.
    fn check_paging(mut lists: Vec<Vec<SortEntry>>, desc: bool, size: usize) {
        for list in lists.iter_mut() {
            list.sort_by(|a, b| compare_entries(a, b, desc));
        }
        let total: usize = lists.iter().map(Vec::len).sum();
        let mut seen = Vec::new();
        let mut page = 0;
        loop {
            let offset = page * size;
            // Each source only needs its first offset + size entries.
            let truncated: Vec<Vec<SortEntry>> = lists
                .iter()
                .map(|l| l.iter().take(offset + size).copied().collect())
                .collect();
            let result = merge_page(&truncated, desc, offset, size);
            if result.is_empty() {
                break;
            }
            assert!(result.len() <= size);
            seen.extend(result);
            page += 1;
        }
        assert_eq!(seen.len(), total);
        let mut unique = seen.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), total, "a game appeared twice");
        let entry = |(s, id): (usize, i32)| *lists[s].iter().find(|x| x.id == id).unwrap();
        for pair in seen.windows(2) {
            let (a, b) = (entry(pair[0]), entry(pair[1]));
            assert_ne!(compare_keys(a.key, b.key, desc), Ordering::Greater, "{a:?} before {b:?}");
        }
    }

    #[test]
    fn merges_newest_first_across_sources() {
        let chesscom = vec![e(Some(50.0), 0), e(Some(30.0), 1), e(Some(10.0), 2)];
        let lichess = vec![e(Some(40.0), 0), e(Some(20.0), 1)];
        let page = merge_page(&[chesscom, lichess], true, 0, 10);
        assert_eq!(page, vec![(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]);
    }

    #[test]
    fn slices_later_pages() {
        let a = vec![e(Some(5.0), 1), e(Some(3.0), 2), e(Some(1.0), 3)];
        let b = vec![e(Some(4.0), 7), e(Some(2.0), 8)];
        assert_eq!(merge_page(&[a.clone(), b.clone()], true, 2, 2), vec![(0, 2), (1, 8)]);
        assert_eq!(merge_page(&[a, b], true, 4, 2), vec![(0, 3)]);
    }

    #[test]
    fn missing_keys_sort_last_in_both_directions() {
        let a = vec![e(Some(1.0), 1), e(None, 2)];
        let b = vec![e(Some(2.0), 1), e(None, 3)];
        let mut sorted_a = a.clone();
        sorted_a.sort_by(|x, y| compare_entries(x, y, true));
        assert_eq!(sorted_a, a);
        let asc = merge_page(&[a.clone(), b.clone()], false, 0, 10);
        assert_eq!(asc, vec![(0, 1), (1, 1), (0, 2), (1, 3)]);
        let desc = merge_page(&[a.clone(), b.clone()], true, 0, 10);
        // Sources are already in their own order; desc reorders the keyed ones.
        assert_eq!(desc[..2], [(1, 1), (0, 1)]);
        assert_eq!(&desc[2..], &[(0, 2), (1, 3)]);
    }

    #[test]
    fn ties_keep_each_source_in_order_and_never_repeat() {
        // Many games with the same key (e.g. ply count 40) in both sources.
        let a: Vec<_> = (0..23).map(|id| e(Some((id % 3) as f64), id)).collect();
        let b: Vec<_> = (0..17).map(|id| e(Some((id % 2) as f64), id)).collect();
        let c: Vec<_> = (0..5).map(|id| e(None, id)).collect();
        for size in [1, 2, 3, 7, 10, 25] {
            check_paging(vec![a.clone(), b.clone(), c.clone()], true, size);
            check_paging(vec![a.clone(), b.clone(), c.clone()], false, size);
        }
    }

    #[test]
    fn empty_sources_are_fine() {
        assert!(merge_page(&[vec![], vec![]], true, 0, 25).is_empty());
        let a = vec![e(Some(1.0), 4)];
        assert_eq!(merge_page(&[vec![], a], true, 0, 25), vec![(1, 4)]);
    }

    #[test]
    fn reads_and_merges_two_real_databases() {
        let dir = tempfile::tempdir().unwrap();
        let open = |name: &str, rows: &str| {
            let db = Connection::open(dir.path().join(name)).unwrap();
            db.execute_batch(include_str!("init-database.sql")).unwrap();
            // A template game (id 0) supplies valid encoded moves for the rows.
            db.execute_batch("INSERT INTO games (white) VALUES ('template');").unwrap();
            update_game(&db, 0, "1. e4 e5 *").unwrap();
            db.execute_batch(&format!(
                "INSERT INTO games (white, black, ply_count, utc_timestamp) VALUES {rows};
                 UPDATE games SET movedata = (SELECT movedata FROM games WHERE id = 0),
                     fen = NULL, annotations = NULL WHERE id > 0;
                 DELETE FROM games WHERE id = 0;"
            ))
            .unwrap();
            db
        };
        let a = open(
            "a.duckdb",
            "('A1', 'x', 40, '2024-01-03 10:00:00'), ('A2', 'x', 40, '2024-01-01 10:00:00'), ('A3', 'x', 40, NULL)",
        );
        let b = open(
            "b.duckdb",
            "('B1', 'x', 40, '2024-01-02 10:00:00'), ('B2', 'x', 40, '2024-01-04 10:00:00')",
        );
        let date_desc = QueryOptions {
            skip_count: true,
            page: None,
            page_size: None,
            sort: GameSort::Date,
            direction: SortDirection::Desc,
        };
        let query = GameQuery::new();
        let lists = vec![
            read_sort_entries(&a, &query, &date_desc, 10).unwrap(),
            read_sort_entries(&b, &query, &date_desc, 10).unwrap(),
        ];
        let page = merge_page(&lists, true, 0, 10);
        let names: Vec<String> = page
            .iter()
            .map(|(s, id)| {
                let db = if *s == 0 { &a } else { &b };
                read_games_by_id(db, &[*id]).unwrap().remove(id).unwrap().white
            })
            .collect();
        assert_eq!(names, ["B2", "A1", "B1", "A2", "A3"]);

        // Equal ply counts: order is by id within a source, stable across limits.
        let ply = QueryOptions {
            sort: GameSort::PlyCount,
            ..date_desc
        };
        let short = read_sort_entries(&a, &query, &ply, 2).unwrap();
        let long = read_sort_entries(&a, &query, &ply, 3).unwrap();
        assert_eq!(short[..], long[..2]);
    }
}
