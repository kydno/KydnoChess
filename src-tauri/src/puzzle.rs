use std::{
    collections::{HashMap, VecDeque},
    fs::remove_file,
    path::{Path, PathBuf},
    sync::Mutex,
};

use duckdb::{params_from_iter, AccessMode, Config, Connection};
use once_cell::sync::Lazy;
use serde::Serialize;
use specta::Type;

use crate::{db::Puzzle, error::Error};

fn is_legacy_database(path: &Path) -> Result<bool, std::io::Error> {
    let mut header = [0; 16];
    std::io::Read::read_exact(&mut std::fs::File::open(path)?, &mut header)?;
    Ok(&header == b"SQLite format 3\0")
}

pub fn open_database(path: &Path) -> Result<Connection, Error> {
    if is_legacy_database(path)? {
        return Err(std::io::Error::other(
            "This puzzle database uses the old SQLite format. Download the latest DuckDB puzzle database.",
        ).into());
    }
    Ok(Connection::open_with_flags(
        path,
        Config::default().access_mode(AccessMode::ReadOnly)?,
    )?)
}

/// Puzzles drawn ahead for each file, so that switching between sets doesn't
/// query them (up to millions of rows) again for every puzzle.
static PUZZLE_CACHE: Lazy<Mutex<HashMap<String, PuzzleCache>>> = Lazy::new(Mutex::default);

#[derive(Debug, Clone, PartialEq)]
struct PuzzleFilter {
    min_rating: u16,
    max_rating: u16,
    theme: Option<String>,
}

#[derive(Debug)]
struct PuzzleCache {
    filter: PuzzleFilter,
    puzzles: VecDeque<Puzzle>,
}

/// Drops the puzzles drawn ahead from a file that has changed.
pub fn forget(file: &str) {
    PUZZLE_CACHE.lock().unwrap().remove(file);
}

const PUZZLES_AHEAD: usize = 20;

/// Which puzzles to draw, in the order they are tried.
#[derive(Clone, Copy)]
enum Draw {
    /// Random ones within the rating range.
    InRange,
    /// The ones closest to the range, for sets that have none in it.
    Nearest,
}

fn draw_puzzles(
    db: &Connection,
    filter: &PuzzleFilter,
    exclude: &[i32],
    draw: Draw,
) -> Result<VecDeque<Puzzle>, Error> {
    let (min, max) = (filter.min_rating, filter.max_rating);
    let mut wanted = String::from("true");
    let mut order = String::from("random()");
    match draw {
        Draw::InRange => wanted.push_str(&format!(" AND rating BETWEEN {min} AND {max}")),
        Draw::Nearest => {
            order = format!("greatest({min} - rating, rating - {max}, 0), random()");
        }
    }
    if !exclude.is_empty() {
        let ids: Vec<String> = exclude.iter().map(i32::to_string).collect();
        wanted.push_str(&format!(" AND id NOT IN ({})", ids.join(",")));
    }
    if filter.theme.is_some() {
        wanted.push_str(
            " AND id IN (SELECT puzzle_id FROM puzzle_themes
              WHERE theme_id IN (SELECT id FROM themes WHERE name = ?))",
        );
    }
    // Picking ids first avoids reading the text of every puzzle in range.
    let query = format!(
        "SELECT id, fen, moves, rating, rating_deviation, popularity, nb_plays FROM puzzles
         WHERE id IN (SELECT id FROM puzzles WHERE {wanted} ORDER BY {order} LIMIT {PUZZLES_AHEAD})
         ORDER BY {order}"
    );
    let puzzles = db
        .prepare(&query)?
        .query_map(params_from_iter(&filter.theme), |row| {
            Ok(Puzzle {
                id: row.get(0)?,
                fen: row.get(1)?,
                moves: row.get(2)?,
                rating: row.get(3)?,
                rating_deviation: row.get(4)?,
                popularity: row.get(5)?,
                nb_plays: row.get(6)?,
            })
        })?
        .collect::<Result<_, _>>()?;
    Ok(puzzles)
}

/// A random puzzle in the rating range that isn't in `exclude` (puzzles already
/// seen, latest last). Small sets run out, so failing that it is the closest one
/// outside the range, and once every puzzle has been seen, one of those again.
#[tauri::command]
#[specta::specta]
pub fn get_puzzle(
    file: String,
    min_rating: u16,
    max_rating: u16,
    theme: Option<String>,
    exclude: Vec<i32>,
) -> Result<Puzzle, Error> {
    let filter = PuzzleFilter {
        min_rating,
        max_rating,
        theme,
    };
    if let Some(cache) = PUZZLE_CACHE.lock().unwrap().get_mut(&file) {
        if cache.filter == filter {
            while let Some(puzzle) = cache.puzzles.pop_front() {
                if !exclude.contains(&puzzle.id) {
                    return Ok(puzzle);
                }
            }
        }
    }

    // The lock isn't held here: other sets stay usable during a slow query.
    let db = open_database(Path::new(&file))?;
    let mut puzzles = draw_puzzles(&db, &filter, &exclude, Draw::InRange)?;
    if puzzles.is_empty() {
        puzzles = draw_puzzles(&db, &filter, &exclude, Draw::Nearest)?;
    }
    let all_seen = puzzles.is_empty();
    if all_seen {
        // Not the one just played, unless it is the only one.
        let last = &exclude[exclude.len().saturating_sub(1)..];
        for (exclude, draw) in [
            (last, Draw::InRange),
            (last, Draw::Nearest),
            (&[], Draw::Nearest),
        ] {
            puzzles = draw_puzzles(&db, &filter, exclude, draw)?;
            if !puzzles.is_empty() {
                break;
            }
        }
    }
    let puzzle = puzzles.pop_front().ok_or(Error::NoPuzzles)?;
    if !all_seen {
        PUZZLE_CACHE
            .lock()
            .unwrap()
            .insert(file, PuzzleCache { filter, puzzles });
    }
    Ok(puzzle)
}

#[derive(Serialize, Type)]
#[serde(rename_all = "camelCase")]
pub struct PuzzleDatabaseInfo {
    title: String,
    description: String,
    puzzle_count: i32,
    storage_size: u64,
    path: String,
}

#[tauri::command]
#[specta::specta]
pub async fn get_puzzle_db_info(file: PathBuf) -> Result<Option<PuzzleDatabaseInfo>, Error> {
    database_info(file)
}

fn database_info(path: PathBuf) -> Result<Option<PuzzleDatabaseInfo>, Error> {
    match is_legacy_database(&path) {
        // An SQLite file: an old puzzle set, or something else that isn't ours to delete.
        Ok(true) => return Ok(None),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
        Ok(false) => {}
    }
    let db = open_database(&path)?;
    let puzzle_count = db.query_row("SELECT COUNT(*) FROM puzzles", [], |row| row.get(0))?;

    let storage_size = path.metadata()?.len();
    let filename = path.file_name().expect("get filename").to_string_lossy();

    Ok(Some(PuzzleDatabaseInfo {
        title: filename.to_string(),
        description: "".to_string(),
        puzzle_count,
        storage_size,
        path: path.to_string_lossy().to_string(),
    }))
}

#[tauri::command]
#[specta::specta]
pub fn delete_puzzle_database(file: String) -> Result<(), Error> {
    match remove_file(&file) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    forget(&file);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn get_puzzle_themes(file: String) -> Result<Vec<String>, Error> {
    let db = open_database(Path::new(&file))?;
    let mut statement = db.prepare("SELECT name FROM themes ORDER BY name")?;
    let result = statement
        .query_map([], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    Ok(result)
}

#[tauri::command]
#[specta::specta]
pub fn get_themes_for_puzzle(file: String, puzzle_id: i32) -> Result<Vec<String>, Error> {
    let db = open_database(Path::new(&file))?;
    let mut statement = db.prepare(
        "SELECT t.name FROM themes t JOIN puzzle_themes pt ON t.id = pt.theme_id
         WHERE pt.puzzle_id = ? ORDER BY t.name",
    )?;
    let result = statement
        .query_map([puzzle_id], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_set(path: &Path, ratings: &[i32]) {
        let db = Connection::open(path).unwrap();
        db.execute_batch(
            "CREATE TABLE puzzles (id INTEGER PRIMARY KEY, fen VARCHAR NOT NULL,
             moves VARCHAR NOT NULL, rating INTEGER NOT NULL, rating_deviation INTEGER NOT NULL,
             popularity INTEGER NOT NULL, nb_plays INTEGER NOT NULL);
             CREATE TABLE themes (id INTEGER PRIMARY KEY, name VARCHAR NOT NULL);
             CREATE TABLE puzzle_themes (puzzle_id INTEGER NOT NULL, theme_id INTEGER NOT NULL);
             INSERT INTO themes VALUES (1, 'fork');
             INSERT INTO puzzle_themes VALUES (1, 1);",
        )
        .unwrap();
        for (i, rating) in ratings.iter().enumerate() {
            db.execute(
                "INSERT INTO puzzles VALUES (?, '', '', ?, 80, 0, 0)",
                [i as i32 + 1, *rating],
            )
            .unwrap();
        }
    }

    #[test]
    fn small_sets_never_run_out() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("small.duckdb");
        make_set(&path, &[500, 900, 1400]);
        let file = path.to_string_lossy().into_owned();
        let get = |min, max, theme: Option<&str>, exclude: &[i32]| {
            get_puzzle(
                file.clone(),
                min,
                max,
                theme.map(str::to_owned),
                exclude.to_vec(),
            )
            .map(|puzzle| puzzle.id)
        };
        assert_eq!(get(800, 1000, None, &[]).unwrap(), 2);
        // None left in range: the closest first.
        assert_eq!(get(800, 1000, None, &[2]).unwrap(), 1);
        assert_eq!(get(800, 1000, None, &[2, 1]).unwrap(), 3);
        // All seen: one in range again, but not the last one twice in a row.
        assert_eq!(get(800, 1000, None, &[2, 1, 3]).unwrap(), 2);
        assert_eq!(get(800, 1000, None, &[1, 3, 2]).unwrap(), 1);
        // A theme with a single puzzle.
        assert_eq!(get(2000, 2100, Some("fork"), &[]).unwrap(), 1);
        assert_eq!(get(2000, 2100, Some("fork"), &[1]).unwrap(), 1);
        assert!(matches!(
            get(0, 3000, Some("pin"), &[]),
            Err(Error::NoPuzzles)
        ));
    }

    #[test]
    fn sets_keep_their_own_puzzles_ahead() {
        let folder = tempfile::tempdir().unwrap();
        let files = ["a", "b"].map(|name| {
            let path = folder.path().join(name);
            make_set(&path, &[1000; 30]);
            path.to_string_lossy().into_owned()
        });
        let ahead = |file: &String| PUZZLE_CACHE.lock().unwrap()[file].puzzles.len();
        let mut seen = Vec::new();
        for i in 1..=5 {
            for file in &files {
                let puzzle = get_puzzle(file.clone(), 900, 1100, None, seen.clone()).unwrap();
                assert!(!seen.contains(&puzzle.id));
                seen.push(puzzle.id);
            }
            assert!(ahead(&files[0]) <= PUZZLES_AHEAD - i);
        }
        delete_puzzle_database(files[0].clone()).unwrap();
        assert!(!PUZZLE_CACHE.lock().unwrap().contains_key(&files[0]));
    }
}
