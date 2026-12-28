// stdin: PGN text. args: outdir. Player names are only hashed for the split.
use rayon::prelude::*;
use shakmaty::{san::San, Chess, Color, Position, Role, Square};
use std::io::{Read, Write};
fn fnv(s: &str) -> u64 { let mut h = 0x9e3779b97f4a7c15u64; for b in s.bytes() { h ^= b.to_ascii_lowercase() as u64; h = h.wrapping_mul(0x100000001b3); } h ^= h >> 32; h = h.wrapping_mul(0xd6e8feb86659fd93); h ^ (h >> 32) }
fn val(r: Role) -> i32 { match r { Role::Pawn => 1, Role::Knight | Role::Bishop => 3, Role::Rook => 5, Role::Queen => 9, Role::King => 0 } }
fn tag<'a>(g: &'a str, k: &str) -> Option<&'a str> { let pat = format!("[{k} \""); let i = g.find(&pat)? + pat.len(); let e = g[i..].find('"')?; Some(&g[i..i + e]) }
fn term(p: &Chess, ev: Option<i32>) -> Option<i32> { if p.is_checkmate() { return Some(if p.turn() == Color::White { -1000 } else { 1000 }); } if p.is_stalemate() || p.is_insufficient_material() { return Some(0); } ev }
fn split(h: u64) -> u8 { match h % 100 { 0..=7 => 2, 8..=14 => 1, _ => 0 } }
fn one(g: &str) -> Vec<(Vec<u8>, Vec<u8>)> { go(g).unwrap_or_default() }
fn go(g: &str) -> Option<Vec<(Vec<u8>, Vec<u8>)>> {
    if !g.contains("[%eval") || g.contains("Title \"BOT\"") || g.contains("[FEN ") { return None; }
    if !tag(g, "Event")?.starts_with("Rated") { return None; }
    let we: u16 = tag(g, "WhiteElo")?.parse().ok()?; let be: u16 = tag(g, "BlackElo")?.parse().ok()?;
    let tc = tag(g, "TimeControl")?; let secs: u32 = if tc == "-" { 1800 } else { let (a, b) = tc.split_once('+')?; a.parse::<u32>().ok()? + 40 * b.parse::<u32>().ok()? };
    let (ws, bs) = (split(fnv(tag(g, "White")?)), split(fnv(tag(g, "Black")?)));
    // a game is used for training only if both players are training players
    let sp = |me: u8, op: u8| if me == 2 { 2 } else if op == 2 { 9 } else if me == 1 { 1 } else if op == 1 { 9 } else { 0u8 };
    let text = &g[g.rfind("]\n\n").map(|i| i + 3)?..];
    let mut pos = Chess::default(); let mut cp: Option<i32> = None; let mut last: Option<Square> = None; let mut out = [Vec::new(), Vec::new()]; let mut n = [0u16; 2]; let mut ply = 0u32;
    let b = text.as_bytes(); let mut i = 0; let mut pending: Option<(Chess, shakmaty::Move)> = None; let mut ev: Option<i32> = None;
    loop {
        while i < b.len() && (b[i] as char).is_whitespace() { i += 1; }
        let end = i >= b.len(); let mut tok = "";
        if !end { if b[i] == b'{' { let e = i + text[i..].find('}')?; let c = &text[i..e]; if let Some(k) = c.find("[%eval ") { let v = &c[k + 7..]; let v = &v[..v.find(']')?]; let v = v.split(',').next()?; ev = Some(if let Some(m) = v.strip_prefix('#') { if m.starts_with('-') { -1000 } else { 1000 } } else { ((v.parse::<f64>().ok()? * 100.0).round() as i32).clamp(-1000, 1000) }); } i = e + 1; continue; }
            let s = i; while i < b.len() && !(b[i] as char).is_whitespace() && b[i] != b'{' { i += 1; } tok = &text[s..i]; }
        let done = end || matches!(tok, "1-0" | "0-1" | "1/2-1/2" | "*");
        if !done && tok.as_bytes()[0].is_ascii_digit() { continue; }
        if let Some((p, m)) = pending.take() {
            ply += 1; let mut a = p.clone(); a.play_unchecked(m); let ncp = term(&a, ev);
            let us = p.turn(); let bd = p.board(); let them = bd.by_color(!us); let to = m.to();
            if let (Some(c0), Some(c1)) = (cp, ncp) { let r = rec(&p, m, &a, c0, c1, last, ply); let k = (us == Color::Black) as usize; if n[k] < 200 { out[k].extend_from_slice(&r); n[k] += 1; } }
            last = if them.contains(to) { Some(to) } else { None }; cp = ncp; pos = a;
        }
        ev = None; if done { break; }
        let san = San::from_ascii(tok.trim_end_matches(['?', '!']).trim_end_matches(['+', '#']).as_bytes()).ok()?; let m = san.to_move(&pos).ok()?; pending = Some((pos.clone(), m));
    }
    let mut res = vec![];
    for (k, (me, op, s)) in [(we, be, sp(ws, bs)), (be, we, sp(bs, ws))].into_iter().enumerate() {
        if n[k] < 8 || s == 9 { continue; }
        let mut h = vec![0u8; 16]; h[4..6].copy_from_slice(&n[k].to_le_bytes()); h[6..8].copy_from_slice(&me.to_le_bytes()); h[8..10].copy_from_slice(&op.to_le_bytes()); h[10] = s; h[11] = k as u8; h[12..16].copy_from_slice(&secs.to_le_bytes());
        res.push((h, std::mem::take(&mut out[k])));
    }
    Some(res)
}
fn rec(p: &Chess, m: shakmaty::Move, a: &Chess, c0: i32, c1: i32, last: Option<Square>, ply: u32) -> [u8; 16] {
    let us = p.turn(); let s = if us == Color::White { 1 } else { -1 }; let bd = p.board(); let them = bd.by_color(!us); let occ = bd.occupied();
    let mut legal = 0u32; let mut caps = 0u32;
    for x in p.legal_moves() { if let Some(r) = x.promotion() { if r != Role::Queen { continue; } } legal += 1; if !x.is_castle() && them.contains(x.to()) { caps += 1; } }
    let (mut pieces, mut bal) = (0, 0); for sq in occ { let pc = bd.piece_at(sq).unwrap(); let v = val(pc.role); if pc.role != Role::Pawn { pieces += v; } bal += if pc.color == us { v } else { -v }; }
    let from = m.from().unwrap(); let to = if m.is_castle() { let f = if m.to() > from { shakmaty::File::G } else { shakmaty::File::C }; Square::from_coords(f, from.rank()) } else { m.to() };
    let att = |sq, c| bd.attacks_to(sq, c, occ); let flip = if us == Color::Black { 56 } else { 0 };
    let capture = them.contains(m.to());
    let fl = p.is_check() as u8 | (capture as u8) << 1 | ((Some(m.to()) == last) as u8) << 2 | (a.is_check() as u8) << 3 | (m.is_castle() as u8) << 4 | (m.is_promotion() as u8) << 5 | (att(to, !us).any() as u8) << 6 | (att(to, us).without(from).any() as u8) << 7;
    let mut hang = 0u8; for sq in bd.by_color(us) & !bd.pawns() & !bd.kings() { if att(sq, !us).any() && att(sq, us).is_empty() { hang += 1; } }
    let mut free = 0; for sq in them & !bd.kings() { if att(sq, us).any() && att(sq, !us).is_empty() { free = free.max(val(bd.role_at(sq).unwrap())); } }
    let f2 = att(from, !us).any() as u8 | (att(from, us).any() as u8) << 1 | ((att(to, !us) & bd.pawns()).any() as u8) << 2 | hang.min(15) << 4;
    let (x, y) = (((s * c0) as i16).to_le_bytes(), ((s * c1) as i16).to_le_bytes());
    [x[0], x[1], y[0], y[1], legal.min(255) as u8, caps.min(255) as u8, pieces.min(255) as u8, (bal as i8) as u8, ply.min(255) as u8, fl, m.role() as u8, m.capture().map_or(0, |r| r as u8), from as u8 ^ flip, to as u8 ^ flip, f2, free as u8]
}
fn main() {
    let dir = std::env::args().nth(1).unwrap(); let w = |n: &str| std::io::BufWriter::new(std::fs::File::create(format!("{dir}/{n}")).unwrap());
    let (mut fs, mut fm) = (w("gm_sides.bin"), w("gm_moves.bin")); let mut inp = std::io::stdin().lock(); let mut rest: Vec<u8> = vec![]; let (mut off, mut ns, mut it) = (0u32, 0usize, 0);
    loop {
        let mut buf = std::mem::take(&mut rest); let start = buf.len(); buf.resize(start + (48 << 20), 0);
        let mut got = start; while got < buf.len() { match inp.read(&mut buf[got..]) { Ok(0) | Err(_) => break, Ok(k) => got += k } }
        let eof = got < buf.len(); buf.truncate(got);
        let mut starts = vec![0usize]; let mut j = 0; let pat = b"\n\n[Event "; while j + pat.len() < buf.len() { if buf[j] == b'\n' && &buf[j..j + pat.len()] == pat { starts.push(j + 2); j += 9; } else { j += 1; } }
        let cut = if eof { buf.len() } else { *starts.last().unwrap() }; if eof { starts.push(buf.len()); }
        rest = buf[cut..].to_vec();
        let outs: Vec<_> = starts.par_windows(2).with_min_len(32).flat_map_iter(|w| std::str::from_utf8(&buf[w[0]..w[1]]).map(one).unwrap_or_default()).collect();
        for (mut h, m) in outs { h[0..4].copy_from_slice(&off.to_le_bytes()); off += (m.len() / 16) as u32; ns += 1; fs.write_all(&h).unwrap(); fm.write_all(&m).unwrap(); }
        it += 1; if it % 10 == 0 || eof { eprintln!("sides {ns} moves {off} MB {}", it * 48); }
        if eof { break; }
    }
}
