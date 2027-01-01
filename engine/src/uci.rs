// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::bitboard::WHITE;
use crate::board::{Board, EMPTY, STARTPOS_FEN};
use crate::eval;
use crate::movegen::{generate_legal, Move};
use crate::nnue::{NetSource, NnueNetwork};
use crate::search::{self, TbProbe, MOVE_NULL};
use crate::syzygy::{Tablebases, DEFAULT_PROBE_LIMIT, MAX_PROBE_LIMIT};
use crate::timeman::{PonderState, SearchLimits, DEFAULT_MOVE_OVERHEAD_MS};
use crate::tt::TranspositionTable;

const DEFAULT_HASH_MB: usize = 64;
const MIN_HASH_MB: usize = 1;
const MAX_HASH_MB: usize = 65536;
const DEFAULT_THREADS: usize = 1;
const MAX_THREADS: usize = 256;
const MAX_MOVE_OVERHEAD_MS: u64 = 5000;
const DEFAULT_MULTIPV: usize = 1;
const MAX_MULTIPV: usize = 256;
const SEARCH_STACK_SIZE: usize = 8 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 1024 * 1024;

fn startpos() -> Board {
    Board::from_fen(STARTPOS_FEN).expect("valid startpos FEN")
}

fn startpos_mode(chess960: bool) -> Board {
    Board::from_fen_mode(STARTPOS_FEN, chess960).expect("valid startpos FEN")
}

fn flush_stdout() {
    let _ = io::stdout().flush();
}

pub(crate) fn emit(args: fmt::Arguments) {
    let mut out = io::stdout().lock();
    let _ = out.write_fmt(args).and_then(|_| out.write_all(b"\n"));
}

macro_rules! out {
    ($($arg:tt)*) => {
        emit(format_args!($($arg)*))
    };
}

#[derive(Debug, PartialEq, Eq)]
enum LineRead {
    Line,
    TooLong,
    Eof,
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_len: usize,
) -> io::Result<LineRead> {
    buf.clear();
    let mut too_long = false;
    let mut read_any = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if available.is_empty() {
            return Ok(if too_long {
                LineRead::TooLong
            } else if read_any {
                LineRead::Line
            } else {
                LineRead::Eof
            });
        }
        read_any = true;
        let (chunk_len, found_newline) = match available.iter().position(|&b| b == b'\n') {
            Some(pos) => (pos + 1, true),
            None => (available.len(), false),
        };
        if !too_long {
            if buf.len() + chunk_len > max_len {
                too_long = true;
                buf.clear();
            } else {
                buf.extend_from_slice(&available[..chunk_len]);
            }
        }
        reader.consume(chunk_len);
        if found_newline {
            return Ok(if too_long {
                LineRead::TooLong
            } else {
                LineRead::Line
            });
        }
    }
}

fn token_spans(s: &str) -> Vec<(usize, &str)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (i, ch) in s.char_indices() {
        match (ch.is_whitespace(), start) {
            (true, Some(st)) => {
                spans.push((st, &s[st..i]));
                start = None;
            }
            (false, None) => start = Some(i),
            _ => {}
        }
    }
    if let Some(st) = start {
        spans.push((st, &s[st..]));
    }
    spans
}

fn parse_setoption(line: &str) -> Option<(String, String)> {
    let spans = token_spans(line);
    let name_idx = spans
        .iter()
        .position(|(_, t)| t.eq_ignore_ascii_case("name"))?;
    let value_idx = spans
        .iter()
        .skip(name_idx + 1)
        .position(|(_, t)| t.eq_ignore_ascii_case("value"))
        .map(|offset| name_idx + 1 + offset);

    let name_end = value_idx.unwrap_or(spans.len());
    let name = spans[name_idx + 1..name_end]
        .iter()
        .map(|(_, t)| t.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    if name.is_empty() {
        return None;
    }

    let value = match value_idx.and_then(|idx| spans.get(idx + 1)) {
        Some(&(start, _)) => line[start..].trim().to_string(),
        None => String::new(),
    };
    Some((name, value))
}

fn parse_time_ms(token: &str) -> Option<u64> {
    token.parse::<i64>().ok().map(|v| v.max(0) as u64)
}

fn parse_go(line: &str, move_overhead: u64) -> SearchLimits {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut limits = SearchLimits {
        move_overhead,
        ..SearchLimits::default()
    };

    fn store<T>(slot: &mut Option<T>, parsed: Option<T>) -> bool {
        match parsed {
            Some(v) => {
                *slot = Some(v);
                true
            }
            None => false,
        }
    }

    let mut i = 1usize;
    while i < tokens.len() {
        let next = tokens.get(i + 1).copied();
        let consumed_value = match (tokens[i], next) {
            ("wtime", Some(v)) => store(&mut limits.wtime, parse_time_ms(v)),
            ("btime", Some(v)) => store(&mut limits.btime, parse_time_ms(v)),
            ("winc", Some(v)) => store(&mut limits.winc, parse_time_ms(v)),
            ("binc", Some(v)) => store(&mut limits.binc, parse_time_ms(v)),
            ("movetime", Some(v)) => store(&mut limits.movetime, parse_time_ms(v)),
            ("movestogo", Some(v)) => store(&mut limits.movestogo, v.parse::<u64>().ok()),
            ("depth", Some(v)) => store(&mut limits.depth, v.parse::<u32>().ok()),
            ("nodes", Some(v)) => store(&mut limits.nodes, v.parse::<u64>().ok()),
            ("mate", Some(v)) => store(&mut limits.mate, v.parse::<u32>().ok()),
            ("infinite", _) => {
                limits.infinite = true;
                false
            }
            ("ponder", _) => {
                limits.ponder = Some(Arc::new(PonderState::default()));
                false
            }
            _ => false,
        };
        i += if consumed_value { 2 } else { 1 };
    }
    limits
}

fn print_bestmove(board: &Board, mv: Move, ponder: Move) {
    if mv != MOVE_NULL && ponder != MOVE_NULL {
        out!(
            "bestmove {} ponder {}",
            board.move_to_uci(mv),
            board.move_to_uci(ponder)
        );
    } else if mv != MOVE_NULL {
        out!("bestmove {}", board.move_to_uci(mv));
    } else {
        out!("bestmove 0000");
    }
    flush_stdout();
}

fn allocate_hash(sizes_mb: &[usize]) -> (TranspositionTable, usize) {
    sizes_mb
        .iter()
        .find_map(|&mb| TranspositionTable::try_new(mb).ok().map(|tt| (tt, mb)))
        .unwrap_or_else(|| (TranspositionTable::minimal(), 0))
}

fn default_network() -> Option<Arc<NnueNetwork>> {
    match NetSource::default_source().load() {
        Ok(net) => net.map(Arc::new),
        Err(e) => {
            out!("info string {} (falling back to PeSTO)", e);
            flush_stdout();
            None
        }
    }
}

struct UciState {
    board: Board,
    hash_history: Vec<u64>,
    tt: Arc<TranspositionTable>,
    hash_mb: usize,
    nnue: Option<Arc<NnueNetwork>>,
    threads: usize,
    move_overhead: u64,
    multipv: usize,
    syzygy: Option<Arc<Tablebases>>,
    syzygy_probe_limit: usize,
    stop: Arc<AtomicBool>,
    search_thread: Option<JoinHandle<()>>,
    pending_bestmove: Option<Move>,
    ponder: Option<Arc<PonderState>>,
    chess960: bool,
}

impl UciState {
    fn new() -> Self {
        let board = startpos();
        let hash_history = vec![board.hash];
        let (tt, hash_mb) = allocate_hash(&[DEFAULT_HASH_MB, MIN_HASH_MB]);
        Self {
            board,
            hash_history,
            tt: Arc::new(tt),
            hash_mb,
            nnue: default_network(),
            threads: DEFAULT_THREADS,
            move_overhead: DEFAULT_MOVE_OVERHEAD_MS,
            multipv: DEFAULT_MULTIPV,
            syzygy: None,
            syzygy_probe_limit: DEFAULT_PROBE_LIMIT,
            stop: Arc::new(AtomicBool::new(false)),
            search_thread: None,
            pending_bestmove: None,
            ponder: None,
            chess960: false,
        }
    }

    fn stop_and_join_search(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.search_thread.take() {
            let _ = handle.join();
        }
        if let Some(mv) = self.pending_bestmove.take() {
            print_bestmove(&self.board, mv, MOVE_NULL);
        }
    }

    fn handle_ponderhit(&mut self) {
        let Some(ponder) = self.ponder.take() else {
            return;
        };
        ponder.ponderhit();
        if self.search_thread.is_none() {
            if let Some(mv) = self.pending_bestmove.take() {
                print_bestmove(&self.board, mv, MOVE_NULL);
            }
        }
    }

    fn resize_hash(&mut self, requested_mb: usize) {
        let mb = requested_mb.clamp(MIN_HASH_MB, MAX_HASH_MB);
        if mb == self.hash_mb {
            self.tt.clear();
            return;
        }
        let previous_mb = self.hash_mb.max(MIN_HASH_MB);
        self.tt = Arc::new(TranspositionTable::minimal());
        match TranspositionTable::try_new(mb) {
            Ok(tt) => {
                self.tt = Arc::new(tt);
                self.hash_mb = mb;
            }
            Err(e) => {
                let (tt, kept_mb) = allocate_hash(&[previous_mb, MIN_HASH_MB]);
                self.tt = Arc::new(tt);
                self.hash_mb = kept_mb;
                if kept_mb > 0 {
                    out!("info string {} (keeping Hash {} MB)", e, kept_mb);
                } else {
                    out!("info string {} (using minimal single-bucket hash table)", e);
                }
                flush_stdout();
            }
        }
    }

    fn set_eval_file(&mut self, value: &str) {
        let source = NetSource::parse(value);
        match source.load() {
            Ok(None) => {
                self.nnue = None;
                out!("info string Unloaded NNUE, using PeSTO evaluation");
            }
            Ok(Some(net)) => {
                self.nnue = Some(Arc::new(net));
                if source == NetSource::Embedded {
                    out!("info string Loaded NNUE from embedded network");
                } else {
                    out!("info string Loaded NNUE from {}", value);
                }
            }
            Err(e) => {
                self.nnue = None;
                out!("info string {} (falling back to PeSTO)", e);
            }
        }
        self.tt.clear();
        flush_stdout();
    }

    fn set_syzygy_path(&mut self, value: &str) {
        let had_tables = self.syzygy.take().is_some();
        let (tables, messages) = Tablebases::load(value);
        for message in &messages {
            out!("info string {}", message);
        }
        if tables.is_none() && messages.is_empty() && had_tables {
            out!("info string Syzygy tablebases disabled");
        }
        self.syzygy = tables.map(Arc::new);
        if had_tables || self.syzygy.is_some() {
            self.tt.clear();
        }
        flush_stdout();
    }

    fn handle_setoption(&mut self, line: &str) {
        self.stop_and_join_search();

        let Some((name, value)) = parse_setoption(line) else {
            return;
        };

        match name.as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    self.resize_hash(mb);
                }
            }
            "threads" => {
                if let Ok(t) = value.parse::<usize>() {
                    self.threads = t.clamp(1, MAX_THREADS);
                }
            }
            "moveoverhead" => {
                if let Ok(ms) = value.parse::<u64>() {
                    self.move_overhead = ms.min(MAX_MOVE_OVERHEAD_MS);
                }
            }
            "multipv" => {
                if let Ok(n) = value.parse::<usize>() {
                    self.multipv = n.clamp(1, MAX_MULTIPV);
                }
            }
            "evalfile" => self.set_eval_file(&value),
            "uci_chess960" => {
                if value.eq_ignore_ascii_case("true") {
                    self.set_chess960(true);
                } else if value.eq_ignore_ascii_case("false") {
                    self.set_chess960(false);
                }
            }
            "syzygypath" => self.set_syzygy_path(&value),
            "syzygyprobelimit" => {
                if let Ok(n) = value.parse::<usize>() {
                    let limit = n.min(MAX_PROBE_LIMIT);
                    if limit != self.syzygy_probe_limit && self.syzygy.is_some() {
                        self.tt.clear();
                    }
                    self.syzygy_probe_limit = limit;
                }
            }
            _ => {}
        }
    }

    fn set_chess960(&mut self, enabled: bool) {
        if enabled == self.chess960 {
            return;
        }
        self.chess960 = enabled;
        self.tt.clear();
        if let Ok(board) = Board::from_fen_mode(&self.board.to_fen(), enabled) {
            self.board = board;
        } else {
            self.board = startpos_mode(enabled);
        }
        self.hash_history = vec![self.board.hash];
    }

    fn handle_position(&mut self, line: &str) {
        self.stop_and_join_search();

        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 2 {
            return;
        }

        let mut idx = 1usize;
        let mut board = if tokens[idx] == "startpos" {
            idx += 1;
            startpos_mode(self.chess960)
        } else if tokens[idx] == "fen" {
            idx += 1;
            let mut fen_parts = Vec::new();
            while idx < tokens.len() && tokens[idx] != "moves" {
                fen_parts.push(tokens[idx]);
                idx += 1;
            }
            let fen = fen_parts.join(" ");
            match Board::from_fen_mode(&fen, self.chess960) {
                Ok(b) => b,
                Err(e) => {
                    out!(
                        "info string Invalid FEN: {}",
                        e.trim_start_matches("invalid FEN: ")
                    );
                    flush_stdout();
                    return;
                }
            }
        } else {
            return;
        };

        let mut history = vec![board.hash];

        if idx < tokens.len() && tokens[idx] == "moves" {
            for &token in &tokens[idx + 1..] {
                match board.parse_uci_move(token) {
                    Some(mv) => {
                        board = board.make(mv);
                        history.push(board.hash);
                    }
                    None => {
                        out!("info string Illegal move in position: {}", token);
                        flush_stdout();
                        break;
                    }
                }
            }
        }

        self.board = board;
        self.hash_history = history;
    }

    fn handle_go(&mut self, line: &str) {
        self.stop_and_join_search();

        let mut limits = parse_go(line, self.move_overhead);
        limits.multipv = self.multipv;
        if limits.infinite {
            limits.ponder = None;
        }
        self.ponder = limits.ponder.clone();
        let hold_bestmove = limits.infinite || self.ponder.is_some();
        self.stop.store(false, Ordering::SeqCst);

        let board = self.board;
        let history = self.hash_history.clone();
        let tt = Arc::clone(&self.tt);
        let nnue = self.nnue.clone();
        let syzygy = self.syzygy.clone();
        let probe_limit = self.syzygy_probe_limit;
        let threads = self.threads;
        let stop = Arc::clone(&self.stop);

        let spawned = std::thread::Builder::new()
            .stack_size(SEARCH_STACK_SIZE)
            .spawn(move || {
                let tb = syzygy.as_deref().map(|tables| TbProbe {
                    tables,
                    probe_limit,
                });
                let res = search::search_position(
                    &board,
                    &history,
                    &tt,
                    nnue.as_deref(),
                    tb,
                    &limits,
                    threads,
                    &stop,
                    true,
                );
                print_bestmove(&board, res.best_move, res.ponder_move);
            });

        match spawned {
            Ok(handle) => self.search_thread = Some(handle),
            Err(e) => {
                out!("info string Failed to spawn search thread: {}", e);
                flush_stdout();
                self.fallback_bestmove(hold_bestmove);
            }
        }
    }

    fn fallback_bestmove(&mut self, infinite: bool) {
        let fallback = generate_legal(&self.board)
            .as_slice()
            .first()
            .copied()
            .unwrap_or(MOVE_NULL);
        if infinite {
            self.pending_bestmove = Some(fallback);
        } else {
            print_bestmove(&self.board, fallback, MOVE_NULL);
        }
    }

    fn handle_newgame(&mut self) {
        self.stop_and_join_search();
        self.tt.clear();
        self.board = startpos_mode(self.chess960);
        self.hash_history = vec![self.board.hash];
    }

    fn handle_display(&self) {
        const PIECE_CHARS: [char; 12] =
            ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'];
        out!(" +---+---+---+---+---+---+---+---+");
        for rank in (0..8).rev() {
            let mut row = String::from(" |");
            for file in 0..8 {
                let sq = rank * 8 + file;
                let pc = self.board.mailbox[sq];
                let ch = if pc == EMPTY {
                    ' '
                } else {
                    PIECE_CHARS[pc as usize]
                };
                row.push_str(&format!(" {} |", ch));
            }
            out!("{} {}", row, rank + 1);
            out!(" +---+---+---+---+---+---+---+---+");
        }
        out!("   a   b   c   d   e   f   g   h");
        out!("");
        out!("Fen: {}", self.board.to_fen());
        out!("Key: {:016x}", self.board.hash);
        self.print_eval();
    }

    fn print_eval(&self) {
        let pesto = eval::evaluate(&self.board);
        let side_str = if self.board.side == WHITE {
            "white"
        } else {
            "black"
        };
        if let Some(ref net) = self.nnue {
            let nnue_cp = net.evaluate_board(&self.board);
            out!(
                "Eval: {} cp (NNUE, {} to move) | PeSTO: {} cp",
                nnue_cp,
                side_str,
                pesto
            );
        } else {
            out!("Eval: {} cp (PeSTO, {} to move)", pesto, side_str);
        }
        flush_stdout();
    }
}

fn print_uci_id() {
    out!("id name ArkChess {}", env!("CARGO_PKG_VERSION"));
    out!("id author Natthaphak Phongsakhot (ArkadianHaus)");
    out!(
        "option name Hash type spin default {} min {} max {}",
        DEFAULT_HASH_MB,
        MIN_HASH_MB,
        MAX_HASH_MB
    );
    out!(
        "option name Threads type spin default {} min 1 max {}",
        DEFAULT_THREADS,
        MAX_THREADS
    );
    out!(
        "option name EvalFile type string default {}",
        NetSource::default_source().name()
    );
    out!(
        "option name MoveOverhead type spin default {} min 0 max {}",
        DEFAULT_MOVE_OVERHEAD_MS,
        MAX_MOVE_OVERHEAD_MS
    );
    out!(
        "option name MultiPV type spin default {} min 1 max {}",
        DEFAULT_MULTIPV,
        MAX_MULTIPV
    );
    out!("option name Ponder type check default false");
    out!("option name UCI_Chess960 type check default false");
    out!("option name SyzygyPath type string default <empty>");
    out!(
        "option name SyzygyProbeLimit type spin default {} min 0 max {}",
        DEFAULT_PROBE_LIMIT,
        MAX_PROBE_LIMIT
    );
    out!("uciok");
    flush_stdout();
}

pub fn run_uci() {
    let mut state = UciState::new();
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut raw = Vec::with_capacity(1024);

    loop {
        match read_bounded_line(&mut input, &mut raw, MAX_LINE_BYTES) {
            Ok(LineRead::Line) => {}
            Ok(LineRead::TooLong) => {
                out!(
                    "info string Ignored input line longer than {} bytes",
                    MAX_LINE_BYTES
                );
                flush_stdout();
                continue;
            }
            Ok(LineRead::Eof) | Err(_) => {
                state.stop_and_join_search();
                break;
            }
        }

        let line = String::from_utf8_lossy(&raw);
        let trimmed = line.trim();
        let cmd = trimmed.split_whitespace().next().unwrap_or("");
        match cmd {
            "uci" => print_uci_id(),
            "isready" => {
                out!("readyok");
                flush_stdout();
            }
            "ucinewgame" => state.handle_newgame(),
            "setoption" => state.handle_setoption(trimmed),
            "position" => state.handle_position(trimmed),
            "go" => state.handle_go(trimmed),
            "stop" => state.stop_and_join_search(),
            "ponderhit" => state.handle_ponderhit(),
            "quit" => {
                state.stop_and_join_search();
                break;
            }
            "d" => state.handle_display(),
            "eval" => state.print_eval(),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nnue::EMPTY_NET_NAME;
    use std::io::Cursor;

    fn parsed(line: &str) -> Option<(String, String)> {
        parse_setoption(line)
    }

    #[test]
    fn setoption_basic_and_case_insensitive() {
        assert_eq!(
            parsed("setoption name Hash value 128"),
            Some(("hash".to_string(), "128".to_string()))
        );
        assert_eq!(
            parsed("setoption NAME EvalFile VALUE net.bin"),
            Some(("evalfile".to_string(), "net.bin".to_string()))
        );
    }

    #[test]
    fn setoption_empty_value_variants() {
        assert_eq!(
            parsed("setoption name EvalFile value"),
            Some(("evalfile".to_string(), String::new()))
        );
        assert_eq!(
            parsed("setoption name EvalFile value <empty>"),
            Some(("evalfile".to_string(), "<empty>".to_string()))
        );
        assert_eq!(
            parsed("setoption name EvalFile"),
            Some(("evalfile".to_string(), String::new()))
        );
    }

    #[test]
    fn setoption_keeps_spaces_in_path_and_tolerates_whitespace() {
        assert_eq!(
            parsed("setoption \t name   EvalFile \t value   C:/My Nets/net 1.bin"),
            Some(("evalfile".to_string(), "C:/My Nets/net 1.bin".to_string()))
        );
        assert_eq!(
            parsed("setoption name Move  Overhead value 50"),
            Some(("move overhead".to_string(), "50".to_string()))
        );
    }

    #[test]
    fn setoption_without_name_is_ignored() {
        assert_eq!(parsed("setoption"), None);
        assert_eq!(parsed("setoption name"), None);
        assert_eq!(parsed("setoption name value 3"), None);
        assert_eq!(parsed("setoption filename x"), None);
    }

    #[test]
    fn bounded_line_reader_discards_oversized_lines() {
        let mut data = vec![b'x'; 50];
        data.extend_from_slice(b"\nisready\nlast");
        let mut reader = io::BufReader::with_capacity(8, Cursor::new(data));
        let mut buf = Vec::new();
        assert_eq!(
            read_bounded_line(&mut reader, &mut buf, 16).unwrap(),
            LineRead::TooLong
        );
        assert_eq!(
            read_bounded_line(&mut reader, &mut buf, 16).unwrap(),
            LineRead::Line
        );
        assert_eq!(buf, b"isready\n");
        assert_eq!(
            read_bounded_line(&mut reader, &mut buf, 16).unwrap(),
            LineRead::Line
        );
        assert_eq!(buf, b"last");
        assert_eq!(
            read_bounded_line(&mut reader, &mut buf, 16).unwrap(),
            LineRead::Eof
        );
    }

    #[test]
    fn go_parser_handles_huge_and_garbage_values() {
        let limits = parse_go(
            "go wtime 9223372036854775807 btime -5 winc x binc 99999999999999999999 movestogo",
            30,
        );
        assert_eq!(limits.wtime, Some(i64::MAX as u64));
        assert_eq!(limits.btime, Some(0));
        assert_eq!(limits.winc, None);
        assert_eq!(limits.binc, None);
        assert_eq!(limits.movestogo, None);
        assert!(parse_go("go infinite", 30).infinite);
    }

    #[test]
    fn go_parser_does_not_swallow_next_keyword() {
        let limits = parse_go("go depth infinite", 30);
        assert_eq!(limits.depth, None);
        assert!(limits.infinite);

        let limits = parse_go("go wtime btime 5000", 30);
        assert_eq!(limits.wtime, None);
        assert_eq!(limits.btime, Some(5000));

        let limits = parse_go("go nodes x depth 7 movestogo y winc 10", 30);
        assert_eq!(limits.nodes, None);
        assert_eq!(limits.depth, Some(7));
        assert_eq!(limits.movestogo, None);
        assert_eq!(limits.winc, Some(10));

        let limits = parse_go("go depth 5 depth x", 30);
        assert_eq!(limits.depth, Some(5));
    }

    #[test]
    fn go_parser_reads_mate() {
        let limits = parse_go("go mate 3", 30);
        assert_eq!(limits.mate, Some(3));
        assert_eq!(limits.depth, None);
        let limits = parse_go("go mate x depth 4", 30);
        assert_eq!(limits.mate, None);
        assert_eq!(limits.depth, Some(4));
        let limits = parse_go("go wtime 1000 mate 2 btime 500", 30);
        assert_eq!(limits.mate, Some(2));
        assert_eq!(limits.btime, Some(500));
    }

    #[test]
    fn go_parser_reads_ponder() {
        let limits = parse_go("go ponder wtime 1000 btime 900", 30);
        assert!(limits.ponder.as_ref().is_some_and(|p| p.is_pondering()));
        assert_eq!(limits.wtime, Some(1000));
        assert_eq!(limits.btime, Some(900));
        assert!(parse_go("go wtime 1000", 30).ponder.is_none());
    }

    #[test]
    fn uci_chess960_ignores_values_other_than_true_and_false() {
        let mut state = UciState::new();
        state.handle_setoption("setoption name UCI_Chess960 value true");
        assert!(state.chess960);
        for bad in ["1", "yes", "", "TRUEX"] {
            state.handle_setoption(&format!("setoption name UCI_Chess960 value {bad}"));
            assert!(state.chess960, "value {bad:?} turned Chess960 off");
        }
        state.handle_setoption("setoption name UCI_Chess960 value FALSE");
        assert!(!state.chess960);
        state.handle_setoption("setoption name UCI_Chess960 value 0");
        assert!(!state.chess960);
    }

    #[test]
    fn switching_uci_chess960_clears_the_tt() {
        let mut state = UciState::new();
        let hash = 0x1234_5678_9ABC_DEF0u64;
        for setting in ["true", "false"] {
            state
                .tt
                .store(hash, MOVE_NULL, 10, 10, 5, crate::tt::BOUND_EXACT, 0);
            assert!(state.tt.probe(hash).is_some());
            state.handle_setoption(&format!("setoption name UCI_Chess960 value {setting}"));
            assert!(
                state.tt.probe(hash).is_none(),
                "TT kept after UCI_Chess960 {setting}"
            );
        }
        state
            .tt
            .store(hash, MOVE_NULL, 10, 10, 5, crate::tt::BOUND_EXACT, 0);
        state.handle_setoption("setoption name UCI_Chess960 value false");
        assert!(state.tt.probe(hash).is_some());
    }

    #[test]
    fn multipv_option_is_clamped() {
        let mut state = UciState::new();
        assert_eq!(state.multipv, 1);
        state.handle_setoption("setoption name MultiPV value 4");
        assert_eq!(state.multipv, 4);
        state.handle_setoption("setoption name MultiPV value 0");
        assert_eq!(state.multipv, 1);
        state.handle_setoption("setoption name MultiPV value 100000");
        assert_eq!(state.multipv, MAX_MULTIPV);
        state.handle_setoption("setoption name MultiPV value x");
        assert_eq!(state.multipv, MAX_MULTIPV);
        state.handle_setoption("setoption name Ponder value true");
        assert_eq!(state.multipv, MAX_MULTIPV);
    }

    #[test]
    fn ponderhit_releases_held_fallback_bestmove() {
        let mut state = UciState::new();
        let ponder = Arc::new(PonderState::default());
        state.ponder = Some(Arc::clone(&ponder));
        state.fallback_bestmove(true);
        assert!(state.pending_bestmove.is_some());
        state.handle_ponderhit();
        assert!(!ponder.is_pondering());
        assert!(state.pending_bestmove.is_none());
        assert!(state.ponder.is_none());

        state.fallback_bestmove(true);
        state.handle_ponderhit();
        assert!(state.pending_bestmove.is_some());
        state.stop_and_join_search();
        assert!(state.pending_bestmove.is_none());
    }

    #[test]
    fn go_parser_movetime_is_tolerant_like_clock_times() {
        assert_eq!(parse_go("go movetime -5", 30).movetime, Some(0));
        assert_eq!(parse_go("go movetime 250", 30).movetime, Some(250));
        assert_eq!(parse_go("go movetime abc", 30).movetime, None);
    }

    #[test]
    fn eval_file_change_clears_tt() {
        let mut state = UciState::new();
        let hash = state.board.hash;
        for value in [EMPTY_NET_NAME, "missing-net-file.bin", ""] {
            state
                .tt
                .store(hash, MOVE_NULL, 123, 0, 5, crate::tt::BOUND_EXACT, 0);
            assert!(state.tt.probe(hash).is_some());
            state.set_eval_file(value);
            assert!(state.tt.probe(hash).is_none());
            assert_eq!(state.tt.hashfull(), 0);
        }
    }

    #[test]
    fn syzygy_changes_clear_tt() {
        let Some(dir) = std::env::var("ARKCHESS_SYZYGY")
            .ok()
            .filter(|d| !d.is_empty())
        else {
            return;
        };
        let mut state = UciState::new();
        let hash = state.board.hash;
        let store = |state: &UciState| {
            state.tt.store(
                hash,
                MOVE_NULL,
                crate::tt::TB_WIN - 1,
                0,
                5,
                crate::tt::BOUND_LOWER,
                0,
            );
            assert!(state.tt.probe(hash).is_some());
        };

        store(&state);
        state.set_syzygy_path("");
        assert!(state.tt.probe(hash).is_some());

        state.set_syzygy_path(&dir);
        assert!(state.syzygy.is_some());
        assert!(state.tt.probe(hash).is_none());

        store(&state);
        state.handle_setoption("setoption name SyzygyProbeLimit value 3");
        assert_eq!(state.syzygy_probe_limit, 3);
        assert!(state.tt.probe(hash).is_none());

        store(&state);
        state.handle_setoption("setoption name SyzygyProbeLimit value 3");
        assert!(state.tt.probe(hash).is_some());
        state.handle_setoption("setoption name SyzygyProbeLimit value 0");
        assert!(state.tt.probe(hash).is_none());

        store(&state);
        state.set_syzygy_path(&dir);
        assert!(state.syzygy.is_some());
        assert!(state.tt.probe(hash).is_none());

        store(&state);
        state.set_syzygy_path("<empty>");
        assert!(state.syzygy.is_none());
        assert!(state.tt.probe(hash).is_none());

        store(&state);
        state.handle_setoption("setoption name SyzygyProbeLimit value 5");
        assert!(state.tt.probe(hash).is_some());
    }

    #[test]
    fn eval_file_embedded_empty_and_path() {
        let embedded = cfg!(feature = "embed-net");
        let expected_default = if embedded { "<embedded>" } else { "<empty>" };
        assert_eq!(NetSource::default_source().name(), expected_default);

        let mut state = UciState::new();
        assert_eq!(state.nnue.is_some(), embedded);
        state.set_eval_file(EMPTY_NET_NAME);
        assert!(state.nnue.is_none());
        state.set_eval_file("<embedded>");
        assert_eq!(state.nnue.is_some(), embedded);
        state.set_eval_file("");
        assert!(state.nnue.is_none());

        let path =
            std::env::temp_dir().join(format!("arkchess_uci_evalfile_{}.bin", std::process::id()));
        std::fs::write(&path, vec![0u8; crate::nnue::RAW_BYTES]).expect("write temp network");
        state.set_eval_file(&path.display().to_string());
        let loaded = state.nnue.is_some();
        let _ = std::fs::remove_file(&path);
        assert!(loaded);

        state.set_eval_file("missing-net-file.bin");
        assert!(state.nnue.is_none());
        state.set_eval_file("<embedded>");
        assert_eq!(state.nnue.is_some(), embedded);
    }

    #[cfg(feature = "embed-net")]
    #[test]
    fn eval_file_path_to_net_matches_embedded_eval() {
        crate::bitboard::init();
        let mut state = UciState::new();
        let embedded_cp = state.nnue.as_ref().unwrap().evaluate_board(&state.board);
        state.set_eval_file(concat!(env!("CARGO_MANIFEST_DIR"), "/../nets/net-002.bin"));
        let file_cp = state.nnue.as_ref().unwrap().evaluate_board(&state.board);
        assert_eq!(embedded_cp, file_cp);
    }

    #[test]
    fn same_size_hash_clears_in_place() {
        let mut state = UciState::new();
        let hash = state.board.hash;
        let before = Arc::as_ptr(&state.tt);
        state
            .tt
            .store(hash, MOVE_NULL, 123, 0, 5, crate::tt::BOUND_EXACT, 0);
        state.handle_setoption(&format!("setoption name Hash value {}", DEFAULT_HASH_MB));
        assert_eq!(Arc::as_ptr(&state.tt), before);
        assert_eq!(state.hash_mb, DEFAULT_HASH_MB);
        assert!(state.tt.probe(hash).is_none());
        state.handle_setoption("setoption name Hash value 2");
        assert_eq!(state.hash_mb, 2);
    }

    #[test]
    fn infinite_fallback_bestmove_waits_for_stop() {
        let mut state = UciState::new();
        state.fallback_bestmove(true);
        assert!(state.pending_bestmove.is_some());
        state.stop_and_join_search();
        assert!(state.pending_bestmove.is_none());
        state.fallback_bestmove(false);
        assert!(state.pending_bestmove.is_none());
    }

    #[test]
    fn handle_position_keeps_board_on_bad_fen_and_stops_at_illegal_move() {
        let mut state = UciState::new();
        state.handle_position("position startpos moves e2e4");
        let before = state.board;
        let before_history = state.hash_history.clone();
        state.handle_position("position fen 8/8/8 w - - 0 1");
        state.handle_position("position fen");
        assert_eq!(state.board.hash, before.hash);
        assert_eq!(state.board.to_fen(), before.to_fen());
        assert_eq!(state.hash_history, before_history);

        state.handle_position("position startpos moves e2e4 e7e5 e1e8 g1f3");
        let mut expected = startpos();
        let mut expected_history = vec![expected.hash];
        for m in ["e2e4", "e7e5"] {
            expected = expected.make(expected.parse_uci_move(m).expect("legal"));
            expected_history.push(expected.hash);
        }
        assert_eq!(state.board.hash, expected.hash);
        assert_eq!(state.board.to_fen(), expected.to_fen());
        assert_eq!(state.hash_history, expected_history);
    }

    #[test]
    fn hash_allocation_reports_what_was_allocated() {
        let (_, mb) = allocate_hash(&[usize::MAX, MIN_HASH_MB]);
        assert_eq!(mb, MIN_HASH_MB);
        let (tt, mb) = allocate_hash(&[usize::MAX]);
        assert_eq!(mb, 0);
        tt.clear();
    }
}
