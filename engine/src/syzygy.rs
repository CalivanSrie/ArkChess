use std::cmp::Reverse;
use std::collections::HashSet;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::num::NonZeroU32;
use std::path::PathBuf;

use shakmaty::{
    Bitboard as SBitboard, Board as SBoard, ByColor, ByRole, CastlingMode, Chess, Color, FromSetup,
    PositionError, Setup, Square,
};
use shakmaty_syzygy::{Dtz, Tablebase, Wdl};

use crate::bitboard::{BISHOP, BLACK, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE};
use crate::board::Board;
use crate::movegen::{generate_legal, Move};
use crate::tt::TB_WIN;

pub const DEFAULT_PROBE_LIMIT: usize = 7;
pub const MAX_PROBE_LIMIT: usize = 7;
pub const PATH_SEPARATOR: char = if cfg!(windows) { ';' } else { ':' };

const MAX_DTZ: i32 = 1 << 18;
const PAWN_CP: i32 = 100;
const WDL_RANKS: [i32; 5] = [-MAX_DTZ, -MAX_DTZ + 101, 0, MAX_DTZ - 101, MAX_DTZ];
const WDL_SCORES: [i32; 5] = [-TB_WIN, -2, 0, 2, TB_WIN];

pub fn split_paths(value: &str) -> Vec<PathBuf> {
    let value = value.trim();
    if value.is_empty() || value.eq_ignore_ascii_case("<empty>") {
        return Vec::new();
    }
    value
        .split(PATH_SEPARATOR)
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootMove {
    pub mv: Move,
    pub rank: i32,
    pub score: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootRanking {
    pub moves: Vec<RootMove>,
    pub dtz: bool,
    pub probes: u64,
}

pub struct Tablebases {
    tables: Tablebase<Chess>,
}

impl Tablebases {
    pub fn load(value: &str) -> (Option<Tablebases>, Vec<String>) {
        let paths = split_paths(value);
        let mut messages = Vec::new();
        if paths.is_empty() {
            return (None, messages);
        }
        let mut tables = Tablebase::new();
        let mut loaded: HashSet<OsString> = HashSet::new();
        let mut seen_dirs: Vec<PathBuf> = Vec::new();
        for path in &paths {
            let entries = match fs::read_dir(path) {
                Ok(entries) => entries,
                Err(e) => {
                    messages.push(format!(
                        "Cannot read Syzygy path {} ({})",
                        path.display(),
                        e
                    ));
                    continue;
                }
            };
            let dir = fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            if seen_dirs.contains(&dir) {
                continue;
            }
            seen_dirs.push(dir);
            let mut files = Vec::new();
            for entry in entries {
                match entry {
                    Ok(entry) => files.push(entry.path()),
                    Err(e) => messages.push(format!(
                        "Cannot read Syzygy path {} ({})",
                        path.display(),
                        e
                    )),
                }
            }
            files.sort();
            let mut added = 0usize;
            for file in &files {
                match tables.add_file(file) {
                    Ok(()) => {
                        added += 1;
                        if let Some(name) = file.file_name() {
                            loaded.insert(name.to_os_string());
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::InvalidInput => {}
                    Err(e) => messages.push(format!(
                        "Cannot load Syzygy file {} ({})",
                        file.display(),
                        e
                    )),
                }
            }
            if added == 0 {
                messages.push(format!("No Syzygy tablebase files in {}", path.display()));
            }
        }
        if loaded.is_empty() || tables.max_pieces() == 0 {
            messages.push("No Syzygy tablebases loaded".to_string());
            return (None, messages);
        }
        messages.push(format!(
            "Loaded {} Syzygy tablebase files (up to {} pieces)",
            loaded.len(),
            tables.max_pieces()
        ));
        (Some(Tablebases { tables }), messages)
    }

    pub fn max_pieces(&self) -> usize {
        self.tables.max_pieces()
    }

    pub fn probe_wdl(&self, board: &Board) -> Option<Wdl> {
        let pos = to_chess(board)?;
        self.tables.probe_wdl_after_zeroing(&pos).ok()
    }

    pub fn probe_dtz(&self, board: &Board) -> Option<i32> {
        let pos = to_chess(board)?;
        self.tables
            .probe_dtz(&pos)
            .ok()
            .map(|dtz| dtz.ignore_rounding().0)
    }

    pub fn rank_root_moves(&self, board: &Board, game_hashes: &[u64]) -> Option<RootRanking> {
        if board.castling != 0 {
            return None;
        }
        let legal = generate_legal(board);
        let moves = legal.as_slice();
        if moves.is_empty() {
            return None;
        }
        let (mut ranked, dtz) = match self.rank_by_dtz(board, moves, game_hashes) {
            Some(ranked) => (ranked, true),
            None => (self.rank_by_wdl(board, moves, game_hashes)?, false),
        };
        ranked.sort_by_key(|m| Reverse(m.rank));
        let best = ranked[0].rank;
        ranked.retain(|m| m.rank == best);
        Some(RootRanking {
            moves: ranked,
            dtz,
            probes: moves.len() as u64,
        })
    }

    fn rank_by_dtz(&self, board: &Board, moves: &[Move], history: &[u64]) -> Option<Vec<RootMove>> {
        let cnt50 = i32::from(board.halfmove);
        let rep = has_repeated(history, board.halfmove);
        let bound = MAX_DTZ / 2 - 100;
        moves
            .iter()
            .map(|&mv| {
                let next = board.make(mv);
                let mut dtz = if next.halfmove == 0 {
                    Dtz::before_zeroing(-self.probe_wdl(&next)?).0
                } else if is_draw_after(&next, history) {
                    0
                } else {
                    let d = -self.probe_dtz(&next)?;
                    d + d.signum()
                };
                if dtz == 2 && is_checkmate(&next) {
                    dtz = 1;
                }
                let rank = if dtz > 0 {
                    if dtz + cnt50 <= 99 && !rep {
                        MAX_DTZ
                    } else {
                        MAX_DTZ / 2 - (dtz + cnt50)
                    }
                } else if dtz < 0 {
                    if -dtz * 2 + cnt50 < 100 {
                        -MAX_DTZ
                    } else {
                        -MAX_DTZ / 2 + (-dtz + cnt50)
                    }
                } else {
                    0
                };
                let score = if rank >= bound {
                    TB_WIN
                } else if rank > 0 {
                    (3.max(rank - (MAX_DTZ / 2 - 200)) * PAWN_CP) / 200
                } else if rank == 0 {
                    0
                } else if rank > -bound {
                    ((-3).min(rank + (MAX_DTZ / 2 - 200)) * PAWN_CP) / 200
                } else {
                    -TB_WIN
                };
                Some(RootMove { mv, rank, score })
            })
            .collect()
    }

    fn rank_by_wdl(&self, board: &Board, moves: &[Move], history: &[u64]) -> Option<Vec<RootMove>> {
        moves
            .iter()
            .map(|&mv| {
                let next = board.make(mv);
                let wdl = if is_draw_after(&next, history) {
                    0
                } else {
                    -(self.probe_wdl(&next)? as i32)
                };
                let idx = (wdl + 2) as usize;
                Some(RootMove {
                    mv,
                    rank: WDL_RANKS[idx],
                    score: WDL_SCORES[idx],
                })
            })
            .collect()
    }
}

pub fn piece_count(board: &Board) -> usize {
    (board.colors[WHITE] | board.colors[BLACK]).count_ones() as usize
}

fn is_checkmate(board: &Board) -> bool {
    board.in_check() && generate_legal(board).as_slice().is_empty()
}

fn is_draw_after(next: &Board, history: &[u64]) -> bool {
    if next.halfmove >= 100 {
        return !is_checkmate(next);
    }
    history
        .iter()
        .rev()
        .take(next.halfmove as usize)
        .filter(|&&h| h == next.hash)
        .count()
        >= 2
}

fn has_repeated(history: &[u64], halfmove: u16) -> bool {
    let window = history.len().min(halfmove as usize + 1);
    let recent = &history[history.len() - window..];
    recent
        .iter()
        .enumerate()
        .any(|(i, h)| recent[i + 1..].contains(h))
}

fn to_chess(board: &Board) -> Option<Chess> {
    if board.castling != 0 {
        return None;
    }
    let by_role = ByRole {
        pawn: SBitboard(board.pieces[PAWN]),
        knight: SBitboard(board.pieces[KNIGHT]),
        bishop: SBitboard(board.pieces[BISHOP]),
        rook: SBitboard(board.pieces[ROOK]),
        queen: SBitboard(board.pieces[QUEEN]),
        king: SBitboard(board.pieces[KING]),
    };
    let by_color = ByColor {
        white: SBitboard(board.colors[WHITE]),
        black: SBitboard(board.colors[BLACK]),
    };
    let mut setup = Setup::empty();
    setup.board = SBoard::try_from_bitboards(by_role, by_color).ok()?;
    setup.turn = if board.side == WHITE {
        Color::White
    } else {
        Color::Black
    };
    setup.ep_square = board.ep.and_then(|sq| Square::try_from(u32::from(sq)).ok());
    setup.halfmoves = u32::from(board.halfmove);
    setup.fullmoves = NonZeroU32::new(u32::from(board.fullmove)).unwrap_or(NonZeroU32::MIN);
    Chess::from_setup(setup, CastlingMode::Standard)
        .or_else(PositionError::ignore_invalid_ep_square)
        .or_else(PositionError::ignore_impossible_check)
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tt::{MATE_THRESHOLD, TB_WIN_IN_MAX_PLY};

    fn board(fen: &str) -> Board {
        crate::bitboard::init();
        Board::from_fen(fen).expect("fen")
    }

    fn tables() -> Option<Tablebases> {
        let dir = std::env::var("ARKCHESS_SYZYGY").ok()?;
        let (tb, _) = Tablebases::load(&dir);
        tb
    }

    #[test]
    fn split_paths_uses_platform_separator() {
        assert!(split_paths("").is_empty());
        assert!(split_paths("   ").is_empty());
        assert!(split_paths("<empty>").is_empty());
        let joined = format!("a{sep} b {sep}{sep}c", sep = PATH_SEPARATOR);
        assert_eq!(
            split_paths(&joined),
            vec![PathBuf::from("a"), PathBuf::from("b"), PathBuf::from("c")]
        );
        assert_eq!(
            split_paths("C:/My Tables/syzygy"),
            if cfg!(windows) {
                vec![PathBuf::from("C:/My Tables/syzygy")]
            } else {
                vec![PathBuf::from("C"), PathBuf::from("/My Tables/syzygy")]
            }
        );
    }

    #[test]
    fn tb_scores_stay_between_eval_and_mate_ranges() {
        const {
            assert!(TB_WIN < MATE_THRESHOLD);
            assert!(TB_WIN_IN_MAX_PLY > crate::nnue::MAX_NNUE_EVAL + 64);
        }
        for score in WDL_SCORES {
            assert!(score.abs() < MATE_THRESHOLD);
        }
    }

    #[test]
    fn empty_and_missing_paths_load_nothing() {
        let (tb, messages) = Tablebases::load("");
        assert!(tb.is_none());
        assert!(messages.is_empty());

        let missing =
            std::env::temp_dir().join(format!("arkchess_missing_syzygy_{}", std::process::id()));
        let (tb, messages) = Tablebases::load(&missing.display().to_string());
        assert!(tb.is_none());
        assert_eq!(messages.len(), 2);
        assert!(messages[0].starts_with("Cannot read Syzygy path"));
        assert_eq!(messages[1], "No Syzygy tablebases loaded");

        let empty_dir =
            std::env::temp_dir().join(format!("arkchess_empty_syzygy_{}", std::process::id()));
        std::fs::create_dir_all(&empty_dir).expect("create temp dir");
        let (tb, messages) = Tablebases::load(&empty_dir.display().to_string());
        let _ = std::fs::remove_dir(&empty_dir);
        assert!(tb.is_none());
        assert!(messages[0].starts_with("No Syzygy tablebase files in"));
    }

    #[test]
    fn repetition_helpers() {
        assert!(!has_repeated(&[1, 2, 3], 2));
        assert!(has_repeated(&[1, 2, 1], 2));
        assert!(!has_repeated(&[1, 2, 1], 1));
        let b = board("8/8/8/8/8/8/1Q6/K6k w - - 10 1");
        assert!(!is_draw_after(&b, &[b.hash]));
        assert!(is_draw_after(&b, &[b.hash, 7, b.hash]));
        let b50 = board("8/8/8/8/8/8/1Q6/K6k w - - 100 1");
        assert!(is_draw_after(&b50, &[]));
        let mated = board("7k/6Q1/6K1/8/8/8/8/8 b - - 100 1");
        assert!(!is_draw_after(&mated, &[]));
    }

    #[test]
    fn conversion_rejects_castling_and_keeps_side_to_move() {
        let b = board("r3k3/8/8/8/8/8/8/4K3 b q - 0 1");
        assert!(to_chess(&b).is_none());
        let b = board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2");
        let pos = to_chess(&b).expect("convert");
        use shakmaty::Position;
        assert_eq!(pos.turn(), Color::White);
        assert_eq!(pos.legal_moves().len(), generate_legal(&b).len());
    }

    #[test]
    fn wdl_probes_classify_basic_endings() {
        let Some(tb) = tables() else {
            return;
        };
        assert!(tb.max_pieces() >= 3);
        let cases = [
            ("8/8/8/4k3/8/8/8/4K2Q w - - 0 1", Wdl::Win),
            ("8/8/8/4k3/8/8/8/4K2Q b - - 0 1", Wdl::Loss),
            ("8/8/8/4k3/8/8/8/R3K3 w - - 0 1", Wdl::Win),
            ("8/8/8/4k3/8/8/8/4K3 w - - 0 1", Wdl::Draw),
            ("8/8/8/4k3/8/8/8/4K1N1 w - - 0 1", Wdl::Draw),
        ];
        for (fen, expected) in cases {
            assert_eq!(tb.probe_wdl(&board(fen)), Some(expected), "{}", fen);
        }
    }

    #[test]
    fn root_ranking_keeps_only_fastest_winning_moves() {
        let Some(tb) = tables() else {
            return;
        };
        let b = board("8/8/8/4k3/8/8/8/4K2Q w - - 0 1");
        let ranking = tb.rank_root_moves(&b, &[b.hash]).expect("ranking");
        assert!(ranking.dtz);
        assert_eq!(ranking.probes, generate_legal(&b).len() as u64);
        assert!(!ranking.moves.is_empty());
        let best = ranking.moves[0].rank;
        for m in &ranking.moves {
            assert_eq!(m.rank, best);
            assert_eq!(m.score, TB_WIN);
            let next = b.make(m.mv);
            assert_eq!(tb.probe_wdl(&next), Some(Wdl::Loss), "{}", m.mv.to_uci());
        }
        for &mv in generate_legal(&b).as_slice() {
            if ranking.moves.iter().any(|m| m.mv == mv) {
                continue;
            }
            let next = b.make(mv);
            let dtz = -tb.probe_dtz(&next).unwrap_or(0);
            let chosen = -tb.probe_dtz(&b.make(ranking.moves[0].mv)).expect("dtz");
            assert!(
                dtz <= 0 || dtz > chosen,
                "{} dtz {} vs {}",
                mv.to_uci(),
                dtz,
                chosen
            );
        }
    }

    fn dtz_from_root(tb: &Tablebases, b: &Board, mv: Move) -> i32 {
        let next = b.make(mv);
        if next.halfmove == 0 {
            1
        } else {
            let d = -tb.probe_dtz(&next).expect("dtz");
            d + d.signum()
        }
    }

    fn winning_dtz(tb: &Tablebases, b: &Board) -> Vec<(Move, i32)> {
        generate_legal(b)
            .as_slice()
            .iter()
            .map(|&mv| (mv, dtz_from_root(tb, b, mv)))
            .filter(|&(_, d)| d > 0)
            .collect()
    }

    fn kept(ranking: &RootRanking) -> Vec<Move> {
        let mut moves: Vec<Move> = ranking.moves.iter().map(|m| m.mv).collect();
        moves.sort_by_key(|m| m.0);
        moves
    }

    #[test]
    fn root_ranking_keeps_every_safe_win_until_a_repetition() {
        let Some(tb) = tables() else {
            return;
        };
        let start = board("8/8/8/4k3/8/8/8/4K2Q w - - 0 1");
        let fresh = tb.rank_root_moves(&start, &[start.hash]).expect("ranking");
        assert!(fresh.dtz);
        let wins = winning_dtz(&tb, &start);
        let mut safe: Vec<Move> = wins.iter().filter(|w| w.1 <= 99).map(|w| w.0).collect();
        safe.sort_by_key(|m| m.0);
        assert_eq!(kept(&fresh), safe);
        assert!(fresh
            .moves
            .iter()
            .all(|m| m.score == TB_WIN && m.rank == MAX_DTZ));
        let fastest = wins.iter().map(|w| w.1).min().expect("winning move");
        assert!(wins.iter().any(|w| w.1 > fastest));

        let mut b = start;
        let mut history = vec![b.hash];
        for uci in ["e1d1", "e5e6", "d1e1", "e6e5"] {
            b = b.make(b.parse_uci_move(uci).expect("legal"));
            history.push(b.hash);
        }
        assert_eq!(b.hash, start.hash);
        assert!(has_repeated(&history, b.halfmove));
        let repeated = tb.rank_root_moves(&b, &history).expect("ranking");
        assert!(repeated.dtz);
        let wins = winning_dtz(&tb, &b);
        let fastest = wins.iter().map(|w| w.1).min().expect("winning move");
        let mut quickest: Vec<Move> = wins
            .iter()
            .filter(|w| w.1 == fastest)
            .map(|w| w.0)
            .collect();
        quickest.sort_by_key(|m| m.0);
        assert_eq!(kept(&repeated), quickest);
        assert!(repeated.moves.iter().all(|m| m.score == TB_WIN));
        assert!(repeated.moves.len() < fresh.moves.len());
    }

    #[test]
    fn root_ranking_sees_en_passant_as_the_only_win() {
        let Some(tb) = tables() else {
            return;
        };
        let ep = board("7k/8/8/3pP3/8/8/8/7K w - d6 0 1");
        assert_eq!(tb.probe_wdl(&ep), Some(Wdl::Win));
        let ranking = tb.rank_root_moves(&ep, &[ep.hash]).expect("ranking");
        assert_eq!(ranking.probes, generate_legal(&ep).len() as u64);
        let moves: Vec<String> = ranking.moves.iter().map(|m| m.mv.to_uci()).collect();
        assert_eq!(moves, vec!["e5d6".to_string()]);
        assert_eq!(ranking.moves[0].score, TB_WIN);

        let no_ep = board("7k/8/8/3pP3/8/8/8/7K w - - 0 1");
        assert_eq!(tb.probe_wdl(&no_ep), Some(Wdl::Draw));
        let ranking = tb.rank_root_moves(&no_ep, &[no_ep.hash]).expect("ranking");
        assert!(ranking
            .moves
            .iter()
            .all(|m| m.score == 0 && m.mv.to_uci() != "e5d6"));
    }

    const KBN_FEN: &str = "8/8/8/4k3/8/8/8/KBN5 w - - {} 60";

    #[test]
    fn root_ranking_keeps_win_when_fifty_move_clock_is_high() {
        let Some(tb) = tables() else {
            return;
        };
        let fresh = board(&KBN_FEN.replace("{}", "0"));
        let fresh_rank = tb.rank_root_moves(&fresh, &[fresh.hash]).expect("ranking");
        let best_dtz = fresh_rank
            .moves
            .iter()
            .map(|m| dtz_from_root(&tb, &fresh, m.mv))
            .min()
            .expect("winning move");
        assert!(best_dtz >= 20, "{}", best_dtz);

        let clock = 99 - best_dtz;
        let late = board(&KBN_FEN.replace("{}", &clock.to_string()));
        let ranking = tb.rank_root_moves(&late, &[late.hash]).expect("ranking");
        assert!(ranking.dtz);
        for m in &ranking.moves {
            assert_eq!(m.score, TB_WIN, "{}", m.mv.to_uci());
            let d = dtz_from_root(&tb, &late, m.mv);
            assert!(d + clock <= 99, "{} dtz {}", m.mv.to_uci(), d);
        }
        let mut losing_the_win = 0;
        for &mv in generate_legal(&late).as_slice() {
            let next = late.make(mv);
            if tb.probe_wdl(&next) != Some(Wdl::Loss) {
                continue;
            }
            if dtz_from_root(&tb, &late, mv) + clock > 99 {
                losing_the_win += 1;
                assert!(!ranking.moves.iter().any(|m| m.mv == mv), "{}", mv.to_uci());
            }
        }
        assert!(losing_the_win > 0);
    }

    #[test]
    fn root_ranking_reports_cursed_win_when_fifty_moves_run_out() {
        let Some(tb) = tables() else {
            return;
        };
        let fresh = board(&KBN_FEN.replace("{}", "0"));
        let fresh_rank = tb.rank_root_moves(&fresh, &[fresh.hash]).expect("ranking");
        let best_dtz = fresh_rank
            .moves
            .iter()
            .map(|m| dtz_from_root(&tb, &fresh, m.mv))
            .min()
            .expect("winning move");
        let clock = 101 - best_dtz;
        let late = board(&KBN_FEN.replace("{}", &clock.to_string()));
        let ranking = tb.rank_root_moves(&late, &[late.hash]).expect("ranking");
        assert!(ranking.dtz);
        for m in &ranking.moves {
            assert!(
                m.score > 0 && m.score < 100,
                "{} {}",
                m.mv.to_uci(),
                m.score
            );
            assert_eq!(dtz_from_root(&tb, &late, m.mv), best_dtz);
        }
    }

    #[test]
    fn root_ranking_of_draws_keeps_all_drawing_moves() {
        let Some(tb) = tables() else {
            return;
        };
        for fen in [
            "8/8/8/4k3/8/8/8/4K3 w - - 0 1",
            "8/8/8/4k3/8/8/8/4K1N1 w - - 0 1",
        ] {
            let b = board(fen);
            let ranking = tb.rank_root_moves(&b, &[b.hash]).expect("ranking");
            assert_eq!(ranking.moves.len(), generate_legal(&b).len(), "{}", fen);
            assert!(ranking.moves.iter().all(|m| m.rank == 0 && m.score == 0));
        }
    }
}
