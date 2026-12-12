use std::io::{self, Write};

use crate::board::Board;
use crate::movegen::generate_legal;
use crate::output::write_line_flush;

pub struct PerftPosition {
    pub name: &'static str,
    pub fen: &'static str,
    pub expected: &'static [u64],
}

pub const STANDARD_POSITIONS: &[PerftPosition] = &[
    PerftPosition {
        name: "pos 1",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        expected: &[20, 400, 8_902, 197_281, 4_865_609, 119_060_324],
    },
    PerftPosition {
        name: "pos 2",
        fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        expected: &[48, 2_039, 97_862, 4_085_603, 193_690_690],
    },
    PerftPosition {
        name: "pos 3",
        fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        expected: &[14, 191, 2_812, 43_238, 674_624, 11_030_083],
    },
    PerftPosition {
        name: "pos 4",
        fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        expected: &[6, 264, 9_467, 422_333, 15_833_292],
    },
    PerftPosition {
        name: "pos 5",
        fen: "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        expected: &[44, 1_486, 62_379, 2_103_487, 89_941_194],
    },
    PerftPosition {
        name: "pos 6",
        fen: "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        expected: &[46, 2_079, 89_890, 3_894_594, 164_075_551],
    },
];

pub const CHESS960_TRICKY_EPD: &str = include_str!("../tests/perft/chess960_tricky.epd");
pub const CHESS960_EPD: &str = include_str!("../tests/perft/chess960.epd");

pub fn parse_epd_line(line: &str) -> Option<(&str, Vec<u64>)> {
    let mut parts = line.split(';');
    let fen = parts.next()?.trim();
    if fen.is_empty() {
        return None;
    }
    let mut counts = Vec::new();
    for part in parts {
        let mut fields = part.split_whitespace();
        let tag = fields.next()?;
        let depth: usize = tag.strip_prefix('D')?.parse().ok()?;
        if depth != counts.len() + 1 {
            return None;
        }
        counts.push(fields.next()?.parse().ok()?);
    }
    if counts.is_empty() {
        return None;
    }
    Some((fen, counts))
}

pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = generate_legal(board);
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0u64;
    for &mv in moves.as_slice() {
        let next = board.make(mv);
        nodes += perft(&next, depth - 1);
    }
    nodes
}

pub fn divide<W: Write>(board: &Board, depth: u32, out: &mut W) -> io::Result<u64> {
    if depth == 0 {
        return Ok(1);
    }
    let moves = generate_legal(board);
    let mut total = 0u64;
    for &mv in moves.as_slice() {
        let count = if depth == 1 {
            1
        } else {
            let next = board.make(mv);
            perft(&next, depth - 1)
        };
        write_line_flush(out, format_args!("{}: {}", board.move_to_uci(mv), count))?;
        total += count;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::{BLACK, WHITE};
    use crate::movegen::{
        FLAG_EP, FLAG_KING_CASTLE, FLAG_PROMO_CAP_B, FLAG_PROMO_CAP_R, FLAG_PROMO_N, FLAG_PROMO_Q,
        FLAG_QUEEN_CASTLE,
    };

    const TEST_NODE_LIMIT: u64 = 5_000_000;

    fn verify_position(index: usize) {
        let pos = &STANDARD_POSITIONS[index];
        let board = Board::from_fen(pos.fen).expect("valid standard FEN");
        assert_eq!(board.to_fen(), pos.fen);
        for (i, &expected) in pos.expected.iter().enumerate() {
            if expected < TEST_NODE_LIMIT {
                let depth = (i + 1) as u32;
                let got = perft(&board, depth);
                assert_eq!(
                    got, expected,
                    "{} depth {}: got {}, expected {}",
                    pos.name, depth, got, expected
                );
            }
        }
    }

    #[test]
    fn epd_line_needs_at_least_one_depth() {
        assert_eq!(parse_epd_line("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), None);
        assert_eq!(parse_epd_line("4k3/8/8/8/8/8/8/4K3 w - - 0 1 ;"), None);
        assert_eq!(
            parse_epd_line("4k3/8/8/8/8/8/8/4K3 w - - 0 1 ;D1 5 ;D2 25"),
            Some(("4k3/8/8/8/8/8/8/4K3 w - - 0 1", vec![5, 25]))
        );
    }

    #[test]
    fn perft_pos1() {
        verify_position(0);
    }

    #[test]
    fn perft_pos2() {
        verify_position(1);
    }

    #[test]
    fn perft_pos3() {
        verify_position(2);
    }

    #[test]
    fn perft_pos4() {
        verify_position(3);
    }

    #[test]
    fn perft_pos5() {
        verify_position(4);
    }

    #[test]
    fn perft_pos6() {
        verify_position(5);
    }

    const WIKI_COUNTS: [(&str, &[u64]); 6] = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
            &[
                20,
                400,
                8_902,
                197_281,
                4_865_609,
                119_060_324,
                3_195_901_860,
            ],
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -",
            &[48, 2_039, 97_862, 4_085_603, 193_690_690, 8_031_647_685],
        ),
        (
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - -",
            &[
                14,
                191,
                2_812,
                43_238,
                674_624,
                11_030_083,
                178_633_661,
                3_009_794_393,
            ],
        ),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq -",
            &[6, 264, 9_467, 422_333, 15_833_292, 706_045_033],
        ),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ -",
            &[44, 1_486, 62_379, 2_103_487, 89_941_194],
        ),
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - -",
            &[46, 2_079, 89_890, 3_894_594, 164_075_551, 6_923_051_137],
        ),
    ];

    fn verify_counts(fen: &str, counts: &[u64], min_depth: u32) {
        let board = Board::from_fen(fen).expect("valid standard FEN");
        for (i, &expected) in counts.iter().enumerate() {
            let depth = (i + 1) as u32;
            if depth < min_depth {
                continue;
            }
            let got = perft(&board, depth);
            assert_eq!(got, expected, "{} depth {}", fen, depth);
        }
    }

    #[test]
    fn standard_positions_match_chessprogramming_wiki() {
        assert_eq!(STANDARD_POSITIONS.len(), WIKI_COUNTS.len());
        for (pos, (wiki_fen, wiki_counts)) in STANDARD_POSITIONS.iter().zip(WIKI_COUNTS) {
            let fields: Vec<&str> = pos.fen.split_whitespace().take(4).collect();
            assert_eq!(fields.join(" "), wiki_fen, "{}", pos.name);
            assert!(!pos.expected.is_empty());
            assert!(wiki_counts.starts_with(pos.expected), "{}", pos.name);
        }
    }

    #[test]
    #[ignore = "slow: every depth used by the suite command (about 600 million nodes)"]
    fn perft_suite_full_depth() {
        for pos in STANDARD_POSITIONS {
            verify_counts(pos.fen, pos.expected, 1);
        }
    }

    #[test]
    #[ignore = "very slow: deepest chessprogramming wiki counts (about 22 billion nodes)"]
    fn perft_wiki_deepest_known_depths() {
        for (pos, (_, wiki_counts)) in STANDARD_POSITIONS.iter().zip(WIKI_COUNTS) {
            verify_counts(pos.fen, wiki_counts, pos.expected.len() as u32 + 1);
        }
    }

    #[test]
    fn zobrist_incremental_matches_full() {
        fn check_tree(board: &Board, depth: u32) {
            assert_eq!(board.hash, board.compute_hash());
            if depth == 0 {
                return;
            }
            for &mv in generate_legal(board).as_slice() {
                let next = board.make(mv);
                check_tree(&next, depth - 1);
            }
        }
        for pos in STANDARD_POSITIONS {
            let board = Board::from_fen(pos.fen).unwrap();
            check_tree(&board, 2);
        }
    }

    const MIRRORED_POSITIONS: [(&str, &[u64]); 2] = [
        (
            "r3k2r/pppbbppp/2n2q1P/1P2p3/3pn3/BN2PNP1/P1PPQPB1/R3K2R b KQkq - 0 1",
            &[48, 2_039, 97_862],
        ),
        (
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            &[6, 264, 9_467, 422_333],
        ),
    ];

    const EP_POSITIONS: [(&str, &str); 2] = [
        (
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "e5f6",
        ),
        (
            "rnbqkbnr/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq f3 0 3",
            "e4f3",
        ),
    ];

    #[test]
    fn mirrored_positions_match_standard_counts() {
        for (fen, expected) in MIRRORED_POSITIONS {
            let board = Board::from_fen(fen).unwrap();
            assert_eq!(board.side, BLACK, "{}", fen);
            for (i, &want) in expected.iter().enumerate() {
                let depth = (i + 1) as u32;
                assert_eq!(perft(&board, depth), want, "{} depth {}", fen, depth);
            }
        }
        let white = Board::from_fen(EP_POSITIONS[0].0).unwrap();
        let black = Board::from_fen(EP_POSITIONS[1].0).unwrap();
        for depth in 1..=3 {
            assert_eq!(
                perft(&white, depth),
                perft(&black, depth),
                "ep depth {}",
                depth
            );
        }
    }

    #[test]
    fn divide_sums_to_perft_and_lists_every_move() {
        let mut fens: Vec<&str> = STANDARD_POSITIONS.iter().map(|p| p.fen).collect();
        fens.extend(MIRRORED_POSITIONS.iter().map(|(fen, _)| *fen));
        fens.extend(EP_POSITIONS.iter().map(|(fen, _)| *fen));
        for fen in fens {
            let board = Board::from_fen(fen).unwrap();
            let legal = generate_legal(&board);
            for depth in 1..=3 {
                let mut out = Vec::new();
                let total = divide(&board, depth, &mut out).unwrap();
                assert_eq!(total, perft(&board, depth), "{} depth {}", fen, depth);
                let text = String::from_utf8(out).unwrap();
                let lines: Vec<&str> = text.lines().collect();
                assert_eq!(lines.len(), legal.len(), "{} depth {}", fen, depth);
                let mut listed = 0u64;
                for (line, &mv) in lines.iter().zip(legal.as_slice()) {
                    let (uci, count) = line.split_once(": ").expect("move: count");
                    assert_eq!(uci, mv.to_uci());
                    let count: u64 = count.parse().unwrap();
                    assert_eq!(count, perft(&board.make(mv), depth - 1), "{} {}", fen, uci);
                    listed += count;
                }
                assert_eq!(listed, total);
            }
            let mut out = Vec::new();
            assert_eq!(divide(&board, 0, &mut out).unwrap(), 1);
            assert!(out.is_empty());
        }
    }

    #[test]
    fn divide_stops_on_closed_output() {
        let board = Board::from_fen(STANDARD_POSITIONS[0].fen).unwrap();
        let err = divide(&board, 2, &mut crate::output::ClosedPipe).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn uci_move_roundtrip_covers_both_colours() {
        let mut fens: Vec<&str> = STANDARD_POSITIONS.iter().map(|p| p.fen).collect();
        fens.extend(MIRRORED_POSITIONS.iter().map(|(fen, _)| *fen));
        fens.extend(EP_POSITIONS.iter().map(|(fen, _)| *fen));
        let mut seen = [[false; 16]; 2];
        let mut check = |board: &Board| {
            for &mv in generate_legal(board).as_slice() {
                let uci = mv.to_uci();
                assert_eq!(
                    board.parse_uci_move(&uci),
                    Some(mv),
                    "{} {}",
                    board.to_fen(),
                    uci
                );
                seen[board.side][mv.flag() as usize] = true;
            }
        };
        for fen in fens {
            let board = Board::from_fen(fen).unwrap();
            check(&board);
            for &mv in generate_legal(&board).as_slice() {
                check(&board.make(mv));
            }
        }
        for side in [WHITE, BLACK] {
            for flag in [
                FLAG_KING_CASTLE,
                FLAG_QUEEN_CASTLE,
                FLAG_EP,
                FLAG_PROMO_N,
                FLAG_PROMO_Q,
                FLAG_PROMO_CAP_B,
                FLAG_PROMO_CAP_R,
            ] {
                assert!(
                    seen[side][flag as usize],
                    "side {} flag {} not exercised",
                    side, flag
                );
            }
        }
        for (fen, ep) in EP_POSITIONS {
            let board = Board::from_fen(fen).unwrap();
            let mv = board.parse_uci_move(ep).expect("en passant is legal");
            assert_eq!(mv.flag(), FLAG_EP, "{}", fen);
        }
    }

    #[test]
    fn uci_move_roundtrip() {
        for pos in STANDARD_POSITIONS {
            let board = Board::from_fen(pos.fen).unwrap();
            for &mv in generate_legal(&board).as_slice() {
                let uci = mv.to_uci();
                let parsed = board.parse_uci_move(&uci);
                assert_eq!(parsed, Some(mv), "failed UCI roundtrip for {}", uci);
            }
        }
    }
}
