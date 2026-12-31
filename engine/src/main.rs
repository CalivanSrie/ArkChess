// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later
mod bitboard;
mod board;
#[cfg(target_arch = "x86_64")]
mod cpu;
mod eval;
mod hugepage;
mod kernels;
mod layers;
mod movegen;
mod nnue;
mod output;
mod perft;
mod search;
mod syzygy;
mod timeman;
mod tt;
mod uci;
mod zobrist;

use std::env;
use std::ffi::OsString;
use std::io::{self, Write};
use std::process;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use crate::board::{Board, STARTPOS_FEN};
use crate::nnue::{NetSource, NnueNetwork};
use crate::output::write_line_flush;
use crate::search::MOVE_NULL;
use crate::timeman::{SearchLimits, MAX_SEARCH_DEPTH};
use crate::tt::TranspositionTable;

const USAGE: &str = "Usage: arkchess [command]
  uci                      Run the UCI protocol loop (default when no command is given)
  bench [depth] [--net PATH]  Search the bench positions to a fixed depth (default 12)
                           --net PATH, <embedded> or <empty> (PeSTO); default: embedded net if built with embed-net, else PeSTO
  perft <depth> [fen]      Count leaf nodes from a position
  divide <depth> [fen]     Perft split by root move
  suite [max_depth]        Run the perft verification suite (standard, then Chess960; Chess960 to depth 5 unless max_depth is given)
  help | -h | --help       Show this message
  -V | --version           Print the engine name and version";

const DEFAULT_BENCH_DEPTH: u32 = 12;
const MAX_BENCH_DEPTH: u32 = MAX_SEARCH_DEPTH;
const MAX_PERFT_DEPTH: u32 = 64;
const DEFAULT_960_SUITE_DEPTH: u32 = 5;
const SEARCH_STACK_SIZE: usize = 8 * 1024 * 1024;

const BENCH_FENS: [&str; 8] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1 w - - 0 9",
    "2r3k1/pp3ppp/2n1pn2/q7/3P4/P1N1PN2/1P2QPPP/2R3K1 w - - 0 16",
];

fn run_bench<W: Write>(depth: u32, net: Option<&NnueNetwork>, out: &mut W) -> io::Result<u64> {
    let tt = TranspositionTable::new(16);
    let start = Instant::now();
    let mut total_nodes: u64 = 0;

    for (idx, &fen) in BENCH_FENS.iter().enumerate() {
        let board = Board::from_fen(fen).expect("valid bench FEN");
        tt.clear();
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            depth: Some(depth),
            ..SearchLimits::default()
        };
        let history = vec![board.hash];
        let res =
            search::search_position(&board, &history, &tt, net, None, &limits, 1, &stop, false);
        total_nodes += res.nodes;
        let best = if res.best_move == MOVE_NULL {
            "0000".to_string()
        } else {
            res.best_move.to_uci()
        };
        write_line_flush(
            out,
            format_args!(
                "Position {}/{}: bestmove {} score {} depth {} nodes {}",
                idx + 1,
                BENCH_FENS.len(),
                best,
                res.score,
                res.depth,
                res.nodes
            ),
        )?;
    }

    let elapsed_us = start.elapsed().as_micros() as u64;
    let nps = if elapsed_us > 0 {
        (total_nodes as u128 * 1_000_000 / elapsed_us as u128) as u64
    } else {
        total_nodes * 1000
    };
    write_line_flush(out, format_args!("{} nodes {} nps", total_nodes, nps))?;
    Ok(total_nodes)
}

fn run_with_big_stack<F: FnOnce() + Send + 'static>(name: &str, f: F) {
    let spawned = std::thread::Builder::new()
        .stack_size(SEARCH_STACK_SIZE)
        .spawn(f);
    match spawned {
        Ok(handle) => {
            if handle.join().is_err() {
                process::exit(1);
            }
        }
        Err(e) => {
            output::stderr_line(format_args!("Failed to spawn {} thread: {}", name, e));
            process::exit(1);
        }
    }
}

fn parse_perft_args(args: &[String], command: &str) -> (Board, u32) {
    if args.is_empty() {
        output::stderr_line(format_args!("Usage: arkchess {} <depth> [fen]", command));
        process::exit(1);
    }
    let depth: u32 = args[0].parse().unwrap_or_else(|_| {
        output::stderr_line(format_args!("Invalid depth: {}", args[0]));
        process::exit(1);
    });
    if depth > MAX_PERFT_DEPTH {
        output::stderr_line(format_args!(
            "Depth {} is too large for {} (maximum {})",
            depth, command, MAX_PERFT_DEPTH
        ));
        process::exit(1);
    }
    let fen = if args.len() > 1 {
        args[1..].join(" ")
    } else {
        STARTPOS_FEN.to_string()
    };
    let board = Board::from_fen_any(&fen).unwrap_or_else(|e| {
        output::stderr_line(format_args!("Invalid FEN: {}", e));
        process::exit(1);
    });
    (board, depth)
}

fn run_perft_cmd(args: &[String]) {
    let (board, depth) = parse_perft_args(args, "perft");
    run_with_big_stack("perft", move || {
        let start = Instant::now();
        let nodes = perft::perft(&board, depth);
        let elapsed = start.elapsed().as_secs_f64();
        let nps = if elapsed > 0.0 {
            (nodes as f64 / elapsed) as u64
        } else {
            0
        };
        let _ = output::stdout_line(format_args!(
            "Perft({}): {} nodes in {:.3}s ({} nps)",
            depth, nodes, elapsed, nps
        ));
    });
}

fn run_divide_cmd(args: &[String]) {
    let (board, depth) = parse_perft_args(args, "divide");
    run_with_big_stack("divide", move || {
        let mut out = io::stdout().lock();
        if let Ok(total) = perft::divide(&board, depth, &mut out) {
            let _ = write_line_flush(&mut out, format_args!("Total: {}", total));
        }
    });
}

fn parse_optional_depth(args: &[String], command: &str) -> Option<u32> {
    if let Some(extra) = args.get(1) {
        output::stderr_line(format_args!(
            "Unexpected argument for {}: {}",
            command, extra
        ));
        output::stderr_line(format_args!("{}", USAGE));
        process::exit(1);
    }
    let arg = args.first()?;
    match arg.parse::<u32>() {
        Ok(depth) => Some(depth),
        Err(_) => {
            output::stderr_line(format_args!("Invalid depth for {}: {}", command, arg));
            output::stderr_line(format_args!("{}", USAGE));
            process::exit(1);
        }
    }
}

fn parse_bench_args(args: &[String]) -> Result<(u32, Option<NetSource>), String> {
    let mut depth: Option<u32> = None;
    let mut net: Option<NetSource> = None;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--net" || arg.starts_with("--net=") {
            if net.is_some() {
                return Err("--net given more than once".to_string());
            }
            let value = match arg.strip_prefix("--net=") {
                Some(v) => v.to_string(),
                None => {
                    i += 1;
                    args.get(i).cloned().ok_or("--net requires a PATH")?
                }
            };
            if value.is_empty() {
                return Err("--net requires a PATH".to_string());
            }
            net = Some(NetSource::parse(&value));
        } else if depth.is_none() && !arg.starts_with('-') {
            let d = arg
                .parse::<u32>()
                .map_err(|_| format!("Invalid depth for bench: {}", arg))?;
            if d == 0 || d > MAX_BENCH_DEPTH {
                return Err(format!(
                    "Invalid depth for bench: {} (must be 1..={})",
                    d, MAX_BENCH_DEPTH
                ));
            }
            depth = Some(d);
        } else {
            return Err(format!("Unexpected argument for bench: {}", arg));
        }
        i += 1;
    }
    Ok((depth.unwrap_or(DEFAULT_BENCH_DEPTH), net))
}

fn run_bench_cmd(args: &[String]) {
    let (depth, source) = parse_bench_args(args).unwrap_or_else(|e| {
        output::stderr_line(format_args!("{}", e));
        output::stderr_line(format_args!("{}", USAGE));
        process::exit(1);
    });
    let source = source.unwrap_or_else(NetSource::default_source);
    let net = source.load().unwrap_or_else(|e| {
        output::stderr_line(format_args!(
            "Error loading NNUE '{}': {}",
            source.name(),
            e
        ));
        process::exit(1);
    });
    let net_display = net.as_ref().map(|_| source.name());
    run_with_big_stack("bench", move || {
        let mut out = io::stdout().lock();
        if let Some(name) = &net_display {
            if write_line_flush(&mut out, format_args!("Using NNUE: {}", name)).is_err() {
                return;
            }
        }
        let _ = run_bench(depth, net.as_ref(), &mut out);
    });
}

fn run_suite_cmd(args: &[String]) {
    let max_depth = parse_optional_depth(args, "suite");
    if max_depth == Some(0) {
        output::stderr_line(format_args!("Invalid depth for suite: 0 (must be >= 1)"));
        process::exit(1);
    }
    let mut out = io::stdout().lock();
    let standard_ok = run_suite(max_depth, &mut out);
    let chess960_ok = run_suite_960(max_depth, &mut out);
    if !standard_ok || !chess960_ok {
        process::exit(1);
    }
}

fn run_suite<W: Write>(max_depth: Option<u32>, out: &mut W) -> bool {
    let mut all_ok = true;
    let mut printing = true;

    for pos in perft::STANDARD_POSITIONS {
        let board = Board::from_fen(pos.fen).unwrap_or_else(|e| {
            output::stderr_line(format_args!("Invalid FEN in suite ({}): {}", pos.name, e));
            process::exit(1);
        });
        for (i, &expected) in pos.expected.iter().enumerate() {
            let depth = (i + 1) as u32;
            if let Some(limit) = max_depth {
                if depth > limit {
                    break;
                }
            }
            let got = perft::perft(&board, depth);
            let line = if got == expected {
                format!("PASS {} depth {}: {}", pos.name, depth, got)
            } else {
                all_ok = false;
                format!(
                    "FAIL {} depth {}: got {}, expected {}",
                    pos.name, depth, got, expected
                )
            };
            if printing && write_line_flush(out, format_args!("{}", line)).is_err() {
                printing = false;
            }
        }
    }

    all_ok
}

fn run_suite_960<W: Write>(max_depth: Option<u32>, out: &mut W) -> bool {
    let mut all_ok = true;
    let mut printing = true;
    let sets = [
        ("960 tricky", perft::CHESS960_TRICKY_EPD),
        ("960", perft::CHESS960_EPD),
    ];
    for (set_name, epd) in sets {
        for (idx, line) in epd.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let Some((fen, counts)) = perft::parse_epd_line(line) else {
                output::stderr_line(format_args!("Invalid EPD in suite ({} {})", set_name, idx));
                process::exit(1);
            };
            let board = Board::from_fen_mode(fen, true).unwrap_or_else(|e| {
                output::stderr_line(format_args!(
                    "Invalid FEN in suite ({} {}): {}",
                    set_name, idx, e
                ));
                process::exit(1);
            });
            let limit = max_depth.unwrap_or(DEFAULT_960_SUITE_DEPTH);
            for (i, &expected) in counts.iter().enumerate() {
                let depth = (i + 1) as u32;
                if depth > limit {
                    break;
                }
                let got = perft::perft(&board, depth);
                let line = if got == expected {
                    format!("PASS {} {} depth {}: {}", set_name, idx, depth, got)
                } else {
                    all_ok = false;
                    format!(
                        "FAIL {} {} depth {}: got {}, expected {}",
                        set_name, idx, depth, got, expected
                    )
                };
                if printing && write_line_flush(out, format_args!("{}", line)).is_err() {
                    printing = false;
                }
            }
        }
    }

    all_ok
}

fn utf8_args<I: IntoIterator<Item = OsString>>(raw: I) -> Result<Vec<String>, String> {
    raw.into_iter()
        .map(|arg| {
            arg.into_string()
                .map_err(|bad| format!("Argument is not valid UTF-8: {}", bad.to_string_lossy()))
        })
        .collect()
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    cpu::ensure_supported();
    bitboard::init();

    let args = utf8_args(env::args_os()).unwrap_or_else(|e| {
        output::stderr_line(format_args!("{}", e));
        output::stderr_line(format_args!("{}", USAGE));
        process::exit(1);
    });
    if args.len() <= 1 {
        uci::run_uci();
        return;
    }

    match args[1].as_str() {
        "uci" => uci::run_uci(),
        "help" | "-h" | "--help" => {
            let _ = output::stdout_line(format_args!("{}", USAGE));
        }
        "-V" | "--version" => {
            let _ = output::stdout_line(format_args!("ArkChess {}", env!("CARGO_PKG_VERSION")));
        }
        "bench" => run_bench_cmd(&args[2..]),
        "perft" => run_perft_cmd(&args[2..]),
        "divide" => run_divide_cmd(&args[2..]),
        "suite" => run_suite_cmd(&args[2..]),
        other => {
            output::stderr_line(format_args!("Unknown command '{}'.", other));
            output::stderr_line(format_args!("{}", USAGE));
            process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn bench_args_default_and_net() {
        assert_eq!(parse_bench_args(&[]).unwrap(), (DEFAULT_BENCH_DEPTH, None));
        assert_eq!(parse_bench_args(&args(&["9"])).unwrap(), (9, None));
        let net = Some(NetSource::File(std::path::PathBuf::from("a.nnue")));
        assert_eq!(
            parse_bench_args(&args(&["--net", "a.nnue"])).unwrap(),
            (DEFAULT_BENCH_DEPTH, net.clone())
        );
        assert_eq!(
            parse_bench_args(&args(&["7", "--net", "a.nnue"])).unwrap(),
            (7, net.clone())
        );
        assert_eq!(
            parse_bench_args(&args(&["--net=a.nnue", "7"])).unwrap(),
            (7, net)
        );
        assert_eq!(
            parse_bench_args(&args(&["--net", "<embedded>"])).unwrap(),
            (DEFAULT_BENCH_DEPTH, Some(NetSource::Embedded))
        );
        assert_eq!(
            parse_bench_args(&args(&["--net=<empty>", "5"])).unwrap(),
            (5, Some(NetSource::Pesto))
        );
        for bad in [
            &["0"][..],
            &["abc"],
            &["9", "10"],
            &["--net"],
            &["--net="],
            &["--net", "a", "--net", "b"],
            &["--depth", "3"],
        ] {
            assert!(parse_bench_args(&args(bad)).is_err(), "{:?}", bad);
        }
        let too_deep = (MAX_BENCH_DEPTH + 1).to_string();
        assert!(parse_bench_args(&args(&[&too_deep])).is_err());
    }

    #[test]
    fn bench_reports_every_position_and_stops_on_closed_output() {
        bitboard::init();
        let mut out = Vec::new();
        let total = run_bench(1, None, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), BENCH_FENS.len() + 1);
        assert!(lines[BENCH_FENS.len()].starts_with(&format!("{} nodes ", total)));
        let err = run_bench(1, None, &mut output::ClosedPipe).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn bench_default_source_follows_embed_feature() {
        let expected = if cfg!(feature = "embed-net") {
            NetSource::Embedded
        } else {
            NetSource::Pesto
        };
        assert_eq!(NetSource::default_source(), expected);
        assert_eq!(
            NetSource::default_source().load().unwrap().is_some(),
            cfg!(feature = "embed-net")
        );
    }

    #[cfg(feature = "embed-net")]
    #[test]
    fn embedded_bench_matches_file_bench() {
        bitboard::init();
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../nets/net-002.bin");
        let from_file = NnueNetwork::load(file).expect("load nets/net-002.bin");
        let embedded = NnueNetwork::load_embedded().expect("load embedded net");
        let (file_out, embedded_out) = std::thread::Builder::new()
            .stack_size(SEARCH_STACK_SIZE)
            .spawn(move || {
                let mut file_out = Vec::new();
                let mut embedded_out = Vec::new();
                let file_nodes = run_bench(5, Some(&from_file), &mut file_out).unwrap();
                let embedded_nodes = run_bench(5, Some(&embedded), &mut embedded_out).unwrap();
                assert_eq!(file_nodes, embedded_nodes);
                (file_out, embedded_out)
            })
            .unwrap()
            .join()
            .unwrap();
        let strip_nps = |out: Vec<u8>| -> Vec<String> {
            let text = String::from_utf8(out).unwrap();
            let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
            lines.pop();
            lines
        };
        assert_eq!(strip_nps(file_out), strip_nps(embedded_out));
    }

    #[test]
    fn suite_result_does_not_depend_on_output() {
        bitboard::init();
        let mut out = Vec::new();
        assert!(run_suite(Some(2), &mut out));
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text.lines().count(), 2 * perft::STANDARD_POSITIONS.len());
        assert!(text.lines().all(|l| l.starts_with("PASS ")));
        assert!(run_suite(Some(2), &mut output::ClosedPipe));
    }
}
