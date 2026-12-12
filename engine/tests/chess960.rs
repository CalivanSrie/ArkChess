use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

const TRICKY: &str = include_str!("perft/chess960_tricky.epd");
const ALL: &str = include_str!("perft/chess960.epd");
const LONG: Duration = Duration::from_secs(60);

fn epd(line: &str) -> (&str, Vec<u64>) {
    let mut parts = line.split(';');
    let fen = parts.next().unwrap().trim();
    let counts = parts
        .map(|p| p.split_whitespace().nth(1).unwrap().parse().unwrap())
        .collect();
    (fen, counts)
}

fn run(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_arkchess"))
        .args(args)
        .output()
        .expect("run engine");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn perft(depth: u32, fen: &str) -> Option<u64> {
    let mut args = vec!["perft".to_string(), depth.to_string()];
    args.extend(fen.split_whitespace().map(str::to_string));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run(&refs);
    out.lines()
        .find_map(|l| l.strip_prefix(&format!("Perft({depth}): ")))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|n| n.parse().ok())
}

struct Engine {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
}

impl Engine {
    fn start() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_arkchess"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn engine");
        let stdin = child.stdin.take().expect("stdin");
        let stdout = child.stdout.take().expect("stdout");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self { child, stdin, rx }
    }

    fn send(&mut self, cmd: &str) {
        writeln!(self.stdin, "{}", cmd).expect("write to engine");
        self.stdin.flush().expect("flush");
    }

    fn until(&self, done: impl Fn(&str) -> bool) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            match self.rx.recv_timeout(LONG) {
                Ok(line) => {
                    let finished = done(&line);
                    lines.push(line);
                    if finished {
                        return lines;
                    }
                }
                Err(_) => panic!("engine stopped answering; got {:?}", lines),
            }
        }
    }

    fn sync(&mut self) -> Vec<String> {
        self.send("isready");
        self.until(|l| l == "readyok")
    }

    fn fen(&mut self) -> String {
        self.send("d");
        self.send("isready");
        let lines = self.until(|l| l == "readyok");
        lines
            .iter()
            .find_map(|l| l.strip_prefix("Fen: "))
            .unwrap_or_else(|| panic!("no Fen line in {:?}", lines))
            .to_string()
    }

    fn bestmove(&mut self, go: &str) -> String {
        self.send(go);
        let lines = self.until(|l| l.starts_with("bestmove"));
        lines.last().unwrap()["bestmove ".len()..]
            .split_whitespace()
            .next()
            .unwrap()
            .to_string()
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

fn engine_960() -> Engine {
    let mut e = Engine::start();
    e.send("uci");
    e.until(|l| l == "uciok");
    e.send("setoption name UCI_Chess960 value true");
    e.sync();
    e
}

#[test]
fn uci_advertises_chess960_option() {
    let mut e = Engine::start();
    e.send("uci");
    let lines = e.until(|l| l == "uciok");
    assert!(
        lines
            .iter()
            .any(|l| l == "option name UCI_Chess960 type check default false"),
        "{:?}",
        lines
    );
}

#[test]
fn tricky_chess960_perft_matches() {
    for line in TRICKY.lines() {
        let (fen, counts) = epd(line);
        for (i, &expected) in counts.iter().enumerate() {
            let depth = i as u32 + 1;
            if expected > 30_000_000 {
                break;
            }
            assert_eq!(perft(depth, fen), Some(expected), "{fen} depth {depth}");
        }
    }
}

#[test]
fn chess960_perft_sample_matches_at_depth_five() {
    for line in ALL.lines().step_by(40) {
        let (fen, counts) = epd(line);
        assert_eq!(perft(5, fen), Some(counts[4]), "{fen}");
    }
}

#[test]
fn suite_covers_every_chess960_position() {
    let out = run(&["suite", "3"]);
    assert!(!out.contains("FAIL"), "{out}");
    let tricky = out
        .lines()
        .filter(|l| l.starts_with("PASS 960 tricky "))
        .count();
    let all = out
        .lines()
        .filter(|l| l.starts_with("PASS 960 ") && !l.starts_with("PASS 960 tricky "))
        .count();
    let depths = |text: &str| -> usize { text.lines().map(|l| epd(l).1.len().min(3)).sum() };
    assert_eq!(tricky, depths(TRICKY));
    assert_eq!(all, depths(ALL));
    assert_eq!(all, 960 * 3);
}

#[test]
fn divide_prints_castling_as_king_takes_rook_for_960_positions() {
    let mut args = vec!["divide", "1"];
    args.extend("k4r2/8/8/8/8/7p/7P/6KR w H - 0 1".split_whitespace());
    let out = run(&args);
    assert!(out.lines().any(|l| l == "g1h1: 1"), "{out}");
    assert!(out.lines().any(|l| l == "Total: 1"), "{out}");
}

#[test]
fn chess960_bestmove_uses_king_takes_rook() {
    let mut e = engine_960();
    e.send("position fen k4r2/8/8/8/8/7p/7P/6KR w H - 0 1");
    assert_eq!(e.bestmove("go depth 4"), "g1h1");
    e.send("position fen k4r2/8/8/8/8/7p/7P/6KR w K - 0 1");
    assert_eq!(e.bestmove("go depth 4"), "g1h1");
}

#[test]
fn chess960_position_accepts_king_takes_rook_castling() {
    let mut e = engine_960();
    e.send("position fen nrbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/NRBQKBNR w HBhb - 0 1 moves g1f3 g8f6 g2g3 g7g6 f1g2 f8g7 e1h1");
    let lines = e.sync();
    assert!(!lines.iter().any(|l| l.contains("Illegal")), "{:?}", lines);
    assert_eq!(
        e.fen(),
        "nrbqk2r/ppppppbp/5np1/8/8/5NP1/PPPPPPBP/NRBQ1RK1 b kq - 3 4"
    );
    e.send("position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1");
    let lines = e.sync();
    assert!(
        lines
            .iter()
            .any(|l| l == "info string Illegal move in position: e1g1"),
        "{:?}",
        lines
    );
    e.send("position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1h1");
    let lines = e.sync();
    assert!(!lines.iter().any(|l| l.contains("Illegal")), "{:?}", lines);
    assert_eq!(
        e.fen(),
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4"
    );
}

#[test]
fn chess960_x_fen_round_trips_through_uci() {
    let mut e = engine_960();
    for fen in [
        "rr6/2kpp3/1ppn2p1/p2b1q1p/P4P1P/1PNN2P1/2PP4/1K2R2R b E - 1 20",
        "nrbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/NRBQKBNR w KQkq - 0 1",
        "qbbnrkr1/p1pppppp/1p4n1/8/2P5/6N1/PPNPPPPP/1BRKBRQ1 b KQkq - 1 3",
    ] {
        e.send(&format!("position fen {fen}"));
        assert_eq!(e.fen(), fen);
    }
    e.send("position fen qbbnrkr1/p1pppppp/1p4n1/8/2P5/6N1/PPNPPPPP/1BRKBRQ1 b FCge - 1 3");
    assert_eq!(
        e.fen(),
        "qbbnrkr1/p1pppppp/1p4n1/8/2P5/6N1/PPNPPPPP/1BRKBRQ1 b KQkq - 1 3"
    );
}

#[test]
fn standard_mode_keeps_e1g1_castling() {
    let mut e = Engine::start();
    e.send("uci");
    e.until(|l| l == "uciok");
    e.send("position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1");
    let lines = e.sync();
    assert!(!lines.iter().any(|l| l.contains("Illegal")), "{:?}", lines);
    assert_eq!(
        e.fen(),
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4"
    );
    e.send("position fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    let lines = e.sync();
    assert!(!lines.iter().any(|l| l.contains("Invalid")), "{:?}", lines);
    assert_eq!(e.fen(), "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    e.send("position fen r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1");
    let lines = e.sync();
    assert!(
        lines.iter().any(|l| l.contains("Invalid FEN")),
        "Shredder-FEN accepted in standard mode: {:?}",
        lines
    );
    e.send("position fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 moves e1h1");
    let lines = e.sync();
    assert!(
        lines
            .iter()
            .any(|l| l == "info string Illegal move in position: e1h1"),
        "{:?}",
        lines
    );
    e.send("position fen 4k3/8/8/8/8/8/6PP/5RK1 w - - 0 1 moves g1h1");
    e.sync();
    assert_eq!(e.fen(), "4k3/8/8/8/8/8/6PP/5R1K b - - 1 1");
}

#[test]
fn divide_keeps_king_takes_rook_for_shredder_fen_with_corner_rooks() {
    let mut args = vec!["divide", "1"];
    args.extend("r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1".split_whitespace());
    let out = run(&args);
    assert!(out.lines().any(|l| l == "e1h1: 1"), "{out}");
    assert!(out.lines().any(|l| l == "e1a1: 1"), "{out}");
    assert!(
        !out.lines()
            .any(|l| l.starts_with("e1g1") || l.starts_with("e1c1")),
        "{out}"
    );
}

#[test]
fn invalid_uci_chess960_value_keeps_chess960_mode() {
    let mut e = engine_960();
    e.send("setoption name UCI_Chess960 value 1");
    e.send("position fen k4r2/8/8/8/8/7p/7P/6KR w H - 0 1");
    let lines = e.sync();
    assert!(!lines.iter().any(|l| l.contains("Invalid")), "{:?}", lines);
    assert_eq!(e.fen(), "k4r2/8/8/8/8/7p/7P/6KR w K - 0 1");
    assert_eq!(e.bestmove("go depth 2"), "g1h1");
}
