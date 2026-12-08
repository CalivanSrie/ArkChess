use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

const MATE_IN_ONE: &str = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1";
const THREE_MOVES: &str = "7k/8/8/8/8/8/8/K7 w - - 0 1";
const STARTPOS: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const LONG: Duration = Duration::from_secs(30);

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
        let mut engine = Self { child, stdin, rx };
        engine.send("isready");
        engine.read_until(|l| l == "readyok", LONG);
        engine
    }

    fn send(&mut self, cmd: &str) {
        writeln!(self.stdin, "{}", cmd).expect("write to engine");
        self.stdin.flush().expect("flush engine stdin");
    }

    fn read_until(&self, done: impl Fn(&str) -> bool, timeout: Duration) -> Vec<String> {
        let deadline = Instant::now() + timeout;
        let mut lines = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(line) => {
                    let finished = done(&line);
                    lines.push(line);
                    if finished {
                        return lines;
                    }
                }
                Err(RecvTimeoutError::Timeout) => panic!("timed out; got {:?}", lines),
                Err(RecvTimeoutError::Disconnected) => panic!("engine exited; got {:?}", lines),
            }
        }
    }

    fn collect_for(&self, window: Duration) -> Vec<String> {
        let deadline = Instant::now() + window;
        let mut lines = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(line) => lines.push(line),
                Err(_) => return lines,
            }
        }
    }

    fn sync(&mut self) -> Vec<String> {
        self.send("isready");
        self.read_until(|l| l == "readyok", LONG)
    }

    fn search(&mut self, go: &str) -> Vec<String> {
        self.send(go);
        self.read_until(|l| l.starts_with("bestmove"), LONG)
    }

    fn is_legal_line(&mut self, fen: &str, moves: &[&str]) -> bool {
        self.send(&format!("position fen {} moves {}", fen, moves.join(" ")));
        let out = self.sync();
        !out.iter().any(|l| l.contains("Illegal move"))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    tokens
        .iter()
        .position(|&t| t == key)
        .and_then(|i| tokens.get(i + 1).copied())
}

fn score_value(line: &str) -> i64 {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let i = tokens.iter().position(|&t| t == "score").expect("score");
    let v: i64 = tokens[i + 2].parse().expect("score value");
    match tokens[i + 1] {
        "cp" => v,
        "mate" if v > 0 => 1_000_000 - v,
        "mate" => -1_000_000 - v,
        other => panic!("unknown score type {}", other),
    }
}

fn pv_moves(line: &str) -> Vec<&str> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let i = tokens.iter().position(|&t| t == "pv").expect("pv");
    tokens[i + 1..].to_vec()
}

fn last_depth_lines(out: &[String]) -> Vec<String> {
    let infos: Vec<&String> = out
        .iter()
        .filter(|l| l.starts_with("info depth") && l.contains(" pv "))
        .collect();
    let last = infos.last().expect("info lines");
    let depth = field(last, "depth").expect("depth");
    infos
        .into_iter()
        .filter(|l| field(l, "depth") == Some(depth))
        .cloned()
        .collect()
}

fn bestmove(out: &[String]) -> (String, Option<String>) {
    let line = out.last().expect("bestmove line");
    let tokens: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(tokens[0], "bestmove", "{}", line);
    let ponder = match tokens.get(2) {
        Some(&"ponder") => Some(tokens[3].to_string()),
        Some(other) => panic!("unexpected token {} in {}", other, line),
        None => None,
    };
    (tokens[1].to_string(), ponder)
}

#[test]
fn uci_advertises_multipv_and_ponder() {
    let mut e = Engine::start();
    e.send("uci");
    let out = e.read_until(|l| l == "uciok", LONG);
    assert!(
        out.iter()
            .any(|l| l == "option name MultiPV type spin default 1 min 1 max 256"),
        "{:?}",
        out
    );
    assert!(
        out.iter()
            .any(|l| l == "option name Ponder type check default false"),
        "{:?}",
        out
    );
}

#[test]
fn multipv_one_output_matches_default() {
    let mut e = Engine::start();
    e.send("position startpos");
    let default_out = e.search("go depth 8");
    e.send("ucinewgame");
    e.send("setoption name MultiPV value 1");
    e.send("position startpos");
    let one_out = e.search("go depth 8");

    let strip = |out: &[String]| -> Vec<(String, String, String)> {
        out.iter()
            .filter(|l| l.starts_with("info depth"))
            .map(|l| {
                assert!(!l.contains("multipv"), "{}", l);
                (
                    field(l, "depth").unwrap().to_string(),
                    field(l, "nodes").unwrap().to_string(),
                    pv_moves(l).join(" "),
                )
            })
            .collect()
    };
    assert_eq!(strip(&default_out), strip(&one_out));
    assert_eq!(bestmove(&default_out), bestmove(&one_out));
}

fn check_multipv(
    e: &mut Engine,
    fen: &str,
    multipv: usize,
    expected: usize,
    go: &str,
) -> Vec<String> {
    e.send(&format!("setoption name MultiPV value {}", multipv));
    e.send(&format!("position fen {}", fen));
    let out = e.search(go);
    let lines = last_depth_lines(&out);
    assert_eq!(lines.len(), expected, "{:?}", out);
    let mut firsts = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        assert_eq!(
            field(line, "multipv"),
            Some((i + 1).to_string().as_str()),
            "{}",
            line
        );
        let pv = pv_moves(line);
        assert!(!pv.is_empty(), "{}", line);
        assert!(
            !firsts.contains(&pv[0].to_string()),
            "duplicate root move: {:?}",
            lines
        );
        firsts.push(pv[0].to_string());
        if i > 0 {
            assert!(
                score_value(&lines[i - 1]) >= score_value(line),
                "{:?}",
                lines
            );
        }
    }
    let (best, _) = bestmove(&out);
    assert_eq!(best, firsts[0]);
    for line in &lines {
        let pv = pv_moves(line);
        assert!(e.is_legal_line(fen, &pv), "illegal pv {}", line);
    }
    lines
}

#[test]
fn multipv_three_lists_distinct_legal_sorted_lines() {
    let mut e = Engine::start();
    let lines = check_multipv(&mut e, MATE_IN_ONE, 3, 3, "go depth 6");
    assert_eq!(pv_moves(&lines[0])[0], "d1d8");
    assert!(lines[0].contains("score mate 1 "), "{}", lines[0]);

    e.send("ucinewgame");
    check_multipv(&mut e, STARTPOS, 4, 4, "go depth 7");
}

#[test]
fn multipv_is_capped_by_number_of_legal_moves() {
    let mut e = Engine::start();
    check_multipv(&mut e, THREE_MOVES, 10, 3, "go depth 4");
    check_multipv(&mut e, MATE_IN_ONE, 256, 20, "go depth 3");
}

#[test]
fn multipv_works_with_threads() {
    let mut e = Engine::start();
    e.send("setoption name Threads value 4");
    let lines = check_multipv(&mut e, MATE_IN_ONE, 3, 3, "go depth 6");
    assert_eq!(pv_moves(&lines[0])[0], "d1d8");
    e.send("ucinewgame");
    let out = check_multipv(&mut e, THREE_MOVES, 2, 2, "go movetime 200");
    assert!(!out.is_empty());
}

fn depth_of(line: &str) -> u32 {
    field(line, "depth")
        .expect("depth")
        .parse()
        .expect("depth value")
}

fn check_complete_groups(e: &mut Engine, fen: &str, multipv: usize, out: &[String]) -> bool {
    let infos: Vec<&String> = out
        .iter()
        .filter(|l| l.starts_with("info depth") && l.contains(" pv "))
        .collect();
    assert!(!infos.is_empty(), "{:?}", out);
    assert_eq!(
        infos.len() % multipv,
        0,
        "incomplete multipv group: {:?}",
        out
    );
    for group in infos.chunks(multipv) {
        let mut firsts = Vec::new();
        for (i, line) in group.iter().enumerate() {
            assert_eq!(
                field(line, "multipv"),
                Some((i + 1).to_string().as_str()),
                "{:?}",
                group
            );
            let pv = pv_moves(line);
            assert!(!pv.is_empty(), "{}", line);
            assert!(!firsts.contains(&pv[0]), "duplicate root move: {:?}", group);
            firsts.push(pv[0]);
        }
    }
    let last = &infos[infos.len() - multipv..];
    let (best, _) = bestmove(out);
    assert_eq!(best, pv_moves(last[0])[0], "{:?}", out);
    let top = depth_of(last[0]);
    for line in last {
        let d = depth_of(line);
        assert!(d == top || d + 1 == top, "{:?}", last);
        assert!(e.is_legal_line(fen, &pv_moves(line)), "illegal pv {}", line);
    }
    let mut seen_stale = false;
    for pair in last.windows(2) {
        let (a, b) = (depth_of(pair[0]), depth_of(pair[1]));
        assert!(b <= a, "{:?}", last);
        seen_stale |= b < a;
    }
    seen_stale
}

#[test]
fn multipv_stopped_mid_depth_reports_every_slot_without_duplicates() {
    let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";
    let mut e = Engine::start();
    e.send("setoption name MultiPV value 3");
    let mut mid_depth_stops = 0;
    for k in 2..=25 {
        e.send("ucinewgame");
        e.send(&format!("position fen {}", fen));
        let out = e.search(&format!("go nodes {}", k * 2000));
        if check_complete_groups(&mut e, fen, 3, &out) {
            mid_depth_stops += 1;
        }
    }
    assert!(mid_depth_stops > 0);

    e.send("ucinewgame");
    e.send("position startpos");
    let out = e.search("go movetime 80");
    check_complete_groups(&mut e, STARTPOS, 3, &out);

    e.send("setoption name Threads value 4");
    e.send("setoption name MultiPV value 4");
    e.send(&format!("position fen {}", fen));
    e.send("go infinite");
    std::thread::sleep(Duration::from_millis(300));
    e.send("stop");
    let out = e.read_until(|l| l.starts_with("bestmove"), LONG);
    check_complete_groups(&mut e, fen, 4, &out);
}

#[test]
fn bestmove_reports_legal_ponder_move() {
    let mut e = Engine::start();
    let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";
    e.send(&format!("position fen {}", fen));
    let out = e.search("go depth 8");
    let (best, ponder) = bestmove(&out);
    let ponder = ponder.expect("ponder move present");
    assert!(e.is_legal_line(fen, &[&best, &ponder]));

    e.send(&format!("position fen {}", MATE_IN_ONE));
    let out = e.search("go depth 4");
    assert_eq!(bestmove(&out), ("d1d8".to_string(), None));
}

#[test]
fn go_ponder_holds_bestmove_until_ponderhit_then_obeys_clock() {
    let mut e = Engine::start();
    e.send("setoption name Ponder value true");
    e.send("position startpos moves e2e4");
    e.send("go ponder wtime 1000 btime 1000");
    let pondering = e.collect_for(Duration::from_millis(1500));
    assert!(
        !pondering.iter().any(|l| l.starts_with("bestmove")),
        "{:?}",
        pondering
    );
    assert!(
        pondering.iter().any(|l| l.starts_with("info depth")),
        "{:?}",
        pondering
    );
    let readyok = e.sync();
    assert!(
        !readyok.iter().any(|l| l.starts_with("bestmove")),
        "{:?}",
        readyok
    );

    let hit = Instant::now();
    e.send("ponderhit");
    let out = e.read_until(|l| l.starts_with("bestmove"), LONG);
    assert!(
        hit.elapsed() < Duration::from_secs(5),
        "{:?}",
        hit.elapsed()
    );
    let (best, ponder) = bestmove(&out);
    let fen_after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
    let mut line = vec![best.as_str()];
    if let Some(p) = ponder.as_deref() {
        line.push(p);
    }
    assert!(e.is_legal_line(fen_after_e4, &line), "{:?}", out);
}

#[test]
fn go_ponder_finished_search_waits_for_stop() {
    let mut e = Engine::start();
    e.send("position startpos");
    e.send("go ponder depth 3");
    let waiting = e.collect_for(Duration::from_millis(800));
    assert!(
        waiting.iter().any(|l| l.starts_with("info depth 3")),
        "{:?}",
        waiting
    );
    assert!(
        !waiting.iter().any(|l| l.starts_with("bestmove")),
        "{:?}",
        waiting
    );
    let out = e.sync();
    assert!(!out.iter().any(|l| l.starts_with("bestmove")), "{:?}", out);
    e.send("stop");
    let out = e.read_until(|l| l.starts_with("bestmove"), LONG);
    let (best, _) = bestmove(&out);
    assert!(best.len() >= 4 && best != "0000", "{:?}", out);

    e.send("go ponder depth 2");
    let waiting = e.collect_for(Duration::from_millis(500));
    assert!(
        !waiting.iter().any(|l| l.starts_with("bestmove")),
        "{:?}",
        waiting
    );
    e.send("ponderhit");
    e.read_until(|l| l.starts_with("bestmove"), LONG);

    e.send("ponderhit");
    let after = e.sync();
    assert!(
        !after.iter().any(|l| l.starts_with("bestmove")),
        "{:?}",
        after
    );
}
