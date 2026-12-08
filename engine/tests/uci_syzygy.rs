use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

const LONG: Duration = Duration::from_secs(60);
const KQK: &str = "8/8/8/4k3/8/8/8/4K2Q w - - 0 1";
const KRK: &str = "8/8/8/4k3/8/8/8/R3K3 w - - 0 1";
const KNK: &str = "8/8/8/4k3/8/8/8/4K1N1 w - - 0 1";
const KQRK_HANGING_ROOK: &str = "4k3/8/8/8/8/8/1r6/1Q2K3 w - - 0 1";
const EP_ONLY_WIN: &str = "7k/8/8/3pP3/8/8/8/7K w - d6 0 1";
const EP_GONE_DRAW: &str = "7k/8/8/3pP3/8/8/8/7K w - - 0 1";
const ONE_LEGAL_MOVE: &str = "7k/8/8/8/8/8/6q1/7K w - - 0 1";
const SEP: char = if cfg!(windows) { ';' } else { ':' };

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
        engine.sync();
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

    fn sync(&mut self) -> Vec<String> {
        self.send("isready");
        self.read_until(|l| l == "readyok", LONG)
    }

    fn setoption(&mut self, name: &str, value: &str) -> Vec<String> {
        self.send(&format!("setoption name {} value {}", name, value));
        self.sync()
    }

    fn search(&mut self, fen: &str, go: &str) -> Vec<String> {
        self.send(&format!("position fen {}", fen));
        self.send(go);
        self.read_until(|l| l.starts_with("bestmove"), LONG)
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

fn tables_dir() -> Option<String> {
    std::env::var("ARKCHESS_SYZYGY")
        .ok()
        .filter(|d| !d.is_empty())
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    tokens
        .iter()
        .position(|&t| t == key)
        .and_then(|i| tokens.get(i + 1).copied())
}

fn last_info(lines: &[String]) -> &str {
    lines
        .iter()
        .rev()
        .find(|l| l.starts_with("info depth"))
        .expect("info line")
}

fn bestmove(lines: &[String]) -> String {
    field(lines.last().expect("bestmove line"), "bestmove")
        .expect("bestmove")
        .to_string()
}

fn score(line: &str) -> (String, i64) {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let i = tokens.iter().position(|&t| t == "score").expect("score");
    (
        tokens[i + 1].to_string(),
        tokens[i + 2].parse().expect("score value"),
    )
}

fn loaded_counts(out: &[String]) -> (usize, usize) {
    let loaded = out
        .iter()
        .find(|l| l.starts_with("info string Loaded "))
        .unwrap_or_else(|| panic!("{:?}", out));
    let tokens: Vec<&str> = loaded.split_whitespace().collect();
    let files = tokens[3].parse().expect("file count");
    let pieces = tokens
        .iter()
        .position(|&t| t == "(up")
        .and_then(|i| tokens.get(i + 2))
        .and_then(|t| t.parse().ok())
        .expect("piece count");
    (files, pieces)
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "arkchess_{}_{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn link_tables(src: &str, dst: &Path, names: &[&str]) {
    for name in names {
        let from = Path::new(src).join(name);
        let to = dst.join(name);
        if fs::hard_link(&from, &to).is_err() {
            fs::copy(&from, &to).expect("copy table file");
        }
    }
}

fn info_lines(lines: &[String]) -> Vec<&String> {
    lines
        .iter()
        .filter(|l| l.starts_with("info depth"))
        .collect()
}

fn root_lines_at_depth_one(e: &mut Engine, position: &str) -> usize {
    e.send(position);
    e.send("go depth 1");
    let lines = e.read_until(|l| l.starts_with("bestmove"), LONG);
    info_lines(&lines)
        .iter()
        .filter(|l| field(l, "depth") == Some("1"))
        .count()
}

fn missing_dir() -> String {
    std::env::temp_dir()
        .join(format!("arkchess_no_syzygy_{}", std::process::id()))
        .display()
        .to_string()
}

#[test]
fn uci_lists_syzygy_options() {
    let mut e = Engine::start();
    e.send("uci");
    let lines = e.read_until(|l| l == "uciok", LONG);
    assert!(lines
        .iter()
        .any(|l| l == "option name SyzygyPath type string default <empty>"));
    assert!(lines
        .iter()
        .any(|l| l == "option name SyzygyProbeLimit type spin default 7 min 0 max 7"));
}

#[test]
fn empty_path_keeps_plain_output() {
    let mut e = Engine::start();
    let out = e.setoption("SyzygyPath", "");
    assert!(
        !out.iter().any(|l| l.starts_with("info string")),
        "{:?}",
        out
    );
    let lines = e.search(KQK, "go depth 4");
    assert!(lines.iter().all(|l| !l.contains("tbhits")), "{:?}", lines);
}

#[test]
fn bad_path_reports_and_engine_keeps_working() {
    let mut e = Engine::start();
    let out = e.setoption("SyzygyPath", &missing_dir());
    assert!(
        out.iter()
            .any(|l| l.starts_with("info string Cannot read Syzygy path")),
        "{:?}",
        out
    );
    assert!(out
        .iter()
        .any(|l| l == "info string No Syzygy tablebases loaded"));
    let lines = e.search(KQK, "go depth 4");
    assert!(lines.iter().all(|l| !l.contains("tbhits")));
    assert_ne!(bestmove(&lines), "0000");
}

#[test]
fn loads_tables_and_reports_tbhits_with_threads() {
    let Some(dir) = tables_dir() else {
        return;
    };
    let mut e = Engine::start();
    let out = e.setoption("SyzygyPath", &format!("{}{}{}", missing_dir(), SEP, dir));
    assert!(out
        .iter()
        .any(|l| l.starts_with("info string Cannot read Syzygy path")));
    let (files, pieces) = loaded_counts(&out);
    assert!(files > 0 && pieces >= 3, "{:?}", out);
    e.setoption("Threads", "4");

    for fen in [KQK, KRK] {
        let lines = e.search(fen, "go depth 8");
        let info = last_info(&lines);
        let hits: u64 = field(info, "tbhits").expect("tbhits").parse().unwrap();
        assert!(hits > 0, "{}", info);
        let (kind, value) = score(info);
        assert_eq!(kind, "cp", "{}", info);
        assert!(value > 30_000, "{}", info);
        assert_ne!(bestmove(&lines), "0000");
    }

    let lines = e.search(KNK, "go depth 6");
    let (kind, value) = score(last_info(&lines));
    assert_eq!((kind.as_str(), value), ("cp", 0));

    e.setoption("SyzygyProbeLimit", "3");
    let lines = e.search(KQRK_HANGING_ROOK, "go depth 6");
    assert_eq!(bestmove(&lines), "b1b2");
    let info = last_info(&lines);
    assert!(field(info, "tbhits").unwrap().parse::<u64>().unwrap() > 0);
    assert!(score(info).1 > 30_000, "{}", info);
    e.setoption("SyzygyProbeLimit", "7");

    e.send(&format!("position fen {}", KQK));
    e.send("go infinite");
    std::thread::sleep(Duration::from_millis(200));
    e.setoption("SyzygyPath", &dir);
    let lines = e.search(KQK, "go depth 6");
    assert!(last_info(&lines).contains("tbhits"));

    let out = e.setoption("SyzygyPath", "<empty>");
    assert!(out
        .iter()
        .any(|l| l == "info string Syzygy tablebases disabled"));
    let lines = e.search(KQK, "go depth 4");
    assert!(lines.iter().all(|l| !l.contains("tbhits")));
    std::thread::sleep(Duration::from_millis(200));
}

#[test]
fn probe_limit_zero_disables_probing() {
    let Some(dir) = tables_dir() else {
        return;
    };
    let mut e = Engine::start();
    e.setoption("SyzygyPath", &dir);
    e.setoption("SyzygyProbeLimit", "0");
    let lines = e.search(KQK, "go depth 6");
    assert_eq!(field(last_info(&lines), "tbhits"), Some("0"));
    e.setoption("SyzygyProbeLimit", "99");
    let lines = e.search(KQK, "go depth 6");
    assert!(
        field(last_info(&lines), "tbhits")
            .unwrap()
            .parse::<u64>()
            .unwrap()
            > 0
    );
}

#[test]
fn damaged_and_repeated_files_do_not_block_other_tables() {
    let dir = scratch_dir("syzygy_damaged");
    fs::write(dir.join("KBvK.rtbw"), [0u8; 10]).expect("write damaged table");
    fs::write(dir.join("KQvK.rtbw"), [0u8; 16]).expect("write placeholder table");
    fs::write(dir.join("notes.txt"), b"not a table").expect("write other file");
    let path = dir.display().to_string();

    let mut e = Engine::start();
    let out = e.setoption("SyzygyPath", &path);
    assert!(!out.iter().any(|l| l.contains("Loaded 0")), "{:?}", out);
    assert_eq!(loaded_counts(&out), (1, 3), "{:?}", out);
    assert!(
        out.iter().any(
            |l| l.starts_with("info string Cannot load Syzygy file") && l.contains("KBvK.rtbw")
        ),
        "{:?}",
        out
    );

    let out = e.setoption("SyzygyPath", &format!("{}{}{}", path, SEP, path));
    assert_eq!(loaded_counts(&out), (1, 3), "{:?}", out);

    let lines = e.search(KQK, "go depth 4");
    assert_ne!(bestmove(&lines), "0000");
    e.setoption("SyzygyProbeLimit", "3");
    let lines = e.search(KQRK_HANGING_ROOK, "go depth 4");
    assert_ne!(bestmove(&lines), "0000");
    drop(e);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn repeated_tables_path_is_counted_once() {
    let Some(dir) = tables_dir() else {
        return;
    };
    let mut e = Engine::start();
    let single = loaded_counts(&e.setoption("SyzygyPath", &dir));
    let doubled = loaded_counts(&e.setoption("SyzygyPath", &format!("{}{}{}", dir, SEP, dir)));
    assert_eq!(single, doubled);
}

#[test]
fn wdl_only_tables_still_rank_the_root() {
    let Some(src) = tables_dir() else {
        return;
    };
    let dir = scratch_dir("syzygy_wdl_only");
    link_tables(&src, &dir, &["KQvK.rtbw", "KRvK.rtbw", "KNvK.rtbw"]);
    let mut e = Engine::start();
    let out = e.setoption("SyzygyPath", &dir.display().to_string());
    assert_eq!(loaded_counts(&out), (3, 3), "{:?}", out);

    for fen in [KQK, KRK] {
        let lines = e.search(fen, "go depth 6");
        let info = last_info(&lines);
        assert!(
            field(info, "tbhits").unwrap().parse::<u64>().unwrap() > 0,
            "{}",
            info
        );
        let (kind, value) = score(info);
        assert_eq!(kind, "cp", "{}", info);
        assert!(value > 30_000, "{}", info);
    }
    let lines = e.search(KNK, "go depth 6");
    assert_eq!(score(last_info(&lines)), ("cp".to_string(), 0));
    drop(e);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn repetition_at_root_narrows_wins_to_fastest() {
    let Some(dir) = tables_dir() else {
        return;
    };
    let mut e = Engine::start();
    e.setoption("SyzygyPath", &dir);
    e.setoption("MultiPV", "256");
    let fresh = root_lines_at_depth_one(&mut e, &format!("position fen {}", KQK));
    let repeated = root_lines_at_depth_one(
        &mut e,
        &format!("position fen {} moves e1d1 e5e6 d1e1 e6e5", KQK),
    );
    assert!(fresh > 1, "{}", fresh);
    assert!(
        repeated >= 1 && repeated < fresh,
        "{} vs {}",
        repeated,
        fresh
    );
}

#[test]
fn en_passant_at_root_is_the_only_win() {
    let Some(dir) = tables_dir() else {
        return;
    };
    let mut e = Engine::start();
    e.setoption("SyzygyPath", &dir);
    let lines = e.search(EP_ONLY_WIN, "go depth 6");
    assert_eq!(bestmove(&lines), "e5d6");
    let (kind, value) = score(last_info(&lines));
    assert_eq!(kind, "cp");
    assert!(value > 30_000, "{}", value);

    let lines = e.search(EP_GONE_DRAW, "go depth 6");
    assert_ne!(bestmove(&lines), "e5d6");
    assert_eq!(score(last_info(&lines)), ("cp".to_string(), 0));
}

fn assert_all_tagged_first(lines: &[String]) {
    let infos = info_lines(lines);
    assert!(!infos.is_empty(), "{:?}", lines);
    for line in infos {
        assert_eq!(field(line, "multipv"), Some("1"), "{}", line);
    }
}

fn multipv_single_root_move(e: &mut Engine, fen: &str, best: &str) {
    let lines = e.search(fen, "go depth 5");
    assert_all_tagged_first(&lines);
    assert_eq!(bestmove(&lines), best);

    e.send(&format!("position fen {}", fen));
    e.send("go infinite");
    std::thread::sleep(Duration::from_millis(200));
    e.send("stop");
    let lines = e.read_until(|l| l.starts_with("bestmove"), LONG);
    assert_all_tagged_first(&lines);
    assert_eq!(bestmove(&lines), best);
}

#[test]
fn multipv_with_one_root_move_tags_every_line() {
    let mut e = Engine::start();
    e.setoption("MultiPV", "3");
    multipv_single_root_move(&mut e, ONE_LEGAL_MOVE, "h1g2");

    let Some(dir) = tables_dir() else {
        return;
    };
    e.setoption("SyzygyPath", &dir);
    multipv_single_root_move(&mut e, EP_ONLY_WIN, "e5d6");
    e.setoption("Threads", "4");
    multipv_single_root_move(&mut e, EP_ONLY_WIN, "e5d6");
}

#[test]
fn disabling_tables_leaves_no_tb_scores_behind() {
    let Some(dir) = tables_dir() else {
        return;
    };
    let mut e = Engine::start();
    e.setoption("SyzygyPath", &dir);
    e.setoption("SyzygyProbeLimit", "3");
    let lines = e.search(KQRK_HANGING_ROOK, "go depth 6");
    assert!(score(last_info(&lines)).1 > 30_000);
    e.setoption("SyzygyPath", "<empty>");
    let lines = e.search(KQRK_HANGING_ROOK, "go depth 6");
    let info = last_info(&lines);
    assert!(!info.contains("tbhits"), "{}", info);
    assert!(score(info).1 < 30_000, "{}", info);

    e.setoption("SyzygyPath", &dir);
    let lines = e.search(KQRK_HANGING_ROOK, "go depth 6");
    assert!(score(last_info(&lines)).1 > 30_000);
    e.setoption("SyzygyProbeLimit", "0");
    let lines = e.search(KQRK_HANGING_ROOK, "go depth 6");
    let info = last_info(&lines);
    assert_eq!(field(info, "tbhits"), Some("0"), "{}", info);
    assert!(score(info).1 < 30_000, "{}", info);
}
