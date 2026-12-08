#[allow(dead_code)]
#[path = "../src/bitboard.rs"]
mod bitboard;
#[allow(dead_code)]
#[path = "../src/board.rs"]
mod board;
#[allow(dead_code)]
#[path = "../src/movegen.rs"]
mod movegen;
#[allow(dead_code)]
#[path = "../src/zobrist.rs"]
mod zobrist;

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use board::{Board, STARTPOS_FEN};
use movegen::generate_legal;

const WAIT: Duration = Duration::from_secs(20);
const TRANSCRIPT_LEN: usize = 80;

const STALEMATE_FEN: &str = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1";
const CHECKMATE_FEN: &str = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3";
const KNOWN_FENS: &[&str] = &[
    STARTPOS_FEN,
    STALEMATE_FEN,
    CHECKMATE_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/8/8/8/8/8/6k1/4K2R w K - 0 1",
    "k7/8/8/8/8/8/8/7K w - - 0 1",
    "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1",
    "K7/8/1q6/8/8/8/8/7k w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    "7k/P7/8/8/8/8/8/K7 w - - 0 1",
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    fn pick<'a, T: ?Sized>(&mut self, items: &[&'a T]) -> &'a T {
        items[self.below(items.len())]
    }
}

struct Engine {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    stderr: Option<JoinHandle<String>>,
    transcript: VecDeque<String>,
    bestmoves: VecDeque<String>,
    readyoks: usize,
    fens: VecDeque<String>,
    closed: bool,
    status: Option<ExitStatus>,
}

impl Engine {
    fn start() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_arkchess"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn engine");
        let stdout = child.stdout.take().expect("stdout");
        let mut stderr_pipe = child.stderr.take().expect("stderr");
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let line = String::from_utf8_lossy(&buf).trim_end().to_string();
                        if tx.send(line).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        let stderr = thread::spawn(move || {
            let mut text = String::new();
            let mut bytes = Vec::new();
            let _ = stderr_pipe.read_to_end(&mut bytes);
            text.push_str(&String::from_utf8_lossy(&bytes));
            text
        });
        let stdin = child.stdin.take();
        Self {
            child,
            stdin,
            lines: rx,
            stderr: Some(stderr),
            transcript: VecDeque::new(),
            bestmoves: VecDeque::new(),
            readyoks: 0,
            fens: VecDeque::new(),
            closed: false,
            status: None,
        }
    }

    fn note(&mut self, entry: String) {
        let mut entry = entry;
        if entry.len() > 160 {
            let mut cut = 160;
            while !entry.is_char_boundary(cut) {
                cut -= 1;
            }
            entry.truncate(cut);
            entry.push_str("...");
        }
        if self.transcript.len() == TRANSCRIPT_LEN {
            self.transcript.pop_front();
        }
        self.transcript.push_back(entry);
    }

    fn fail(&mut self, what: &str) -> ! {
        let _ = self.child.kill();
        let log: Vec<String> = self.transcript.iter().cloned().collect();
        panic!("{}\nrecent transcript:\n{}", what, log.join("\n"));
    }

    fn send_bytes(&mut self, bytes: &[u8]) {
        let shown = String::from_utf8_lossy(bytes).into_owned();
        self.note(format!("> {}", shown.trim_end()));
        let ok = match self.stdin.as_mut() {
            Some(stdin) => stdin.write_all(bytes).and_then(|_| stdin.flush()).is_ok(),
            None => false,
        };
        if !ok {
            self.fail("engine stdin closed unexpectedly");
        }
    }

    fn send(&mut self, line: &str) {
        let mut bytes = line.as_bytes().to_vec();
        bytes.push(b'\n');
        self.send_bytes(&bytes);
    }

    fn take(&mut self, line: String) {
        if line.contains("panicked") {
            self.note(format!("< {}", line));
            self.fail("engine reported a panic on stdout");
        }
        let first = line.split_whitespace().next().unwrap_or("");
        match first {
            "bestmove" => self.bestmoves.push_back(line.clone()),
            "readyok" => self.readyoks += 1,
            "Fen:" => self.fens.push_back(line["Fen:".len()..].trim().to_string()),
            _ => {}
        }
        if first != "info" {
            self.note(format!("< {}", line));
        }
    }

    fn pump_until<F: FnMut(&Self) -> bool>(&mut self, mut done: F, what: &str) {
        let deadline = Instant::now() + WAIT;
        while !done(self) {
            if self.closed {
                self.fail(&format!("engine output closed while waiting for {}", what));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => self.take(line),
                Err(RecvTimeoutError::Timeout) => {
                    self.fail(&format!("timed out after {:?} waiting for {}", WAIT, what))
                }
                Err(RecvTimeoutError::Disconnected) => self.closed = true,
            }
        }
    }

    fn bestmove(&mut self) -> String {
        self.pump_until(|e| !e.bestmoves.is_empty(), "bestmove");
        self.bestmoves.pop_front().expect("bestmove queued")
    }

    fn readyok(&mut self) {
        self.pump_until(|e| e.readyoks > 0, "readyok");
        self.readyoks -= 1;
    }

    fn sync(&mut self) {
        self.send("isready");
        self.readyok();
    }

    fn current_fen(&mut self) -> String {
        self.sync();
        self.fens.clear();
        self.send("d");
        self.pump_until(|e| !e.fens.is_empty(), "Fen line from d");
        self.fens.pop_front().expect("fen queued")
    }

    fn current_board(&mut self) -> Board {
        let fen = self.current_fen();
        match Board::from_fen(&fen) {
            Ok(board) => board,
            Err(e) => self.fail(&format!("engine position '{}' does not parse: {}", fen, e)),
        }
    }

    fn check_bestmove(&mut self, line: &str, board: &Board) {
        if let Err(e) = bestmove_error(line, board) {
            self.fail(&format!("{} (position {})", e, board.to_fen()));
        }
    }

    fn expect_legal_bestmove(&mut self, board: &Board) -> String {
        let line = self.bestmove();
        self.check_bestmove(&line, board);
        line
    }

    fn wait_exit(&mut self) -> ExitStatus {
        self.stdin = None;
        let deadline = Instant::now() + WAIT;
        while !self.closed {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => self.take(line),
                Err(RecvTimeoutError::Timeout) => self.fail("engine did not exit"),
                Err(RecvTimeoutError::Disconnected) => self.closed = true,
            }
        }
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    self.status = Some(status);
                    break;
                }
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(5)),
                _ => self.fail("engine process did not exit after closing stdout"),
            }
        }
        let stderr = self
            .stderr
            .take()
            .map(|h| h.join().unwrap_or_default())
            .unwrap_or_default();
        if stderr.contains("panicked") || !stderr.trim().is_empty() {
            self.fail(&format!("unexpected stderr: {}", stderr));
        }
        let status = self.status.expect("status");
        if !status.success() {
            self.fail(&format!("engine exited with {:?}", status));
        }
        status
    }

    fn quit_clean(mut self) {
        self.send("quit");
        self.wait_exit();
        if !self.bestmoves.is_empty() || self.readyoks != 0 {
            let extra = format!(
                "unexpected extra output: bestmoves {:?}, readyok {}",
                self.bestmoves, self.readyoks
            );
            self.fail(&extra);
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if self.status.is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn bestmove_error(line: &str, board: &Board) -> Result<(), String> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 2 || tokens[0] != "bestmove" {
        return Err(format!("malformed bestmove line '{}'", line));
    }
    let legal = generate_legal(board);
    if tokens[1] == "0000" {
        if legal.len() != 0 {
            return Err(format!(
                "'{}' although {} legal moves exist",
                line,
                legal.len()
            ));
        }
        if tokens.len() != 2 {
            return Err(format!("unexpected trailing tokens in '{}'", line));
        }
        return Ok(());
    }
    let Some(&mv) = legal.as_slice().iter().find(|m| m.to_uci() == tokens[1]) else {
        return Err(format!("illegal move in '{}'", line));
    };
    match tokens.get(2) {
        None => Ok(()),
        Some(&"ponder") => {
            let next = board.make(mv);
            let ponder = tokens.get(3).copied().unwrap_or("");
            if tokens.len() == 4
                && generate_legal(&next)
                    .as_slice()
                    .iter()
                    .any(|m| m.to_uci() == ponder)
            {
                Ok(())
            } else {
                Err(format!("bad ponder move in '{}'", line))
            }
        }
        Some(_) => Err(format!("unexpected trailing tokens in '{}'", line)),
    }
}

fn random_placement(rng: &mut Rng) -> String {
    let mut squares = [b'.'; 64];
    let white_king = rng.below(64);
    squares[white_king] = b'K';
    let mut black_king = rng.below(64);
    while black_king == white_king {
        black_king = rng.below(64);
    }
    squares[black_king] = b'k';
    let extra = rng.below(14);
    for _ in 0..extra {
        let sq = rng.below(64);
        if squares[sq] == b'.' {
            let piece = b"PNBRQpnbrqPPpp"[rng.below(14)];
            let back_rank = !(8..56).contains(&sq);
            if !(back_rank && (piece == b'P' || piece == b'p')) || rng.chance(5) {
                squares[sq] = piece;
            }
        }
    }
    let mut out = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            let c = squares[rank * 8 + file];
            if c == b'.' {
                empty += 1;
            } else {
                if empty > 0 {
                    out.push(char::from(b'0' + empty));
                    empty = 0;
                }
                out.push(c as char);
            }
        }
        if empty > 0 {
            out.push(char::from(b'0' + empty));
        }
        if rank > 0 {
            out.push('/');
        }
    }
    out
}

fn mangle(rng: &mut Rng, s: &str) -> String {
    let mut chars: Vec<char> = s.chars().collect();
    let edits = 1 + rng.below(3);
    for _ in 0..edits {
        let pos = if chars.is_empty() {
            0
        } else {
            rng.below(chars.len())
        };
        let noise = [
            '9', '0', '/', 'x', 'K', 'k', 'p', 'P', ' ', '€', '♔', '\u{3000}', '-', '8',
        ];
        match rng.below(4) {
            0 if !chars.is_empty() => {
                chars.remove(pos);
            }
            1 => chars.insert(pos, noise[rng.below(noise.len())]),
            2 if !chars.is_empty() => chars[pos] = noise[rng.below(noise.len())],
            _ => {
                let text: String = chars.iter().collect();
                let mut ranks: Vec<&str> = text.split('/').collect();
                let at = rng.below(ranks.len());
                ranks.insert(at, ranks[at]);
                chars = ranks.join("/").chars().collect();
            }
        }
    }
    chars.into_iter().collect()
}

fn random_fen(rng: &mut Rng) -> String {
    const CASTLING: &[&str] = &[
        "-", "KQkq", "KQ", "kq", "K", "q", "KQkqKQkq", "X", "Kk", "qkQK", "--",
    ];
    const EP: &[&str] = &[
        "-", "e3", "e6", "a3", "h6", "d4", "z9", "e", "e33", "-1", "a0",
    ];
    const COUNTERS: &[&str] = &[
        "0",
        "1",
        "99",
        "100",
        "150",
        "-1",
        "65535",
        "65536",
        "4294967296",
        "99999999999999999999999",
        "abc",
        "+5",
        "0x10",
    ];
    let side = rng.pick(&["w", "b", "w", "b", "x", "W", "-"]);
    let mut fields = vec![
        random_placement(rng),
        side.to_string(),
        rng.pick(CASTLING).to_string(),
        rng.pick(EP).to_string(),
        rng.pick(COUNTERS).to_string(),
        rng.pick(COUNTERS).to_string(),
    ];
    match rng.below(12) {
        0..=3 => {
            fields[1] = rng.pick(&["w", "b"]).to_string();
            fields[4] = "0".to_string();
            fields[5] = "1".to_string();
        }
        4 => fields[0] = mangle(rng, &fields[0]),
        5 => {
            let known = rng.pick(KNOWN_FENS).split(' ').next().unwrap_or("");
            fields[0] = mangle(rng, known);
        }
        6 => return rng.pick(KNOWN_FENS).to_string(),
        7 => fields.truncate(rng.below(7)),
        8 => fields.push(rng.pick(COUNTERS).to_string()),
        9 => {
            let kingless = fields[0].replace(['K', 'k'], "1");
            fields[0] = if rng.chance(50) {
                kingless
            } else {
                fields[0].replace('k', "K")
            };
        }
        10 => fields.truncate(4),
        _ => {}
    }
    fields.join(" ")
}

fn random_move_list(rng: &mut Rng, start: Option<Board>) -> String {
    const GARBAGE: &[&str] = &[
        "e2e9", "a7a8x", "0000", "e1g1", "E2E4", "é2é4", "e2", "e2e4e5", "moves", "--", "h1h1",
        "a1a8q", "e7e8k", "€", "♔♕",
    ];
    let mut board = start;
    let mut out = Vec::new();
    let count = rng.below(30);
    for _ in 0..count {
        if rng.chance(8) {
            out.push(rng.pick(GARBAGE).to_string());
            continue;
        }
        let Some(b) = board else {
            out.push(rng.pick(GARBAGE).to_string());
            continue;
        };
        let legal = generate_legal(&b);
        if legal.len() == 0 {
            out.push(rng.pick(GARBAGE).to_string());
            board = None;
            continue;
        }
        let mv = legal.as_slice()[rng.below(legal.len())];
        let text = mv.to_uci();
        out.push(if rng.chance(5) {
            text.to_uppercase()
        } else {
            text
        });
        board = Some(b.make(mv));
    }
    out.join(" ")
}

fn random_position(rng: &mut Rng) -> String {
    match rng.below(14) {
        0 => "position startpos".to_string(),
        1..=3 => {
            let start = Board::from_fen(STARTPOS_FEN).ok();
            format!("position startpos moves {}", random_move_list(rng, start))
        }
        4..=6 => format!("position fen {}", random_fen(rng)),
        7..=9 => {
            let fen = random_fen(rng);
            let start = Board::from_fen(&fen).ok();
            format!(
                "position fen {} moves {}",
                fen,
                random_move_list(rng, start)
            )
        }
        10 => rng
            .pick(&[
                "position",
                "position fen",
                "position moves e2e4",
                "position startpos e2e4",
                "position fen moves e2e4",
                "position xyz",
                "position startpos moves",
                "position fen 8/8/8/8/8/8/8/8 w - - 0 1",
                "position fen 9/8/8/8/8/8/8/8 w - - 0 1",
                "position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 extra",
                "position \t startpos \t moves \t e2e4  \t e7e5",
            ])
            .to_string(),
        11 => {
            let known = rng.pick(KNOWN_FENS);
            let start = Board::from_fen(known).ok();
            format!(
                "position fen {} moves {}",
                known,
                random_move_list(rng, start)
            )
        }
        _ => format!("position fen {}", rng.pick(KNOWN_FENS)),
    }
}

fn random_setoption(rng: &mut Rng) -> String {
    const VALUES: &[&str] = &[
        "0",
        "-1",
        "1",
        "2",
        "abc",
        "99999999999999999999999",
        "",
        "1.5",
        "+3",
        " 4 ",
        "true",
        "<empty>",
        "€",
    ];
    match rng.below(10) {
        0 => format!(
            "setoption name Hash value {}",
            rng.pick(&[
                "0",
                "-1",
                "1",
                "2",
                "8",
                "abc",
                "",
                "99999999999999999999999"
            ])
        ),
        1 => format!(
            "setoption name Threads value {}",
            rng.pick(&[
                "0",
                "-3",
                "1",
                "2",
                "4",
                "abc",
                "",
                "99999999999999999999999"
            ])
        ),
        2 => format!(
            "setoption name MoveOverhead value {}",
            rng.pick(&["-1", "0", "10", "5000", "100000", "x", ""])
        ),
        3 => format!(
            "setoption name EvalFile value {}",
            rng.pick(&[
                "<empty>",
                "<embedded>",
                "nonexistent-net.bin",
                "",
                ".",
                "нет-файла.bin",
                "<EMPTY>"
            ])
        ),
        4 => format!(
            "setoption name {} value {}",
            rng.pick(&[
                "Foo",
                "UCI_Chess960",
                "Ponder",
                "MultiPV",
                "Clear Hash",
                "Move Overhead",
                "шахматы"
            ]),
            rng.pick(VALUES)
        ),
        5 => rng
            .pick(&[
                "setoption",
                "setoption name",
                "setoption value 5",
                "setoption name Hash value",
                "setoption name Threads value 2 extra",
                "SETOPTION name Hash value 1",
                "setoption name   Hash   value  \t 2",
                "setoption name Hash Hash value 1",
                "setoption name value value",
                "setoption NAME threads VALUE 1",
            ])
            .to_string(),
        _ => format!(
            "setoption name {} value {}",
            rng.pick(&["Hash", "Threads", "MoveOverhead"]),
            rng.pick(VALUES)
        ),
    }
}

fn random_go(rng: &mut Rng) -> (String, bool) {
    const BOUNDED: &[&str] = &[
        "depth 0",
        "depth 1",
        "depth 2",
        "depth 3",
        "nodes 0",
        "nodes 1",
        "nodes 100",
        "nodes 2000",
        "movetime 0",
        "movetime 1",
        "movetime 5",
        "movetime 20",
        "depth 0 nodes 0",
        "depth 2 depth x",
    ];
    const UNBOUNDED: &[&str] = &[
        "",
        "infinite",
        "ponder",
        "depth 99999",
        "depth -1",
        "depth 4294967296",
        "nodes -5",
        "movetime -1",
        "movetime abc",
        "mate 0",
        "mate 1",
        "depth",
        "nodes",
        "searchmoves e2e4 d2d4",
        "infinite depth 1",
    ];
    const KEYS: &[&str] = &["wtime", "btime", "winc", "binc", "movestogo", "mate"];
    const VALUES: &[&str] = &[
        "-1",
        "0",
        "1",
        "50",
        "1000",
        "-9223372036854775808",
        "9223372036854775807",
        "18446744073709551616",
        "abc",
        "",
    ];
    let bounded = rng.chance(60);
    let mut parts = vec!["go".to_string()];
    let head = if bounded {
        rng.pick(BOUNDED)
    } else {
        rng.pick(UNBOUNDED)
    };
    let mut extras = Vec::new();
    for _ in 0..rng.below(4) {
        extras.push(format!("{} {}", rng.pick(KEYS), rng.pick(VALUES)));
    }
    if rng.chance(10) {
        extras.push(rng.pick(&["garbage", "€", "searchmoves", "go"]).to_string());
    }
    let at = rng.below(extras.len() + 1);
    extras.insert(at, head.to_string());
    parts.extend(extras);
    (parts.join(" ").trim_end().to_string(), bounded)
}

fn noise_line(rng: &mut Rng) -> (Vec<u8>, usize) {
    const TEXT: &[&str] = &[
        "",
        "   ",
        "\t",
        "uci",
        "ucinewgame",
        "debug on",
        "register later",
        "foo",
        "goo",
        "go-",
        "positionstartpos",
        "привет ♔♕",
        "stop",
        "ponderhit",
        "eval",
        "d",
        "isready extra tokens",
        "\u{feff}isready",
        "\u{0}\u{1}\u{7f}",
        "  isready  ",
    ];
    match rng.below(6) {
        0 => (vec![0xff, 0xfe, b'g', b'o', 0xc3], 0),
        1 => {
            let text = rng.pick(TEXT);
            let ready = usize::from(text.trim() == "isready" || text.starts_with("isready "));
            (text.as_bytes().to_vec(), ready)
        }
        2 => (random_setoption(rng).into_bytes(), 0),
        3 => (b"isready".to_vec(), 1),
        _ => (random_position(rng).into_bytes(), 0),
    }
}

fn line_end(rng: &mut Rng) -> &'static [u8] {
    if rng.chance(20) {
        b"\r\n"
    } else {
        b"\n"
    }
}

fn run_go(engine: &mut Engine, rng: &mut Rng, board: &Board, go: &str, bounded: bool) {
    let mut end = go.as_bytes().to_vec();
    end.extend_from_slice(line_end(rng));
    engine.send_bytes(&end);
    let mode = rng.below(10);
    if bounded && mode < 5 {
        engine.expect_legal_bestmove(board);
        return;
    }
    match mode {
        5 | 6 => {
            engine.send("isready");
            engine.readyok();
        }
        7 => thread::sleep(Duration::from_millis(rng.below(4) as u64)),
        8 => {
            engine.send_bytes(&end);
            engine.expect_legal_bestmove(board);
        }
        _ => {}
    }
    engine.send(if rng.chance(85) {
        "stop"
    } else {
        "stop now please"
    });
    engine.expect_legal_bestmove(board);
}

#[test]
fn bestmove_checker_accepts_only_legal_answers() {
    let start = Board::from_fen(STARTPOS_FEN).expect("startpos");
    let mate = Board::from_fen(CHECKMATE_FEN).expect("mate");
    let stalemate = Board::from_fen(STALEMATE_FEN).expect("stalemate");
    assert!(bestmove_error("bestmove e2e4", &start).is_ok());
    assert!(bestmove_error("bestmove g1f3 ponder d7d5", &start).is_ok());
    assert!(bestmove_error("bestmove 0000", &mate).is_ok());
    assert!(bestmove_error("bestmove 0000", &stalemate).is_ok());
    for bad in [
        "bestmove 0000",
        "bestmove e2e5",
        "bestmove E2E4",
        "bestmove",
        "bestmove e2e4 ponder e2e4",
        "bestmove e2e4 ponder",
        "bestmove e2e4 extra",
        "info bestmove e2e4",
    ] {
        assert!(bestmove_error(bad, &start).is_err(), "{}", bad);
    }
    assert!(bestmove_error("bestmove f1e2", &mate).is_err());
    for board in [&mate, &stalemate] {
        for bad in [
            "bestmove 0000 extra",
            "bestmove 0000 ponder e2e4",
            "bestmove 0000 0000",
        ] {
            assert!(bestmove_error(bad, board).is_err(), "{}", bad);
        }
    }
}

#[test]
fn fuzzed_uci_session_always_answers_with_legal_bestmove() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut engine = Engine::start();
    engine.send("uci");
    engine.sync();
    let mut gos = 0usize;
    let mut commands = 0usize;
    let started = Instant::now();
    for _ in 0..400 {
        let mut pending_ready = 0;
        for _ in 0..rng.below(6) {
            let (mut bytes, ready) = noise_line(&mut rng);
            bytes.extend_from_slice(line_end(&mut rng));
            engine.send_bytes(&bytes);
            pending_ready += ready;
            commands += 1;
        }
        for _ in 0..pending_ready {
            engine.readyok();
        }
        if rng.chance(70) {
            let mut bytes = random_position(&mut rng).into_bytes();
            bytes.extend_from_slice(line_end(&mut rng));
            engine.send_bytes(&bytes);
            commands += 1;
        }
        if rng.chance(20) {
            let fen = rng.pick(&[STALEMATE_FEN, CHECKMATE_FEN]);
            engine.send(&format!("position fen {}", fen));
            commands += 1;
        }
        let board = engine.current_board();
        let (go, bounded) = random_go(&mut rng);
        run_go(&mut engine, &mut rng, &board, &go, bounded);
        gos += 1;
        commands += 4;
    }
    engine.sync();
    engine.quit_clean();
    assert!(
        gos >= 400 && commands >= 2000,
        "gos {} commands {}",
        gos,
        commands
    );
    let limit = Duration::from_secs(if cfg!(debug_assertions) { 600 } else { 60 });
    assert!(
        started.elapsed() < limit,
        "fuzz took {:?}",
        started.elapsed()
    );
}

#[test]
fn every_garbage_fen_is_rejected_or_searchable() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut engine = Engine::start();
    for _ in 0..300 {
        let fen = random_fen(&mut rng);
        engine.send(&format!("position fen {}", fen));
        let board = engine.current_board();
        if let Ok(parsed) = Board::from_fen(&fen) {
            if parsed.to_fen() != board.to_fen() {
                engine.fail(&format!(
                    "accepted FEN '{}' but engine holds '{}'",
                    fen,
                    board.to_fen()
                ));
            }
        }
        engine.send("go depth 1");
        engine.expect_legal_bestmove(&board);
    }
    engine.quit_clean();
}

#[test]
fn oversized_odd_and_binary_lines_are_survived() {
    let mut engine = Engine::start();
    let mut huge = vec![b'x'; 1_500_000];
    huge.push(b'\n');
    engine.send_bytes(&huge);
    let mut long_position = b"position startpos moves ".to_vec();
    while long_position.len() < 1_100_000 {
        long_position.extend_from_slice(b"e2e4 ");
    }
    long_position.push(b'\n');
    engine.send_bytes(&long_position);
    let mut unicode = "€".repeat(400_000).into_bytes();
    unicode.extend_from_slice(b"\r\n");
    engine.send_bytes(&unicode);
    engine.send_bytes(b"\xff\xfe\x00\x01garbage\x80\r\n\r\n\n\t\n");
    engine.send_bytes(b"isready\r\n");
    engine.readyok();
    let start = Board::from_fen(STARTPOS_FEN).expect("startpos");
    assert_eq!(engine.current_fen(), STARTPOS_FEN);

    let mut shuffle = String::from("position startpos moves");
    for _ in 0..10_000 {
        shuffle.push_str(" g1f3 g8f6 f3g1 f6g8");
    }
    engine.send(&shuffle);
    assert_eq!(
        engine.current_fen(),
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 40000 20001"
    );
    let board = engine.current_board();
    engine.send("go depth 4");
    engine.expect_legal_bestmove(&board);
    engine.send("position fen 8/8/8/8/8/8/6k1/4K2R w K - 65535 65535 moves e1g1 g2h1");
    let board = engine.current_board();
    engine.send("go depth 3");
    engine.expect_legal_bestmove(&board);

    engine.send("position startpos\r");
    engine.send_bytes(b"go depth 2\r\n");
    engine.expect_legal_bestmove(&start);
    engine.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    engine.send("go depth 5");
    let line = engine.bestmove();
    assert_eq!(line, "bestmove 0000");
    engine.send("position fen rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3");
    engine.send("go infinite");
    engine.sync();
    engine.send("stop");
    assert_eq!(engine.bestmove(), "bestmove 0000");
    engine.quit_clean();
}

#[test]
fn input_is_crlf_terminated_throughout() {
    let mut engine = Engine::start();
    engine.send_bytes(
        b"uci\r\nsetoption name Hash value 2\r\nsetoption name Threads value 2\r\nucinewgame\r\n",
    );
    engine.send_bytes(b"position startpos moves e2e4 e7e5\r\nisready\r\n");
    engine.readyok();
    let board = engine.current_board();
    assert_eq!(
        board.to_fen(),
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"
    );
    engine.send_bytes(b"go depth 3\r\n");
    engine.expect_legal_bestmove(&board);
    engine.send_bytes(b"go infinite\r\nstop\r\n");
    engine.expect_legal_bestmove(&board);
    engine.send_bytes(b"quit\r\n");
    engine.wait_exit();
}

fn stress_go_stop(threads: usize, rounds: usize) {
    let mut rng = Rng(0xA076_1D64_78BD_642F ^ threads as u64);
    let mut engine = Engine::start();
    engine.send(&format!("setoption name Threads value {}", threads));
    engine.send("setoption name Hash value 8");
    let positions: Vec<Board> = KNOWN_FENS
        .iter()
        .map(|f| Board::from_fen(f).expect("known fen"))
        .collect();
    for round in 0..rounds {
        let fen = KNOWN_FENS[round % KNOWN_FENS.len()];
        let board = positions[round % KNOWN_FENS.len()];
        engine.send(&format!("position fen {}", fen));
        engine.send("go infinite");
        match rng.below(4) {
            0 => {
                for _ in 0..1 + rng.below(3) {
                    engine.send("isready");
                    engine.readyok();
                }
            }
            1 => thread::sleep(Duration::from_millis(rng.below(5) as u64)),
            _ => {}
        }
        engine.send("stop");
        engine.expect_legal_bestmove(&board);
        if round % 25 == 0 {
            engine.send("stop");
            engine.sync();
        }
    }
    engine.quit_clean();
}

#[test]
fn stress_go_infinite_stop_single_thread() {
    stress_go_stop(1, 300);
}

#[test]
fn stress_go_infinite_stop_multi_thread() {
    stress_go_stop(8, 300);
}

#[test]
fn stress_newgame_threads_and_position_during_search() {
    let mut rng = Rng(0xE703_7ED1_A0B4_28DB);
    let mut engine = Engine::start();
    engine.send("setoption name Hash value 4");
    let start = Board::from_fen(STARTPOS_FEN).expect("startpos");
    let kiwipete = Board::from_fen(KNOWN_FENS[3]).expect("kiwipete");
    let mut threads = 1;
    for round in 0..150 {
        engine.send(&format!("position fen {}", KNOWN_FENS[3]));
        engine.send(if rng.chance(50) {
            "go infinite"
        } else {
            "go depth 60"
        });
        if rng.chance(50) {
            engine.sync();
        }
        match round % 4 {
            0 => {
                engine.send("ucinewgame");
                engine.expect_legal_bestmove(&kiwipete);
                engine.send("go depth 2");
                engine.expect_legal_bestmove(&start);
            }
            1 => {
                threads = if threads == 1 { 8 } else { 1 };
                engine.send(&format!("setoption name Threads value {}", threads));
                engine.expect_legal_bestmove(&kiwipete);
                engine.send("go infinite");
                engine.sync();
                engine.send("stop");
                engine.expect_legal_bestmove(&kiwipete);
            }
            2 => {
                engine.send("position startpos moves e2e4");
                engine.expect_legal_bestmove(&kiwipete);
                let after = start.make(start.parse_uci_move("e2e4").expect("legal"));
                engine.send("go nodes 500");
                engine.expect_legal_bestmove(&after);
            }
            _ => {
                engine.send("go infinite");
                engine.expect_legal_bestmove(&kiwipete);
                engine.send("setoption name Hash value 2");
                engine.expect_legal_bestmove(&kiwipete);
            }
        }
        engine.sync();
    }
    engine.quit_clean();
}

#[test]
fn stress_isready_is_answered_while_searching() {
    let mut engine = Engine::start();
    let board = Board::from_fen(KNOWN_FENS[3]).expect("kiwipete");
    for threads in [1, 8] {
        engine.send(&format!("setoption name Threads value {}", threads));
        engine.send(&format!("position fen {}", KNOWN_FENS[3]));
        engine.send("go infinite");
        for _ in 0..200 {
            let sent = Instant::now();
            engine.send("isready");
            engine.readyok();
            if sent.elapsed() > Duration::from_secs(2) {
                engine.fail(&format!("readyok took {:?} during search", sent.elapsed()));
            }
        }
        engine.send("stop");
        engine.expect_legal_bestmove(&board);
    }
    engine.quit_clean();
}

#[test]
fn stress_quit_and_eof_during_search() {
    let board = Board::from_fen(KNOWN_FENS[3]).expect("kiwipete");
    for i in 0..16 {
        let mut engine = Engine::start();
        let threads = if i % 2 == 0 { 1 } else { 8 };
        engine.send(&format!("setoption name Threads value {}", threads));
        engine.send(&format!("position fen {}", KNOWN_FENS[3]));
        engine.send(if i % 4 < 2 {
            "go infinite"
        } else {
            "go depth 60"
        });
        engine.sync();
        if i % 3 == 2 {
            engine.wait_exit();
        } else {
            engine.send("quit");
            engine.wait_exit();
        }
        let line = engine.bestmove();
        engine.check_bestmove(&line, &board);
        assert!(engine.bestmoves.is_empty());
    }
}
