use std::process::{Command, Output, Stdio};

fn closed_pipe() -> Stdio {
    let (reader, writer) = std::io::pipe().expect("create pipe");
    drop(reader);
    Stdio::from(writer)
}

fn run_with_closed_stdout(args: &[&str]) {
    let output = Command::new(env!("CARGO_BIN_EXE_arkchess"))
        .args(args)
        .stdin(Stdio::null())
        .stdout(closed_pipe())
        .stderr(Stdio::piped())
        .output()
        .expect("run engine");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{:?} exited with {:?}; stderr: {}",
        args,
        output.status,
        stderr
    );
    assert!(
        !stderr.contains("panicked"),
        "{:?} stderr: {}",
        args,
        stderr
    );
    assert!(
        !stderr.contains("failed printing"),
        "{:?} stderr: {}",
        args,
        stderr
    );
}

fn run_with_closed_stderr(args: &[&str]) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_arkchess"))
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(closed_pipe())
        .output()
        .expect("run engine");
    assert_eq!(
        output.status.code(),
        Some(1),
        "{:?} exited with {:?}",
        args,
        output.status
    );
    output
}

#[test]
fn divide_exits_quietly_when_stdout_is_closed() {
    run_with_closed_stdout(&["divide", "4"]);
}

#[test]
fn bench_exits_quietly_when_stdout_is_closed() {
    run_with_closed_stdout(&["bench", "3"]);
}

#[test]
fn suite_exits_quietly_when_stdout_is_closed() {
    run_with_closed_stdout(&["suite", "2"]);
}

#[test]
fn perft_and_help_exit_quietly_when_stdout_is_closed() {
    run_with_closed_stdout(&["perft", "4"]);
    run_with_closed_stdout(&["help"]);
}

#[test]
fn uci_session_exits_quietly_when_stdout_is_closed() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_arkchess"))
        .stdin(Stdio::piped())
        .stdout(closed_pipe())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn engine");
    {
        use std::io::Write;
        let mut stdin = child.stdin.take().expect("stdin");
        let _ = stdin.write_all(b"uci\nisready\nposition startpos\ngo depth 2\nquit\n");
    }
    let output = child.wait_with_output().expect("wait for engine");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "exited with {:?}; stderr: {}",
        output.status,
        stderr
    );
    assert!(!stderr.contains("panicked"), "stderr: {}", stderr);
}

#[test]
fn error_paths_exit_with_code_one_when_stderr_is_closed() {
    for args in [
        &["no-such-command"][..],
        &["perft"],
        &["perft", "x"],
        &["perft", "99"],
        &["divide", "2", "not", "a", "fen"],
        &["bench", "--net"],
        &["bench", "--net", "no-such-net-file.bin"],
        &["suite", "0"],
        &["suite", "1", "2"],
        &["suite", "x"],
    ] {
        let output = run_with_closed_stderr(args);
        assert!(
            output.stdout.is_empty(),
            "{:?} stdout: {:?}",
            args,
            output.stdout
        );
    }
}
