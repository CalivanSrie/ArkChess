use std::io::Write;
use std::process::{Command, Stdio};

fn expected_version_line() -> String {
    format!("ArkChess {}", env!("CARGO_PKG_VERSION"))
}

#[test]
fn version_flags_print_name_and_version() {
    for flag in ["--version", "-V"] {
        let output = Command::new(env!("CARGO_BIN_EXE_arkchess"))
            .arg(flag)
            .stdin(Stdio::null())
            .output()
            .expect("run engine");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{} exited with {:?}; stderr: {}",
            flag,
            output.status,
            stderr
        );
        assert_eq!(
            stdout.trim_end(),
            expected_version_line(),
            "{} stdout: {:?}",
            flag,
            stdout
        );
        assert_eq!(stdout.lines().count(), 1, "{} stdout: {:?}", flag, stdout);
        assert!(stderr.is_empty(), "{} stderr: {}", flag, stderr);
    }
}

#[test]
fn uci_id_name_matches_version_flag() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_arkchess"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn engine");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(b"uci\nquit\n").expect("write uci");
    }
    let output = child.wait_with_output().expect("wait for engine");
    assert!(output.status.success(), "exited with {:?}", output.status);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let expected = format!("id name {}", expected_version_line());
    assert!(
        stdout.lines().any(|l| l.trim_end() == expected),
        "stdout: {}",
        stdout
    );
    let author = "id author Natthaphak Phongsakhot (ArkadianHaus)";
    assert!(
        stdout.lines().any(|l| l.trim_end() == author),
        "stdout: {}",
        stdout
    );
}
