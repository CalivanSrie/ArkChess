use std::io::Write;
use std::process::{Command, Stdio};

fn run_uci(input: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_arkchess"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn engine");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(input.as_bytes())
        .expect("write uci input");
    let output = child.wait_with_output().expect("wait for engine");
    assert!(output.status.success(), "{:?}", output.status);
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn eval_file_default_and_embedded_value() {
    let out = run_uci(
        "uci\nsetoption name EvalFile value <embedded>\nsetoption name EvalFile value <empty>\nisready\nquit\n",
    );
    let lines: Vec<&str> = out.lines().collect();
    if cfg!(feature = "embed-net") {
        assert!(
            lines.contains(&"option name EvalFile type string default <embedded>"),
            "{}",
            out
        );
        assert!(
            lines.contains(&"info string Loaded NNUE from embedded network"),
            "{}",
            out
        );
    } else {
        assert!(
            lines.contains(&"option name EvalFile type string default <empty>"),
            "{}",
            out
        );
        assert!(
            lines.iter().any(
                |l| l.starts_with("info string This build has no embedded NNUE")
                    && l.ends_with("(falling back to PeSTO)")
            ),
            "{}",
            out
        );
    }
    assert!(
        lines.contains(&"info string Unloaded NNUE, using PeSTO evaluation"),
        "{}",
        out
    );
    assert!(lines.contains(&"readyok"), "{}", out);
}
