use std::ffi::OsString;
use std::process::{Command, Stdio};

#[cfg(unix)]
fn non_utf8_arg() -> OsString {
    use std::os::unix::ffi::OsStringExt;
    OsString::from_vec(vec![b'b', 0xff, b'x'])
}

#[cfg(windows)]
fn non_utf8_arg() -> OsString {
    use std::os::windows::ffi::OsStringExt;
    OsString::from_wide(&[u16::from(b'b'), 0xD800, u16::from(b'x')])
}

fn run_with(args: &[OsString]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_arkchess"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run arkchess")
}

#[test]
fn non_utf8_command_is_rejected_with_exit_code_1() {
    let output = run_with(&[non_utf8_arg()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "exited with {:?}; stderr: {}",
        output.status,
        stderr
    );
    assert!(stderr.contains("not valid UTF-8"), "stderr: {}", stderr);
    assert!(output.stdout.is_empty());
}

#[test]
fn non_utf8_net_path_is_rejected_with_exit_code_1() {
    let mut net = OsString::from("--net=");
    net.push(non_utf8_arg());
    let output = run_with(&[OsString::from("bench"), OsString::from("1"), net]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "exited with {:?}; stderr: {}",
        output.status,
        stderr
    );
    assert!(stderr.contains("not valid UTF-8"), "stderr: {}", stderr);
}
