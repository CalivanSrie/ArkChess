// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};

const NETWORK_BYTES: usize = 6_326_336;
const HUGE_PAGE_KB: u64 = 2048;

fn huge_kilobytes(child: &Child) -> u64 {
    fs::read_to_string(format!("/proc/{}/smaps", child.id()))
        .expect("memory map of the engine")
        .lines()
        .filter_map(|line| line.strip_prefix("AnonHugePages:"))
        .filter_map(|rest| rest.split_whitespace().next()?.parse::<u64>().ok())
        .sum()
}

#[test]
fn network_weights_use_huge_pages() {
    let mode =
        fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").unwrap_or_default();
    if !mode.contains("[madvise]") && !mode.contains("[always]") {
        println!("huge pages are off on this computer: {}", mode.trim());
        return;
    }
    let net = std::env::temp_dir().join(format!("arkchess_huge_pages_{}.bin", std::process::id()));
    fs::write(&net, vec![0u8; NETWORK_BYTES]).expect("write network");

    let mut child = Command::new(env!("CARGO_BIN_EXE_arkchess"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn engine");
    let mut stdin = child.stdin.take().expect("stdin");
    let mut lines = BufReader::new(child.stdout.take().expect("stdout")).lines();
    let mut run = |commands: &str| {
        writeln!(stdin, "{commands}\nisready").expect("write command");
        let mut seen = String::new();
        for line in lines.by_ref() {
            let line = line.expect("engine output");
            if line == "readyok" {
                break;
            }
            seen += &line;
        }
        seen
    };

    run("setoption name Hash value 1\nsetoption name EvalFile value <empty>");
    let before = huge_kilobytes(&child);
    let loaded = run(&format!("setoption name EvalFile value {}", net.display()));
    let after = huge_kilobytes(&child);
    run("quit");
    child.wait().expect("engine exit");
    let _ = fs::remove_file(&net);

    assert!(loaded.contains("Loaded NNUE from"), "{loaded}");
    assert!(
        after >= before + HUGE_PAGE_KB,
        "{before} kB before the network, {after} kB after"
    );
}
