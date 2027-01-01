use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

const FIRST_YEAR: i64 = 2026;
const OWNER_UTC_OFFSET_SECS: i64 = 7 * 3600;
const OWNER: &str = "Natthaphak Phongsakhot (ArkadianHaus)";
const FILES: [&str; 14] = [
    "../README.md",
    "src/board.rs",
    "src/kernels/avx2.rs",
    "src/kernels/mod.rs",
    "src/kernels/neon.rs",
    "src/kernels/portable.rs",
    "src/kernels/sse2.rs",
    "src/layers.rs",
    "src/main.rs",
    "src/movegen.rs",
    "src/nnue.rs",
    "src/search.rs",
    "src/uci.rs",
    "tests/huge_pages.rs",
];

fn year_from_days(days: i64) -> i64 {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    yoe + era * 400 + if month <= 2 { 1 } else { 0 }
}

fn current_year() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after 1970")
        .as_secs() as i64;
    owner_year(secs)
}

fn owner_year(unix_secs: i64) -> i64 {
    year_from_days((unix_secs + OWNER_UTC_OFFSET_SECS).div_euclid(86_400))
}

fn expected_years(year: i64) -> String {
    if year == FIRST_YEAR {
        FIRST_YEAR.to_string()
    } else {
        format!("{}\u{2013}{}", FIRST_YEAR, year)
    }
}

fn copyright_years(text: &str) -> Vec<String> {
    let suffix = format!(" {}", OWNER);
    text.lines()
        .filter_map(|line| {
            let start = line.find("Copyright ")? + "Copyright ".len();
            let rest = line[start..]
                .trim_start_matches("(C) ")
                .trim_start_matches("(c) ");
            let end = rest.find(&suffix)?;
            Some(rest[..end].to_string())
        })
        .collect()
}

#[test]
fn year_from_days_matches_calendar() {
    assert_eq!(year_from_days(0), 1970);
    assert_eq!(year_from_days(20_453), 2025);
    assert_eq!(year_from_days(20_454), 2026);
    assert_eq!(year_from_days(20_454 + 364), 2026);
    assert_eq!(year_from_days(20_454 + 365), 2027);
    assert_eq!(year_from_days(-1), 1969);
}

#[test]
fn year_changes_at_midnight_of_the_owner() {
    let utc_new_year = 20_819 * 86_400;
    assert_eq!(owner_year(utc_new_year - 7 * 3600 - 1), 2026);
    assert_eq!(owner_year(utc_new_year - 7 * 3600), 2027);
}

#[test]
fn expected_years_single_then_range() {
    assert_eq!(expected_years(2026), "2026");
    assert_eq!(expected_years(2027), "2026\u{2013}2027");
    assert_eq!(expected_years(2029), "2026\u{2013}2029");
}

#[test]
fn copyright_lines_use_current_year_range() {
    let want = expected_years(current_year());
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in FILES {
        let text = std::fs::read_to_string(root.join(rel)).expect("read file");
        let found = copyright_years(&text);
        assert!(
            !found.is_empty(),
            "{}: no copyright line for {}",
            rel,
            OWNER
        );
        for years in found {
            assert_eq!(years, want, "{}: copyright years", rel);
        }
    }
}
