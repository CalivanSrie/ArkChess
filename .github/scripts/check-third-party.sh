#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
  echo "usage: check-third-party.sh <arkchess binary>" >&2
  exit 2
fi

binary="$1"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
licenses="${root}/THIRD_PARTY_LICENSES.md"
failed=0

missing() {
  echo "THIRD_PARTY_LICENSES.md does not cover $1" >&2
  failed=1
}

listed="$(sed -n 's/^Used by: //p' "$licenses" | tr ',' '\n' | sed -E 's/^ +//; s/ \(.*$//' | sort -u)"

rust="$(sed -n 's/^channel = "\(.*\)"$/\1/p' "${root}/engine/rust-toolchain.toml")"
if ! grep -qF "standard library of Rust ${rust}," "$licenses"; then
  missing "the standard library of Rust ${rust}"
fi

crates="$(
  cd "${root}/engine" || exit 1
  for target in x86_64-unknown-linux-musl aarch64-unknown-linux-musl x86_64-pc-windows-msvc aarch64-apple-darwin x86_64-apple-darwin; do
    cargo tree --locked --edges normal,no-proc-macro --target "$target" --prefix none --format '{p}' || exit 1
  done | awk '$1 != "arkchess" { print $1 " " substr($2, 2) }' | sort -u
)"
while read -r name version; do
  if ! grep -qxF -- "${name} ${version}" <<<"$listed"; then
    missing "the crate ${name} ${version}"
  fi
done <<<"$crates"

if ! embedded="$(LC_ALL=C grep -aoE '/(rust/deps|cargo/registry/[0-9a-f]+)[/\\]+[A-Za-z0-9_-]+-[0-9]+\.[0-9]+\.[0-9]+' "$binary" \
  | sed -E 's/^.*[\\/]([A-Za-z0-9_-]+)-([0-9.]+)$/\1 \2/' | sort -u)"; then
  echo "no libraries of the Rust standard library found in ${binary}" >&2
  exit 1
fi
while read -r name version; do
  if ! grep -qxF -- "${name} ${version}" <<<"$listed"; then
    missing "${name} ${version} in the Rust standard library"
  fi
done <<<"$embedded"

for file in engine/src/syzygy.rs engine/src/search.rs engine/tests/perft/chess960.epd engine/tests/perft/chess960_tricky.epd; do
  if [ ! -f "${root}/${file}" ] || ! grep -qF "\`${file}\`" "$licenses"; then
    missing "$file"
  fi
done

if [ "$failed" -ne 0 ]; then
  exit 1
fi
echo "THIRD_PARTY_LICENSES.md covers $(wc -l <<<"$crates" | tr -d ' ') crates and $(wc -l <<<"$embedded" | tr -d ' ') libraries of the Rust standard library"
