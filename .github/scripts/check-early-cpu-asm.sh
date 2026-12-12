set -euo pipefail

if [ "$#" -ne 1 ] || [ ! -s "$1" ]; then
  echo "usage: check-early-cpu-asm.sh FILE.s" >&2
  exit 2
fi
ASM="$1"
AWK_FILE="$(dirname "$0")/early-cpu-asm.awk"
test -s "$AWK_FILE"

check() {
  awk -v required="early_cpu_check early_exit_unsupported" -f "$AWK_FILE" "$1"
}

expect() {
  local want="$1" file="$2" log="$3" rc=0
  check "$file" > "$log" 2>&1 || rc=$?
  if [ "$rc" -ne "$want" ]; then
    cat "$log"
    echo "self-test on ${file##*/}: expected exit code ${want}, got ${rc}" >&2
    exit 1
  fi
  echo "self-test on ${file##*/}: exit code ${rc} as expected"
}

RC=0
check "$ASM" || RC=$?
case "$RC" in
  0) echo "functions run before main use only baseline x86-64 instructions" ;;
  1) echo "functions run before main use instructions above baseline x86-64" >&2; exit 1 ;;
  3) echo "the early CPU check was not found in the assembly" >&2; exit 1 ;;
  *) echo "the checker failed with exit code ${RC}" >&2; exit 1 ;;
esac

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

awk '{ print } /^[^ \t#]/ && index($0, "early_exit_unsupported") && $0 ~ /:[ \t\r]*$/ { print "\tvmovdqa\t%ymm0, %ymm1"; n++ } END { if (n == 0) exit 1 }' "$ASM" > "$TMP/avx.s" \
  || { echo "self-test: no early_exit_unsupported label to insert into" >&2; exit 1; }
expect 1 "$TMP/avx.s" "$TMP/avx.log"

awk '{ print } /^[^ \t#]/ && index($0, "early_cpu_check") && $0 ~ /:[ \t\r]*$/ { print "\tpopcntq\t%rax, %rax"; n++ } END { if (n == 0) exit 1 }' "$ASM" > "$TMP/popcnt.s" \
  || { echo "self-test: no early_cpu_check label to insert into" >&2; exit 1; }
expect 1 "$TMP/popcnt.s" "$TMP/popcnt.log"

awk '{ gsub(/early_exit_unsupported/, "renamed_function"); print }' "$ASM" > "$TMP/renamed.s"
expect 3 "$TMP/renamed.s" "$TMP/renamed.log"

awk '/^[ \t]*\.section[ \t]+(\.init_array|\.CRT\$XC)/ { drop = 1; next } /^[ \t]*\.(section|text|data|bss)/ { drop = 0 } !drop { print }' "$ASM" > "$TMP/noroot.s"
expect 3 "$TMP/noroot.s" "$TMP/noroot.log"
