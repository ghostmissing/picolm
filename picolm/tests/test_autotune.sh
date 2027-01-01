#!/bin/sh
# Smoke test for the kernel autotuner (experimental/autotune_*).
#
#   sh tests/test_autotune.sh [gpu.json]
#
# 1. builds picolm-autotune-cpu and runs a quick sweep with a deliberately
#    broken candidate (--inject-bad) that must be rejected, never timed;
# 2. runs experimental/autotune_emit.py on the result (plus an optional
#    autotune_volta JSON, e.g. from `./picolm-autotune-gpu --quick --inject-bad`);
# 3. checks tune_report.json against the schema (autotune_emit.py --check);
# 4. compiles the emitted picolm_tuned_dispatch.h with -Wall -Wextra -Werror
#    as C11 and as C++ (when a C++ compiler is present) and runs it.
set -eu
cd "$(dirname "$0")/.."
T=$(mktemp -d "${TMPDIR:-/tmp}/autotune-test.XXXXXX")
trap 'rm -rf "$T"' EXIT INT TERM
fail() { echo "FAIL: $*" >&2; exit 1; }

CC=${CC:-cc}
make -s picolm-autotune-cpu >"$T/build.log" 2>&1 || { tail -30 "$T/build.log" >&2; fail "build picolm-autotune-cpu"; }
./picolm-autotune-cpu --quick --reps 5 --inject-bad --out "$T/cpu.json" || fail "cpu tuner"

python3 - "$T/cpu.json" <<'EOF' || fail "cpu JSON checks"
import json, sys
d = json.load(open(sys.argv[1]))
assert d["tool"] == "autotune_cpu", "tool"
c = d["gemv_chunk"]["candidates"]
bad = [x for x in c if x.get("injected_bug")]
if d["cpu"]["threads"] >= 2:
    assert bad, "no injected candidate in output"
assert all(x["valid"] is False and "ms" not in x for x in bad), "injected bug was accepted or timed"
assert all(x["valid"] for x in c if not x.get("injected_bug")), "a real candidate failed validation"
for b in d["gemv_chunk"]["best"]:
    assert b["ms"] > 0 and b["default_ms"] > 0, "gemv best"
for b in d["kq_cols"]["best"]:
    assert b["group"] in (1, 2, 4, 8), "kq group"
print("cpu JSON ok: %d candidates, %d injected and rejected" % (len(c), len(bad)))
EOF

GPU=""
if [ $# -ge 1 ]; then
    [ -r "$1" ] || fail "cannot read $1"
    python3 - "$1" <<'EOF' || fail "gpu JSON checks"
import json, sys
d = json.load(open(sys.argv[1]))
assert d["tool"] == "autotune_volta", "tool"
def walk(o, acc):
    if isinstance(o, dict):
        if o.get("injected_bug"):
            acc.append(o)
        for v in o.values(): walk(v, acc)
    elif isinstance(o, list):
        for v in o: walk(v, acc)
    return acc
bad = walk(d, [])
assert all(x["valid"] is False and "ms" not in x for x in bad), "injected GPU bug accepted or timed"
print("gpu JSON ok: %d injected candidates rejected" % len(bad))
EOF
    GPU="--gpu $1"
fi

# shellcheck disable=SC2086
python3 experimental/autotune_emit.py --cpu "$T/cpu.json" $GPU \
    --json "$T/tune_report.json" --header "$T/picolm_tuned_dispatch.h" >/dev/null || fail "emit"
python3 experimental/autotune_emit.py --check "$T/tune_report.json" || fail "schema"

cat > "$T/main.c" <<'EOF'
#include <stdio.h>
#include "picolm_tuned_dispatch.h"
#include "picolm_tuned_dispatch.h"   /* include guard */
int main(void) {
    int n = 0;
    for (const ptune_entry_t *e = ptune_entries(); e->macro; e++) {
        if (e->tuned < 0) return 2;
        n++;
    }
    printf("%d tuned entries\n", n);
    return n > 0 ? 0 : 1;
}
EOF
$CC -std=c11 -Wall -Wextra -Werror -pedantic -I"$T" -o "$T/h_c" "$T/main.c" || fail "header does not compile as C11"
"$T/h_c" >/dev/null || fail "header table empty"
CXX=${CXX:-c++}
if command -v "$CXX" >/dev/null 2>&1; then
    cp "$T/main.c" "$T/main.cc"
    $CXX -std=c++11 -Wall -Wextra -Werror -I"$T" -o "$T/h_cc" "$T/main.cc" || fail "header does not compile as C++"
fi
echo "PASS: autotune smoke test"
