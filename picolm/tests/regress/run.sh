#!/usr/bin/env bash
# tests/regress/run.sh -- baseline-vs-candidate regression suite for picolm.
#
#   run.sh compare --base <bin|ref> --cand <bin|ref> --model <gguf> [...]
#   run.sh build   [--src <dir>] [--tiers "native avx2 avx512 scalar cuda"]
#
# compare: greedy-decode token identity, logits A/B and a short perplexity
#          check, candidate against baseline, on every --model given.
# build:   compile the tree for each SIMD tier (and CUDA when nvcc exists).
#
# Exit: 0 pass, 1 fail, 2 setup problem, 3 nothing checked (all models absent).
# See tests/regress/README.md.
set -u
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DEFAULT="$(cd "$HERE/../.." && pwd)"          # the picolm/ source dir
PY="${PYTHON:-python3}"

die()  { echo "regress: $*" >&2; exit 2; }
log()  { echo "$*" | tee -a "$SUMMARY"; }
have() { command -v "$1" >/dev/null 2>&1; }

usage() {
    sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

compare options (env fallback in brackets):
  --base X / --cand X   picolm binary, or a git ref (built with --make) [REGRESS_BASE, REGRESS_CAND]
  --model GGUF          repeatable; missing files are skipped   [REGRESS_MODELS, ':'-separated]
  --gpu                 PICOLM_GPU=1 and -ngl <--ngl> (default -1) for both runs
  --base-env "A=1 B=2"  extra environment for the baseline run only (also --cand-env)
  --args "..."          extra picolm arguments for both runs (also --base-args, --cand-args)
  --quick               3 generation cases instead of 7, PPL on 4 chunks
  --exact               require bit-identical logits, tokens and PPL
  --rel-tol F           max |dlogit| / logit range          (default 2e-2)
  --kl-tol F            max KL(base||cand) per position     (default 1e-2)
  --tie-gap F           largest baseline top1-top2 gap a token split may flip (default 0.25)
  --ppl-tol F           max relative PPL change             (default 5e-3)
  --ppl-text FILE       perplexity text (default: bundled text/sample.txt) [REGRESS_PPL_TEXT]
  --ppl-ctx N / --ppl-chunks K   (default 256 / 8; --quick 4)
  --no-ppl, --no-logits, --no-gen   skip a part
  --chat                wrap prompts in the model's chat template (-pf) instead of raw text
  --ctx N               -c for generation runs (default 2048)
  --long-bytes N        size of the long prompt, cut from the PPL text (default 3000, ~700 tokens)
  -j N                  threads (default: picolm's own choice)
  --timeout S           per picolm run (default 1200)
  --make "TARGET ARGS"  how to build a git-ref --base/--cand (default "all") [REGRESS_MAKE]
  --work DIR            scratch dir (default: mktemp) [REGRESS_WORK]; --keep keeps dumps
  REGRESS_RUN_PREFIX    command put before every picolm run (e.g. a GPU lock wrapper)

build options:
  --src DIR             source tree to build (default: this checkout's picolm/)
  --tiers "..."         default "native avx2 avx512 scalar cuda" (cuda skipped without nvcc)
  --cuda-args "..."     extra make args for the cuda tier [REGRESS_CUDA_MAKE]
  --out DIR             keep the binaries as DIR/picolm-<tier>
  -j N                  make jobs (default: nproc)
EOF
}

# --------------------------------------------------------------------------
# build matrix
# --------------------------------------------------------------------------
cmd_build() {
    local src="$SRC_DEFAULT" tiers="native avx2 avx512 scalar cuda" out="" jobs
    local cuda_args="${REGRESS_CUDA_MAKE:-}"
    jobs="$(nproc 2>/dev/null || echo 4)"
    while [ $# -gt 0 ]; do
        case "$1" in
            --src) src="$2"; shift 2 ;;
            --tiers) tiers="$2"; shift 2 ;;
            --cuda-args) cuda_args="$2"; shift 2 ;;
            --out) out="$2"; shift 2 ;;
            -j) jobs="$2"; shift 2 ;;
            -h|--help) usage; exit 0 ;;
            *) die "build: unknown option $1" ;;
        esac
    done
    [ -f "$src/Makefile" ] || die "build: no Makefile in $src"
    local work; work="$(mktemp -d "${TMPDIR:-/tmp}/picolm-build.XXXXXX")"
    SUMMARY="$work/summary.txt"; : > "$SUMMARY"
    [ -n "$out" ] && mkdir -p "$out"
    local fail=0 t target extra want
    local rev="not a git checkout"
    if git -C "$src" rev-parse -q HEAD >/dev/null 2>&1; then
        rev="$(git -C "$src" rev-parse --short HEAD)"
        git -C "$src" diff --quiet HEAD -- . || rev="$rev + local changes"
    fi
    log "build matrix: $src ($rev)"
    for t in $tiers; do
        extra=""; want=""
        case "$t" in
            native)  target=all ;;
            avx2)    target=avx2;   want=-DPICOLM_AVX2 ;;
            # The Makefile picks AVX-512 flags when NATIVE_MARCH enables it, so
            # this compiles the AVX-512 paths on any x86-64 host (running the
            # binary still needs an AVX-512 CPU).
            avx512)  target=all; extra="NATIVE_MARCH=-march=x86-64-v4"; want=-DPICOLM_AVX512 ;;
            scalar)  target=scalar ;;
            sse2|sse3|avx) target=$t ;;
            cuda)    target=cuda; extra="$cuda_args"
                     if ! have "${NVCC:-nvcc}"; then log "  $t: SKIP (no nvcc)"; continue; fi ;;
            *) log "  $t: unknown tier"; fail=1; continue ;;
        esac
        local d="$work/$t"
        mkdir -p "$d"
        # Copy the tree without build outputs, then build it in isolation.
        (cd "$src" && tar --exclude='*.o' --exclude='./picolm' --exclude='./CVS' -cf - .) | (cd "$d" && tar -xf -)
        local t0=$SECONDS rc
        # shellcheck disable=SC2086
        make -C "$d" -j"$jobs" $target $extra > "$work/$t.log" 2>&1; rc=$?
        local secs=$((SECONDS - t0))
        local nwarn nerr
        nwarn=$(grep -c 'warning:' "$work/$t.log")
        nerr=$(grep -c 'error' "$work/$t.log")
        if [ $rc -eq 0 ] && [ ! -x "$d/picolm" ]; then rc=99; fi
        if [ $rc -eq 0 ] && [ -n "$want" ] && ! grep -q -- "$want" "$work/$t.log"; then
            log "  $t: rc=0 but $want never appeared on a compile line"; rc=98
        fi
        log "  $(printf '%-7s' "$t") rc=$rc  ${secs}s  warnings=$nwarn  error-lines=$nerr"
        if [ $rc -ne 0 ]; then
            fail=1
            grep -E 'error|Error' "$work/$t.log" | head -n 8 | sed 's/^/      /' | tee -a "$SUMMARY"
        elif [ -n "$out" ]; then
            cp "$d/picolm" "$out/picolm-$t"
        fi
        rm -rf "$d"
    done
    log "build matrix: $([ $fail -eq 0 ] && echo PASS || echo FAIL)  (logs in $work)"
    return $fail
}

# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------
# Generation cases: name | prompt file (relative to prompts/, or @long) | extra args | tokens
CASES_ALL=(
    "short|01_short.txt||32"
    "one-word|02_one_word.txt||24"
    "story|03_story.txt||48"
    "technical|04_technical.txt||48"
    "list|05_list.txt||32"
    "long|@long||24"
    "long-ub6|@long|--prefill-ubatch 6|16"
)
CASES_QUICK=(
    "short|01_short.txt||32"
    "story|03_story.txt||48"
    "long-ub6|@long|--prefill-ubatch 6|16"
)

# Build a git ref into $WORK/bin-<label>/picolm; print the binary path.
build_ref() {
    local ref="$1" label="$2" dir="$WORK/build-$label" repo
    repo="$(git -C "$SRC_DEFAULT" rev-parse --show-toplevel 2>/dev/null)" || die "--$label $ref: not a file and no git repo"
    git -C "$repo" rev-parse --verify -q "$ref^{commit}" >/dev/null || die "--$label: '$ref' is neither an executable nor a git ref"
    local sub; sub="$(cd "$SRC_DEFAULT" && git rev-parse --show-prefix)"; sub="${sub%/}"
    mkdir -p "$dir"
    git -C "$repo" archive --format=tar "$ref" ${sub:+"$sub"} | tar -x -C "$dir" || die "git archive $ref failed"
    local b="$dir/${sub:-.}"
    echo "  building $label = $ref ($(git -C "$repo" rev-parse --short "$ref")) with make $MAKE_SPEC" >&2
    # shellcheck disable=SC2086
    make -C "$b" -j"$(nproc 2>/dev/null || echo 4)" $MAKE_SPEC > "$dir.log" 2>&1 || die "build of $ref failed, see $dir.log"
    [ -x "$b/picolm" ] || die "build of $ref produced no binary, see $dir.log"
    echo "$b/picolm"
}

resolve_bin() {  # <spec> <label>
    if [ -f "$1" ] && [ -x "$1" ]; then (cd "$(dirname "$1")" && echo "$PWD/$(basename "$1")")
    else build_ref "$1" "$2"; fi
}

# run_picolm <label> <outprefix> <args...>; env from $RUN_ENV_<label>
run_picolm() {
    local label="$1" pre="$2"; shift 2
    local bin envx
    if [ "$label" = base ]; then bin="$BASE_BIN"; envx="$BASE_ENV"; else bin="$CAND_BIN"; envx="$CAND_ENV"; fi
    local gpuenv=() gpuargs=()
    if [ "$GPU" = 1 ]; then gpuenv=(PICOLM_GPU=1); gpuargs=(-ngl "$NGL"); fi
    local rc
    # shellcheck disable=SC2086
    ${REGRESS_RUN_PREFIX:-} env -u PICOLM_GPU -u PICOLM_DUMP_LOGITS "${gpuenv[@]}" $envx "${DUMPENV[@]}" \
        timeout "$TIMEOUT" "$bin" "$MODEL" "$@" "${gpuargs[@]}" $THREADS $COMMON_ARGS \
        $([ "$label" = base ] && echo "$BASE_ARGS" || echo "$CAND_ARGS") \
        > "$pre.out" 2> "$pre.err"
    rc=$?
    [ $rc -eq 0 ] && [ "$GPU" = 1 ] && ! gpu_check "$pre.err" && rc=86
    return $rc
}

# In GPU mode a run that silently fell back to the CPU (another process
# holding VRAM, a CPU-only binary, an init failure) would compare CPU with
# CPU and pass. Fail it loudly instead. REGRESS_GPU_CHECK=0 turns this off.
gpu_check() {  # <errfile>
    [ "${REGRESS_GPU_CHECK:-1}" = 0 ] && return 0
    local why=""
    if ! grep -aqE 'INFO: GPU initialized|^\[GPU\] device' "$1"; then
        why="no GPU initialisation in the log (CPU-only binary, or PICOLM_GPU ignored)"
    else
        why="$(grep -aoE 'GPU upload incomplete[^(]*|GPU init failed|GPU KV cache allocation failed|GPU->CPU fallback|device KV cache allocation failed' "$1" | sort -u | head -n 3 | tr '\n' ';')"
    fi
    [ -z "$why" ] && return 0
    {
        echo "regress: GPU-FALLBACK: $why"
        echo "regress: this run did not (fully) run on the GPU; free VRAM now: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null || echo unknown)"
    } >> "$1"
    return 1
}

speed() {  # <errfile> -> "prefill/gen tok/s"
    local p g
    p=$(grep -ao 'Prefill: .*(\([0-9.]*\) tok/s' "$1" | grep -o '([0-9.]* tok/s' | head -n1 | tr -dc '0-9.')
    g=$(grep -ao 'Generation: .*(\([0-9.]*\) tok/s' "$1" | grep -o '([0-9.]* tok/s' | head -n1 | tr -dc '0-9.')
    echo "${p:--}/${g:--}"
}

compare_model() {
    local mname; mname="$(basename "$MODEL" .gguf)"
    local mdir="$WORK/$mname"; mkdir -p "$mdir"
    local mfail=0
    log ""
    log "== $mname"
    head -c "$LONG_BYTES" "$PPL_TEXT_EFF" > "$mdir/long.txt"

    if [ "$DO_GEN" = 1 ]; then
        local c name pf extra ntok
        for c in "${CASES[@]}"; do
            IFS='|' read -r name pf extra ntok <<< "$c"
            [ "$pf" = "@long" ] && pf="$mdir/long.txt" || pf="$HERE/prompts/$pf"
            local pargs=()
            if [ "$CHAT" = 1 ]; then pargs=(-pf "$(cat "$pf")"); else pargs=(--prompt-file "$pf"); fi
            local lab rc
            for lab in base cand; do
                DUMPENV=()
                [ "$DO_LOGITS" = 1 ] && DUMPENV=(PICOLM_DUMP_LOGITS="$mdir/$name.$lab.logits")
                # shellcheck disable=SC2086
                run_picolm "$lab" "$mdir/$name.$lab" "${pargs[@]}" -t 0 --repeat-penalty 1 -s 42 \
                        -n "$ntok" -c "$CTX" $extra; rc=$?
                if [ $rc -ne 0 ]; then
                    log "  $(printf '%-10s' "$name") FAIL: $lab run $([ $rc = 86 ] && echo "fell back to the CPU (GPU-FALLBACK)" || echo "exited $rc") (see $mdir/$name.$lab.err)"
                    tail -n 3 "$mdir/$name.$lab.err" | sed 's/^/      /' | tee -a "$SUMMARY"
                    mfail=1; continue 2
                fi
            done
            local same_text=no
            cmp -s "$mdir/$name.base.out" "$mdir/$name.cand.out" && same_text=yes
            local verdict="PASS" detail=""
            if [ "$DO_LOGITS" = 1 ]; then
                local lg_args=()
                [ "$EXACT" = 1 ] && lg_args+=(--exact)
                lg_args+=(--rel-tol "$REL_TOL" --kl-tol "$KL_TOL" --tie-gap "$TIE_GAP" --json "$mdir/$name.json")
                detail="$("$PY" "$HERE/lgcmp.py" "${lg_args[@]}" "$mdir/$name.base.logits" "$mdir/$name.cand.logits")"
                local lrc=$?
                # rc 2 (empty/unreadable dump, vocab or position mismatch) fails
                # too: a lost dump hook must not turn into a silent PASS.
                if [ $lrc -ne 0 ]; then
                    verdict="FAIL"
                    [ $lrc -eq 2 ] && detail="(no comparable logits dump) $detail"
                fi
                [ "$KEEP" = 1 ] || rm -f "$mdir/$name.base.logits" "$mdir/$name.cand.logits"
            fi
            # Without logits to explain a difference, the text has to match.
            if [ "$same_text" = no ] && { [ "$DO_LOGITS" = 0 ] || [ "$EXACT" = 1 ]; }; then verdict="FAIL"; fi
            [ "$verdict" = FAIL ] && mfail=1
            log "  $(printf '%-10s' "$name") $verdict  tokens-identical=$same_text  speed base $(speed "$mdir/$name.base.err") cand $(speed "$mdir/$name.cand.err") (prefill/gen tok/s)"
            [ -n "$detail" ] && echo "$detail" | sed 's/^/      /' | tee -a "$SUMMARY"
            if [ "$same_text" = no ]; then
                echo "      base: $(head -c 160 "$mdir/$name.base.out" | tr '\n' ' ')" | tee -a "$SUMMARY"
                echo "      cand: $(head -c 160 "$mdir/$name.cand.out" | tr '\n' ' ')" | tee -a "$SUMMARY"
            fi
        done
    fi

    if [ "$DO_PPL" = 1 ]; then
        local pc=$CTX; [ "$PPL_CTX" -gt "$pc" ] && pc=$PPL_CTX
        local lab ok=1 pb="" pcv=""
        for lab in base cand; do
            DUMPENV=()
            if ! run_picolm "$lab" "$mdir/ppl.$lab" --prompt-file "$PPL_TEXT_EFF" --ppl "$PPL_CTX" \
                    --ppl-chunks "$PPL_CHUNKS" -c "$pc"; then
                log "  ppl        FAIL: $lab run failed (see $mdir/ppl.$lab.err)"
                tail -n 3 "$mdir/ppl.$lab.err" | sed 's/^/      /' | tee -a "$SUMMARY"
                ok=0; mfail=1; break
            fi
        done
        if [ $ok = 1 ]; then
            local lb lc
            lb="$(grep -a '^PPL:' "$mdir/ppl.base.out" | head -n1)"
            lc="$(grep -a '^PPL:' "$mdir/ppl.cand.out" | head -n1)"
            pb="$(echo "$lb" | awk '{print $2}')"; pcv="$(echo "$lc" | awk '{print $2}')"
            if [ -z "$pb" ] || [ -z "$pcv" ]; then
                log "  ppl        FAIL: no PPL line (base '$lb', cand '$lc')"; mfail=1
            else
                local v
                # Both values must be positive finite numbers: awk takes -v
                # values as strings, so nan/inf would otherwise compare as PASS.
                v=$(awk -v a="$pb" -v b="$pcv" -v t="$PPL_TOL" -v e="$EXACT" 'BEGIN{
                    num = "^[0-9]+([.][0-9]*)?([eE][-+]?[0-9]+)?$";
                    if (a !~ num || b !~ num || a+0 <= 0 || b+0 <= 0 || a+0 > 1e300 || b+0 > 1e300) {
                        printf "FAIL not a positive finite PPL"; exit }
                    r=(b-a)/a; if (r<0) r=-r;
                    bad = (e==1) ? (a!=b) : (r>t);
                    printf "%s rel %.2e", bad ? "FAIL" : "PASS", r }')
                case "$v" in FAIL*) mfail=1 ;; esac
                log "  ppl        ${v%% *}  base $pb  cand $pcv  (${v#* }, tol $([ "$EXACT" = 1 ] && echo exact || echo "$PPL_TOL"); text $(basename "$PPL_TEXT_EFF"))"
                log "             base: $lb"
                log "             cand: $lc"
            fi
        fi
    fi
    log "== $mname: $([ $mfail = 0 ] && echo PASS || echo FAIL)"
    return $mfail
}

cmd_compare() {
    BASE_SPEC="${REGRESS_BASE:-}"; CAND_SPEC="${REGRESS_CAND:-}"
    local models=() m
    if [ -n "${REGRESS_MODELS:-}" ]; then IFS=':' read -r -a models <<< "$REGRESS_MODELS"; fi
    GPU=0; NGL=-1; BASE_ENV=""; CAND_ENV=""; COMMON_ARGS=""; BASE_ARGS=""; CAND_ARGS=""
    QUICK=0; EXACT=0; REL_TOL=2e-2; KL_TOL=1e-2; TIE_GAP=0.25; PPL_TOL=5e-3
    PPL_TEXT="${REGRESS_PPL_TEXT:-$HERE/text/sample.txt}"; PPL_CTX=256; PPL_CHUNKS=""
    DO_PPL=1; DO_LOGITS=1; DO_GEN=1; CHAT=0; CTX=2048; LONG_BYTES=3000; THREADS=""; TIMEOUT=1200
    MAKE_SPEC="${REGRESS_MAKE:-all}"; WORK="${REGRESS_WORK:-}"; KEEP=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --base) BASE_SPEC="$2"; shift 2 ;;
            --cand) CAND_SPEC="$2"; shift 2 ;;
            --model) models+=("$2"); shift 2 ;;
            --gpu) GPU=1; shift ;;
            --ngl) NGL="$2"; shift 2 ;;
            --base-env) BASE_ENV="$2"; shift 2 ;;
            --cand-env) CAND_ENV="$2"; shift 2 ;;
            --args) COMMON_ARGS="$2"; shift 2 ;;
            --base-args) BASE_ARGS="$2"; shift 2 ;;
            --cand-args) CAND_ARGS="$2"; shift 2 ;;
            --quick) QUICK=1; shift ;;
            --exact) EXACT=1; shift ;;
            --rel-tol) REL_TOL="$2"; shift 2 ;;
            --kl-tol) KL_TOL="$2"; shift 2 ;;
            --tie-gap) TIE_GAP="$2"; shift 2 ;;
            --ppl-tol) PPL_TOL="$2"; shift 2 ;;
            --ppl-text) PPL_TEXT="$2"; shift 2 ;;
            --ppl-ctx) PPL_CTX="$2"; shift 2 ;;
            --ppl-chunks) PPL_CHUNKS="$2"; shift 2 ;;
            --no-ppl) DO_PPL=0; shift ;;
            --no-logits) DO_LOGITS=0; shift ;;
            --no-gen) DO_GEN=0; shift ;;
            --chat) CHAT=1; shift ;;
            --ctx) CTX="$2"; shift 2 ;;
            --long-bytes) LONG_BYTES="$2"; shift 2 ;;
            -j) THREADS="-j $2"; shift 2 ;;
            --timeout) TIMEOUT="$2"; shift 2 ;;
            --make) MAKE_SPEC="$2"; shift 2 ;;
            --work) WORK="$2"; shift 2 ;;
            --keep) KEEP=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) die "compare: unknown option $1 (see --help)" ;;
        esac
    done
    [ -n "$BASE_SPEC" ] || die "compare: --base is required"
    [ -n "$CAND_SPEC" ] || die "compare: --cand is required"
    [ ${#models[@]} -gt 0 ] || die "compare: give at least one --model (or REGRESS_MODELS)"
    have "$PY" || die "compare: $PY not found"
    have timeout || die "compare: timeout(1) not found"
    [ -z "$PPL_CHUNKS" ] && { [ "$QUICK" = 1 ] && PPL_CHUNKS=4 || PPL_CHUNKS=8; }
    if [ "$QUICK" = 1 ]; then CASES=("${CASES_QUICK[@]}"); else CASES=("${CASES_ALL[@]}"); fi
    if [ "$DO_PPL" = 1 ] && [ ! -r "$PPL_TEXT" ]; then die "compare: cannot read --ppl-text $PPL_TEXT"; fi
    PPL_TEXT_EFF="$PPL_TEXT"
    [ -r "$PPL_TEXT_EFF" ] || PPL_TEXT_EFF="$HERE/text/sample.txt"
    if [ -z "$WORK" ]; then WORK="$(mktemp -d "${TMPDIR:-/tmp}/picolm-regress.XXXXXX")"; else mkdir -p "$WORK"; fi
    WORK="$(cd "$WORK" && pwd)"
    SUMMARY="$WORK/summary.txt"; : > "$SUMMARY"

    BASE_BIN="$(resolve_bin "$BASE_SPEC" base)" || exit 2
    CAND_BIN="$(resolve_bin "$CAND_SPEC" cand)" || exit 2

    log "picolm regression: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    log "  base: $BASE_SPEC -> $BASE_BIN ${BASE_ENV:+[env $BASE_ENV]} ${BASE_ARGS:+[args $BASE_ARGS]}"
    log "  cand: $CAND_SPEC -> $CAND_BIN ${CAND_ENV:+[env $CAND_ENV]} ${CAND_ARGS:+[args $CAND_ARGS]}"
    log "  mode: $([ "$GPU" = 1 ] && echo "GPU (PICOLM_GPU=1 -ngl $NGL)" || echo CPU)  $([ "$EXACT" = 1 ] && echo exact || echo "close (rel $REL_TOL, KL $KL_TOL, tie-gap $TIE_GAP, ppl $PPL_TOL)")  cases ${#CASES[@]}  ${COMMON_ARGS:+args [$COMMON_ARGS]}"
    log "  work: $WORK"

    local fail=0 checked=0 t0=$SECONDS
    for m in "${models[@]}"; do
        if [ ! -r "$m" ]; then log ""; log "== SKIP $m (not found)"; continue; fi
        MODEL="$m"; checked=$((checked + 1))
        local ms=$SECONDS
        compare_model || fail=1
        log "   ($((SECONDS - ms)) s)"
    done
    log ""
    if [ $checked = 0 ]; then log "RESULT: SKIP (no model found)  $((SECONDS - t0)) s"; exit 3; fi
    log "RESULT: $([ $fail = 0 ] && echo PASS || echo FAIL)  ($checked model(s), $((SECONDS - t0)) s; summary $SUMMARY)"
    return $fail
}

sub="${1:-}"; [ $# -gt 0 ] && shift
case "$sub" in
    compare) cmd_compare "$@" ;;
    build)   cmd_build "$@" ;;
    -h|--help|help|"") usage; [ -n "$sub" ] ;;
    *) die "unknown command '$sub' (compare | build)" ;;
esac
