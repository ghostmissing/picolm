# Regression suite: baseline vs candidate

One command that answers "does this branch still compute the same thing as
`main`?" for a kernel, decode-loop or build change. It runs two picolm builds
side by side on the same model and inputs and compares what comes out.

No model files live in Git. Models are passed with `--model` (or
`REGRESS_MODELS`); a missing file is reported as `SKIP`, never as a failure.
The prompts and the perplexity text in `prompts/` and `text/` were written for
this suite and are free to use.

## What it checks

`run.sh compare` runs, per model:

| Check | How | Pass (default "close" mode) | `--exact` |
| --- | --- | --- | --- |
| Greedy token identity | 7 cases (3 with `--quick`): five prompts of 1 to ~90 tokens, a ~700-token prompt, and the same long prompt prefilled in 6-token ubatches (`--prefill-ubatch 6`) so small-batch prefill runs at depth; raw text, `-t 0 --repeat-penalty 1`, 16 to 48 new tokens | tokens may differ only after a split that the logits explain (below) | identical text |
| Logits A/B | `PICOLM_DUMP_LOGITS` from both runs, compared position by position (prefill logits first, then every decode step) up to the first argmax split, by `lgcmp.py` | max \|dlogit\| / logit range <= `--rel-tol` (2e-2), KL(base\|\|cand) <= `--kl-tol` (1e-2), and a split only where the baseline's top-1/top-2 gap is <= `--tie-gap` (0.25) | bit-identical logits, no split |
| Perplexity | `picolm --ppl 256 --ppl-chunks 8` (4 with `--quick`) on `text/sample.txt`, or on any text with `--ppl-text` (e.g. WikiText-2 `wiki.test.raw`) | relative change <= `--ppl-tol` (5e-3) | identical PPL |

In both modes a NaN/Inf logit in either dump, a missing or unreadable dump,
and a PPL that is not a positive finite number fail the check.

It also prints prefill and generation tok/s of both builds for every case.
These come from short runs: use them as a sanity check, not as the benchmark
for a performance claim.

`run.sh build` compiles the tree once per tier in a scratch copy: `native`
(`make`), `avx2` (`make avx2`), `avx512` (`make NATIVE_MARCH=-march=x86-64-v4`,
so the AVX-512 paths compile on any x86-64 host), `scalar` (`make scalar`) and
`cuda` (`make cuda`, skipped when `nvcc` is missing). It checks that the
expected `-DPICOLM_*` define reached the compile lines and reports rc,
warnings and error lines per tier.

Three more modes check one build on its own (no baseline):

`run.sh spec` runs every case three times with greedy decoding: plain,
`--spec ngram`, and `--spec ngram --spec-verify-seq`. The `--spec-verify-seq`
text must equal the plain text byte for byte, and so must the batched
`--spec ngram` text, unless `--allow-split` turns a batched difference into a
`WARN` (batched verify rounds differently from single-token decode and may
flip a near-tie). A speculative run that reports `spec: disabled` or prints no
`spec[...]` statistics fails, so a drafter that switched itself off cannot
pass. Each line shows the drafter's acceptance, tokens per forward and the
generation tok/s of the three runs.

`run.sh server` starts `picolm --server` on `127.0.0.1` and a free port and
runs `srvcheck.py` against it (greedy unless noted):

| Check | Pass |
| --- | --- |
| `completion-cli` | `/completion` on a raw prompt returns the same text as the CLI with the same settings (the CLI prints one token more than `-n`; that one extra token is allowed) |
| `completion-kv` | a follow-up `/completion` whose prompt extends the first prompt and answer reuses the cache (`timings.cache_n > 0`, only the new tail evaluated) |
| `completion-same` | the first prompt again after an unrelated request (full re-prefill) gives the same text; twice more (fully cached) gives the same text both times. A fully cached text that splits from the prefilled one is a `WARN`: the last prompt token is re-evaluated by the single-token path, which can flip a near-tie |
| `chat-kv` | two `/v1/chat/completions` turns both return text; turn 2's reuse of turn 1 is printed (templates that re-render earlier turns, and recurrent models without a nearby state checkpoint, reuse less); the same turn-2 request again evaluates at most 1 prompt token |
| `chat-stream` | that request with `"stream": true`: the SSE `delta` contents join to the non-streamed text and the stream ends with `[DONE]` |
| `dry` | a sampled `/completion` with `dry_multiplier` > 0 returns text |
| `xtc` | a `/completion` with `xtc_probability` > 0 is accepted and returns text (request parsing only) |
| `slot-file` | the server runs with `--slot-save-path` in the work dir: the cache at prompt + answer, saved and restored after an unrelated request (through `/slots?action=save\|restore`, and through a `/completion` with `kv_cache_file`), continues with exactly the text the live cache gave, from the restored positions; a `kv_cache_file` that does not exist yet prefills fresh and creates the file; a `kv_cache_file` with a path in it gets HTTP 400 |
| `shutdown` | the server exits within 20 s of `SIGTERM`; it is also stopped when `run.sh` exits or is interrupted |

`run.sh sanitize` builds CUDA unit-test targets in a scratch copy of the tree
and runs each under `compute-sanitizer --tool memcheck` (`--tool` picks
`racecheck`, `initcheck` or `synccheck`). A test passes when it exits 0 and
the sanitizer reports `ERROR SUMMARY: 0 errors`. Default targets:
`test-q8-gemm-gpu test-attn-decode-gpu test-moe-topk-nan-gpu
test-kq-gemv-mc-gpu test-iq-gemv-mc-gpu`; set others with `--targets`.

`run.sh ubatch` runs one build as a `compare` against itself: the baseline
prefills with `PICOLM_UBATCH=2048` (`--ref-ubatch`), the candidate with
`PICOLM_UBATCH=512` (`--ubatch`), so the candidate's prompt crosses ubatch
boundaries and carries the KV cache and SSM state from one chunk to the next.
It runs the `long` case on a ~1200-token prompt (`--long-bytes 5000`) and the
PPL check with `--ppl-ctx 1152` (the prefilled half, 577 tokens, crosses the
boundary at 512). `--env` adds environment to both runs.

The sharp form of the check is bit identity. Two things make a split round
differently without being wrong: a chunk shorter than `PICOLM_H16_MIN` (128)
takes the Q8_K GEMM kernels instead of the fp16 GEMM, and a `CUBLAS=1` build
lets cuBLAS pick its algorithm by batch size. With both out of the way, a
split at a multiple of 64 tokens (the SSM chunk) must give bit-identical
logits and PPL, on dense and SSM-hybrid models alike:

    make cuda CUDA_ARCH=sm_70          # no CUBLAS=1
    tests/regress/run.sh ubatch --bin ./picolm --gpu --model m.gguf \
        --env PICOLM_H16_MIN=2 --exact

A default build under the close-mode tolerances can still fail the `long`
case on a prompt with a near-tie: there the split moves logits about as much
as any rounding change (turning the fp16 GEMM off does the same).

Exit status: `0` pass, `1` fail, `2` setup problem, `3` nothing checked (no
model found).

## For Doers

Build your branch, keep a build of the `main` it started from, then:

    tests/regress/run.sh compare --base ../main-build/picolm --cand ./picolm \
        --model /path/to/model.gguf [--model /path/to/second.gguf]

`--base` and `--cand` also take a git ref, which is archived and built in the
scratch dir (`--make "cuda CUDA_ARCH=sm_70"` sets the make target and
arguments; default `all`):

    tests/regress/run.sh compare --base origin/main --cand HEAD --model m.gguf

GPU runs: add `--gpu` (sets `PICOLM_GPU=1`, `-ngl -1`; `--ngl N` for partial
offload). Flag A/B on one binary: `--base-env "PICOLM_X=0" --cand-env
"PICOLM_X=1"` with the same binary for both. Extra arguments: `--args`,
`--base-args`, `--cand-args` (for example `--args "-ctk q8_0 -ctv q8_0"`).
Chat models that loop on raw text: `--chat` wraps the prompts with `-pf`.
`REGRESS_RUN_PREFIX` is put in front of every picolm run, for a GPU lock or a
wait-until-idle wrapper on a shared machine.

Which mode to claim:

- The change should not touch numerics (refactor, scheduling, CUDA graphs,
  build fixes, speculative decoding with greedy acceptance on the same
  backend): run with `--exact`.
- The change alters rounding (new GEMM, different accumulation order or
  precision): the default close mode, and paste the `lgcmp` lines and the PPL
  line. Add a WikiText-2 run (`--ppl-text .../wiki.test.raw --ppl-ctx 512
  --ppl-chunks 16`) for anything that touches a whole model's matmuls.

Changes to speculative decoding, the server or CUDA kernels have their own
modes (`--bin` also takes a git ref; `--gpu`, `--args`, `--env` work as above):

    tests/regress/run.sh spec --bin ./picolm --model m.gguf [--gpu] [--quick]
    tests/regress/run.sh server --bin ./picolm --model m.gguf [--gpu]
    tests/regress/run.sh sanitize --cuda-args "CUDA_ARCH=sm_70" \
        [--targets "test-attn-decode-gpu test-q8-gemm-gpu"]

Changes to chunked prefill (KV cache writes at `start_pos`, RoPE positions,
SSM state or conv carry-over between chunks) also need
`tests/regress/run.sh ubatch --bin ./picolm --model m.gguf --gpu`.

Paste the `summary.txt` from the work dir (its path is printed at the end) into
the review request.

## For Checkers

Check out the exact SHA under review, build it, build the `main` it is based
on, and run the same command the Doer ran (it is at the top of their
`summary.txt`). A difference in the verdict, or numbers that do not match the
posted evidence, is a reason to ask. Then `run.sh build` on the candidate tree
for the compile matrix.

## Reading a failure

    technical  FAIL  tokens-identical=no ...
        positions 6/49  split pos 207 (base gap 0.042)  max|d| 0.47  rel 0.023  KL 0.007 ...
          FAIL: max rel dlogit 0.0228 > 0.02 (pos 204)

`positions 6/49`: 6 positions were comparable before the argmax split at
absolute position 207, where the baseline's top two logits were 0.042 apart.
`rel` is the largest logit difference relative to the logit range of that
position, `KL` the largest per-position KL divergence. A real bug usually
shows as `rel` of order 0.1 to 1 at the very first position (the prefill
logits) or as a PPL change of whole percents. Rounding changes stay around
1e-3 to 1e-2.

The work dir (`--work`, default a fresh `mktemp -d`) keeps every run's stdout,
stderr and the per-case `lgcmp` JSON; `--keep` also keeps the logit dumps.

`FAIL: base run fell back to the CPU (GPU-FALLBACK)` in `--gpu` mode means
picolm did not run on the GPU: no GPU initialisation in its log (a CPU-only
binary), or a failed weight upload or KV allocation, usually because another
process holds the VRAM. The reason and the VRAM in use are appended to that
run's `.err` file. Without this check a fallback would compare CPU with CPU
and pass. Free the GPU and rerun; `REGRESS_GPU_CHECK=0` disables the check.
