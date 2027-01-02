# Differential GGUF fuzzer

`run_fuzz.py` builds small random-weight GGUFs (`mk_synth_gguf.py`) with the
tensor layout of each supported architecture, runs one picolm binary over them
through several code paths, and compares the paths logit by logit. Nothing
here checks that the model "talks": the weights are random. What it checks is
that two ways of computing the same thing agree, on files whose bit patterns a
well-behaved quantizer would rarely produce.

Standard-library Python only (no numpy, no gguf-py). It reuses
`tests/regress/lgcmp.py` for the logit comparison.

```sh
make                                   # or: make cuda CUDA_ARCH=sm_70
python3 tests/fuzz/run_fuzz.py --bin ./picolm                      # CPU tests
python3 tests/fuzz/run_fuzz.py --bin ./picolm --san-bin /tmp/san/picolm
python3 tests/fuzz/run_fuzz.py --bin ./picolm --gpu \
        --gpu-wrap "flock /tmp/gpu.lock" --compute-sanitizer       # CUDA build
make fuzz-picolm FUZZ_ARGS="--arch llama,qwen35 --quant Q4_K,IQ3_S --seeds 1-3"
python3 tests/fuzz/mk_synth_gguf.py --list
```

A sanitizer build for `--san-bin` (ASan + UBSan, SIMD flags still added by
`all`):

```sh
make all CFLAGS="-O1 -g -std=c11 -D_GNU_SOURCE -fno-common -fopenmp -DPICOLM_SERVER \
    -fsanitize=address,undefined -fno-omit-frame-pointer" \
    LDFLAGS="-lm -lpthread -fopenmp -fsanitize=address,undefined"
```

Build it in a copy of the tree: it overwrites the normal objects.

## What a cell is

One cell is (architecture, quant type, seed). The seed fixes both the weights
and the prompt: 160 tokens, BOS first, with a few short segments repeated so
that the n-gram drafter has matches. Every run is greedy (`-t 0
--repeat-penalty 1`), uses `--tokens` (no tokenizer in the loop),
`PICOLM_IGNORE_EOS=1`, and decodes 32 tokens. The reference is a CPU run with
the whole prompt in one prefill, dumping the logits of the prefill and of
every decode step (`PICOLM_DUMP_LOGITS`).

| test | what runs | compared with |
|---|---|---|
| `ub37` | `--prefill-ubatch 37` (crosses every boundary at an odd size) | reference logits |
| `ub1` | `--prefill-ubatch 1` (the whole prompt through the decode kernels) | reference logits |
| `j1` | `-j 1` instead of `-j N` | reference logits |
| `spec-ng` | `--spec ngram` | plain greedy text; a difference is WARN (near-tie rounding is allowed) |
| `spec-seq` | `--spec ngram --spec-verify-seq` | plain greedy text, must be byte-identical |
| `san` | the reference run on the `--san-bin` build | no ASan/UBSan report, then reference logits |
| `gpu` | `PICOLM_GPU=1 -ngl -1` (full-GPU path) | CPU reference logits |
| `gpu-ub37` | the same with `--prefill-ubatch 37` | CPU reference logits |
| `gpu-hyb` | `PICOLM_GPU_PATH=0` (CPU-driven hybrid decode) | CPU reference logits |
| `gpu-spec-ng`, `gpu-spec-seq` | spec on the GPU path | GPU plain greedy text |
| `memcheck` | `compute-sanitizer --tool memcheck` on the `gpu` run | exit status / error summary |

With `--gpu` the same CUDA binary provides the CPU reference (it runs on the
CPU when `PICOLM_GPU` is unset). `--gpu-wrap` prefixes only the GPU runs, for
a shared-GPU lock.

Logit verdicts come from `lgcmp.py`: any NaN/Inf fails; positions are compared
up to the first greedy split, a split is only allowed where the reference's
top-1/top-2 gap is a near tie (`--tie-gap`), and `--rel-tol` / `--kl-tol`
bound the per-position deviation. A deviation above the tolerance but within
`--fail-factor` (5x) of it, with no split, is WARN rather than FAIL: random
weights amplify ordinary rounding differences (for example decode-path
activation quantization) more than trained weights do.

A `gpu`, `gpu-ub37` or `gpu-hyb` miss is checked against a second GPU run,
the oracle: the same binary with every int8 / fp16 matmul shortcut off
(`PICOLM_H16_GEMM=0 PICOLM_H16_MIN=1000000 PICOLM_F16_GEMM=0
PICOLM_NO_Q8_HMMA=1 PICOLM_NO_IMMA=1 PICOLM_FORCE_F32_MATMUL=1 PICOLM_NO_GEMV=1
PICOLM_NO_IQ_GEMV=1`: float activations, float accumulation). The CPU
reference runs every K-quant / IQ matmul on Q8_K or Q8_0 activations (up to
~1% rounding per element), and in some cells (IQ3_S, IQ2_XS) the random net
turns that into several percent of logit deviation. If the oracle misses the
reference too, and the tested run is within `--noise-factor` of the
reference's distance from the oracle (2x on the relative logit deviation, 4x
on KL, which grows with its square; or within the tolerance of the oracle),
the cell is `NOISE`: the reference cannot judge that path at this tolerance.
Its resolution there is the oracle's distance from the reference: a
deviation of that size (2-29% in the five IQ3_S / IQ2_XS cells that failed
on a V100; a synthetic 5-10% logit error on top of the real run still read
`NOISE`) is not seen. Before, those cells failed on every run and so told
nothing either.
A bug outside the matmuls that the oracle shares would also read as `NOISE`
there; the K-quant cells (Q4_K, IQ4_NL) of the same architecture still catch
it, since their reference is not noisy. `--noise-factor 0` turns the oracle
off.

Matrix values:

- `PASS`, `FAIL`, `WARN` as above; `NAN` non-finite logits.
- `NOISE` a GPU logit miss explained by the CPU reference's int8 activation
  rounding (see the oracle above; the numbers are in the reason). Not counted
  as a failure.
- `ERR` the test run crashed, timed out or exited non-zero (counted as a failure).
- `n/a` the path does not apply: spec is disabled for the architecture (the
  reason is in `results.json`), or the GPU run fell back to the CPU.
- `LOAD` the reference run failed: this build does not accept the file.
  Reported, not counted as a bug.

Every FAIL/NAN/ERR cell gets `<out>/repro/<cell>/` with the GGUF, `REPRO.txt`
(the generator command, the prompt and every exact command line with its
environment), and the logs and dumps of each run. `--out` defaults to
`picolm-fuzz` in the system temp dir, outside the source tree. The matrix is
also written to `<out>/matrix.md` and everything to `<out>/results.json`.
`--budget MIN` stops starting new cells after that many minutes.

## Architectures

`mk_synth_gguf.py` writes tensor names, shapes and metadata the way the
loaders read them (`model_gguf.c`, `model_gemma4.c`, `model_glm5.c`), at a
small size (embedding 256-512, 2-6 layers, vocab 512, GPT-2 byte-level
tokenizer with one token per byte):

| arch | GGUF arch | covers |
|---|---|---|
| `llama` | llama | GQA, SwiGLU, pairwise RoPE |
| `qwen3` | qwen3 | GQA with Q/K RMSNorm, NEOX RoPE |
| `qwen35` | qwen35 | gated delta-net SSM layers + full attention every 4th layer (fused Q/gate, partial RoPE) |
| `qwen35moe` | qwen35moe | the same with routed experts and a gated shared expert |
| `glm4moe` | glm4moe | leading dense block, sigmoid routing with selection bias, shared expert, Q/K/V bias, partial RoPE |
| `gemma4` | gemma4 | sliding-window and global layers (head dims 256/512), per-layer KV heads, proportional RoPE, sandwich norms, layer scale, tied embeddings, logit softcap |
| `gemma4moe` | gemma4 | the same plus the routed expert FFN (fused gate/up) |
| `muse-glimmer` | muse-glimmer | SWA/global pattern, Q/K norm, sigmoid attention gate, logit scale and softcap |
| `glm5next` | glm5next | KDA linear attention, MLA with sparse indexer, hyper-connections, MoE, NextN layer (layout of `tools/mk_glm5_tiny.py`) |

The sliding window is 32 tokens (`--swa`), shorter than the prompt, so the
window is actually exercised.

MoE archs use all experts per token by default (`--moe-used -1`). With top-k
routing, a rounding-sized difference can move a token to another expert and
jump the logits far past any tolerance; that is expected behaviour, not a
bug, and it drowned everything else in early sweeps. `--moe-used 0` restores
the architecture's top-k (2 of 8, 4 of 16 for glm5next) for targeted runs
(crash, NaN and sanitizer findings stay meaningful there).

Not generated, and why:

- gemma3n: blocked on the GPU by the loader, own per-layer-input layout.
- gpt2, gptneox, stablelm: LayerNorm models, no GPU LayerNorm path (the GPU
  run falls back to the CPU), so there is nothing to diff on the GPU side.
- deepseek2, deepseek41, qwen4, sensenova_loop, spark2_5, granite, ergo,
  mistral3: not generated yet (time-boxed; `tools/mk_deepseek2_tiny.py` and
  `tools/mk_dsv41_tiny.py` describe the first two).

## Quant types and weights

`F16 Q8_0 Q4_K Q5_K Q6_K IQ4_NL IQ3_S IQ2_XS` (`--quant`). Each block is
random bytes with its fp16 scale field(s) overwritten so the dequantized
weights have roughly the intended standard deviation (1/sqrt(rows) for
matrices). Random bits are a valid encoding for all of these types, and they
reach cases a quantizer seldom produces: extreme sub-block scales, every grid
entry, every sign pattern. One exception: Q8_0 values are kept in
[-127, 127], because quantizers never emit -128 and the int8 SIMD dot
products rely on that (`abs(-128)` overflows); -128 would only test the
generator.

A matrix whose row length is not a multiple of the chosen type's block size
falls back to Q8_0 (or F16), so K- and IQ-quant cells also contain some Q8_0
tensors. Norms, biases, routers and small SSM vectors stay F32, as the
loaders require.

## Reading results

- `ub1` differs more than `ub37` on most cells: the decode kernels quantize
  activations, the batched prefill kernels do not. Tolerance-level WARNs here
  are expected; a FAIL with a large deviation or an early non-tie split is
  worth a look.
- A spec `n/a` means picolm declined (`spec: disabled, ...` on stderr), which
  is correct behaviour for architectures without batched verify.
- `--san-ignore SITE` (repeatable) stops an already-filed sanitizer site from
  failing every cell, so new sites stay visible.
