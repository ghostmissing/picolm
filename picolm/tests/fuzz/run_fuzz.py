#!/usr/bin/env python3
"""Differential fuzzer: synthetic GGUFs x code paths, pass/fail matrix.

For every (architecture, quant type, seed) cell, mk_synth_gguf.py writes a
small random-weight GGUF. One reference run (CPU, whole prompt in one
prefill, greedy) dumps the logits of the prefill and of every decode step
(PICOLM_DUMP_LOGITS). Each test then runs another code path on the same file
and prompt and compares against that reference:

  CPU tests (any build)
    ub37      prefill in 37-token ubatches (odd size: crosses every boundary)
    ub1       prefill one token at a time (the decode kernels)
    j1        one thread instead of -j N
    spec-ng   --spec ngram: greedy text must equal the plain run
    spec-seq  --spec ngram --spec-verify-seq: must be byte-identical
    san       the same run under an ASan/UBSan build (--san-bin): no
              sanitizer report, and logits within tolerance of the reference
  GPU tests (a CUDA build, --gpu; the reference stays on the CPU)
    gpu       PICOLM_GPU=1 -ngl -1, full-GPU decode path
    gpu-ub37  the same with 37-token prefill ubatches
    gpu-hyb   PICOLM_GPU_PATH=0 (CPU-driven hybrid decode)
    gpu-spec-ng / gpu-spec-seq   spec vs plain on the GPU path (text)
    memcheck  compute-sanitizer --tool memcheck on the gpu run

Logit comparisons use tests/regress/lgcmp.py (NaN/Inf always fails; a
greedy split is allowed only at a near tie). The prompt repeats a few
segments so the n-gram drafter has something to draft.

Cell values: PASS, FAIL, NAN (non-finite logits), WARN (spec-ng text
differs: allowed near-tie rounding, see the reason), NOISE (a GPU logit test
misses the CPU reference, but a float-activation GPU oracle run misses it just
as far and this run is as close to the oracle as the reference is: the CPU's
int8 activation rounding amplified by the random net, not counted as a
failure; --noise-factor), n/a (the path does not
apply: spec disabled for the architecture, GPU fell back to CPU), LOAD (the
reference run failed: the file is not accepted by this build; reported, not
counted as a bug), ERR (crash/timeout of the test run itself: counted as a
failure).

On FAIL/NAN/ERR the GGUF, the seed and the exact command lines are copied to
<out>/repro/<arch>-<quant>-s<seed>/ (outside the source tree by default).

Standard library only.

    python3 tests/fuzz/run_fuzz.py --bin ./picolm --san-bin /tmp/san/picolm
    python3 tests/fuzz/run_fuzz.py --bin ./picolm --gpu --gpu-wrap "flock /tmp/gpu.lock"
"""
import argparse
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mk_synth_gguf as mk  # noqa: E402

LGCMP = os.path.join(HERE, "..", "regress", "lgcmp.py")

CPU_TESTS = ["ub37", "ub1", "j1", "spec-ng", "spec-seq", "san"]
GPU_TESTS = ["gpu", "gpu-ub37", "gpu-hyb", "gpu-spec-ng", "gpu-spec-seq", "memcheck"]
SAN_PAT = ("AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer")
GPU_INIT_PAT = ("INFO: GPU initialized", "uploading model weights to GPU", ": on GPU ")
GPU_FALLBACK_PAT = ("falling back to CPU", "running on the CPU", "GPU MoE needs")


def make_prompt(seed, vocab, n):
    """bos + random tokens with repeated segments (so n-grams recur)."""
    r = random.Random(seed * 7919 + 17)
    ids = [i for i in range(vocab) if i not in (256, 257)]
    segs = [[r.choice(ids) for _ in range(r.randint(4, 9))] for _ in range(5)]
    out = [257]
    while len(out) < n:
        if r.random() < 0.6:
            out += r.choice(segs)
        else:
            out += [r.choice(ids) for _ in range(r.randint(1, 4))]
    return out[:n]


class Runner:
    def __init__(self, a):
        self.a = a

    def run(self, tag, d, gguf, toks, extra=(), env=None, gpu=False, binpath=None,
            wrap=(), dump=True):
        """Run picolm once; return dict(rc, out, err, lg, cmd, env, secs)."""
        a = self.a
        lg = os.path.join(d, tag + ".lg")
        for p in (lg,):
            if os.path.exists(p):
                os.remove(p)
        e = dict(os.environ)
        e.pop("PICOLM_GPU", None)
        e["PICOLM_IGNORE_EOS"] = "1"
        envd = {"PICOLM_IGNORE_EOS": "1"}
        if dump:
            e["PICOLM_DUMP_LOGITS"] = envd["PICOLM_DUMP_LOGITS"] = lg
        if gpu:
            e["PICOLM_GPU"] = envd["PICOLM_GPU"] = "1"
        for k, v in (env or {}).items():
            e[k] = envd[k] = v
        cmd = list(wrap) + [binpath or a.bin, gguf, "--tokens", ",".join(map(str, toks)),
                            "-n", str(a.n), "-t", "0", "--repeat-penalty", "1",
                            "-c", str(a.ctx), "-j", str(a.threads)]
        if gpu:
            cmd += ["-ngl", "-1"]
        cmd += list(extra)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, env=e, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=a.timeout)
            rc, out, err = p.returncode, p.stdout, p.stderr.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as x:
            rc, out, err = "timeout", x.stdout or b"", (x.stderr or b"").decode("utf-8", "replace")
        with open(os.path.join(d, tag + ".err"), "w") as f:
            f.write(err)
        with open(os.path.join(d, tag + ".out"), "wb") as f:
            f.write(out)
        return {"tag": tag, "rc": rc, "out": out, "err": err, "lg": lg, "cmd": cmd,
                "env": envd, "secs": round(time.time() - t0, 2)}


def lgcmp(a, base, cand, jpath):
    cmd = [sys.executable, LGCMP, base, cand, "--rel-tol", str(a.rel_tol), "--kl-tol",
           str(a.kl_tol), "--tie-gap", str(a.tie_gap), "--json", jpath]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        with open(jpath) as f:
            j = json.load(f)
    except (OSError, ValueError):
        j = {}
    return p.returncode, j, p.stdout.decode("utf-8", "replace")


def tail(s, n=6):
    return " | ".join(l.strip() for l in s.strip().splitlines()[-n:])


def first_line(s, pat):
    for l in s.splitlines():
        if any(p in l for p in pat):
            return l.strip()
    return ""


def logit_verdict(a, ref, r, d):
    """Compare a run's dump to the reference dump; return (verdict, reason)."""
    if r["rc"] != 0:
        return "ERR", "rc=%s: %s" % (r["rc"], tail(r["err"], 3))
    if not os.path.exists(r["lg"]):
        return "ERR", "no logit dump"
    rc, j, txt = lgcmp(a, ref["lg"], r["lg"], os.path.join(d, r["tag"] + ".cmp.json"))
    if j.get("nonfinite"):
        return "NAN", "non-finite logits: %s" % (j.get("nonfinite"),)
    if rc == 0:
        return "PASS", "max_rel %.2e kl %.2e split %s" % (
            j.get("max_rel_dlogit") or 0, j.get("max_kl") or 0, j.get("first_split_pos"))
    if rc == 2:
        return "ERR", "lgcmp: " + tail(txt, 2)
    why = "; ".join(j.get("reasons") or [tail(txt, 2)])
    f = a.fail_factor
    if ("split" not in why and (j.get("max_rel_dlogit") or 0) <= f * a.rel_tol
            and (j.get("max_kl") or 0) <= f * a.kl_tol):
        return "WARN", "within %gx tolerance: %s" % (f, why)
    return "FAIL", why


# The CPU reference runs every K-quant / IQ matmul on int8 (Q8_K / Q8_0)
# activations, an error of up to ~1% per element. The synthetic random-weight
# nets amplify any rounding difference into a logit deviation of several percent
# in some cells (IQ3_S, IQ2_XS), so a GPU path that rounds differently (fp16 or
# float activations) can miss the tolerance without being wrong. The oracle is
# the same binary on the GPU with every int8 / fp16 matmul shortcut switched off
# (float activations, float accumulation): when the oracle misses the reference
# by as much as the tested run, and the tested run stays as close to the oracle
# as the reference is (--noise-factor), the deviation is the reference's
# rounding, not a bug.
ORACLE_ENV = {"PICOLM_H16_GEMM": "0", "PICOLM_H16_MIN": "1000000", "PICOLM_F16_GEMM": "0",
              "PICOLM_NO_Q8_HMMA": "1", "PICOLM_NO_IMMA": "1", "PICOLM_FORCE_F32_MATMUL": "1",
              "PICOLM_NO_GEMV": "1", "PICOLM_NO_IQ_GEMV": "1"}


def dev(j):
    return (j.get("max_rel_dlogit") or 0), (j.get("max_kl") or 0)


def ref_noise(a, R, d, gguf, toks, ref, r, runs, why):
    """A failing GPU logit test: is it the CPU reference's int8 rounding?
    Returns a reason string if so, else None."""
    o = runs.get("gpu-oracle")
    if o is None:
        gw = shlex.split(a.gpu_wrap) if a.gpu_wrap else []
        o = runs["gpu-oracle"] = R.run("gpu-oracle", d, gguf, toks, env=ORACLE_ENV, gpu=True, wrap=gw)
    if o["rc"] != 0 or not os.path.exists(o["lg"]) or not gpu_used(o):
        return None
    _, jo, _ = lgcmp(a, ref["lg"], o["lg"], os.path.join(d, "gpu-oracle.cmp.json"))
    if jo.get("nonfinite") or jo.get("verdict") != "FAIL":
        return None            # the oracle matches the reference: the tested path is off
    _, jc, _ = lgcmp(a, o["lg"], r["lg"], os.path.join(d, r["tag"] + ".oracle.cmp.json"))
    if jc.get("nonfinite"):
        return None
    (orl, okl), (crl, ckl) = dev(jo), dev(jc)
    k = a.noise_factor
    # KL grows with the square of a logit deviation: k on rel, k^2 on KL
    if crl <= max(k * orl, a.rel_tol) and ckl <= max(k * k * okl, a.kl_tol):
        return ("CPU int8-activation reference noise: %s; float GPU oracle vs ref rel %.2e kl %.2e, "
                "this run vs oracle rel %.2e kl %.2e" % (why, orl, okl, crl, ckl))
    return None


def spec_verdict(plain, r, exact):
    if r["rc"] != 0:
        return "ERR", "rc=%s: %s" % (r["rc"], tail(r["err"], 3))
    dis = first_line(r["err"], ("spec: disabled",))
    if dis:
        return "n/a", dis
    stat = first_line(r["err"], ("spec[",))
    if not stat:
        return "FAIL", "no spec stats line"
    if r["out"] == plain["out"]:
        return "PASS", stat
    return ("FAIL" if exact else "WARN"), "text differs from plain; " + stat


def gpu_used(r):
    """The run initialised the GPU and did not announce a CPU fallback."""
    return (any(p in r["err"] for p in GPU_INIT_PAT)
            and not any(p in r["err"] for p in GPU_FALLBACK_PAT))


def run_cell(a, R, arch, quant, seed, workdir):
    name = "%s-%s-s%d" % (arch, quant, seed)
    d = os.path.join(workdir, name)
    os.makedirs(d, exist_ok=True)
    gguf = os.path.join(d, name + ".gguf")
    info = mk.build(arch, quant, seed, gguf, vocab=a.vocab, swa=a.swa, moe_used=a.moe_used)
    toks = make_prompt(seed, a.vocab, a.prompt_len)
    res = {"cell": name, "arch": arch, "quant": quant, "seed": seed, "info": info, "tests": {}}
    T = res["tests"]
    runs = {}

    ref = R.run("ref", d, gguf, toks)
    runs["ref"] = ref
    ok_ref = ref["rc"] == 0 and os.path.exists(ref["lg"])
    if not ok_ref:
        res["load"] = "LOAD"
        res["reason"] = "reference run rc=%s: %s" % (ref["rc"], tail(ref["err"], 3))
        for t in a.tests:
            T[t] = ("LOAD", res["reason"])
    else:
        # the reference must itself be finite
        rc, j, _ = lgcmp(a, ref["lg"], ref["lg"], os.path.join(d, "ref.self.json"))
        if j.get("nonfinite"):
            res["load"] = "NAN"
            for t in a.tests:
                T[t] = ("NAN", "reference logits non-finite")
        else:
            res["load"] = "ok"
            for t in a.tests:
                T[t] = one_test(a, R, t, d, gguf, toks, ref, runs)
    bad = [t for t, (v, _) in T.items() if v in ("FAIL", "NAN", "ERR")] or \
        (["ref"] if res["load"] == "NAN" else [])
    if bad:
        save_repro(a, res, gguf, toks, runs, bad)
    if not a.keep:
        shutil.rmtree(d, ignore_errors=True)
    return res


def one_test(a, R, t, d, gguf, toks, ref, runs):
    gw = shlex.split(a.gpu_wrap) if a.gpu_wrap else []
    if t == "ub37":
        r = runs[t] = R.run(t, d, gguf, toks, ["--prefill-ubatch", "37"])
        return logit_verdict(a, ref, r, d)
    if t == "ub1":
        r = runs[t] = R.run(t, d, gguf, toks, ["--prefill-ubatch", "1"])
        return logit_verdict(a, ref, r, d)
    if t == "j1":
        old = a.threads
        a.threads = 1
        try:
            r = runs[t] = R.run(t, d, gguf, toks)
        finally:
            a.threads = old
        return logit_verdict(a, ref, r, d)
    if t in ("spec-ng", "spec-seq"):
        ex = ["--spec", "ngram"] + (["--spec-verify-seq"] if t == "spec-seq" else [])
        r = runs[t] = R.run(t, d, gguf, toks, ex, dump=False)
        return spec_verdict(ref, r, exact=(t == "spec-seq"))
    if t == "san":
        if not a.san_bin:
            return "n/a", "no --san-bin"
        r = runs[t] = R.run(t, d, gguf, toks, binpath=a.san_bin,
                            env={"ASAN_OPTIONS": "detect_leaks=0:abort_on_error=0",
                                 "UBSAN_OPTIONS": "print_stacktrace=1"})
        hits = []
        for l in r["err"].splitlines():
            if any(p in l for p in SAN_PAT):
                site = l.split(": runtime error")[0].split("ERROR: ")[-1].strip()
                if site not in [h[0] for h in hits]:
                    hits.append((site, l.strip()))
        known = [h for h in hits if any(k in h[0] for k in a.san_ignore)]
        hits = [h for h in hits if h not in known]
        if hits:
            return "FAIL", "sanitizer (%d site%s): %s" % (
                len(hits), "" if len(hits) == 1 else "s", " || ".join(h[1][:160] for h in hits[:4]))
        v, why = logit_verdict(a, ref, r, d)
        if known:
            why += " (ignored sanitizer sites: %s)" % ", ".join(h[0] for h in known)
        return v, why
    if t in ("gpu", "gpu-ub37", "gpu-hyb"):
        if not a.gpu:
            return "n/a", "no --gpu"
        ex = ["--prefill-ubatch", "37"] if t == "gpu-ub37" else []
        env = {"PICOLM_GPU_PATH": "0"} if t == "gpu-hyb" else None
        r = runs[t] = R.run(t, d, gguf, toks, ex, env=env, gpu=True, wrap=gw)
        if r["rc"] == 0 and not gpu_used(r):
            return "n/a", "ran on CPU: " + (first_line(r["err"], GPU_FALLBACK_PAT) or "no GPU init line")
        v, why = logit_verdict(a, ref, r, d)
        if v in ("FAIL", "WARN") and a.noise_factor > 0:
            noise = ref_noise(a, R, d, gguf, toks, ref, r, runs, why)
            if noise:
                return "NOISE", noise
        return v, why
    if t in ("gpu-spec-ng", "gpu-spec-seq"):
        if not a.gpu:
            return "n/a", "no --gpu"
        plain = runs.get("gpu")
        if plain is None:
            plain = runs["gpu"] = R.run("gpu", d, gguf, toks, gpu=True, wrap=gw)
        if plain["rc"] != 0:
            return "ERR", "gpu plain run failed"
        if not gpu_used(plain):
            return "n/a", "ran on CPU: " + (first_line(plain["err"], GPU_FALLBACK_PAT) or "no GPU init line")
        ex = ["--spec", "ngram"] + (["--spec-verify-seq"] if t == "gpu-spec-seq" else [])
        r = runs[t] = R.run(t, d, gguf, toks, ex, gpu=True, wrap=gw, dump=False)
        return spec_verdict(plain, r, exact=(t == "gpu-spec-seq"))
    if t == "memcheck":
        if not (a.gpu and a.compute_sanitizer):
            return "n/a", "no --gpu/--compute-sanitizer"
        cs = [a.compute_sanitizer, "--tool", "memcheck", "--error-exitcode", "99",
              "--print-limit", "20"]
        r = runs[t] = R.run(t, d, gguf, toks, gpu=True, wrap=gw + cs, dump=False)
        if not gpu_used(r) and r["rc"] == 0:
            return "n/a", "ran on CPU: " + (first_line(r["err"], GPU_FALLBACK_PAT) or "no GPU init line")
        summ = first_line(r["err"], ("ERROR SUMMARY",))
        if r["rc"] == 0:
            return "PASS", summ or "clean"
        return "FAIL", "rc=%s %s %s" % (r["rc"], summ, first_line(r["err"], ("=========  Invalid",
                                                                         "========= Invalid")))
    return "n/a", "unknown test"


def save_repro(a, res, gguf, toks, runs, bad):
    rd = os.path.join(a.out, "repro", res["cell"])
    os.makedirs(rd, exist_ok=True)
    shutil.copy2(gguf, os.path.join(rd, os.path.basename(gguf)))
    lines = ["# %s  failing: %s" % (res["cell"], ", ".join(bad)),
             "# regenerate the GGUF:",
             "python3 tests/fuzz/mk_synth_gguf.py --arch %s --quant %s --seed %d --vocab %d --swa %d "
             "--moe-used %d -o %s" % (res["arch"], res["quant"], res["seed"], a.vocab, a.swa,
                                     a.moe_used, os.path.basename(gguf)),
             "# prompt tokens: %s" % ",".join(map(str, toks)), ""]
    for tag, r in runs.items():
        envs = " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in sorted(r["env"].items()))
        lines.append("# %s (rc=%s, %.1fs): %s" % (tag, r["rc"], r["secs"],
                                                 res["tests"].get(tag, ("", ""))[1] if tag != "ref" else ""))
        lines.append(envs + " " + " ".join(shlex.quote(c) for c in r["cmd"]) + " </dev/null")
        for ext in (".err", ".out", ".lg", ".cmp.json"):
            src = os.path.join(os.path.dirname(gguf), tag + ext)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(rd, tag + ext))
    with open(os.path.join(rd, "REPRO.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(rd, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    res["repro"] = rd


def matrix(results, tests):
    hdr = ["cell", "load"] + tests
    rows = [hdr, ["---"] * len(hdr)]
    for r in results:
        rows.append([r["cell"], r.get("load", "?")] + [r["tests"].get(t, ("-", ""))[0] for t in tests])
    w = [max(len(str(x[i])) for x in rows) for i in range(len(hdr))]
    return "\n".join("| " + " | ".join(str(x[i]).ljust(w[i]) for i in range(len(hdr))) + " |"
                     for x in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=os.path.join(HERE, "..", "..", "picolm"), help="picolm binary")
    ap.add_argument("--san-bin", help="ASan/UBSan build of picolm for the san test")
    ap.add_argument("--san-ignore", action="append", default=[], metavar="SITE",
                    help="sanitizer report sites containing SITE (e.g. tokenizer.c:193) do not fail "
                         "the san test; for already-filed findings (repeatable)")
    ap.add_argument("--gpu", action="store_true", help="--bin is a CUDA build: add the GPU tests")
    ap.add_argument("--gpu-wrap", default="", help='prefix for GPU runs, e.g. "flock /tmp/gpu.lock"')
    ap.add_argument("--compute-sanitizer", nargs="?", const="compute-sanitizer", default="",
                    help="run the memcheck test with this compute-sanitizer binary")
    ap.add_argument("--arch", default="all", help="comma list or 'all' (%s)" % ",".join(mk.ARCHS))
    ap.add_argument("--quant", default="all", help="comma list or 'all' (%s)" % ",".join(mk.SWEEP_QUANTS))
    ap.add_argument("--seeds", default="1", help="comma list or range a-b")
    ap.add_argument("--tests", default="", help="comma list (default: CPU tests, plus GPU tests with --gpu)")
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "picolm-fuzz"),
                    help="results and reproducers (default: %(default)s)")
    ap.add_argument("-n", type=int, default=32, help="decode steps per run (default 32)")
    ap.add_argument("--prompt-len", type=int, default=160)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--threads", "-j", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--swa", type=int, default=32, help="sliding window of the SWA archs (< prompt)")
    ap.add_argument("--moe-used", type=int, default=-1,
                    help="experts per token in the MoE archs: -1 (default) all experts, so a "
                         "rounding difference cannot flip the top-k choice and jump the logits; "
                         "0 the arch's top-k default; N exactly N")
    ap.add_argument("--fail-factor", type=float, default=5.0,
                    help="a logit deviation over the tolerance but within this factor of it "
                         "(and no split) is WARN, beyond it FAIL (default %(default)s)")
    ap.add_argument("--noise-factor", type=float, default=2.0,
                    help="a gpu/gpu-ub37/gpu-hyb logit miss is NOISE (not a failure) when the "
                         "float GPU oracle misses the CPU reference too and this run is within "
                         "this factor of the reference's distance from the oracle (rel; its "
                         "square for KL); 0 disables "
                         "the oracle (default %(default)s)")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per picolm run")
    ap.add_argument("--rel-tol", type=float, default=2e-2)
    ap.add_argument("--kl-tol", type=float, default=1e-2)
    ap.add_argument("--tie-gap", type=float, default=0.25)
    ap.add_argument("--keep", action="store_true", help="keep every cell's work dir")
    ap.add_argument("--budget", type=float, default=0, help="stop starting new cells after this many minutes")
    a = ap.parse_args()

    archs = list(mk.ARCHS) if a.arch == "all" else a.arch.split(",")
    quants = list(mk.SWEEP_QUANTS) if a.quant == "all" else a.quant.split(",")
    for x in archs:
        if x not in mk.ARCHS:
            ap.error("unknown arch " + x)
    for x in quants:
        if x not in mk.QTYPES:
            ap.error("unknown quant " + x)
    if "-" in a.seeds and "," not in a.seeds:
        lo, hi = map(int, a.seeds.split("-"))
        seeds = list(range(lo, hi + 1))
    else:
        seeds = [int(s) for s in a.seeds.split(",")]
    if a.tests:
        a.tests = a.tests.split(",")
    else:
        a.tests = [t for t in CPU_TESTS if t != "san" or a.san_bin]
        if a.gpu:
            a.tests = ["ub37"] + [t for t in GPU_TESTS if t != "memcheck" or a.compute_sanitizer]
    if not os.access(a.bin, os.X_OK):
        ap.error("no picolm binary at %s (build it first, or pass --bin)" % a.bin)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="work-", dir=a.out)

    R = Runner(a)
    results = []
    t0 = time.time()
    cells = [(x, q, s) for s in seeds for x in archs for q in quants]
    for i, (x, q, s) in enumerate(cells):
        if a.budget and time.time() - t0 > a.budget * 60:
            print("budget reached, %d cells not run" % (len(cells) - i), flush=True)
            break
        c0 = time.time()
        r = run_cell(a, R, x, q, s, workdir)
        results.append(r)
        flat = " ".join("%s=%s" % (t, v) for t, (v, _) in r["tests"].items())
        print("[%d/%d] %-28s %5.1fs load=%s %s" % (i + 1, len(cells), r["cell"], time.time() - c0,
                                                  r["load"], flat), flush=True)
        for t, (v, why) in r["tests"].items():
            if v in ("FAIL", "NAN", "ERR", "WARN", "NOISE"):
                print("        %s %s: %s" % (t, v, why), flush=True)
        if r.get("repro"):
            print("        reproducer: %s" % r["repro"], flush=True)
    if not a.keep:
        shutil.rmtree(workdir, ignore_errors=True)

    m = matrix(results, a.tests)
    counts = {}
    for r in results:
        for v, _ in r["tests"].values():
            counts[v] = counts.get(v, 0) + 1
    summary = "cells %d, %s, %.0fs" % (len(results), ", ".join("%s %d" % kv for kv in sorted(counts.items())),
                                       time.time() - t0)
    print("\n" + m + "\n\n" + summary)
    with open(os.path.join(a.out, "matrix.md"), "w") as f:
        f.write(m + "\n\n" + summary + "\n")
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"args": {k: v for k, v in vars(a).items()}, "results": results}, f, indent=1, default=str)
    print("results: %s" % a.out)
    return 1 if any(v in ("FAIL", "NAN", "ERR") for r in results for v, _ in r["tests"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
