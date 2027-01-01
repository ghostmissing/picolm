#!/usr/bin/env python3
"""autotune_emit.py -- turn autotune_cpu / autotune_volta JSON into a tuning profile.

    python3 experimental/autotune_emit.py [--cpu cpu.json] [--gpu gpu.json]
                                          [--json tune_report.json]
                                          [--header picolm_tuned_dispatch.h]
    python3 experimental/autotune_emit.py --check tune_report.json

Writes:
  tune_report.json          the raw sweeps plus a "recommendations" list: for each
                            knob, picolm's current default, the tuned value, the
                            measured times of both, and how the knob is set
                            (an existing env flag, or a compile-time constant
                            that would need a kernel change).
  picolm_tuned_dispatch.h   the tuned values as PTUNE_* macros (each behind
                            #ifndef, with the current default in a comment) and
                            a small table, for a later dispatch change to include.
                            Nothing in picolm includes it today.

A knob whose tuned value is within NOISE_PCT of the default keeps the default:
the report says so instead of recommending a change that is only noise.
"""
import argparse
import datetime
import json
import sys

SCHEMA = "picolm-autotune/1"
NOISE_PCT = 3.0

REC_KEYS = {"name": str, "scope": str, "setting": str, "default": (int, float, str),
            "tuned": (int, float, str), "default_ms": (int, float, type(None)),
            "tuned_ms": (int, float, type(None)), "gain_pct": (int, float, type(None)),
            "verdict": str, "note": str, "macro": str}


def gain(default_ms, tuned_ms):
    if not default_ms or tuned_ms is None:
        return None
    return round(100.0 * (default_ms - tuned_ms) / default_ms, 2)


def rec(name, scope, setting, default, tuned, default_ms, tuned_ms, macro, note=""):
    g = gain(default_ms, tuned_ms)
    if tuned == default:
        verdict = "default_optimal"
    elif g is not None and g < NOISE_PCT:
        verdict = "default_within_noise"
        tuned = default
    else:
        verdict = "change"
    return {"name": name, "scope": scope, "setting": setting, "default": default, "tuned": tuned,
            "default_ms": None if default_ms is None else round(default_ms, 5),
            "tuned_ms": None if tuned_ms is None else round(tuned_ms, 5),
            "gain_pct": g, "verdict": verdict, "note": note, "macro": macro}


def cpu_recs(cpu):
    out = []
    for b in cpu["gemv_chunk"]["best"]:
        q = b["qtype"]
        out.append(rec("PICOLM_MATMUL_CHUNK", "cpu", "env", 32, b["chunk"], b["default_ms"], b["ms"],
                       "PTUNE_CPU_MATMUL_CHUNK_" + q.upper(),
                       "decode GEMV %s at %d threads; fastest thread count %d (%.1f GB/s); tuner pool, not tensor.c's"
                       % (q, b["threads"], b["best_threads"], b["best_threads_gbps"])))
    mr = cpu["min_rows"]
    pts = {p["d"]: p for p in mr["points"] if p["valid"]}
    tuned = mr["best"]["min_rows"] or max(pts) + 1
    dflt = mr["default"]
    floor_note = ""
    if tuned < 4:   # tensor.c never threads d < 4 whatever the threshold says
        tuned, floor_note = 4, "; measured crossover below 4, clamped to tensor.c's d<4 floor"

    def at(d):  # time the rule "thread when rows >= thr" gives, summed over the swept d
        return sum((p["threaded_us"] if dd >= d else p["single_us"]) for dd, p in pts.items()) / 1e3
    out.append(rec("PICOLM_MATMUL_MIN_ROWS", "cpu", "env", dflt, tuned, at(dflt), at(tuned),
                   "PTUNE_CPU_MATMUL_MIN_ROWS",
                   "Q8_0 n=%d; ms summed over d in %s; tuner spin pool, so threading"
                   " overhead is a lower bound on tensor.c's%s" % (mr["n"], sorted(pts), floor_note)))
    for b in cpu["kq_cols"]["best"]:
        out.append(rec("Q4_K column group (vec_dot_q4_K_q8_K_cols)", "cpu", "compile", 8, b["group"],
                       b["default_ms"], b["ms"], "PTUNE_CPU_KQ_COLS_GROUP_NB%d" % b["nb"],
                       "%d activation columns, one thread" % b["nb"]))
    return out


def gpu_recs(gpu):
    out = []
    g = gpu["gemv"]
    if g.get("best"):
        b = g["best"]
        d = g["default"]
        same = (b["warps"], b["rows_per_block"], b["vdr"]) == (d["warps"], d["rows_per_block"], d["vdr"])
        own = sum(p["ms"] for p in g["points"] if p.get("valid") and (p.get("warps"), p.get("rows_per_block"), p.get("vdr")) == (d["warps"], d["rows_per_block"], d["vdr"]))
        out.append(rec("Q8_0 decode GEMV shape (GEMV_WARPS/R/GEMV_VDR)", "gpu", "compile",
                       "W4 R1 V2", "W4 R1 V2" if same else "W%d R%d V%d" % (b["warps"], b["rows_per_block"], b["vdr"]),
                       g["layer_ms_default"], b["layer_ms"], "PTUNE_GPU_Q8_GEMV",
                       "ms per dense layer (Q, KV, up, down); default = picolm_q8_0_gemv itself; the tuner's own"
                       " kernel at the default shape takes %.4f ms, so the shape alone is worth %.1f%%"
                       % (own, 100.0 * (own - b["layer_ms"]) / own if own else 0.0)))
    for b in gpu["gemv_mc"]["best"]:
        if not b["warps"]:
            continue
        out.append(rec("Q8_0 GEMV_MC rows per block, S=%d" % b["S"], "gpu", "compile",
                       "W4 R%d" % b["default_rows_per_block"], "W%d R%d" % (b["warps"], b["rows_per_block"]),
                       b["default_ms"], b["ms"], "PTUNE_GPU_Q8_MC_S%d" % b["S"],
                       "default = picolm_q8_0_gemv_mc_launch; ms summed over Q, up, down"))
    pf = gpu.get("prefill")
    if pf:
        rows = pf["summary"]

        def best_small(r):
            c = [r[k] for k in ("hmma_nosplit", "hmma_t160", "hmma_t320", "hmma_t640", "gemv_mc", "gemv_wide") if k in r]
            return min(c) if c else None
        # H16_MIN: smallest swept S from which h16 is at least as fast as every
        # below-threshold path at that S and at all larger swept S.
        thr = None
        for r in reversed(rows):
            bs = best_small(r)
            if "h16" in r and bs is not None and r["h16"] <= bs:
                thr = r["S"]
            else:
                break
        def cost(t):  # ms summed over swept S >= 16 when h16 starts at t (the rest at split-K 320)
            s = 0.0
            for r in rows:
                if r["S"] < 16:
                    continue
                small = r.get("hmma_t320", best_small(r))
                s += r["h16"] if (r["S"] >= t and "h16" in r) else small
            return s
        dflt = pf["default"]["h16_min"]
        if thr is not None:
            out.append(rec("PICOLM_H16_MIN", "gpu", "env", dflt, thr, cost(dflt), cost(thr), "PTUNE_GPU_H16_MIN",
                           "Q8_0, Volta; ms summed over swept S >= 16 and Q/up/down"))
        # split-K target for the HMMA tile between the GEMV and H16_MIN
        sums = {t: 0.0 for t in ("hmma_nosplit", "hmma_t160", "hmma_t320", "hmma_t640")}
        okk = set(sums)
        for r in rows:
            if r["S"] <= 8 or r["S"] >= dflt:
                continue
            for k in list(sums):
                if k in r:
                    sums[k] += r[k]
                else:
                    okk.discard(k)
        cand = {k: v for k, v in sums.items() if k in okk and v > 0}
        if cand and "hmma_t320" in cand:
            bk = min(cand, key=cand.get)
            tv = {"hmma_nosplit": 0, "hmma_t160": 160, "hmma_t320": 320, "hmma_t640": 640}
            out.append(rec("HMMA split-K block target", "gpu", "compile", 320, tv[bk], cand["hmma_t320"], cand[bk],
                           "PTUNE_GPU_HMMA_SPLITK_TARGET", "Q8_0, 8 < S < %d, summed" % dflt))
        # GEMV_MC upper bound: is the HMMA tile already faster at S = 8, or the
        # wide GEMV still faster at S = 12/16?
        mc_max = pf["default"]["gemv_mc_max"]
        r8 = next((r for r in rows if r["S"] == 8), None)
        wide = [r for r in rows if "gemv_wide" in r]
        if r8 and "gemv_mc" in r8:
            h8 = min(r8[k] for k in ("hmma_nosplit", "hmma_t160", "hmma_t320", "hmma_t640") if k in r8)
            tuned, note = mc_max, "S=8: gemv_mc %.3f ms vs best HMMA %.3f ms" % (r8["gemv_mc"], h8)
            for r in wide:
                hs = min(r[k] for k in ("hmma_nosplit", "hmma_t160", "hmma_t320", "hmma_t640") if k in r)
                note += "; S=%d: wide GEMV %.3f vs HMMA %.3f" % (r["S"], r["gemv_wide"], hs)
                if r["gemv_wide"] < hs:
                    tuned = max(tuned, r["S"])
            out.append(rec("PICOLM_Q8_GEMV_MC_MAX", "gpu", "compile", mc_max, tuned, None, None,
                           "PTUNE_GPU_Q8_GEMV_MC_MAX", note + " (a larger value needs wider mc instantiations)"))
    return out


def moe_model(cpu, gpu):
    """PICOLM_MOE_SPLIT cost model: per decode token and layer, K_host routed
    experts live in host RAM; s of them are copied to the GPU and run there,
    the other K_host - s run on the CPU at the same time. Balanced when
    (K_host - s) * t_cpu = s * (t_h2d + t_gpu), i.e. s = K_host * t_cpu / (t_cpu + t_h2d + t_gpu).
    Bytes-only model from measured rates; not an end-to-end measurement."""
    if not cpu or not gpu:
        return None
    # DRAM rate: the Q8_0 sweep (46 MB of weights) is past any desktop L3;
    # the Q4_K one (25 MB) can sit partly in a large L3 and read high.
    q4 = next((b for b in cpu["gemv_chunk"]["best"] if b["qtype"] == "Q8_0"), None)
    h2d = max(gpu["h2d"]["points"], key=lambda p: p["mb"])
    gg = [p for p in gpu["gemv"]["points"] if p.get("kernel") == "picolm_q8_0_gemv" and p["valid"]]
    if not q4 or not gg:
        return None
    gpu_gbps = max(p["gbps"] for p in gg)
    expert_mb = 3 * 4096 * 1408 * 4.5 / 8 / 2**20   # gate+up+down, hidden 4096, ffn 1408, ~4.5 bpw
    out = {"expert_mb": round(expert_mb, 2), "cpu_gbps": max(q4["gbps"], q4["best_threads_gbps"]), "cpu_rate_from": "Q8_0 GEMV sweep", "h2d_gbps": h2d["gbps"], "gpu_gbps": round(gpu_gbps, 1),
           "default_split": 3, "by_k_host": []}
    # The split does not depend on the expert size (every term is bytes over a
    # rate), only on the three rates. The host rate depends on the expert quant:
    # the measured Q8_0 rate, and the ~22 GB/s model_ssm.c quotes for IQ dots.
    t_gpu = expert_mb / 1024 / h2d["gbps"] * 1e3 + expert_mb / 1024 / gpu_gbps * 1e3
    out["t_gpu_ms"] = round(t_gpu, 3)
    for label, rate in (("measured_q8_0", out["cpu_gbps"]), ("iq_22gbps", 22.0)):
        t_cpu = expert_mb / 1024 / rate * 1e3
        for k in (4, 6, 8):
            sx = k * t_cpu / (t_cpu + t_gpu)
            out["by_k_host"].append({"cpu_rate": label, "cpu_gbps": rate, "k_host": k, "split": int(round(sx)),
                                     "split_exact": round(sx, 2), "t_cpu_ms": round(t_cpu, 3)})
    return out


def check(rep):
    errs = []
    if rep.get("schema") != SCHEMA:
        errs.append("schema is not %s" % SCHEMA)
    for k in ("generated_utc", "recommendations"):
        if k not in rep:
            errs.append("missing key " + k)
    if "cpu" not in rep and "gpu" not in rep:
        errs.append("neither cpu nor gpu section")
    for i, r in enumerate(rep.get("recommendations", [])):
        for k, t in REC_KEYS.items():
            if k not in r:
                errs.append("recommendation %d: missing %s" % (i, k))
            elif not isinstance(r[k], t):
                errs.append("recommendation %d: %s has type %s" % (i, k, type(r[k]).__name__))
        if r.get("verdict") not in ("default_optimal", "default_within_noise", "change"):
            errs.append("recommendation %d: bad verdict %r" % (i, r.get("verdict")))
        if r.get("scope") not in ("cpu", "gpu"):
            errs.append("recommendation %d: bad scope" % i)
    for sec in ("cpu", "gpu"):
        s = rep.get(sec)
        if not s:
            continue
        # every timed candidate must have passed validation
        def walk(o):
            if isinstance(o, dict):
                if o.get("valid") is False and "ms" in o:
                    errs.append("%s: an invalid candidate was timed: %s" % (sec, json.dumps(o)))
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(s)
    return errs


def c_value(v):
    if isinstance(v, (int, float)):
        return str(v)
    return None


def header(rep):
    L = ["/* picolm_tuned_dispatch.h -- generated by experimental/autotune_emit.py; do not edit.",
         " *",
         " * Tuned dispatch values measured on:"]
    if "cpu" in rep:
        c = rep["cpu"]["cpu"]
        L.append(" *   CPU: %s, %d threads, %s" % (c["model"], c["threads"], c["isa"]))
    if "gpu" in rep:
        g = rep["gpu"]["gpu"]
        L.append(" *   GPU: %s (cc %s, %d SMs)" % (g["name"], g["cc"], g["sms"]))
    L += [" * Generated %s. Nothing includes this file yet: it is input for a later" % rep["generated_utc"],
          " * dispatch change, reviewed like any other. Each PTUNE_* value can be",
          " * overridden with -D; the comment gives picolm's current default and the",
          " * measured gain (verdict default_optimal / default_within_noise keeps the default). */",
          "#ifndef PICOLM_TUNED_DISPATCH_H", "#define PICOLM_TUNED_DISPATCH_H", ""]
    rows = []
    for r in rep["recommendations"]:
        v = c_value(r["tuned"])
        g = "n/a" if r["gain_pct"] is None else "%+.1f%%" % r["gain_pct"]
        if v is None:   # a shape string such as "W4 R2 V2": emit its numbers
            parts = str(r["tuned"]).split()
            L.append("/* %s: default %s, tuned %s (%s, %s) */" % (r["name"], r["default"], r["tuned"], r["verdict"], g))
            for p in parts:
                key = {"W": "WARPS", "R": "ROWS", "V": "VDR"}.get(p[0])
                if key and p[1:].isdigit():
                    L += ["#ifndef %s_%s" % (r["macro"], key), "#define %s_%s %s" % (r["macro"], key, p[1:]), "#endif"]
        else:
            L.append("/* %s: default %s, tuned %s (%s, %s) */" % (r["name"], r["default"], r["tuned"], r["verdict"], g))
            L += ["#ifndef %s" % r["macro"], "#define %s %s" % (r["macro"], v), "#endif"]
            rows.append((r["macro"], r["name"], r["default"], v))
    L += ["", "typedef struct { const char *macro; const char *knob; double dflt; double tuned; } ptune_entry_t;",
          "/* The numeric entries, ending with a NULL macro. */",
          "static inline const ptune_entry_t *ptune_entries(void) {",
          "    static const ptune_entry_t t[] = {"]
    for m, n, d, v in rows:
        dv = d if isinstance(d, (int, float)) else 0
        L.append('        { "%s", "%s", %s, %s },' % (m, n.replace('"', "'"), dv, m))
    L += ["        { 0, 0, 0, 0 }", "    };", "    return t;", "}", "", "#endif /* PICOLM_TUNED_DISPATCH_H */", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu")
    ap.add_argument("--gpu")
    ap.add_argument("--json", default="tune_report.json")
    ap.add_argument("--header", default="picolm_tuned_dispatch.h")
    ap.add_argument("--check", metavar="REPORT", help="validate a tune_report.json and exit")
    a = ap.parse_args()
    if a.check:
        with open(a.check) as f:
            errs = check(json.load(f))
        for e in errs:
            print("schema: " + e, file=sys.stderr)
        return 1 if errs else 0
    if not a.cpu and not a.gpu:
        ap.error("give --cpu and/or --gpu")
    rep = {"schema": SCHEMA,
           "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "noise_pct": NOISE_PCT, "recommendations": []}
    cpu = gpu = None
    if a.cpu:
        with open(a.cpu) as f:
            cpu = json.load(f)
        rep["cpu"] = cpu
        rep["recommendations"] += cpu_recs(cpu)
    if a.gpu:
        with open(a.gpu) as f:
            gpu = json.load(f)
        rep["gpu"] = gpu
        rep["recommendations"] += gpu_recs(gpu)
    m = moe_model(cpu, gpu)
    if m:
        rep["moe_split_model"] = m
    errs = check(rep)
    if errs:
        for e in errs:
            print("schema: " + e, file=sys.stderr)
        return 1
    with open(a.json, "w") as f:
        json.dump(rep, f, indent=1)
        f.write("\n")
    with open(a.header, "w") as f:
        f.write(header(rep))
    for r in rep["recommendations"]:
        g = "" if r["gain_pct"] is None else " %+.1f%%" % r["gain_pct"]
        print("%-4s %-52s default %-10s tuned %-10s %s%s" % (r["scope"], r["name"][:52], r["default"], r["tuned"], r["verdict"], g))
    return 0


if __name__ == "__main__":
    sys.exit(main())
