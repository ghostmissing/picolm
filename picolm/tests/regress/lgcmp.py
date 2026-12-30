#!/usr/bin/env python3
"""Compare two PICOLM_DUMP_LOGITS files (baseline vs candidate).

A dump holds one block per generated position:
    pos=<p> vocab=<V>
    <id> <logit>          (V lines)
The first block is the logits after prefill, the rest come from decode.

With greedy sampling (-t 0, --repeat-penalty 1) the generated token at each
position is the argmax of that block, so the dump also gives the token ids.
Positions are compared until the first argmax split; after a split the two
runs see different contexts and the logits are no longer comparable.

Per position: max |dlogit|, the same divided by the baseline logit range,
top-1 agreement, top-5 overlap and KL(base || cand) of the softmax.

Verdict (exit code 0 pass, 1 fail, 2 bad input):
  always   any NaN/Inf logit (baseline or candidate) or a non-finite KL fails.
  --exact  every compared logit identical and no split.
  default  max rel |dlogit| <= --rel-tol, max KL <= --kl-tol, and a split is
           allowed only where the baseline's top-1/top-2 gap is <= --tie-gap
           (a near tie that a legitimate rounding change may flip).

Standard library only (numpy is used when present, for speed).
"""
import argparse
import json
import math
import sys
from array import array
import heapq
from itertools import count, repeat
from operator import mul, neg

try:
    import numpy as np  # optional
except ImportError:  # pragma: no cover
    np = None


def load(path):
    """Return a list of (pos, logits) with logits as array('f') or ndarray."""
    rows = []
    with open(path, "rb") as f:
        tok = f.read().split()
    i, n = 0, len(tok)
    while i + 1 < n:
        if not tok[i].startswith(b"pos="):
            i += 1
            continue
        pos, vocab = int(tok[i][4:]), int(tok[i + 1].split(b"=", 1)[1])
        end = i + 2 + 2 * vocab
        if end > n:  # truncated tail (run killed): drop it
            break
        vals = tok[i + 3:end:2]  # "<id> <logit>" pairs: keep the logits
        if np is not None:
            try:
                v = np.array(vals, dtype=np.float32)
            except ValueError:  # spellings numpy will not parse (e.g. "-nan")
                v = np.array([float(x) for x in vals], dtype=np.float32)
        else:
            v = array("f", map(float, vals))
        rows.append((pos, v))
        i = end
    return rows


def top_k(v, k):
    """Indices of the k largest values, ties to the lower index."""
    if np is not None:
        idx = np.argpartition(-v, k)[:k]
        return [int(j) for j in idx[np.lexsort((idx, -v[idx]))]]
    return [-j for _, j in heapq.nlargest(k, zip(v, map(neg, count())))]


def argmax(v):
    return top_k(v, 1)[0] if np is None else int(np.argmax(v))


def first_nonfinite(v):
    """Index of the first NaN/Inf in v, or None when every value is finite."""
    if np is not None:
        bad = np.flatnonzero(~np.isfinite(v))
        return int(bad[0]) if bad.size else None
    if all(map(math.isfinite, v)):
        return None
    return next(j for j, x in enumerate(v) if not math.isfinite(x))


def stats(a, b):
    """max abs diff, logit range of a, KL(a||b)."""
    if np is not None:
        d = float(np.max(np.abs(a.astype(np.float64) - b)))
        rng = float(a.max() - a.min())
        la = a.astype(np.float64) - a.max()
        lb = b.astype(np.float64) - b.max()
        la -= math.log(np.exp(la).sum())
        lb -= math.log(np.exp(lb).sum())
        kl = float((np.exp(la) * (la - lb)).sum())
        return d, rng, max(kl, 0.0)
    # Standard-library path, kept to C-level map() calls for speed.
    diff = list(map(float.__sub__, a, b))
    d = max(map(abs, diff))
    amax, bmax = max(a), max(b)
    rng = amax - min(a)
    ea = list(map(math.exp, map(float.__sub__, a, repeat(amax))))
    za = math.fsum(ea)
    zb = math.fsum(map(math.exp, map(float.__sub__, b, repeat(bmax))))
    # KL = sum p_a (la - lb) = E_a[a - b] - (amax - bmax) - (log za - log zb)
    kl = math.fsum(map(mul, ea, diff)) / za - (amax - bmax) - (math.log(za) - math.log(zb))
    return d, rng, max(kl, 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--exact", action="store_true", help="require identical logits")
    ap.add_argument("--rel-tol", type=float, default=2e-2, help="max |dlogit| / baseline range (default 2e-2)")
    ap.add_argument("--kl-tol", type=float, default=1e-2, help="max KL(base||cand) per position (default 1e-2)")
    ap.add_argument("--tie-gap", type=float, default=0.25, help="largest baseline top1-top2 logit gap a split may flip (default 0.25)")
    ap.add_argument("--json", help="also write the summary as JSON to this path")
    args = ap.parse_args()

    try:
        ra, rb = load(args.base), load(args.cand)
    except OSError as e:
        print("lgcmp: cannot read logits dump: %s" % e)
        return 2
    out = {"base_positions": len(ra), "cand_positions": len(rb)}
    if not ra or not rb:
        print("lgcmp: no logits in %s" % (args.base if not ra else args.cand))
        return 2
    n = min(len(ra), len(rb))
    if len(ra[0][1]) != len(rb[0][1]):
        print("lgcmp: vocab differs (%d vs %d)" % (len(ra[0][1]), len(rb[0][1])))
        return 2

    worst_abs = worst_rel = worst_kl = 0.0
    worst_rel_pos = worst_kl_pos = None
    top5 = []
    split = None
    split_gap = None
    bitexact = True
    nonfinite = None
    for i in range(n):
        pa, a = ra[i]
        pb, b = rb[i]
        if pa != pb:
            print("lgcmp: position mismatch at block %d (pos %d vs %d)" % (i, pa, pb))
            return 2
        for side, v in (("base", a), ("cand", b)):
            j = first_nonfinite(v)
            if j is not None:
                nonfinite = "non-finite logit (%s) in %s at pos %d, token %d" % (v[j], side, pa, j)
                break
        if nonfinite is not None:
            break
        d, rng, kl = stats(a, b)
        if not (math.isfinite(d) and math.isfinite(kl)):
            nonfinite = "non-finite comparison at pos %d (max|d| %s, KL %s)" % (pa, d, kl)
            break
        rel = d / rng if rng > 0 else d
        if d != 0.0:
            bitexact = False
        if d > worst_abs:
            worst_abs = d
        if rel > worst_rel:
            worst_rel, worst_rel_pos = rel, pa
        if kl > worst_kl:
            worst_kl, worst_kl_pos = kl, pa
        ta, tb = top_k(a, 5), top_k(b, 5)
        top5.append(len(set(ta) & set(tb)) / 5.0)
        if argmax(a) != argmax(b):
            split = pa
            split_gap = float(a[ta[0]] - a[ta[1]])
            break

    compared = len(top5)
    if nonfinite is not None:
        bitexact = False
    out.update({
        "compared_positions": compared,
        "first_split_pos": split,
        "split_base_gap": split_gap,
        "max_abs_dlogit": worst_abs,
        "max_rel_dlogit": worst_rel,
        "max_rel_pos": worst_rel_pos,
        "max_kl": worst_kl,
        "max_kl_pos": worst_kl_pos,
        "top1_agree": (compared - (1 if split is not None else 0)) / compared if compared else None,
        "top5_overlap_mean": sum(top5) / compared if compared else 0.0,
        "top5_overlap_min": min(top5) if compared else 0.0,
        "nonfinite": nonfinite,
        "bitexact": bitexact and split is None,
        "length_differs": len(ra) != len(rb),
    })

    reasons = []
    if nonfinite is not None:
        reasons.append(nonfinite)
    if args.exact:
        if not bitexact and nonfinite is None:
            reasons.append("logits differ (max |d| %.3g)" % worst_abs)
        if split is not None:
            reasons.append("argmax split at pos %d" % split)
        if split is None and len(ra) != len(rb):
            reasons.append("different number of generated positions (%d vs %d)" % (len(ra), len(rb)))
    else:
        if worst_rel > args.rel_tol:
            reasons.append("max rel dlogit %.3g > %.3g (pos %s)" % (worst_rel, args.rel_tol, worst_rel_pos))
        if worst_kl > args.kl_tol:
            reasons.append("max KL %.3g > %.3g (pos %s)" % (worst_kl, args.kl_tol, worst_kl_pos))
        if split is not None and split_gap > args.tie_gap:
            reasons.append("argmax split at pos %d where the baseline gap is %.3f > tie gap %.3f"
                           % (split, split_gap, args.tie_gap))
    out["verdict"] = "FAIL" if reasons else "PASS"
    out["reasons"] = reasons

    if split is None:
        sp = "none" if len(ra) == len(rb) else "none (lengths %d vs %d)" % (len(ra), len(rb))
    else:
        sp = "pos %d (base gap %.3f)" % (split, split_gap)
    print("positions %d/%d  split %s  max|d| %.3g  rel %.3g  KL %.3g  top5 %.2f (min %.2f)  %s"
          % (compared, n, sp, worst_abs, worst_rel, worst_kl, out["top5_overlap_mean"],
             out["top5_overlap_min"], "bit-exact" if out["bitexact"] else ""))
    for r in reasons:
        print("  FAIL: " + r)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
