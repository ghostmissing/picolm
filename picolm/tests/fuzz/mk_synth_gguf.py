#!/usr/bin/env python3
"""Write a tiny synthetic GGUF with the tensor layout of a real architecture.

The files are for differential testing only (tests/fuzz/run_fuzz.py): the
weights are random, the model writes no language, and the only thing that
matters is that two code paths (CPU vs GPU, batched vs single-token, plain vs
sanitized build) agree on the same file.

Every quantized tensor is filled with random block bytes, then the block's
fp16 super-scale(s) are overwritten with a value chosen so the dequantized
weights have roughly the requested standard deviation. Random bits are valid
for every supported type (all grid indices of the IQ types exist), and they
reach code paths a well-behaved quantizer never produces (extreme sub-block
scales, every grid entry, every sign pattern).

Tensor names, shapes (GGUF ne[] order: ne0 = row length) and metadata keys
follow the GGUF files the loaders in model_gguf.c / model_gemma4.c /
model_glm5.c read. A tensor whose row length is not a multiple of the chosen
quant type's block size falls back to Q8_0 (or F16 when the row is not a
multiple of 32); norms, biases, routers and small SSM vectors stay F32.

Standard library only.

    python3 tests/fuzz/mk_synth_gguf.py --list
    python3 tests/fuzz/mk_synth_gguf.py --arch llama --quant Q4_K --seed 3 -o /tmp/x.gguf
"""
import argparse
import math
import os
import random
import struct
import sys

# --------------------------------------------------------------------------
# GGUF value and tensor types
# --------------------------------------------------------------------------
GGUF_MAGIC = 0x46554747
ALIGN = 32

KV_U32, KV_I32, KV_F32, KV_BOOL, KV_STR, KV_ARR, KV_U64 = 4, 5, 6, 7, 8, 9, 10

# name: (ggml type id, elements per block, bytes per block)
QTYPES = {
    "F32":    (0, 1, 4),
    "F16":    (1, 1, 2),
    "Q8_0":   (8, 32, 34),
    "Q4_K":   (12, 256, 144),
    "Q5_K":   (13, 256, 176),
    "Q6_K":   (14, 256, 210),
    "IQ2_XS": (17, 256, 74),
    "IQ4_NL": (20, 32, 18),
    "IQ3_S":  (21, 256, 110),
}
# The quant types the fuzzer sweeps by default (F32 is only used for vectors).
SWEEP_QUANTS = ["F16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ3_S", "IQ2_XS"]

# Dequantized RMS of a random block per unit of the fp16 super-scale d
# (derived from each format's dequantization formula with uniform random bits).
# Used to pick d for a target weight standard deviation. The K-quants' dmin is
# set to centre the (otherwise all-positive) sub-block values.
_RMS_PER_D = {
    "Q8_0": 73.9,      # d * int8
    "Q4_K": 257.0,     # d * sc6 * q4 - dmin * m6, dmin = 7.5 d
    "Q5_K": 524.0,     # d * sc6 * q5 - dmin * m6, dmin = 15.5 d
    "Q6_K": 1366.0,    # d * int8 scale * (q6 - 32)
    "IQ4_NL": 63.0,    # d * kvalues_iq4nl
    "IQ3_S": 111.0,    # d * (1 + 2 * s4) * grid * sign
    "IQ2_XS": 65.0,    # d * (0.5 + s4) * 0.25 * grid * sign
}


_NO_M128 = bytes(range(128)) + b"\x81" + bytes(range(129, 256))


def f16_bits(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


class Rng:
    """Seeded source of random bytes and floats (random.Random, portable)."""

    def __init__(self, seed):
        self.r = random.Random(seed)

    def bytes(self, n):
        return bytearray(self.r.getrandbits(8 * n).to_bytes(n, "little")) if n else bytearray()

    def uniform(self, a, b):
        return self.r.uniform(a, b)

    def floats(self, n, scale, centre=0.0):
        u = self.r.random
        return [centre + scale * (2.0 * u() - 1.0) for _ in range(n)]


def quant_bytes(rng, qname, n_elems, std):
    """Random tensor data of qname with roughly the given weight std."""
    tid, blk, bsz = QTYPES[qname]
    if qname == "F32":
        vals = rng.floats(n_elems, std * math.sqrt(3.0))
        return struct.pack("<%df" % n_elems, *vals)
    if qname == "F16":
        vals = rng.floats(n_elems, std * math.sqrt(3.0))
        return struct.pack("<%de" % n_elems, *vals)
    assert n_elems % blk == 0, (qname, n_elems)
    nb = n_elems // blk
    buf = rng.bytes(nb * bsz)
    if qname == "Q8_0":
        # Quantizers emit q in [-127, 127] (round(x / (amax / 127))); the
        # int8 SIMD dot products rely on that (abs(-128) overflows), so -128
        # would be a generator artefact, not a file a real model can contain.
        buf = bytearray(bytes(buf).translate(_NO_M128))
    d = std / _RMS_PER_D[qname]
    # Vary the block scale a little (x0.5..x1.5) so blocks are not all alike.
    jit = [rng.uniform(0.5, 1.5) for _ in range(nb)]
    pack = struct.pack_into
    if qname in ("Q8_0", "IQ4_NL", "IQ3_S", "IQ2_XS"):
        for b in range(nb):
            pack("<H", buf, b * bsz, f16_bits(d * jit[b]))
    elif qname == "Q4_K":
        for b in range(nb):
            pack("<HH", buf, b * bsz, f16_bits(d * jit[b]), f16_bits(7.5 * d * jit[b]))
    elif qname == "Q5_K":
        for b in range(nb):
            pack("<HH", buf, b * bsz, f16_bits(d * jit[b]), f16_bits(15.5 * d * jit[b]))
    elif qname == "Q6_K":
        for b in range(nb):
            pack("<H", buf, b * bsz + 208, f16_bits(d * jit[b]))
    else:
        raise ValueError(qname)
    return bytes(buf)


# --------------------------------------------------------------------------
# GGUF writer
# --------------------------------------------------------------------------
class Writer:
    def __init__(self, arch, rng, quant):
        self.arch = arch
        self.rng = rng
        self.quant = quant
        self.kv = []          # (key, type, value, elem_type)
        self.tensors = []     # (name, ne, qname, data)
        self.type_counts = {}
        self.add("general.architecture", KV_STR, arch)
        self.add("general.name", KV_STR, "synthetic-%s" % arch)
        self.add("general.alignment", KV_U32, ALIGN)

    # metadata -----------------------------------------------------------
    def add(self, key, t, v, et=None):
        self.kv.append((key, t, v, et))

    def u32(self, key, v):
        self.add(key, KV_U32, int(v))

    def f32(self, key, v):
        self.add(key, KV_F32, float(v))

    def arr(self, key, et, vals):
        self.add(key, KV_ARR, list(vals), et)

    # tensors ------------------------------------------------------------
    def pick_type(self, ne0, want):
        _, blk, _ = QTYPES[want]
        if ne0 % blk == 0:
            return want
        if ne0 % 32 == 0:
            return "Q8_0"
        return "F16"

    def mat(self, name, ne, std=None, qname=None):
        """A weight matrix (ne0 = input/row length); quantized per the sweep."""
        n = 1
        for x in ne:
            n *= x
        if std is None:
            std = 1.0 / math.sqrt(ne[0])
        q = self.pick_type(ne[0], qname or self.quant)
        self._t(name, ne, q, quant_bytes(self.rng, q, n, std))

    def vec(self, name, ne, centre=0.0, spread=0.1, values=None):
        """An F32 tensor (norm weight, bias, router, SSM vector)."""
        if isinstance(ne, int):
            ne = [ne]
        n = 1
        for x in ne:
            n *= x
        if values is None:
            values = self.rng.floats(n, spread, centre)
        assert len(values) == n
        self._t(name, ne, "F32", struct.pack("<%df" % n, *values))

    def _t(self, name, ne, q, data):
        self.tensors.append((name, list(ne), q, data))
        self.type_counts[q] = self.type_counts.get(q, 0) + 1

    # serialisation ------------------------------------------------------
    @staticmethod
    def _s(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _val(self, t, v, et):
        if t == KV_U32:
            return struct.pack("<I", v)
        if t == KV_I32:
            return struct.pack("<i", v)
        if t == KV_U64:
            return struct.pack("<Q", v)
        if t == KV_F32:
            return struct.pack("<f", v)
        if t == KV_BOOL:
            return struct.pack("<B", 1 if v else 0)
        if t == KV_STR:
            return self._s(v)
        if t == KV_ARR:
            out = [struct.pack("<IQ", et, len(v))]
            for x in v:
                out.append(self._val(et, x, None))
            return b"".join(out)
        raise ValueError(t)

    def write(self, path):
        head = [struct.pack("<IIQQ", GGUF_MAGIC, 3, len(self.tensors), len(self.kv))]
        for key, t, v, et in self.kv:
            head.append(self._s(key) + struct.pack("<I", t) + self._val(t, v, et))
        off = 0
        offs = []
        for name, ne, q, data in self.tensors:
            offs.append(off)
            off += len(data)
            off = (off + ALIGN - 1) // ALIGN * ALIGN
        for (name, ne, q, data), o in zip(self.tensors, offs):
            head.append(self._s(name) + struct.pack("<I", len(ne)) +
                        struct.pack("<%dQ" % len(ne), *ne) +
                        struct.pack("<IQ", QTYPES[q][0], o))
        hb = b"".join(head)
        pad = (-len(hb)) % ALIGN
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(hb)
            f.write(b"\0" * pad)
            pos = 0
            for (name, ne, q, data), o in zip(self.tensors, offs):
                if o > pos:
                    f.write(b"\0" * (o - pos))
                    pos = o
                f.write(data)
                pos += len(data)
        os.replace(tmp, path)


# --------------------------------------------------------------------------
# tokenizer: GPT-2 byte-level vocabulary (one token per byte, no merges used)
# --------------------------------------------------------------------------
N_SPECIAL = 2  # <|endoftext|> (eos), <|bos|>


def gpt2_byte_chars():
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    out = [None] * 256
    for b in keep:
        out[b] = chr(b)
    n = 0
    for b in range(256):
        if out[b] is None:
            out[b] = chr(256 + n)
            n += 1
    return out


def add_tokenizer(w, vocab, pre):
    assert vocab >= 256 + N_SPECIAL
    bc = gpt2_byte_chars()
    toks = bc + ["<|endoftext|>", "<|bos|>"]
    toks += ["<x%d>" % i for i in range(vocab - len(toks))]
    w.add("tokenizer.ggml.model", KV_STR, "gpt2")
    w.add("tokenizer.ggml.pre", KV_STR, pre)
    w.arr("tokenizer.ggml.tokens", KV_STR, toks)
    w.arr("tokenizer.ggml.token_type", KV_I32, [1] * 256 + [3, 3] + [1] * (vocab - 258))
    w.arr("tokenizer.ggml.merges", KV_STR, ["%s %s" % (bc[0], bc[1])])
    w.u32("tokenizer.ggml.eos_token_id", 256)
    w.u32("tokenizer.ggml.bos_token_id", 257)
    w.add("tokenizer.ggml.add_bos_token", KV_BOOL, False)


# --------------------------------------------------------------------------
# architectures
# --------------------------------------------------------------------------
def _head(w, A, L, E, F, H, KV, HD, ctx=4096, eps=1e-5, base=10000.0, rope_dim=None):
    w.u32(A + "block_count", L)
    w.u32(A + "context_length", ctx)
    w.u32(A + "embedding_length", E)
    if F:
        w.u32(A + "feed_forward_length", F)
    w.u32(A + "attention.head_count", H)
    if KV is not None:
        w.u32(A + "attention.head_count_kv", KV)
    w.u32(A + "attention.key_length", HD)
    w.u32(A + "attention.value_length", HD)
    w.f32(A + "attention.layer_norm_rms_epsilon", eps)
    w.f32(A + "rope.freq_base", base)
    w.u32(A + "rope.dimension_count", rope_dim or HD)


def _norm(w, name, n):
    w.vec(name, n, centre=1.0, spread=0.2)


def _ffn(w, p, E, F):
    w.mat(p + "ffn_gate.weight", [E, F])
    w.mat(p + "ffn_up.weight", [E, F])
    w.mat(p + "ffn_down.weight", [F, E])


def _embd(w, E, V, tied=False):
    # Tied output: keep logits O(4) (rms-normed h . row); else unit-scale rows.
    w.mat("token_embd.weight", [E, V], std=(4.0 / math.sqrt(E)) if tied else 1.0)
    _norm(w, "output_norm.weight", E)
    if not tied:
        w.mat("output.weight", [E, V], std=3.0 / math.sqrt(E))


def arch_llama(w, o):
    """Llama / Mistral: GQA attention, SwiGLU FFN, pairwise RoPE."""
    E, F, H, KV, HD, L, V = 512, 768, 4, 2, 128, o.layers or 2, o.vocab
    A = "llama."
    _head(w, A, L, E, F, H, KV, HD)
    w.u32(A + "vocab_size", V)
    add_tokenizer(w, V, "default")
    _embd(w, E, V)
    for l in range(L):
        p = "blk.%d." % l
        _norm(w, p + "attn_norm.weight", E)
        _norm(w, p + "ffn_norm.weight", E)
        w.mat(p + "attn_q.weight", [E, H * HD])
        w.mat(p + "attn_k.weight", [E, KV * HD])
        w.mat(p + "attn_v.weight", [E, KV * HD])
        w.mat(p + "attn_output.weight", [H * HD, E])
        _ffn(w, p, E, F)


def arch_qwen3(w, o):
    """Qwen3 dense: GQA with per-head Q/K RMSNorm, NEOX (half-split) RoPE."""
    E, F, H, KV, HD, L, V = 512, 768, 8, 2, 128, o.layers or 2, o.vocab
    A = "qwen3."
    _head(w, A, L, E, F, H, KV, HD, eps=1e-6, base=1e6)
    w.u32(A + "vocab_size", V)
    add_tokenizer(w, V, "qwen2")
    _embd(w, E, V)
    for l in range(L):
        p = "blk.%d." % l
        _norm(w, p + "attn_norm.weight", E)
        _norm(w, p + "ffn_norm.weight", E)
        w.mat(p + "attn_q.weight", [E, H * HD])
        w.mat(p + "attn_k.weight", [E, KV * HD])
        w.mat(p + "attn_v.weight", [E, KV * HD])
        w.mat(p + "attn_output.weight", [H * HD, E])
        _norm(w, p + "attn_q_norm.weight", HD)
        _norm(w, p + "attn_k_norm.weight", HD)
        _ffn(w, p, E, F)


def _qwen35(w, o, moe):
    """Qwen3.5/3.6: gated-delta-net SSM layers with a full-attention layer
    every 4th block (fused Q|gate, Q/K norm, partial NEOX RoPE); dense SwiGLU
    or routed MoE + gated shared expert."""
    E, H, KV, HD, L, V = 512, 4, 2, 256, o.layers or 4, o.vocab
    F = 768
    NE, FE = 8, 256
    NU = NE if o.moe_used < 0 else (o.moe_used or 2)
    DK, NK, NV, DV = 128, 2, 4, 128          # state size, k groups, v heads, v head dim
    INNER = NV * DV
    CONV = 2 * NK * DK + INNER
    A = ("qwen35moe." if moe else "qwen35.")
    _head(w, A, L, E, 0 if moe else F, H, KV, HD, eps=1e-6, base=1e7, rope_dim=64)
    w.arr(A + "rope.dimension_sections", KV_I32, [11, 11, 10, 0])
    w.u32(A + "ssm.conv_kernel", 4)
    w.u32(A + "ssm.state_size", DK)
    w.u32(A + "ssm.group_count", NK)
    w.u32(A + "ssm.time_step_rank", NV)
    w.u32(A + "ssm.inner_size", INNER)
    w.u32(A + "full_attention_interval", 4)
    w.u32(A + "vocab_size", V)
    if moe:
        w.u32(A + "expert_count", NE)
        w.u32(A + "expert_used_count", NU)
        w.u32(A + "expert_feed_forward_length", FE)
        w.u32(A + "expert_shared_feed_forward_length", FE)
    add_tokenizer(w, V, "qwen2")
    _embd(w, E, V)
    for l in range(L):
        p = "blk.%d." % l
        _norm(w, p + "attn_norm.weight", E)
        _norm(w, p + "post_attention_norm.weight", E)
        if l % 4 == 3:
            w.mat(p + "attn_q.weight", [E, 2 * H * HD])
            w.mat(p + "attn_k.weight", [E, KV * HD])
            w.mat(p + "attn_v.weight", [E, KV * HD])
            w.mat(p + "attn_output.weight", [H * HD, E])
            _norm(w, p + "attn_q_norm.weight", HD)
            _norm(w, p + "attn_k_norm.weight", HD)
        else:
            w.mat(p + "attn_qkv.weight", [E, CONV])
            w.mat(p + "attn_gate.weight", [E, INNER])
            w.vec(p + "ssm_conv1d.weight", [4, CONV], spread=0.5)
            w.vec(p + "ssm_a", NV, centre=-1.25, spread=0.75)
            w.vec(p + "ssm_dt.bias", NV, spread=0.5)
            w.vec(p + "ssm_alpha.weight", [E, NV], spread=1.0 / math.sqrt(E) * 1.7)
            w.vec(p + "ssm_beta.weight", [E, NV], spread=1.0 / math.sqrt(E) * 1.7)
            _norm(w, p + "ssm_norm.weight", DV)
            w.mat(p + "ssm_out.weight", [INNER, E])
        if moe:
            w.vec(p + "ffn_gate_inp.weight", [E, NE], spread=1.7 / math.sqrt(E))
            w.vec(p + "ffn_gate_inp_shexp.weight", E, spread=1.7 / math.sqrt(E))
            w.mat(p + "ffn_gate_exps.weight", [E, FE, NE])
            w.mat(p + "ffn_up_exps.weight", [E, FE, NE])
            w.mat(p + "ffn_down_exps.weight", [FE, E, NE])
            w.mat(p + "ffn_gate_shexp.weight", [E, FE])
            w.mat(p + "ffn_up_shexp.weight", [E, FE])
            w.mat(p + "ffn_down_shexp.weight", [FE, E])
        else:
            _ffn(w, p, E, F)


def arch_qwen35(w, o):
    """Qwen3.5/3.6 dense hybrid: GDN SSM layers + every 4th full attention."""
    _qwen35(w, o, moe=False)


def arch_qwen35moe(w, o):
    """Qwen3.5/3.6 MoE hybrid: as qwen35 with routed experts + shared expert."""
    _qwen35(w, o, moe=True)


def arch_glm4moe(w, o):
    """GLM-4.5 / Air: leading dense block, then sigmoid-routed MoE with
    selection bias and one shared expert; Q/K/V biases, partial NEOX RoPE."""
    E, F, H, KV, HD, L, V = 512, 768, 8, 2, 128, o.layers or 3, o.vocab
    NE, FE = 8, 256
    NU = NE if o.moe_used < 0 else (o.moe_used or 2)
    A = "glm4moe."
    _head(w, A, L, E, F, H, KV, HD, base=1e6, rope_dim=64)
    w.u32(A + "expert_count", NE)
    w.u32(A + "expert_used_count", NU)
    w.u32(A + "expert_feed_forward_length", FE)
    w.u32(A + "expert_shared_count", 1)
    w.u32(A + "leading_dense_block_count", 1)
    w.u32(A + "expert_gating_func", 2)
    w.f32(A + "expert_weights_scale", 1.0)
    w.add(A + "expert_weights_norm", KV_BOOL, True)
    w.u32(A + "nextn_predict_layers", 0)
    w.u32(A + "vocab_size", V)
    add_tokenizer(w, V, "glm4")
    _embd(w, E, V)
    for l in range(L):
        p = "blk.%d." % l
        _norm(w, p + "attn_norm.weight", E)
        _norm(w, p + "post_attention_norm.weight", E)
        w.mat(p + "attn_q.weight", [E, H * HD])
        w.mat(p + "attn_k.weight", [E, KV * HD])
        w.mat(p + "attn_v.weight", [E, KV * HD])
        w.vec(p + "attn_q.bias", H * HD, spread=0.2)
        w.vec(p + "attn_k.bias", KV * HD, spread=0.2)
        w.vec(p + "attn_v.bias", KV * HD, spread=0.2)
        w.mat(p + "attn_output.weight", [H * HD, E])
        if l < 1:
            _ffn(w, p, E, F)
        else:
            w.vec(p + "ffn_gate_inp.weight", [E, NE], spread=1.7 / math.sqrt(E))
            w.vec(p + "exp_probs_b.bias", NE, spread=0.1)
            w.mat(p + "ffn_gate_exps.weight", [E, FE, NE])
            w.mat(p + "ffn_up_exps.weight", [E, FE, NE])
            w.mat(p + "ffn_down_exps.weight", [FE, E, NE])
            w.mat(p + "ffn_gate_shexp.weight", [E, FE])
            w.mat(p + "ffn_up_shexp.weight", [E, FE])
            w.mat(p + "ffn_down_shexp.weight", [FE, E])


def _gemma4(w, o, moe):
    """Gemma 4: sliding-window layers (small head dim) interleaved with global
    layers (large head dim, proportional RoPE via rope_freqs), per-layer KV
    head counts, sandwich norms, layer output scale, tied embeddings, logit
    softcap; the MoE variant adds a routed expert FFN next to the dense one."""
    E, F, H, L, V = 512, 768, 4, o.layers or 4, o.vocab
    HDS, HDF = 256, 512   # the head dims of the released models (GPU kernels are built for these)
    NE, FE = 8, 256
    NU = NE if o.moe_used < 0 else (o.moe_used or 2)
    SWA = o.swa
    pattern = [(l % 4) != 3 for l in range(L)]
    kv = [2 if s else 1 for s in pattern]
    A = "gemma4."
    w.u32(A + "block_count", L)
    w.u32(A + "context_length", 8192)
    w.u32(A + "embedding_length", E)
    w.u32(A + "feed_forward_length", F)
    w.u32(A + "attention.head_count", H)
    w.arr(A + "attention.head_count_kv", KV_I32, kv)
    w.f32(A + "rope.freq_base", 1e6)
    w.f32(A + "rope.freq_base_swa", 1e4)
    w.f32(A + "attention.layer_norm_rms_epsilon", 1e-6)
    w.u32(A + "attention.key_length", HDF)
    w.u32(A + "attention.value_length", HDF)
    w.u32(A + "attention.key_length_swa", HDS)
    w.u32(A + "attention.value_length_swa", HDS)
    w.u32(A + "rope.dimension_count", HDF)
    w.u32(A + "rope.dimension_count_swa", HDS)
    w.f32(A + "final_logit_softcapping", 30.0)
    w.u32(A + "attention.sliding_window", SWA)
    w.u32(A + "attention.shared_kv_layers", 0)
    w.u32(A + "embedding_length_per_layer_input", 0)
    w.arr(A + "attention.sliding_window_pattern", KV_BOOL, pattern)
    if moe:
        w.u32(A + "expert_count", NE)
        w.u32(A + "expert_used_count", NU)
        w.u32(A + "expert_feed_forward_length", FE)
    add_tokenizer(w, V, "default")
    _embd(w, E, V, tied=True)
    # proportional RoPE: the first quarter of the global pairs rotate
    nf = HDF // 2
    w.vec("rope_freqs.weight", nf, values=[1.0 if i < nf // 4 else 1e30 for i in range(nf)])
    for l in range(L):
        p = "blk.%d." % l
        hd = HDS if pattern[l] else HDF
        _norm(w, p + "attn_norm.weight", E)
        w.mat(p + "attn_q.weight", [E, H * hd])
        w.mat(p + "attn_k.weight", [E, kv[l] * hd])
        w.mat(p + "attn_v.weight", [E, kv[l] * hd])
        w.mat(p + "attn_output.weight", [H * hd, E])
        _norm(w, p + "attn_q_norm.weight", hd)
        _norm(w, p + "attn_k_norm.weight", hd)
        _norm(w, p + "post_attention_norm.weight", E)
        _norm(w, p + "ffn_norm.weight", E)
        _ffn(w, p, E, F)
        _norm(w, p + "post_ffw_norm.weight", E)
        w.vec(p + "layer_output_scale.weight", 1, centre=0.8, spread=0.1)
        if moe:
            w.vec(p + "ffn_gate_inp.weight", [E, NE], spread=1.7 / math.sqrt(E))
            _norm(w, p + "ffn_gate_inp.scale", E)
            w.mat(p + "ffn_gate_up_exps.weight", [E, 2 * FE, NE])
            w.mat(p + "ffn_down_exps.weight", [FE, E, NE])
            _norm(w, p + "ffn_down_exps.scale", NE)
            _norm(w, p + "pre_ffw_norm_2.weight", E)
            _norm(w, p + "post_ffw_norm_1.weight", E)
            _norm(w, p + "post_ffw_norm_2.weight", E)


def arch_gemma4(w, o):
    """Gemma 4 dense: SWA + global layers, proportional RoPE, softcap."""
    _gemma4(w, o, moe=False)


def arch_gemma4moe(w, o):
    """Gemma 4 MoE: as gemma4 plus routed experts (fused gate|up)."""
    _gemma4(w, o, moe=True)


def arch_muse_glimmer(w, o):
    """Muse Glimmer 1.5: dense SwiGLU, SWA/global GQA pattern, Q/K norm,
    sigmoid attention output gate, sandwich norms, logit scale + softcap."""
    E, F, H, KV, HD, L, V = 512, 768, 4, 2, 128, o.layers or 4, o.vocab
    A = "muse-glimmer."
    _head(w, A, L, E, F, H, KV, HD, base=5e5)
    w.f32(A + "rope.freq_base_swa", 5e5)
    w.f32(A + "final_logit_softcapping", 20.0)
    w.f32(A + "logit_scale", 0.5)
    w.u32(A + "attention.sliding_window", o.swa)
    w.arr(A + "attention.sliding_window_pattern", KV_BOOL, [(l % 4) != 3 for l in range(L)])
    w.u32(A + "vocab_size", V)
    add_tokenizer(w, V, "default")
    _embd(w, E, V)
    for l in range(L):
        p = "blk.%d." % l
        w.mat(p + "attn_q.weight", [E, H * HD])
        w.mat(p + "attn_k.weight", [E, KV * HD])
        w.mat(p + "attn_v.weight", [E, KV * HD])
        w.mat(p + "attn_gate.weight", [E, H * HD])
        w.mat(p + "attn_output.weight", [H * HD, E])
        _ffn(w, p, E, F)
        _norm(w, p + "attn_norm.weight", E)
        _norm(w, p + "ffn_norm.weight", E)
        _norm(w, p + "post_attention_norm.weight", E)
        _norm(w, p + "post_ffw_norm.weight", E)
        _norm(w, p + "attn_q_norm.weight", HD)
        _norm(w, p + "attn_k_norm.weight", HD)


def arch_glm5next(w, o):
    """GLM-5.3-Flash (glm5next): KDA linear-attention layers and MLA layers
    with a sparse indexer, hyper-connections, leading dense FFN blocks, then
    sigmoid-routed MoE; last block is the NextN (MTP) layer. Layout as in
    tools/mk_glm5_tiny.py."""
    E, NH, KDA, L, V = 256, 4, 128, o.layers or 6, o.vocab
    DI = NH * KDA
    QL, KVL, MHD = 64, 128, 64
    INH, IDIM, ITOPK, KPOOL, HC = 4, 32, 8, 4, 4
    NE, FE, FD, NDL = 16, E, 2 * E, 3
    NU = NE if o.moe_used < 0 else (o.moe_used or 4)

    def is_mla(il):
        return il % 4 == 3 or il == L - 1

    A = "glm5next."
    w.u32(A + "block_count", L)
    w.u32(A + "context_length", 4096)
    w.u32(A + "embedding_length", E)
    w.u32(A + "feed_forward_length", FD)
    w.u32(A + "attention.head_count", NH)
    w.f32(A + "attention.layer_norm_rms_epsilon", 1e-5)
    w.u32(A + "expert_count", NE)
    w.u32(A + "expert_used_count", NU)
    w.u32(A + "expert_gating_func", 2)
    w.u32(A + "vocab_size", V)
    w.arr(A + "attention.head_count_kv", KV_U32, [1 if is_mla(i) else 0 for i in range(L)])
    w.u32(A + "attention.q_lora_rank", QL)
    w.u32(A + "attention.kv_lora_rank", KVL)
    w.u32(A + "rope.dimension_count", 0)
    w.u32(A + "attention.key_length", DI)
    w.u32(A + "attention.value_length", DI)
    w.u32(A + "attention.key_length_mla", MHD)
    w.u32(A + "attention.value_length_mla", MHD)
    w.f32(A + "attention.layer_norm_epsilon", 1e-6)
    w.u32(A + "ssm.conv_kernel", 4)
    w.u32(A + "kda.head_dim", KDA)
    w.f32(A + "kda.gate_lower_bound", -5.0)
    w.u32(A + "attention.indexer.head_count", INH)
    w.u32(A + "attention.indexer.key_length", IDIM)
    w.u32(A + "attention.indexer.top_k", ITOPK)
    w.u32(A + "attention.indexer.kpool", KPOOL)
    w.u32(A + "hyper_connection.count", HC)
    w.u32(A + "hyper_connection.sinkhorn_iterations", 20)
    w.f32(A + "hyper_connection.epsilon", 1e-6)
    w.u32(A + "expert_feed_forward_length", FE)
    w.u32(A + "expert_shared_feed_forward_length", FE)
    w.u32(A + "expert_shared_count", 1)
    w.u32(A + "leading_dense_block_count", NDL)
    w.f32(A + "expert_weights_scale", 2.5)
    w.add(A + "expert_weights_norm", KV_BOOL, True)
    w.arr(A + "swiglu_clamp_exp", KV_F32, [10.0] * L)
    w.arr(A + "swiglu_clamp_shexp", KV_F32, [10.0] * L)
    w.u32(A + "nextn_predict_layers", 1)
    add_tokenizer(w, V, "glm4")
    _embd(w, E, V)
    mix = (2 + HC) * HC
    for il in range(L):
        p = "blk.%d." % il
        nextn = il == L - 1
        if not nextn:
            for k in ("attn", "ffn"):
                w.vec(p + "hc_%s_fn.weight" % k, [E * HC, mix], spread=0.05)
                w.vec(p + "hc_%s_base.weight" % k, mix, spread=0.0)
                w.vec(p + "hc_%s_scale.weight" % k, 3, centre=1.0, spread=0.0)
        _norm(w, p + "attn_norm.weight", E)
        _norm(w, p + "ffn_norm.weight", E)
        if is_mla(il):
            w.mat(p + "attn_q_a.weight", [E, QL])
            _norm(w, p + "attn_q_a_norm.weight", QL)
            w.mat(p + "attn_q_b.weight", [QL, NH * MHD])
            w.mat(p + "attn_kv_a_mqa.weight", [E, KVL])
            _norm(w, p + "attn_kv_a_norm.weight", KVL)
            w.mat(p + "attn_k_b.weight", [MHD, KVL, NH])
            w.mat(p + "attn_v_b.weight", [KVL, MHD, NH])
            w.mat(p + "attn_output.weight", [NH * MHD, E])
            _norm(w, p + "indexer.k_norm.weight", IDIM)
            w.vec(p + "indexer.k_norm.bias", IDIM, spread=0.0)
            w.vec(p + "indexer.proj.weight", [E, INH], spread=0.05)
            w.vec(p + "indexer.attn_k.weight", [E, IDIM], spread=0.05)
            w.vec(p + "indexer.attn_q_b.weight", [QL, INH * IDIM], spread=0.05)
            w.vec(p + "indexer_compressor_gate.weight", [E, IDIM], spread=0.05)
            w.vec(p + "indexer_compressor_ape.weight", [IDIM, KPOOL], spread=0.0)
        else:
            w.mat(p + "attn_q.weight", [E, DI])
            w.mat(p + "attn_k.weight", [E, DI])
            w.mat(p + "attn_v.weight", [E, DI])
            for k in ("q", "k", "v"):
                w.vec(p + "ssm_conv1d_%s.weight" % k, [4, 1, DI], spread=0.1)
            w.vec(p + "ssm_f_a.weight", [E, KDA], spread=0.05)
            w.vec(p + "ssm_f_b.weight", [KDA, DI], spread=0.05)
            w.vec(p + "ssm_g_a.weight", [E, KDA], spread=0.05)
            w.vec(p + "ssm_g_b.weight", [KDA, DI], spread=0.05)
            w.vec(p + "ssm_beta.weight", [E, NH], spread=0.05)
            w.vec(p + "ssm_a", NH, centre=-1.0, spread=1.0)
            w.vec(p + "ssm_dt.bias", DI, spread=0.0)
            _norm(w, p + "ssm_norm.weight", KDA)
            w.mat(p + "attn_output.weight", [DI, E])
        if nextn:
            w.mat(p + "nextn.eh_proj.weight", [2 * E, E])
            for k in ("enorm", "hnorm", "shared_head_norm"):
                _norm(w, p + "nextn.%s.weight" % k, E)
        if il < NDL:
            _ffn(w, p, E, FD)
        else:
            w.vec(p + "ffn_gate_inp.weight", [E, NE], spread=0.01)
            w.vec(p + "exp_probs_b.bias", NE, spread=0.0)
            w.mat(p + "ffn_gate_exps.weight", [E, FE, NE])
            w.mat(p + "ffn_up_exps.weight", [E, FE, NE])
            w.mat(p + "ffn_down_exps.weight", [FE, E, NE])
            w.mat(p + "ffn_gate_shexp.weight", [E, FE])
            w.mat(p + "ffn_up_shexp.weight", [E, FE])
            w.mat(p + "ffn_down_shexp.weight", [FE, E])


# name: (builder, gguf general.architecture)
ARCHS = {
    "llama":        (arch_llama, "llama"),
    "qwen3":        (arch_qwen3, "qwen3"),
    "qwen35":       (arch_qwen35, "qwen35"),
    "qwen35moe":    (arch_qwen35moe, "qwen35moe"),
    "glm4moe":      (arch_glm4moe, "glm4moe"),
    "gemma4":       (arch_gemma4, "gemma4"),
    "gemma4moe":    (arch_gemma4moe, "gemma4"),
    "muse-glimmer": (arch_muse_glimmer, "muse-glimmer"),
    "glm5next":     (arch_glm5next, "glm5next"),
}


class Opts:
    def __init__(self, layers=0, vocab=512, swa=32, moe_used=0):
        self.layers, self.vocab, self.swa, self.moe_used = layers, vocab, swa, moe_used


def build(arch, quant, seed, path, layers=0, vocab=512, swa=32, moe_used=0):
    """Write one synthetic GGUF; return a small description dict."""
    fn, gguf_arch = ARCHS[arch]
    if quant not in QTYPES:
        raise ValueError("unknown quant type %s" % quant)
    # Fold arch and quant into the seed so every cell gets its own weights.
    mix = seed * 1000003 + sum(map(ord, arch)) * 131 + sum(map(ord, quant))
    w = Writer(gguf_arch, Rng(mix), quant)
    o = Opts(layers, vocab, swa, moe_used)
    fn(w, o)
    w.write(path)
    return {"arch": arch, "gguf_arch": gguf_arch, "quant": quant, "seed": seed,
            "vocab": vocab, "tensors": len(w.tensors), "types": dict(w.type_counts),
            "bytes": os.path.getsize(path)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="llama", help="one of: " + ", ".join(ARCHS))
    ap.add_argument("--quant", default="Q8_0", help="one of: " + ", ".join(SWEEP_QUANTS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layers", type=int, default=0, help="block count (0: per-arch default)")
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--swa", type=int, default=32, help="sliding window for SWA archs")
    ap.add_argument("--moe-used", type=int, default=0,
                    help="experts used per token: 0 per-arch top-k default (2 of 8, 4 of 16), "
                         "-1 all experts (no top-k routing discontinuity)")
    ap.add_argument("-o", "--output")
    ap.add_argument("--list", action="store_true", help="list archs and quant types")
    a = ap.parse_args()
    if a.list:
        for k, (fn, ga) in ARCHS.items():
            print("%-13s %-13s %s" % (k, ga, (fn.__doc__ or "").strip().splitlines()[0]))
        print("quant types: " + " ".join(SWEEP_QUANTS))
        return 0
    if not a.output:
        ap.error("-o is required")
    if a.arch not in ARCHS:
        ap.error("unknown arch %s" % a.arch)
    info = build(a.arch, a.quant, a.seed, a.output, a.layers, a.vocab, a.swa, a.moe_used)
    print("wrote %s: %s" % (a.output, info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
