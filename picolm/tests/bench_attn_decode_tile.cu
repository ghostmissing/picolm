/* bench_attn_decode_tile: decode attention, one layer, head to head on the same KV cache:
 *   cur   the path attn_decode_dispatch took before the 16-key tile kernel: the warp launcher
 *         (which runs the 32-key F16/Q8_0 tile kernel when a split has >= 64 keys) for KV types
 *         0..2, else the generic split kernel
 *   t16   picolm_gpu_attention_decode_tile_launch (backend_gpu_attn_decode_tile.cuh), 128 keys per split (BENCH_TK=<n>)
 *   ref   the generic split kernel, 64 keys per split (accuracy reference)
 * Each is followed by the merge kernel; times are the median of reps (split + merge, us).
 *
 *   make bench-attn-decode-tile
 *   ./bench_attn_decode_tile <n_heads> <n_kv> <head_dim> <ctx> <kt> <vt> [reps]
 *   kt/vt: 0=F16 1=Q8_0 2=Q4_0 3=TQ3 4=TQ4 (random payload, valid block scales) */
#include "backend_gpu_kernels.cuh"
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <vector>

static uint64_t rs = 88172645463325252ULL;
static unsigned rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (unsigned)(rs >> 16); }
static float frnd(void) { return ((int)(rnd() % 20001) - 10000) / 10000.f; }
static int blk_bytes(int t) { return t == 0 ? 64 : t == 1 ? 34 : t == 2 ? 18 : t == 3 ? 14 : 18; }   /* per 32 values */

static void fill(uint8_t *p, size_t nblocks, int t) {
    const int bb = blk_bytes(t);
    for (size_t b = 0; b < nblocks; b++, p += bb) {
        if (t == 0) { for (int j = 0; j < 32; j++) { __half h = __float2half(frnd() * 3.f); memcpy(p + 2 * j, &h, 2); } continue; }
        __half sc = __float2half(0.004f + 0.02f * (rnd() % 1000) / 1000.f); memcpy(p, &sc, 2);
        for (int j = 2; j < bb; j++) p[j] = (uint8_t)rnd();
    }
}

enum { CUR, T16, REF };

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s n_heads n_kv head_dim ctx kt vt [reps]\n", argv[0]); return 2; }
    const int H = atoi(argv[1]), KV = atoi(argv[2]), D = atoi(argv[3]), ctx = atoi(argv[4]), kt = atoi(argv[5]), vt = atoi(argv[6]);
    const int reps = argc > 7 ? atoi(argv[7]) : 50;
    const int G = H / KV, pos = ctx - 1, max_seq = ctx, total = ctx;
    const size_t khs = (size_t)D / 32 * blk_bytes(kt), vhs = (size_t)D / 32 * blk_bytes(vt);
    const size_t kps = khs * KV, vps = vhs * KV, kb = kps * max_seq, vb = vps * max_seq;
    std::vector<uint8_t> hk(kb), hv(vb);
    fill(hk.data(), kb / blk_bytes(kt), kt); fill(hv.data(), vb / blk_bytes(vt), vt);
    std::vector<float> hq((size_t)H * D); for (auto &x : hq) x = frnd() * 2.f;
    uint16_t *dk, *dv; float *dq, *dy, *part;
    cudaMalloc(&dk, kb); cudaMalloc(&dv, vb); cudaMalloc(&dq, hq.size() * 4); cudaMalloc(&dy, hq.size() * 4);
    cudaMalloc(&part, (size_t)H * 512 * (D + 2) * 4);
    cudaMemcpy(dk, hk.data(), kb, cudaMemcpyHostToDevice); cudaMemcpy(dv, hv.data(), vb, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
    const int warp_ok = kt <= 2 && vt <= 2 && (D == 64 || D == 128 || D == 256) && (G <= 8 || (G <= 16 && D <= 128));
    std::vector<float> out[3];
    double us[3] = {0, 0, 0};
    const char *used[3] = {"", "t16", "ref"};
    for (int which = 0; which < 3; which++) {
        int ns, use_warp = which == CUR && warp_ok;
        if (which == T16) { const char *e = getenv("BENCH_TK"); const int tk = e ? atoi(e) : 128; ns = (total + tk - 1) / tk; }
        else if (use_warp) { int eff = KV * (G > 12 ? 2 : 1); ns = (384 + eff - 1) / eff; if (ns > (total + 15) / 16) ns = (total + 15) / 16; }
        else ns = (total + 63) / 64;
        if (ns > 512) ns = 512; if (ns < 2) ns = 2;
        const int chunk = (total + ns - 1) / ns;
        if (which == CUR) used[CUR] = use_warp ? ((kt == vt && kt <= 1 && chunk >= 64) ? "tile32" : "warp") : "split";
        float *pm = part, *psum = pm + (size_t)H * ns, *pacc = psum + (size_t)H * ns;
        const size_t sh = 2 * D * 2 + 256 * 4 + (size_t)G * D * 4 + G * 8 + 8, msh = (size_t)G * 2 * 4 + (size_t)G * 512 * 4;
        std::vector<float> t(reps);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (int r = -3; r < reps; r++) {
            cudaEventRecord(a);
            int ok = 1;
            if (which == T16)
                ok = picolm_gpu_attention_decode_tile_launch(dim3(KV, ns), 0, pm, psum, pacc, dq, dk, dv, 0, pos, H, KV, D, max_seq,
                        kps, khs, vhs, ns, chunk, 0, kt, 0, pos + 1, ns, 0, vps, vt);
            else if (use_warp)
                ok = picolm_gpu_attention_decode_warp_launch(dim3(KV, ns), 0, pm, psum, pacc, dq, dk, dv, 0, pos, H, KV, D, max_seq,
                        kps, khs, vhs, ns, chunk, 0, kt, 0, pos + 1, ns, 0, vps, vt);
            else
                picolm_gpu_attention_decode_split_kernel<<<dim3(KV, ns), 256, (unsigned)sh>>>(pm, psum, pacc, dq, dk, dv, 0, pos, H, KV, D,
                        max_seq, kps, khs, vhs, ns, chunk, 0, kt, 0, pos + 1, ns, 0, vps, vt);
            if (!ok) { printf("SKIP %s: launcher refused the shape\n", which == T16 ? "t16" : "cur"); return 3; }
            picolm_gpu_attention_decode_merge_kernel<<<dim3(KV, G), 128, (unsigned)msh>>>(dy, pm, psum, pacc, H, KV, D, ns);
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 0) t[r] = ms;
        }
        cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(e)); return 1; }
        std::sort(t.begin(), t.end()); us[which] = t[reps / 2] * 1000.0;
        out[which].resize(hq.size()); cudaMemcpy(out[which].data(), dy, hq.size() * 4, cudaMemcpyDeviceToHost);
    }
    double e[2] = {0, 0}, mx = 0;
    for (size_t i = 0; i < hq.size(); i++) {
        mx = fmax(mx, fabs(out[REF][i]));
        for (int w = 0; w < 2; w++) e[w] = fmax(e[w], fabs(out[w][i] - out[REF][i]));
    }
    const double gb = (double)(kb + vb) / 1e9;
    printf("H=%d KV=%d G=%d D=%d ctx=%d kt=%d vt=%d | cur(%s) %.1f us %.0f GB/s | t16 %.1f us %.0f GB/s | t16/cur %.2fx | ref %.1f us | maxerr cur %.1e t16 %.1e (|y|max %.2f)%s\n",
           H, KV, G, D, ctx, kt, vt, used[CUR], us[CUR], gb / (us[CUR] * 1e-6), us[T16], gb / (us[T16] * 1e-6), us[CUR] / us[T16], us[REF],
           e[0], e[1], mx, (e[0] > 1e-3 * fmax(1, mx) || e[1] > 1e-3 * fmax(1, mx)) ? "  MISMATCH" : "");
    return 0;
}
