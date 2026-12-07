// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Directed stress test of the inter-group L1 path (remote-group requests, RG_BURST_EN bursts).
// Every core writes one 1 KiB slice and verifies another one written by a different core, so
// most accesses cross groups. Covered, each phase separated by fence + barrier:
//   P1  unit-stride vector store       (full 4-lane bursts)
//   P2  misaligned, odd-length vector  (partial bursts / singles at both ends)
//   P3  strided vector store           (singles, holes in the lane mask)
//   P4  strided vector load            (verification through the vector read path)
//   P5  scalar read-modify-write       (Snitch path, same port as AMOs)
//   P6  amoadd.w + LR/SC on counters spread over all groups
//   P7  vector store -> load of the same words without a fence (per-lane ordering)
//   P8  bank offset 14: every slice in a few controllers (hot spot, remote vs. local fairness)
//   P9  partial partition (2 private / 2 shared controllers per tile)
// At bank offset 6 one slice covers exactly one group: lines rotate over the banks, then the
// tiles, then the groups. Returns the number of mismatches seen by all cores (0 = pass).

#include <l1cache.h>
#include <snrt.h>
#include <stdint.h>
#include "printf.h"

#define SLICE_WORDS  256u
#define MAX_CORES    256u
#define NCNT         64u
#define AMO_ROUNDS   4u
#define NLRSC        8u
#define MAX_REPORTS  4u

static uint32_t buf[MAX_CORES * SLICE_WORDS] __attribute__((section(".dram")))
    __attribute__((aligned(16384)));
static uint32_t stg[MAX_CORES * SLICE_WORDS] __attribute__((section(".dram")))
    __attribute__((aligned(16384)));
static uint32_t chk[MAX_CORES * SLICE_WORDS] __attribute__((section(".dram")))
    __attribute__((aligned(16384)));
static uint32_t cnt[NCNT * 16] __attribute__((section(".dram")))
    __attribute__((aligned(4096)));
static uint32_t err_total __attribute__((section(".dram")));

static inline uint32_t pat(uint32_t s, uint32_t i, uint32_t ph) {
  return 0x5A5A5A5Au ^ (s << 20) ^ (i << 6) ^ (ph * 0x9E3779B1u);
}

// Expected word i of slice s after the main sequence (P1..P5, P7).
static uint32_t expect(uint32_t s, uint32_t i, uint32_t upto) {
  uint32_t v = pat(s, i, 1);
  if (upto >= 2 && i >= 1 && i < 204) v = pat(s, i, 2);
  if (upto >= 3 && (i % 3) == 2 && i < 242) v = pat(s, i, 3);
  if (upto >= 5 && (i % 4) == 0) v ^= 0xFFFF0000u;
  if (upto >= 7 && i >= 64 && i < 192) v = pat(s, i, 7);
  return v;
}

static inline void sync_all(void) {
  asm volatile("fence" ::: "memory");
  snrt_cluster_hw_barrier();
}

static inline void phase(uint32_t cid, const char *name) {
  if (cid == 0) printf("[rg-stress] %s\n", name);
}

static void vcopy(uint32_t *dst, const uint32_t *src, uint32_t n) {
  while (n) {
    uint32_t vl;
    asm volatile("vsetvli %0, %1, e32, m8, ta, ma" : "=r"(vl) : "r"(n));
    asm volatile("vle32.v v0, (%0)" ::"r"(src) : "memory");
    asm volatile("vse32.v v0, (%0)" ::"r"(dst) : "memory");
    src += vl;
    dst += vl;
    n -= vl;
  }
}

// dst[e * stride_w] = src[e]
static void vscatter(uint32_t *dst, uint32_t stride_w, const uint32_t *src, uint32_t n) {
  while (n) {
    uint32_t vl;
    asm volatile("vsetvli %0, %1, e32, m8, ta, ma" : "=r"(vl) : "r"(n));
    asm volatile("vle32.v v0, (%0)" ::"r"(src) : "memory");
    asm volatile("vsse32.v v0, (%0), %1" ::"r"(dst), "r"(stride_w * 4) : "memory");
    src += vl;
    dst += vl * stride_w;
    n -= vl;
  }
}

// dst[e] = src[e * stride_w]
static void vgather(uint32_t *dst, const uint32_t *src, uint32_t stride_w, uint32_t n) {
  while (n) {
    uint32_t vl;
    asm volatile("vsetvli %0, %1, e32, m8, ta, ma" : "=r"(vl) : "r"(n));
    asm volatile("vlse32.v v0, (%0), %1" ::"r"(src), "r"(stride_w * 4) : "memory");
    asm volatile("vse32.v v0, (%0)" ::"r"(dst) : "memory");
    src += vl * stride_w;
    dst += vl;
    n -= vl;
  }
}

// Eight independent loads issued back to back into distinct registers (Snitch keeps them all in
// flight), so a remote read-back costs one NoC round trip per eight words instead of one per word.
#define LOAD8_OFS(v, p, o0, o1, o2, o3, o4, o5, o6, o7)                                  \
  do {                                                                                   \
    uint32_t r0_, r1_, r2_, r3_, r4_, r5_, r6_, r7_;                                     \
    asm volatile("lw %0, " #o0 "(%8)\n\tlw %1, " #o1 "(%8)\n\tlw %2, " #o2 "(%8)\n\t"     \
                 "lw %3, " #o3 "(%8)\n\tlw %4, " #o4 "(%8)\n\tlw %5, " #o5 "(%8)\n\t"     \
                 "lw %6, " #o6 "(%8)\n\tlw %7, " #o7 "(%8)"                               \
                 : "=&r"(r0_), "=&r"(r1_), "=&r"(r2_), "=&r"(r3_),                       \
                   "=&r"(r4_), "=&r"(r5_), "=&r"(r6_), "=&r"(r7_)                        \
                 : "r"(p)                                                                \
                 : "memory");                                                            \
    (v)[0] = r0_; (v)[1] = r1_; (v)[2] = r2_; (v)[3] = r3_;                              \
    (v)[4] = r4_; (v)[5] = r5_; (v)[6] = r6_; (v)[7] = r7_;                              \
  } while (0)
// Word strides 1, 4 and 16.
#define LOAD8_W1(v, p)  LOAD8_OFS(v, p, 0, 4, 8, 12, 16, 20, 24, 28)
#define LOAD8_W4(v, p)  LOAD8_OFS(v, p, 0, 16, 32, 48, 64, 80, 96, 112)
#define LOAD8_W16(v, p) LOAD8_OFS(v, p, 0, 64, 128, 192, 256, 320, 384, 448)

static uint32_t report(const char *what, uint32_t cid, uint32_t s, uint32_t i, uint32_t got,
                       uint32_t exp, uint32_t errs) {
  if (errs < MAX_REPORTS)
    printf("[rg-stress] %s C%d slice %d word %d: got %08x exp %08x\n", what, cid, s, i, got, exp);
  return errs + 1;
}

// Scalar and vector read-back of slice s.
static uint32_t verify_slice(const char *what, uint32_t cid, uint32_t s, uint32_t upto,
                             uint32_t ph_fill) {
  uint32_t errs = 0, v[8];
  volatile uint32_t *sl = &buf[s * SLICE_WORDS];
  uint32_t *ck = &chk[cid * SLICE_WORDS];
  for (uint32_t i = 0; i < SLICE_WORDS; i += 8) {
    LOAD8_W1(v, &sl[i]);
    for (uint32_t k = 0; k < 8; k++) {
      uint32_t exp = ph_fill ? pat(s, i + k, ph_fill) : expect(s, i + k, upto);
      if (v[k] != exp) errs = report(what, cid, s, i + k, v[k], exp, errs);
    }
  }
  vcopy(ck, (const uint32_t *)sl, SLICE_WORDS);
  asm volatile("fence" ::: "memory");
  for (uint32_t i = 0; i < SLICE_WORDS; i += 8) {
    LOAD8_W1(v, &ck[i]);
    for (uint32_t k = 0; k < 8; k++) {
      uint32_t exp = ph_fill ? pat(s, i + k, ph_fill) : expect(s, i + k, upto);
      if (v[k] != exp) errs = report(what, cid, s, i + k, v[k], exp, errs);
    }
  }
  return errs;
}

// Unit-stride fill of slice s with phase ph through the vector path.
static void fill_slice(uint32_t cid, uint32_t s, uint32_t ph) {
  uint32_t *st = &stg[cid * SLICE_WORDS];
  for (uint32_t i = 0; i < SLICE_WORDS; i++) st[i] = pat(s, i, ph);
  asm volatile("fence" ::: "memory");
  vcopy(&buf[s * SLICE_WORDS], st, SLICE_WORDS);
}

int main() {
  const uint32_t cid = snrt_cluster_core_idx();
  const uint32_t ncores = snrt_cluster_core_num();
  // Written / verified slices: two permutations of the cores (ncores is a power of two).
  const uint32_t ws = (cid * 5u + 1u) % ncores;
  const uint32_t vs = (cid * 7u + 3u) % ncores;
  uint32_t *st = &stg[cid * SLICE_WORDS];
  uint32_t *slw = &buf[ws * SLICE_WORDS];
  uint32_t errs = 0;

  if (cid == 0) {
    err_total = 0;
    for (uint32_t k = 0; k < NCNT * 16; k++) cnt[k] = 0;
    printf("[rg-stress] %d cores\n", ncores);
  }
  // Line interleaving: one slice per group, all four lanes of a block on one controller.
  l1d_xbar_config(6);
  sync_all();

  phase(cid, "P1 full bursts");
  // P1: full bursts
  fill_slice(cid, ws, 1);
  sync_all();
  errs += verify_slice("P1", cid, vs, 1, 0);
  sync_all();

  phase(cid, "P2 misaligned");
  // P2: misaligned start, odd length (partial bursts at both ends)
  for (uint32_t i = 1; i < 204; i++) st[i] = pat(ws, i, 2);
  asm volatile("fence" ::: "memory");
  vcopy(slw + 1, st + 1, 203);
  sync_all();
  errs += verify_slice("P2", cid, vs, 2, 0);
  sync_all();

  phase(cid, "P3 strided store");
  // P3: strided store, every third word from word 2 (lane masks with holes / singles)
  for (uint32_t e = 0; e < 80; e++) st[e] = pat(ws, 3 * e + 2, 3);
  asm volatile("fence" ::: "memory");
  vscatter(slw + 2, 3, st, 80);
  sync_all();
  errs += verify_slice("P3", cid, vs, 3, 0);

  // P4: strided load of the odd words of the verified slice
  {
    uint32_t *ck = &chk[cid * SLICE_WORDS];
    vgather(ck, &buf[vs * SLICE_WORDS + 1], 2, 127);
    asm volatile("fence" ::: "memory");
    for (uint32_t e = 0; e < 127; e += 8) {
      uint32_t v[8];
      LOAD8_W1(v, &ck[e]);
      for (uint32_t k = 0; k < 8 && e + k < 127; k++) {
        uint32_t exp = expect(vs, 2 * (e + k) + 1, 3);
        if (v[k] != exp) errs = report("P4", cid, vs, 2 * (e + k) + 1, v[k], exp, errs);
      }
    }
  }
  sync_all();

  phase(cid, "P5 scalar rmw");
  // P5: scalar read-modify-write of the own slice
  {
    volatile uint32_t *w = slw;
    for (uint32_t i = 0; i < SLICE_WORDS; i += 32) {
      uint32_t v[8];
      LOAD8_W4(v, &w[i]);
      for (uint32_t k = 0; k < 8; k++) w[i + 4 * k] = v[k] ^ 0xFFFF0000u;
    }
  }
  sync_all();
  errs += verify_slice("P5", cid, vs, 5, 0);
  sync_all();

  phase(cid, "P6 atomics");
  // P6: atomics on counters spread over all groups
  for (uint32_t r = 0; r < AMO_ROUNDS; r++) {
    for (uint32_t k = 0; k < NCNT; k++) {
      uint32_t kk = (k + cid) % NCNT;
      __atomic_fetch_add(&cnt[kk * 16], 1u, __ATOMIC_RELAXED);
    }
  }
  for (uint32_t k = 0; k < NLRSC; k++) {
    uint32_t *p = &cnt[((k * 9u + cid) % NCNT) * 16 + 1];
    uint32_t old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(p, &old, old + 1u, 1, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED)) {
    }
  }
  sync_all();
  if (cid == 0) {
    uint32_t lrsc_sum = 0;
    for (uint32_t k = 0; k < NCNT; k += 8) {
      uint32_t a[8], l[8];
      LOAD8_W16(a, &cnt[k * 16]);
      LOAD8_W16(l, &cnt[k * 16 + 1]);
      for (uint32_t m = 0; m < 8; m++) {
        if (a[m] != ncores * AMO_ROUNDS)
          errs = report("P6amo", cid, k + m, 0, a[m], ncores * AMO_ROUNDS, errs);
        lrsc_sum += l[m];
      }
    }
    if (lrsc_sum != ncores * NLRSC)
      errs = report("P6lrsc", cid, 0, 1, lrsc_sum, ncores * NLRSC, errs);
  }
  sync_all();

  phase(cid, "P7 vector raw");
  // P7: vector store then load of the same words, no fence in between
  {
    uint32_t *ck = &chk[cid * SLICE_WORDS];
    for (uint32_t i = 64; i < 192; i++) st[i] = pat(ws, i, 7);
    asm volatile("fence" ::: "memory");
    vcopy(slw + 64, st + 64, 128);
    vcopy(ck + 64, slw + 64, 128);
    asm volatile("fence" ::: "memory");
    for (uint32_t i = 64; i < 192; i += 8) {
      uint32_t v[8];
      LOAD8_W1(v, &ck[i]);
      for (uint32_t k = 0; k < 8; k++)
        if (v[k] != pat(ws, i + k, 7)) errs = report("P7", cid, ws, i + k, v[k], pat(ws, i + k, 7), errs);
    }
  }
  sync_all();
  errs += verify_slice("P7v", cid, vs, 7, 0);

  phase(cid, "P8 hot spot");
  // P8: bank offset 14, all slices on a handful of controllers (hot spot)
  l1d_xbar_config(14);
  fill_slice(cid, ws, 8);
  sync_all();
  errs += verify_slice("P8", cid, vs, 0, 8);

  phase(cid, "P9 partial partition");
  // P9: 2 private + 2 shared controllers per tile, line interleaving
  l1d_xbar_config(6);
  l1d_part(2);
  fill_slice(cid, ws, 9);
  sync_all();
  errs += verify_slice("P9", cid, vs, 0, 9);
  l1d_part(0);

  __atomic_fetch_add(&err_total, errs, __ATOMIC_RELAXED);
  sync_all();
  uint32_t total = __atomic_load_n(&err_total, __ATOMIC_RELAXED);
  if (cid == 0) printf("[rg-stress] done, %d mismatches\n", total);
  sync_all();
  return total ? 1 : 0;
}
