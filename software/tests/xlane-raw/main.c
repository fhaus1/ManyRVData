// Copyright 2026 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Cross-lane RAW stress test: a vector store followed by a vector load of overlapping words,
// without a fence in between.
//
// Spatz orders the two only at issue: the load starts once every store request has been handed
// to its port, store acks are never waited for (they only feed the fences). Lane = element index
// relative to the base address, so with the store shifted by s words, word x is written by lane
// (x - s) % 4 and read by lane x % 4. For s != 0 the store and the load of the same word travel
// over different lane planes (tile xbars, intra-group ports, NoC channels) that only meet at the
// cache controller. A stale read means the load overtook the store.
//
// One iteration touches one 64 B line (vl elements, shift s words):
//   W  vse32  new values -> line[s .. s+vl-1]
//   L  vle32  line[0 .. vl-1] -> capture buffer      (words x >= s are checked)
// Target lines: every controller of the own tile, of another tile of the group and of a tile in
// another group (line interleaving, l1d_xbar_config(6): lines rotate over the controllers, then
// the tiles, then the groups). vl = 4 puts W and L one beat apart (tightest race), vl = 12 is a
// three-beat access.
//
// Phases, separated by fence + barrier:
//   P1 solo        one victim per tile, all other cores idle
//   P2 all         every vector core is a victim (symmetric background traffic)
//   P3 skew        one victim per tile, the other cores of the tile generate lane-skewed traffic:
//                  stride-64 B vector stores/loads (element e hits line base + e, so lane k always
//                  hits controller k: each controller has exactly one hot plane) plus scalar
//                  stores (in the baseline NoC mapping the Snitch plane shares channel 0 with
//                  lane 0)
//   P4 skew+fence  P3 with fence.spatz between W and L (control, must be clean)
// s = 0 (every word stored and loaded by the same lane) is the same-lane control in every phase.
//
// Return value: bit 0 (1) = cross-lane RAW violations without fence (the hazard is real),
//               bit 1 (2) = same-lane (s = 0) violations, bit 2 (4) = violations despite
//               fence.spatz; 8 = unsupported configuration.

#include <l1cache.h>
#include <snrt.h>
#include <stdint.h>
#include "printf.h"

#ifndef PASSES
#define PASSES 4u  // passes over all target lines per (vl, s)
#endif
#ifndef NLANES
#define NLANES 4u  // Spatz memory ports (lanes) per core
#endif
#define CHUNK       8u   // iterations between two read-back checks
#define VL_MAX      16u  // e32, m1 at VLEN = 512
#define LINE_WORDS  16u  // 64 B cache line
#define NUM_PHASES  4u
#define NUM_VL      2u
#define NUM_SHIFT   4u
#define NUM_CLASS   3u
#define MAX_REPORTS 12u
#define MAX_VPU     256u
#define MAX_VPT     4u
#define MAX_LINES   (NUM_CLASS * MAX_VPT)

static const uint32_t vl_list[NUM_VL] = {4, 12};
static const char *const phase_name[NUM_PHASES] = {"P1 solo", "P2 all", "P3 skew",
                                                   "P4 skew+fence"};
static const char *const class_name[NUM_CLASS] = {"own tile", "same group", "other group"};

// Victim lines: NUM_CLASS * vpt copies of one interleaving cycle (nvpu lines) -> no two victims
// ever share a line (copy = class * vpt + slot, the target tile is a bijection per class).
#define VBUF_WORDS (NUM_CLASS * MAX_VPT * MAX_VPU * LINE_WORDS)
static uint32_t vbuf[VBUF_WORDS] __attribute__((section(".dram"))) __attribute__((aligned(16384)));
// Aggressor scratch, shared by all aggressors (contents are never checked).
#define AGG_LINES 1024u
static uint32_t agg[AGG_LINES * LINE_WORDS] __attribute__((section(".dram")))
    __attribute__((aligned(16384)));
// Per-VPU source of the stored values and capture of the loaded values.
static uint32_t stg[MAX_VPU * VL_MAX] __attribute__((section(".dram"))) __attribute__((aligned(64)));
static uint32_t cap[MAX_VPU * CHUNK * VL_MAX] __attribute__((section(".dram")))
    __attribute__((aligned(64)));

static uint32_t err_cnt[NUM_PHASES][NUM_VL][NUM_SHIFT][NUM_CLASS] __attribute__((section(".dram")));
static uint32_t chk_cnt[NUM_PHASES][NUM_VL][NUM_SHIFT][NUM_CLASS] __attribute__((section(".dram")));
static uint32_t n_reports __attribute__((section(".dram")));
static uint32_t victims_done __attribute__((section(".dram")));

// Stored value: tag 0x4, VPU, element index (relative to the store base), iteration.
static inline uint32_t val(uint32_t vid, uint32_t e, uint32_t it) {
  return 0x40000000u | (vid << 20) | (e << 16) | (it & 0xFFFFu);
}
// Content of window word x before the first store of a (vl, s) round.
#define INIT_VAL(x) (0xD0000000u | (x))

static inline void sync_all(void) {
  asm volatile("fence" ::: "memory");
  snrt_cluster_hw_barrier();
}

// W then L in one block, so nothing the compiler emits can sit between them.
static inline void raw_iter(uint32_t vl, const uint32_t *src, uint32_t it, uint32_t *w,
                            const uint32_t *r, uint32_t *c, int fenced) {
  if (fenced)
    asm volatile("vsetvli zero, %0, e32, m1, ta, ma\n\t"
                 "vle32.v v8, (%1)\n\t"
                 "vadd.vx v8, v8, %2\n\t"
                 "vse32.v v8, (%3)\n\t"
                 "sfence.vma\n\t"
                 "vle32.v v16, (%4)\n\t"
                 "vse32.v v16, (%5)"
                 ::"r"(vl), "r"(src), "r"(it), "r"(w), "r"(r), "r"(c)
                 : "memory", "v8", "v16");
  else
    asm volatile("vsetvli zero, %0, e32, m1, ta, ma\n\t"
                 "vle32.v v8, (%1)\n\t"
                 "vadd.vx v8, v8, %2\n\t"
                 "vse32.v v8, (%3)\n\t"
                 "vle32.v v16, (%4)\n\t"
                 "vse32.v v16, (%5)"
                 ::"r"(vl), "r"(src), "r"(it), "r"(w), "r"(r), "r"(c)
                 : "memory", "v8", "v16");
}

// Reports are recorded by the victims and printed by core 0 after the phase: concurrent printf
// from several cores interleaves on the UART.
typedef struct {
  uint32_t vl, s, cls, vid, line, x, got, exp, it;
} report_t;
static report_t reports[MAX_REPORTS] __attribute__((section(".dram")));

static void report(uint32_t ph, uint32_t vl, uint32_t s, uint32_t cls, uint32_t vid,
                   const uint32_t *line, uint32_t x, uint32_t got, uint32_t exp, uint32_t it) {
  (void)ph;
  const uint32_t i = __atomic_fetch_add(&n_reports, 1u, __ATOMIC_RELAXED);
  if (i >= MAX_REPORTS) return;
  report_t *r = &reports[i];
  r->vl = vl; r->s = s; r->cls = cls; r->vid = vid; r->line = (uint32_t)line;
  r->x = x; r->got = got; r->exp = exp; r->it = it;
}

// Core 0 only, after the phase barrier.
static void print_reports(uint32_t ph) {
  const uint32_t n = n_reports;
  for (uint32_t i = 0; i < n && i < MAX_REPORTS; i++) {
    const report_t *r = &reports[i];
    const uint32_t x = r->x, s = r->s, got = r->got;
    printf("[xlane-raw] %s vl=%d s=%d %s: VPU %d line 0x%x word %d (st lane %d -> ld lane %d) "
           "got %08x exp %08x",
           phase_name[ph], r->vl, s, class_name[r->cls], r->vid, r->line, x, (x - s) % NLANES,
           x % NLANES, got, r->exp);
    if (got == INIT_VAL(x))
      printf(": initial value, first store not seen\n");
    else if ((got >> 28) == 0x4u && ((got >> 20) & 0xFFu) == r->vid &&
             ((got >> 16) & 0xFu) == x - s)
      printf(": stale, value of the store %d iterations earlier\n", r->it - (got & 0xFFFFu));
    else
      printf(": unexpected value\n");
  }
  if (n > MAX_REPORTS) printf("[xlane-raw] %s: %d more reports suppressed\n", phase_name[ph],
                              n - MAX_REPORTS);
}

typedef struct {
  uint32_t ph, vid, nline;
  int fenced;
  uint32_t *line[MAX_LINES];
  uint8_t cls[MAX_LINES];
} victim_t;

static void victim(const victim_t *v) {
  uint32_t err[NUM_VL][NUM_SHIFT][NUM_CLASS] = {0};
  uint32_t chk[NUM_VL][NUM_SHIFT][NUM_CLASS] = {0};
  const uint32_t *src = &stg[v->vid * VL_MAX];
  uint32_t *cp = &cap[v->vid * CHUNK * VL_MAX];
  const uint32_t total = PASSES * v->nline;

  for (uint32_t vi = 0; vi < NUM_VL; vi++) {
    const uint32_t vl = vl_list[vi];
    for (uint32_t s = 0; s < NUM_SHIFT; s++) {
      for (uint32_t l = 0; l < v->nline; l++)
        for (uint32_t x = 0; x < s + vl; x++) v->line[l][x] = INIT_VAL(x);
      snrt_fence();

      for (uint32_t it0 = 0; it0 < total; it0 += CHUNK) {
        const uint32_t n = (total - it0 < CHUNK) ? total - it0 : CHUNK;
        for (uint32_t k = 0; k < n; k++) {
          const uint32_t l = (it0 + k) % v->nline;
          raw_iter(vl, src, it0 + k + 1, v->line[l] + s, v->line[l], cp + k * VL_MAX, v->fenced);
        }
        snrt_fence();
        for (uint32_t k = 0; k < n; k++) {
          const uint32_t l = (it0 + k) % v->nline, it = it0 + k + 1, c = v->cls[l];
          const volatile uint32_t *got = cp + k * VL_MAX;
          for (uint32_t x = s; x < vl; x++) {
            const uint32_t g = got[x], e = val(v->vid, x - s, it);
            chk[vi][s][c]++;
            if (g != e) {
              err[vi][s][c]++;
              report(v->ph, vl, s, c, v->vid, v->line[l], x, g, e, it);
            }
          }
        }
      }
    }
  }

  for (uint32_t vi = 0; vi < NUM_VL; vi++)
    for (uint32_t s = 0; s < NUM_SHIFT; s++)
      for (uint32_t c = 0; c < NUM_CLASS; c++) {
        if (chk[vi][s][c])
          __atomic_fetch_add(&chk_cnt[v->ph][vi][s][c], chk[vi][s][c], __ATOMIC_RELAXED);
        if (err[vi][s][c])
          __atomic_fetch_add(&err_cnt[v->ph][vi][s][c], err[vi][s][c], __ATOMIC_RELAXED);
      }
}

// Runs until every victim of the phase is done.
static void aggressor(uint32_t vid, uint32_t nvict, uint32_t nctrl) {
  // 64 lines per vector access: element e on line start + e, i.e. lane k on controller
  // (start + k) % nctrl = k, cycling over all tiles and groups.
  const uint32_t start = (vid * 64u) % (AGG_LINES - 64u);
  uint32_t *a = &agg[start * LINE_WORDS];
  volatile uint32_t *sc = a;
  const uint32_t stride = LINE_WORDS * 4u;
  uint32_t n = 0;
  while (__atomic_load_n(&victims_done, __ATOMIC_RELAXED) < nvict) {
    asm volatile("vsetvli zero, %0, e32, m4, ta, ma\n\t"
                 "vsse32.v v24, (%1), %2\n\t"
                 "vlse32.v v28, (%1), %2"
                 ::"r"(64u), "r"(a), "r"(stride)
                 : "memory", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    // Scalar stores to the controller-0 lines of eight consecutive tiles.
    for (uint32_t k = 0; k < 8u; k++) sc[k * nctrl * LINE_WORDS] = n + k;
    n++;
  }
}

int main() {
  const uint32_t cid = snrt_cluster_core_idx();
  const uint32_t ncores = snrt_cluster_core_num();
  const uint32_t nvpu = snrt_cluster_vpu_num();
  const uint32_t ntiles = snrt_cluster_tile_num();
  const uint32_t ngroups = snrt_cluster_group_num();
  const uint32_t tpg = ntiles / ngroups;
  const uint32_t vpt = nvpu / ntiles;  // vector cores per tile = L1 controllers per tile
  const uint32_t nctrl = vpt;
  const uint32_t vid = cid / (ncores / nvpu);
  const uint32_t tile = snrt_cluster_tile_idx();
  const uint32_t slot = vid % vpt;
  const uint32_t grp = tile / tpg, tl = tile % tpg;
  const uint32_t cycle_lines = nctrl * ntiles;  // one line on every controller of the cluster
  const int prim = snrt_cluster_is_primary();

  const int cfg_ok = nvpu <= MAX_VPU && vpt <= MAX_VPT && NUM_CLASS * nctrl <= MAX_LINES &&
                     ((uint32_t)vbuf % (cycle_lines * LINE_WORDS * 4u)) == 0;
  if (cid == 0) {
    printf("[xlane-raw] %d VPUs, %d tiles, %d groups, %d controllers/tile, %d passes\n", nvpu,
           ntiles, ngroups, nctrl, PASSES);
    if (!cfg_ok) printf("[xlane-raw] unsupported configuration\n");
    for (uint32_t i = 0; i < NUM_PHASES * NUM_VL * NUM_SHIFT * NUM_CLASS; i++) {
      (&err_cnt[0][0][0][0])[i] = 0;
      (&chk_cnt[0][0][0][0])[i] = 0;
    }
    n_reports = 0;
  }
  if (!cfg_ok) {
    sync_all();
    return 8;
  }
  if (prim)
    for (uint32_t e = 0; e < VL_MAX; e++) stg[vid * VL_MAX + e] = val(vid, e, 0);
  l1d_xbar_config(6);
  sync_all();

  // Target lines: class-major within each controller so consecutive iterations change class.
  victim_t v;
  v.vid = vid;
  v.nline = 0;
  for (uint32_t c = 0; c < nctrl; c++)
    for (uint32_t k = 0; k < NUM_CLASS; k++) {
      uint32_t tt;
      if (k == 0)
        tt = tile;
      else if (k == 1 && tpg > 1)
        tt = grp * tpg + (tl + 1) % tpg;
      else if (k == 2 && ngroups > 1)
        tt = ((grp + ngroups / 2) % ngroups) * tpg + tl;
      else
        continue;
      const uint32_t copy = k * vpt + slot;
      v.line[v.nline] = &vbuf[(copy * cycle_lines + c + nctrl * tt) * LINE_WORDS];
      v.cls[v.nline] = k;
      v.nline++;
    }

  for (uint32_t ph = 0; ph < NUM_PHASES; ph++) {
    const int all = (ph == 1);
    const uint32_t nvict = all ? nvpu : ntiles;
    if (cid == 0) {
      victims_done = 0;
      n_reports = 0;
      printf("[xlane-raw] %s\n", phase_name[ph]);
    }
    sync_all();
    v.ph = ph;
    v.fenced = (ph == 3);
    if (prim && (all || slot == 0)) {
      victim(&v);
      __atomic_fetch_add(&victims_done, 1u, __ATOMIC_RELAXED);
    } else if (prim && ph >= 2) {
      aggressor(vid, nvict, nctrl);
    }
    sync_all();
    if (cid == 0) print_reports(ph);
    sync_all();
  }

  uint32_t ret = 0;
  if (cid == 0) {
    printf("[xlane-raw] errors/checks per class (%s | %s | %s)\n", class_name[0],
           class_name[1], class_name[2]);
    for (uint32_t ph = 0; ph < NUM_PHASES; ph++)
      for (uint32_t vi = 0; vi < NUM_VL; vi++)
        for (uint32_t s = 0; s < NUM_SHIFT; s++) {
          const uint32_t *e = err_cnt[ph][vi][s], *c = chk_cnt[ph][vi][s];
          const uint32_t sum = e[0] + e[1] + e[2];
          printf("[xlane-raw] %s vl=%d s=%d: %d/%d | %d/%d | %d/%d%s\n", phase_name[ph],
                 vl_list[vi], s, e[0], c[0], e[1], c[1], e[2], c[2], sum ? "  <-- FAIL" : "");
          if (sum) ret |= (s == 0) ? 2u : (ph == 3) ? 4u : 1u;
        }
    printf("[xlane-raw] done: %s%s%s%s\n", ret ? "" : "clean",
           (ret & 1u) ? "cross-lane RAW violations " : "",
           (ret & 2u) ? "same-lane violations " : "",
           (ret & 4u) ? "violations despite fence " : "");
  }
  sync_all();
  return (int)ret;
}
