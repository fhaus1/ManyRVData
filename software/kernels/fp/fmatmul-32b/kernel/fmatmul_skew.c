// Copyright 2023 ETH Zurich and University of Bologna.
//
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Skewed ("NoC-distributed") variant of matmul_4xVL.
//
// In all-shared mode the home tile of an address is
//   tile = addr[(xbar_offset + 2) +: log2(NumTiles)]
// (tcdm_cache_interco.sv), i.e. one tile owns 4 consecutive cachelines at
// offset 6 (256 B). The baseline kernel walks the reduction index k = 0..K-1
// in the same order on every core, so at any moment every core loads the same
// B row, and that row lives in a single tile: all cores hammer one tile, and
// XY routing piles their requests onto the links leading into it.
//
// This kernel computes exactly the same C, but every core walks k starting at
// its own k_rot and wraps around (k_rot, k_rot+1, ..., K-1, 0, ..., k_rot-1).
// The p (column) chunks are rotated the same way by p_rot. The rotation is in
// whole B rows / whole vector chunks, so every vle32 still covers the same
// aligned cachelines as the baseline -- only the order changes. Choosing
// k_rot / p_rot per core (see fmatmul_skew_pick_* below) turns the all-to-one
// pattern into a permutation over the tiles.
//
// m_rot rotates the order of the core's 4-row blocks of A (and C), which
// spreads the scalar A loads when a core owns more than one block.
//
// Only the floating-point summation order changes, so C differs from the
// baseline by rounding only.

#include <stddef.h>
#include <stdint.h>

// Number of L1 cache controllers per tile: the bank field below the tile
// field in the shared address map is 2 bits wide.
#ifndef FMATMUL_SKEW_BANK_BITS
#define FMATMUL_SKEW_BANK_BITS 2
#endif

// Home tile of an address in all-shared mode.
static inline uint32_t fmatmul_skew_tile_of(const void *addr,
                                            uint32_t xbar_offset,
                                            uint32_t num_tiles) {
  return ((uint32_t)(uintptr_t)addr >> (xbar_offset + FMATMUL_SKEW_BANK_BITS)) &
         (num_tiles - 1);
}

// Pick the starting B row for this core. Preference: the lane-th row of B
// (within the first vector chunk this core will load) whose home tile is
// this core's own tile, so the first B access is local and, as all cores
// advance one row per step, the destination tiles stay a permutation.
// If B has no row in this tile (B smaller than the tile period), fall back to
// spreading the start rows evenly over K by core index.
static inline unsigned int
fmatmul_skew_pick_k(const float *b, unsigned int K, unsigned int P,
                    unsigned int p_first, uint32_t my_tile, uint32_t lane,
                    uint32_t xbar_offset, uint32_t num_tiles,
                    unsigned int cid, unsigned int active_cores) {
  unsigned int first_match = K;
  unsigned int matches = 0;
  for (unsigned int k = 0; k < K; ++k)
    if (fmatmul_skew_tile_of(b + k * P + p_first, xbar_offset, num_tiles) ==
        my_tile) {
      if (matches == 0)
        first_match = k;
      ++matches;
    }

  if (matches == 0)
    return (unsigned int)(((unsigned long long)cid * K) / active_cores) % K;

  // Take the (lane % matches)-th matching row, so the cores of one tile start
  // on different rows when the tile owns several.
  unsigned int want = lane % matches;
  for (unsigned int k = first_match; k < K; ++k)
    if (fmatmul_skew_tile_of(b + k * P + p_first, xbar_offset, num_tiles) ==
        my_tile) {
      if (want == 0)
        return k;
      --want;
    }
  return first_match;
}

// ---------------
// 4xVL, skewed
// ---------------
//
// Same software pipeline as matmul_4xVL (kernel/fmatmul.c); the only changes
// are that the a__ column index and the b__ row pointer wrap at K, the p
// chunks are visited starting at p_rot, and the 4-row blocks starting at
// m_rot. N (the reduction length, = gemm K) must be even, as in the baseline.

void matmul_4xVL_skew_d1(float *c, const float *a, const float *b,
                      const unsigned int m_start, const unsigned int m_end,
                      const unsigned int N, const unsigned int P,
                      const unsigned int p_start, const unsigned int p_end,
                      const unsigned int k_rot, const unsigned int p_rot,
                      const unsigned int m_rot) {

  // VLMAX for e32/m4; all chunks but possibly the last are this wide.
  size_t vlmax;
  asm volatile("vsetvli %[gvl], %[vl], e32, m4, ta, ma"
               : [gvl] "=r"(vlmax)
               : [vl] "r"(p_end - p_start));
  const unsigned int n_pchunks = (p_end - p_start + vlmax - 1) / vlmax;
  const unsigned int n_mblocks = (m_end - m_start) / 4;

  unsigned int pc = p_rot % n_pchunks;
  for (unsigned int pi = 0; pi < n_pchunks; ++pi) {
    const unsigned int p = p_start + pc * vlmax;
    if (++pc == n_pchunks)
      pc = 0;

    size_t gvl;
    asm volatile("vsetvli %[gvl], %[vl], e32, m4, ta, ma"
                 : [gvl] "=r"(gvl)
                 : [vl] "r"(p_end - p));
    (void)gvl;

    const float *b_ = b + p;
    const float *b_end = b_ + N * P; // one past the last row of this chunk
    const float *b_rot = b_ + k_rot * P;
    float *c_ = c + p;

    unsigned int mb = n_mblocks ? m_rot % n_mblocks : 0;
    for (unsigned int mi = 0; mi < n_mblocks; ++mi) {
      const unsigned int m = m_start + 4 * mb;
      if (++mb == n_mblocks)
        mb = 0;

      const float *a_ = a + m * N;
      unsigned int kk = k_rot; // column of A currently loaded into t*
      const float *a__ = a_ + kk;

      asm volatile("vle32.v v16, (%0);" ::"r"(b_rot));
      const float *b__ = b_rot + P;
      if (b__ == b_end)
        b__ = b_;

      float *c__ = c_ + m * P;

      float t0, t1, t2, t3;

      t0 = *a__;
      a__ += N;
      t1 = *a__;
      a__ += N;
      t2 = *a__;
      a__ += N;
      t3 = *a__;

      unsigned int n = 0;

      while (n < N) {
        asm volatile("vle32.v v20, (%0);" ::"r"(b__));
        b__ += P;
        if (b__ == b_end)
          b__ = b_;

        ++n;
        if (++kk == N)
          kk = 0;
        a__ = a_ + kk;

        if (n == 1) {
          asm volatile("vfmul.vf v0, v16, %0" ::"f"(t0));
          t0 = *a__;
          a__ += N;
          asm volatile("vfmul.vf v4, v16, %0" ::"f"(t1));
          t1 = *a__;
          a__ += N;
          asm volatile("vfmul.vf v8, v16, %0" ::"f"(t2));
          t2 = *a__;
          a__ += N;
          asm volatile("vfmul.vf v12, v16, %0" ::"f"(t3));
          t3 = *a__;
        } else {
          asm volatile("vfmacc.vf v0, %0, v16" ::"f"(t0));
          t0 = *a__;
          a__ += N;
          asm volatile("vfmacc.vf v4, %0, v16" ::"f"(t1));
          t1 = *a__;
          a__ += N;
          asm volatile("vfmacc.vf v8, %0, v16" ::"f"(t2));
          t2 = *a__;
          a__ += N;
          asm volatile("vfmacc.vf v12, %0, v16" ::"f"(t3));
          t3 = *a__;
        }

        ++n;
        if (++kk == N)
          kk = 0;
        a__ = a_ + kk;

        if (n == N)
          break;

        asm volatile("vle32.v v16, (%0);" ::"r"(b__));
        b__ += P;
        if (b__ == b_end)
          b__ = b_;

        asm volatile("vfmacc.vf v0, %0, v20" ::"f"(t0));
        t0 = *a__;
        a__ += N;
        asm volatile("vfmacc.vf v4, %0, v20" ::"f"(t1));
        t1 = *a__;
        a__ += N;
        asm volatile("vfmacc.vf v8, %0, v20" ::"f"(t2));
        t2 = *a__;
        a__ += N;
        asm volatile("vfmacc.vf v12, %0, v20" ::"f"(t3));
        t3 = *a__;
      }

      asm volatile("vfmacc.vf v0, %0, v20" ::"f"(t0));
      asm volatile("vse32.v v0, (%0);" ::"r"(c__));
      c__ += P;
      asm volatile("vfmacc.vf v4, %0, v20" ::"f"(t1));
      asm volatile("vse32.v v4, (%0);" ::"r"(c__));
      c__ += P;
      asm volatile("vfmacc.vf v8, %0, v20" ::"f"(t2));
      asm volatile("vse32.v v8, (%0);" ::"r"(c__));
      c__ += P;
      asm volatile("vfmacc.vf v12, %0, v20" ::"f"(t3));
      asm volatile("vse32.v v12, (%0);" ::"r"(c__));
    }
  }
}

// ---------------
// 4xVL, skewed, 4-deep B pipeline
// ---------------
//
// matmul_4xVL / matmul_4xVL_skew_d1 double-buffer B (v16/v20): the load of
// row k+1 can only start once row k-1's vfmaccs have released its register,
// so a B load has about one row of compute (4 x VL/4 FPU cycles = 32 cycles
// at VL=32) to come back. That is plenty for a local cache hit, but an
// inter-group round trip is several times longer, and the kernel then runs
// at the round-trip rate instead of the FPU rate.
//
// This version rotates B through four buffers (v16/v20/v24/v28 -- free in the
// 4xVL register plan) and keeps four sets of A scalars in flight, so every
// load is issued three rows (~96 cycles) before it is consumed. Spatz has 32
// outstanding words per memory port, i.e. room for four 32-element rows.
// N (the reduction length, = gemm K) must be a multiple of 4.
//
// Rows are given as a list (rows[0..nrows-1], nrows a multiple of 4) instead
// of a contiguous range, processed four at a time in list order, so the
// caller can hand each core the rows of A (and C) whose home is its own tile
// (see fmatmul_skew_pick_rows). A contiguous range is just rows[i] = m + i.

#define SKEW_MUL4(VB, x0, x1, x2, x3)                                         \
  do {                                                                         \
    asm volatile("vfmul.vf v0, " VB ", %0" ::"f"(x0));                         \
    asm volatile("vfmul.vf v4, " VB ", %0" ::"f"(x1));                         \
    asm volatile("vfmul.vf v8, " VB ", %0" ::"f"(x2));                         \
    asm volatile("vfmul.vf v12, " VB ", %0" ::"f"(x3));                        \
  } while (0)

#define SKEW_MAC4(VB, x0, x1, x2, x3)                                         \
  do {                                                                         \
    asm volatile("vfmacc.vf v0, %0, " VB ::"f"(x0));                           \
    asm volatile("vfmacc.vf v4, %0, " VB ::"f"(x1));                           \
    asm volatile("vfmacc.vf v8, %0, " VB ::"f"(x2));                           \
    asm volatile("vfmacc.vf v12, %0, " VB ::"f"(x3));                          \
  } while (0)

// Load the next B row into VB and the matching A column into x0..x3, then
// advance (with wrap-around at K) to the row after it.
#define SKEW_LOAD(VB, x0, x1, x2, x3)                                         \
  do {                                                                         \
    asm volatile("vle32.v " VB ", (%0);" ::"r"(bp));                           \
    bp += P;                                                                   \
    if (bp == b_end)                                                           \
      bp = b_;                                                                 \
    x0 = ar0[kk];                                                              \
    x1 = ar1[kk];                                                              \
    x2 = ar2[kk];                                                              \
    x3 = ar3[kk];                                                              \
    if (++kk == N)                                                             \
      kk = 0;                                                                  \
  } while (0)

void matmul_4xVL_skew(float *c, const float *a, const float *b,
                      const unsigned int *rows, const unsigned int nrows,
                      const unsigned int N, const unsigned int P,
                      const unsigned int p_start, const unsigned int p_end,
                      const unsigned int k_rot, const unsigned int p_rot,
                      const unsigned int m_rot) {

  size_t vlmax;
  asm volatile("vsetvli %[gvl], %[vl], e32, m4, ta, ma"
               : [gvl] "=r"(vlmax)
               : [vl] "r"(p_end - p_start));
  const unsigned int n_pchunks = (p_end - p_start + vlmax - 1) / vlmax;
  const unsigned int n_mblocks = nrows / 4;
  const unsigned int n_groups = N / 4; // groups of 4 rows of B

  unsigned int pc = p_rot % n_pchunks;
  for (unsigned int pi = 0; pi < n_pchunks; ++pi) {
    const unsigned int p = p_start + pc * vlmax;
    if (++pc == n_pchunks)
      pc = 0;

    size_t gvl;
    asm volatile("vsetvli %[gvl], %[vl], e32, m4, ta, ma"
                 : [gvl] "=r"(gvl)
                 : [vl] "r"(p_end - p));
    (void)gvl;

    const float *b_ = b + p;
    const float *b_end = b_ + N * P;
    float *c_ = c + p;

    unsigned int mb = n_mblocks ? m_rot % n_mblocks : 0;
    for (unsigned int mi = 0; mi < n_mblocks; ++mi) {
      const unsigned int *rb = rows + 4 * mb;
      if (++mb == n_mblocks)
        mb = 0;

      const float *ar0 = a + rb[0] * N;
      const float *ar1 = a + rb[1] * N;
      const float *ar2 = a + rb[2] * N;
      const float *ar3 = a + rb[3] * N;
      const float *bp = b_ + k_rot * P; // next B row to load
      unsigned int kk = k_rot;          // next A column to load

      float a0, a1, a2, a3, b0, b1, b2, b3;
      float c0, c1, c2, c3, d0, d1, d2, d3;

      // Prologue: four rows in flight.
      SKEW_LOAD("v16", a0, a1, a2, a3);
      SKEW_LOAD("v20", b0, b1, b2, b3);
      SKEW_LOAD("v24", c0, c1, c2, c3);
      SKEW_LOAD("v28", d0, d1, d2, d3);

      if (n_groups == 1) {
        SKEW_MUL4("v16", a0, a1, a2, a3);
        SKEW_MAC4("v20", b0, b1, b2, b3);
        SKEW_MAC4("v24", c0, c1, c2, c3);
        SKEW_MAC4("v28", d0, d1, d2, d3);
      } else {
        // First group: initialise the accumulators, refill behind.
        SKEW_MUL4("v16", a0, a1, a2, a3);
        SKEW_LOAD("v16", a0, a1, a2, a3);
        SKEW_MAC4("v20", b0, b1, b2, b3);
        SKEW_LOAD("v20", b0, b1, b2, b3);
        SKEW_MAC4("v24", c0, c1, c2, c3);
        SKEW_LOAD("v24", c0, c1, c2, c3);
        SKEW_MAC4("v28", d0, d1, d2, d3);
        SKEW_LOAD("v28", d0, d1, d2, d3);

        for (unsigned int g = 2; g < n_groups; ++g) {
          SKEW_MAC4("v16", a0, a1, a2, a3);
          SKEW_LOAD("v16", a0, a1, a2, a3);
          SKEW_MAC4("v20", b0, b1, b2, b3);
          SKEW_LOAD("v20", b0, b1, b2, b3);
          SKEW_MAC4("v24", c0, c1, c2, c3);
          SKEW_LOAD("v24", c0, c1, c2, c3);
          SKEW_MAC4("v28", d0, d1, d2, d3);
          SKEW_LOAD("v28", d0, d1, d2, d3);
        }

        // Last group: drain, nothing left to load.
        SKEW_MAC4("v16", a0, a1, a2, a3);
        SKEW_MAC4("v20", b0, b1, b2, b3);
        SKEW_MAC4("v24", c0, c1, c2, c3);
        SKEW_MAC4("v28", d0, d1, d2, d3);
      }

      asm volatile("vse32.v v0, (%0);" ::"r"(c_ + rb[0] * P));
      asm volatile("vse32.v v4, (%0);" ::"r"(c_ + rb[1] * P));
      asm volatile("vse32.v v8, (%0);" ::"r"(c_ + rb[2] * P));
      asm volatile("vse32.v v12, (%0);" ::"r"(c_ + rb[3] * P));
    }
  }
}

#undef SKEW_MUL4
#undef SKEW_MAC4
#undef SKEW_LOAD

// Row assignment that keeps A (and C) local. In all-shared mode the bytes of
// an A row are homed in the tile(s) tile_of(&A[r * N] ...). A row of at most
// one tile's interleave (256 B) lives in one tile; a longer row (e.g. 512 B at
// K = 128) covers `span` consecutive tiles. Rows are therefore bucketed by
// the aligned block of `span` tiles that holds the whole row (span = 1: one
// tile). If span divides the tiles of a group, a block never leaves its group,
// so the scalar A loads and the C stores of a core go to its own tile or a
// neighbour tile in its group and never enter the inter-group NoC. Nothing is
// copied or made private: the matrices stay where they are in the globally
// shared address map, only the row -> core assignment changes.
//
// If every block owns exactly rows_per_core * (cores in the block) rows, the
// i-th core of block B takes the i-th slice of the rows homed in B. The test
// is global (every core evaluates the same histogram), so either all cores use
// the local assignment or all fall back to the contiguous one -- the rows are
// always partitioned exactly once. C follows A when C - A is a multiple of the
// tile period (num_tiles * 256 B), as in the generated data headers.
// Returns the block size in tiles (1 = tile-local), or 0 for contiguous rows.
#define FMATMUL_SKEW_MAX_TILES 64 // histogram lives on the (small) core stack
static inline unsigned int
fmatmul_skew_pick_rows(unsigned int *rows, const float *a, unsigned int M,
                       unsigned int N, unsigned int rows_per_core,
                       unsigned int cid, unsigned int active_cores,
                       unsigned int num_cores, uint32_t my_tile, uint32_t lane,
                       uint32_t cores_per_tile, uint32_t xbar_offset,
                       uint32_t num_tiles, uint32_t tiles_per_group) {
  const uint32_t tile_bytes = 1u << (xbar_offset + FMATMUL_SKEW_BANK_BITS);
  const uint32_t row_bytes = N * sizeof(float);
  uint32_t span = 1;
  while (span * tile_bytes < row_bytes)
    span <<= 1;

  int local = (active_cores == num_cores) &&
              (num_tiles <= FMATMUL_SKEW_MAX_TILES) &&
              (M == rows_per_core * active_cores) && tiles_per_group &&
              (span <= tiles_per_group) && (tiles_per_group % span == 0);
  if (local) {
    const uint32_t nblocks = num_tiles / span;
    unsigned short hist[FMATMUL_SKEW_MAX_TILES];
    for (unsigned int blk = 0; blk < nblocks; ++blk)
      hist[blk] = 0;
    for (unsigned int r = 0; r < M; ++r) {
      const float *row = a + r * N;
      const uint32_t blk =
          fmatmul_skew_tile_of(row, xbar_offset, num_tiles) / span;
      // The whole row must sit in one block (no straddling).
      if (fmatmul_skew_tile_of((const char *)row + row_bytes - 1, xbar_offset,
                               num_tiles) / span != blk)
        local = 0;
      ++hist[blk];
    }
    for (unsigned int blk = 0; blk < nblocks; ++blk)
      if (hist[blk] != rows_per_core * cores_per_tile * span)
        local = 0;
  }

  if (local) {
    const uint32_t my_blk = my_tile / span;
    const uint32_t idx = (my_tile % span) * cores_per_tile + lane;
    unsigned int seen = 0, n = 0;
    const unsigned int first = idx * rows_per_core;
    for (unsigned int r = 0; r < M && n < rows_per_core; ++r)
      if (fmatmul_skew_tile_of(a + r * N, xbar_offset, num_tiles) / span ==
          my_blk) {
        if (seen >= first)
          rows[n++] = r;
        ++seen;
      }
  } else {
    for (unsigned int i = 0; i < rows_per_core; ++i)
      rows[i] = cid * rows_per_core + i;
  }
  return local ? span : 0;
}
