// Copyright 2023 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0

// NoC-distributed twin of main.c: identical setup, timing and verification,
// but the matmul runs through matmul_4xVL_skew (kernel/fmatmul_skew.c), where
// each core starts its K walk on a B row owned by its own tile instead of all
// cores streaming B row 0, 1, 2, ... in lockstep.
#define FMATMUL_SKEW 1
#include "main.c"
