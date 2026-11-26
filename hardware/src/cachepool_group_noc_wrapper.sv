// Copyright 2025 ETH Zurich and University of Bologna.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

// Description: Wrapper around cachepool_group that handles inter-group
// interconnection: master-side concentration xbar, flit packing, floo_router
// instances (req + rsp), and a slave-side dispatch xbar.
//
// Author: Diyou Shen <dishen@iis.ee.ethz.ch>
// Author: Fabian Hauser <fhauser@student.ethz.ch>


`include "common_cells/registers.svh"
`include "common_cells/assertions.svh"
`include "axi/typedef.svh"

`ifdef RG_BURST_EN
// ---------------------------------------------------------------------------
// Request-side burst packer of ONE remote slot (inter-group NoC)
// ---------------------------------------------------------------------------
// Takes the NrSpatzVectorPorts vector-lane requests of one slot and presents ONE request per
// cycle to the master xbar. Every cycle an anchor lane f is picked among the valid lanes that were
// not yet issued in the current round (round robin among them, see "Anchor" below). Lane k (the anchor included) is a burst candidate if
//   - it is valid, not an atomic, and accesses word k of its block (addr[AlignBits-1:0] == 4k),
//   - its block (addr[31:AlignBits]) is the anchor's block,
//   - write / size / core / tile / is_fpu / dst_tile_id equal the anchor's,
//   - it really is vector lane k (user.port_id == k).
//   merge : the anchor is a candidate and at least one other lane is. Result: ONE wide request,
//           addr = block base, burst_mask = candidate lanes (holes allowed), word k = lane k,
//           port_id = 0, req_id = id of lane 0, burst_req_id[k-1] = id of lane k. All masked
//           lanes are consumed at once.
//   single: otherwise the anchor alone: data in word 0, its own lane stays in user.port_id,
//           burst_mask = 0. Only that lane is consumed.
// The selection depends on which lanes are valid *now*, so it is latched while the output is
// valid but not accepted (stable payload for the xbar). valid never depends on ready.
module cachepool_rg_burst_pack
  import cachepool_pkg::*;
(
  input  logic                                            clk_i,
  input  logic                                            rst_ni,
  // Lane requests of one slot (index k = vector port k)
  input  remote_group_req_chan_t [NrSpatzVectorPorts-1:0] req_i,
  input  logic                   [NrSpatzVectorPorts-1:0] req_valid_i,
  output logic                   [NrSpatzVectorPorts-1:0] req_ready_o,
  // Wide request towards the master xbar
  output noc_group_req_chan_t                             burst_o,
  output logic                                            burst_valid_o,
  input  logic                                            burst_ready_i
);

  localparam int unsigned NumLanes  = NrSpatzVectorPorts;
  localparam int unsigned DataW     = $bits(narrow_data_t);
  localparam int unsigned ByteW     = DataW / 8;
  // Block = NumLanes words, word k of the block belongs to lane k.
  localparam int unsigned AlignBits = $clog2(NumLanes * ByteW);
  localparam int unsigned AddrW     = $bits(narrow_addr_t);
  localparam int unsigned IdxW      = $clog2(NumLanes);

  typedef logic [IdxW-1:0]     lane_idx_t;
  typedef logic [NumLanes-1:0] lane_mask_t;

  // -------------------------------------------------------------------------
  // Anchor: fair per round, round robin inside the round
  // -------------------------------------------------------------------------
  // served_q holds the lanes that were issued in the current round, as anchor or as merge
  // partner. The anchor is chosen among the valid lanes NOT yet served (elig). Only when every
  // valid lane has been served does a new round start (elig falls back to all valid lanes).
  // So each valid lane can be anchor at most once per round, and it is issued at least once per
  // round. A merge group that covers several lane positions (e.g. lanes 1 and 3 in one block)
  // gets one turn per round, not one turn per lane position. A lane that was invalid while the
  // round ran is served first once it becomes valid.
  // No lag is remembered beyond the round, so masked / tail lanes cannot carry a debt into later
  // instructions. Lanes can still drift out of lockstep, but issue slots stay fair.
  // The RR pointer only breaks ties inside a round: it follows the issued anchor + 1.
  lane_idx_t  rr_q, rr_d;
  lane_idx_t  first_comb, scan_idx;
  lane_mask_t served_q, served_d;
  lane_mask_t unserved_valid, elig;

  assign unserved_valid = req_valid_i & ~served_q;
  assign elig           = (unserved_valid != '0) ? unserved_valid : req_valid_i;

  always_comb begin
    first_comb = '0;
    scan_idx   = '0;
    for (int unsigned i = NumLanes; i > 0; i--) begin
      scan_idx = rr_q + lane_idx_t'(i - 1);
      if (elig[scan_idx]) first_comb = scan_idx;
    end
  end

  // -------------------------------------------------------------------------
  // Burst candidates relative to the anchor
  // -------------------------------------------------------------------------
  remote_group_req_chan_t anchor;
  lane_mask_t             cand, sel_comb;
  logic                   merge_comb;

  assign anchor = req_i[first_comb];

  always_comb begin
    for (int unsigned k = 0; k < NumLanes; k++) begin
      cand[k] = req_valid_i[k]
             && (req_i[k].amo                        == reqrsp_pkg::AMONone)
             && (req_i[k].addr[AlignBits-1:0]        == AlignBits'(k * ByteW))
             && (req_i[k].addr[AddrW-1:AlignBits]    == anchor.addr[AddrW-1:AlignBits])
             && (req_i[k].write                      == anchor.write)
             && (req_i[k].size                       == anchor.size)
             && (req_i[k].user.core_id               == anchor.user.core_id)
             && (req_i[k].user.tile_id               == anchor.user.tile_id)
             && (req_i[k].user.is_fpu                == anchor.user.is_fpu)
             && (req_i[k].user.dst_tile_id           == anchor.user.dst_tile_id)
             // The lane is rebuilt from the position in the burst, it MUST be the real one,
             // otherwise the response would be routed to the wrong plane / port.
             && (req_i[k].user.port_id               == portid_t'(k));
    end
    // Merge only if the anchor itself fits and brings at least one partner along.
    merge_comb = cand[first_comb] && ((cand & ~(lane_mask_t'(1) << first_comb)) != '0);
    if (!(|req_valid_i))  sel_comb = '0;
    else if (merge_comb)  sel_comb = cand;
    else                  sel_comb = lane_mask_t'(1) << first_comb;
  end

  // -------------------------------------------------------------------------
  // Decision, latched while the output is not accepted
  // -------------------------------------------------------------------------
  logic       locked_q, locked_d, merge_q, merge_d;
  lane_idx_t  first_q, first_d;
  lane_mask_t sel_q, sel_d;

  logic       use_merge;
  lane_idx_t  use_first, base;
  lane_mask_t sel_mask;

  assign use_merge = locked_q ? merge_q : merge_comb;
  assign use_first = locked_q ? first_q : first_comb;
  assign sel_mask  = locked_q ? sel_q   : sel_comb;
  assign base      = use_first;

  always_comb begin
    // Valid only if every selected lane is (still) valid; a locked selection can lose a lane
    // when the tile gates its requests during a cache flush.
    burst_valid_o = (|sel_mask) && ((sel_mask & ~req_valid_i) == '0);
    req_ready_o   = sel_mask & {NumLanes{burst_valid_o && burst_ready_i}};
  end

  always_comb begin
    // Lock only while the output is offered but not accepted. If a locked selection loses a
    // lane (valid withdrawn), the lock is dropped and the next cycle decides afresh; otherwise a
    // locked merge would wait forever for a lane that has nothing more to send.
    locked_d = burst_valid_o && !burst_ready_i;
    merge_d  = use_merge;
    first_d  = use_first;
    sel_d    = sel_mask;
    rr_d     = rr_q;
    served_d = served_q;
    if (burst_valid_o && burst_ready_i) begin
      rr_d = use_first + lane_idx_t'(1);
      // The issued anchor was unserved -> same round, accumulate. Otherwise every lane of the
      // burst was served already (fallback) -> this burst opens a new round.
      // Decided on sel_mask / served_q, which are both stable while the decision is locked.
      served_d = ((sel_mask & ~served_q) != '0) ? (served_q | sel_mask) : sel_mask;
    end
  end

  `FF(locked_q, locked_d, 1'b0, clk_i, rst_ni)
  `FF(merge_q,  merge_d,  1'b0, clk_i, rst_ni)
  `FF(first_q,  first_d,  '0,   clk_i, rst_ni)
  `FF(sel_q,    sel_d,    '0,   clk_i, rst_ni)
  `FF(rr_q,     rr_d,     '0,   clk_i, rst_ni)
  `FF(served_q, served_d, '0,   clk_i, rst_ni)

  // -------------------------------------------------------------------------
  // Output channel. burst_mask / burst_req_id are always set here, whatever the tile drives.
  // -------------------------------------------------------------------------
  always_comb begin
    burst_o = '0;
    if (burst_valid_o) begin
      burst_o.addr                = req_i[base].addr;
      burst_o.write               = req_i[base].write;
      burst_o.amo                 = req_i[base].amo;
      burst_o.size                = req_i[base].size;
      burst_o.user                = req_i[base].user;
      burst_o.user.burst_mask     = '0;
      burst_o.user.burst_req_id   = '0;
      if (use_merge) begin
        // Block base, lane 0 identity (the split rebuilds each lane from its word position).
        burst_o.addr[AlignBits-1:0] = '0;
        burst_o.user.port_id        = '0;
        burst_o.user.req_id         = sel_mask[0] ? req_i[0].user.req_id : '0;
        burst_o.user.burst_mask     = rg_burst_mask_t'(sel_mask);
        for (int unsigned k = 0; k < NumLanes; k++) begin
          if (sel_mask[k]) begin
            burst_o.data[k*DataW +: DataW] = req_i[k].data;
            burst_o.strb[k*ByteW +: ByteW] = req_i[k].strb;
            // Lane 0 keeps its id in user.req_id, lanes 1.. travel in burst_req_id.
            if (k > 0) burst_o.user.burst_req_id[(k > 0) ? k - 1 : 0] = req_i[k].user.req_id;
          end
        end
      end else begin
        burst_o.data[DataW-1:0] = req_i[base].data;
        burst_o.strb[ByteW-1:0] = req_i[base].strb;
      end
    end
  end

  // -------------------------------------------------------------------------
  // Debug statistics (simulation only, NOC_DEBUG_COUNTERS != 0)
  // -------------------------------------------------------------------------
  // Printed by the wrapper (gen_burst_slot), together with the scalar port of the slot.
  //   stat_fire_lanes[k-1]   : accepted outputs that carried k lanes (k = 1: single, NumLanes: full)
  //   stat_single_valid[k-1] : accepted singles while k lanes were valid (k > 1: lanes were waiting
  //                            but did not merge)
  //   stat_nm_*              : singles accepted while at least two lanes were valid, by reason
  //                            another valid lane could not join the anchor. The reasons are not
  //                            exclusive (one single can count in several).
  //     locked   : merge possible now, but a single was already latched (lane skew)
  //     misalign : the anchor does not access its own word of the block (addr[3:2] != lane)
  //     noncontig: another valid lane is in a different block or not at its own word
  //     amo      : an atomic among the valid lanes
  //     rwsize   : mixed read/write or access size
  //     user     : core / tile / is_fpu / dst_tile_id differ
  //     portid   : lane k does not carry port_id k
  //   stat_stall             : cycles offered to the master xbar but not accepted
`ifndef TARGET_SYNTHESIS
`ifdef NOC_DEBUG_COUNTERS
  if (`NOC_DEBUG_COUNTERS != 0) begin : gen_dbg
    logic [63:0] stat_fire_lanes   [NumLanes];
    logic [63:0] stat_single_valid [NumLanes];
    logic [63:0] stat_nm_locked, stat_nm_misalign, stat_nm_noncontig, stat_nm_amo;
    logic [63:0] stat_nm_rwsize, stat_nm_user, stat_nm_portid;
    logic [63:0] stat_stall;

    logic fire, multi_valid;
    logic r_misalign, r_noncontig, r_amo, r_rwsize, r_user, r_portid;

    assign fire        = burst_valid_o && burst_ready_i;
    assign multi_valid = $countones(req_valid_i) > 1;

    always_comb begin
      r_misalign  = (anchor.addr[AlignBits-1:0] != AlignBits'(int'(first_comb) * ByteW));
      r_noncontig = 1'b0;
      r_amo       = 1'b0;
      r_rwsize    = 1'b0;
      r_user      = 1'b0;
      r_portid    = 1'b0;
      for (int unsigned k = 0; k < NumLanes; k++) begin
        if (req_valid_i[k]) begin
          r_noncontig |= (req_i[k].addr[AlignBits-1:0]     != AlignBits'(k * ByteW))
                      || (req_i[k].addr[AddrW-1:AlignBits] != anchor.addr[AddrW-1:AlignBits]);
          r_amo       |= (req_i[k].amo != reqrsp_pkg::AMONone);
          r_rwsize    |= (req_i[k].write != anchor.write) || (req_i[k].size != anchor.size);
          r_user      |= (req_i[k].user.core_id     != anchor.user.core_id)
                      || (req_i[k].user.tile_id     != anchor.user.tile_id)
                      || (req_i[k].user.is_fpu      != anchor.user.is_fpu)
                      || (req_i[k].user.dst_tile_id != anchor.user.dst_tile_id);
          r_portid    |= (req_i[k].user.port_id != portid_t'(k));
        end
      end
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
        stat_fire_lanes   <= '{default: '0};
        stat_single_valid <= '{default: '0};
        stat_nm_locked    <= '0;
        stat_nm_misalign  <= '0;
        stat_nm_noncontig <= '0;
        stat_nm_amo       <= '0;
        stat_nm_rwsize    <= '0;
        stat_nm_user      <= '0;
        stat_nm_portid    <= '0;
        stat_stall        <= '0;
      end else begin
        if (burst_valid_o && !burst_ready_i) stat_stall <= stat_stall + 64'd1;
        if (fire) begin
          stat_fire_lanes[$countones(sel_mask) - 1] <= stat_fire_lanes[$countones(sel_mask) - 1] + 64'd1;
          if (!use_merge) begin
            stat_single_valid[$countones(req_valid_i) - 1] <=
              stat_single_valid[$countones(req_valid_i) - 1] + 64'd1;
            if (multi_valid) begin
              if (merge_comb)  stat_nm_locked    <= stat_nm_locked    + 64'd1;
              if (r_misalign)  stat_nm_misalign  <= stat_nm_misalign  + 64'd1;
              if (r_noncontig) stat_nm_noncontig <= stat_nm_noncontig + 64'd1;
              if (r_amo)       stat_nm_amo       <= stat_nm_amo       + 64'd1;
              if (r_rwsize)    stat_nm_rwsize    <= stat_nm_rwsize    + 64'd1;
              if (r_user)      stat_nm_user      <= stat_nm_user      + 64'd1;
              if (r_portid)    stat_nm_portid    <= stat_nm_portid    + 64'd1;
            end
          end
        end
      end
    end
  end
`endif
`endif

endmodule : cachepool_rg_burst_pack


// ---------------------------------------------------------------------------
// Eject-side burst splitter (inter-group NoC), one per wide request channel
// ---------------------------------------------------------------------------
// Turns the wide eject flit back into the narrow lane requests the slave xbar saw before bursts:
//   burst  (burst_mask != 0): one request on every output lane m with burst_mask[m] set,
//          addr (block base) + 4m, word m / strb m, user.port_id = hdr.src_port_id = m,
//          user.req_id = req_id (m = 0) or burst_req_id[m-1] (m > 0)
//   single (burst_mask == 0): one request on output lane (port_id % NumLanes), unchanged
//          (the scalar port, port_id >= NumLanes, shares the output of lane port_id % NumLanes,
//          exactly like it shared the NoC channel before)
// burst_mask / burst_req_id are cleared, so everything behind this block is identical to a
// build without bursts, including the response path. Output lane m feeds slave xbar input
// (tile, wide channel + m), i.e. the plane its response returns on (rg_noc_chan).
// The flit is consumed once every wanted lane has accepted it (per-lane done bits).
module cachepool_rg_burst_split
  import cachepool_pkg::*;
(
  input  logic                                     clk_i,
  input  logic                                     rst_ni,
  input  noc_group_req_t                           req_i,
  input  logic                                     req_valid_i,
  output logic                                     req_ready_o,
  output noc_group_nreq_t [NrSpatzVectorPorts-1:0] req_o,
  output logic            [NrSpatzVectorPorts-1:0] req_valid_o,
  input  logic            [NrSpatzVectorPorts-1:0] req_ready_i
);

  localparam int unsigned NumLanes = NrSpatzVectorPorts;
  localparam int unsigned DataW    = $bits(narrow_data_t);
  localparam int unsigned ByteW    = DataW / 8;
  localparam int unsigned IdxW     = $clog2(NumLanes);

  logic                is_burst;
  logic [IdxW-1:0]     single_lane;
  logic [NumLanes-1:0] want, fire, done_q, done_d;
  logic                all_done;

  assign is_burst    = rg_is_burst(req_i.payload.user.burst_mask);
  assign single_lane = req_i.payload.user.port_id[IdxW-1:0];
  // A burst only fans out to its masked lanes (holes are skipped, they need no done bit).
  assign want        = is_burst ? NumLanes'(req_i.payload.user.burst_mask)
                                : (NumLanes'(1) << single_lane);

  for (genvar m = 0; m < NumLanes; m++) begin : gen_lane
    noc_group_nreq_t lane_flit;

    always_comb begin
      lane_flit                           = '0;
      lane_flit.hdr                       = req_i.hdr;
      lane_flit.payload.write             = req_i.payload.write;
      lane_flit.payload.amo               = req_i.payload.amo;
      lane_flit.payload.size              = req_i.payload.size;
      lane_flit.payload.user              = req_i.payload.user;
      lane_flit.payload.user.burst_mask   = '0;
      lane_flit.payload.user.burst_req_id = '0;
      if (is_burst) begin
        lane_flit.hdr.src_port_id         = portid_t'(m);
        lane_flit.payload.addr            = req_i.payload.addr + narrow_addr_t'(m * ByteW);
        lane_flit.payload.data            = req_i.payload.data[m*DataW +: DataW];
        lane_flit.payload.strb            = req_i.payload.strb[m*ByteW +: ByteW];
        lane_flit.payload.user.port_id    = portid_t'(m);
        if (m > 0) begin
          lane_flit.payload.user.req_id   = req_i.payload.user.burst_req_id[(m > 0) ? m - 1 : 0];
        end
      end else begin
        lane_flit.payload.addr            = req_i.payload.addr;
        lane_flit.payload.data            = req_i.payload.data[DataW-1:0];
        lane_flit.payload.strb            = req_i.payload.strb[ByteW-1:0];
      end
    end

    assign req_o[m]       = lane_flit;
    assign req_valid_o[m] = req_valid_i && want[m] && !done_q[m];
    assign fire[m]        = req_valid_o[m] && req_ready_i[m];
  end

  assign all_done    = &(~want | done_q | fire);
  assign req_ready_o = req_valid_i && all_done;

  always_comb begin
    done_d = done_q | fire;
    if (req_valid_i && all_done) done_d = '0;
  end

  `FF(done_q, done_d, '0, clk_i, rst_ni)

  `ASSERT(SplitBurstAligned,
          req_valid_i && is_burst |-> (req_i.payload.addr[$clog2(NumLanes * ByteW)-1:0] == '0),
          clk_i, !rst_ni,
          "cachepool_rg_burst_split: burst address not aligned to the block")

endmodule : cachepool_rg_burst_split
`endif

module cachepool_group_noc_wrapper
  import cachepool_pkg::*;
  import floo_pkg::*;
  import spatz_pkg::*;
  import fpnew_pkg::fpu_implementation_t;
  import snitch_pma_pkg::snitch_pma_t;
  import snitch_icache_pkg::icache_l1_events_t;
  #(
    parameter int                     unsigned               AxiAddrWidth                       = 48,
    parameter int                     unsigned               AxiDataWidth                       = 512,
    parameter int                     unsigned               AxiIdWidthIn                       = 2,
    parameter int                     unsigned               AxiIdWidthOut                      = 2,
    parameter int                     unsigned               AxiUserWidth                       = 1,
    parameter logic                            [31:0]        BootAddr                           = 32'h0,
    parameter logic                            [31:0]        UartAddr                           = 32'h0,
    parameter int                     unsigned               NumCC                              = 0,
    parameter int                     unsigned               TCDMDepth                          = 1024,
    parameter int                     unsigned               ClusterPeriphSize                  = 64,
    parameter int                     unsigned               NrBanks                            = 2 * NumCC,
    parameter int                     unsigned               ICacheLineWidth                    = 0,
    parameter int                     unsigned               ICacheLineCount                    = 0,
    parameter int                     unsigned               ICacheSets                         = 0,
    parameter fpu_implementation_t                           FPUImplementation                  = fpu_implementation_t'(0),
    parameter int                     unsigned               NumSpatzFPUs                       = 1,
    parameter int                     unsigned               NumSpatzIPUs                       = 1,
    parameter snitch_pma_t                                   SnitchPMACfg                       = '0,
    parameter int                     unsigned               NumIntOutstandingLoads             = 1,
    parameter int                     unsigned               NumIntOutstandingMem               = 4,
    parameter int                     unsigned               NumSpatzOutstandingLoads           = 4,
    parameter bit                                            RegisterOffloadRsp                 = 1,
    parameter bit                                            RegisterOffloadReq                 = 0,
    parameter bit                                            RegisterCoreReq                    = 0,
    parameter bit                                            RegisterCoreRsp                    = 0,
    parameter bit                                            RegisterTCDMCuts                   = 1'b0,
    parameter bit                                            RegisterExt                        = 1'b0,
    parameter bit                                            RegisterBarrier                    = 1'b0,
    parameter axi_pkg::xbar_latency_e                        XbarLatency                        = axi_pkg::CUT_ALL_PORTS,
    parameter int                     unsigned               MaxMstTrans                        = 4,
    parameter int                     unsigned               MaxSlvTrans                        = 4,
    parameter type                                           axi_in_req_t                       = logic,
    parameter type                                           axi_in_resp_t                      = logic,
    parameter type                                           axi_out_req_t                      = logic,
    parameter type                                           axi_out_resp_t                     = logic,
    parameter type                                           impl_in_t                          = logic,
    parameter int                     unsigned               MemoryMacroLatency                 = 1 + RegisterTCDMCuts,
    parameter int                     unsigned               NrSramCfg                          = 1,
    /// Folded data bank configuration (0 = auto: min(4, L1AssoPerCtrl)).
    parameter bit                                            UseFoldedDataBanks                 = 1'b1,
    parameter int                     unsigned               FoldWayGroup                       = 0,
    /// Use hash-based way selection (1 way per lookup, no LRU).
    parameter bit                                            UseHashWaySelect                   = 1'b1,
    /// Enable the SRAM forwarding buffer (default on; requires UseHashWaySelect).
    parameter bit                                            UseForwardingBuffer                = 1'b1
  ) (
    input  logic                                                          clk_i,
    input  logic                                                          rst_ni,
    input  logic                                                          debug_req_i,
    input  logic                                                          meip_i,
    input  logic                                                          mtip_i,
    input  logic                                                          msip_i,
    input  logic              [9:0]                                       hart_base_id_i,
    input  logic              [TileIDWidth-1:0]                           tile_base_id_i,
    input  axi_addr_t                                                     cluster_base_addr_i,
    // L2 refill TCDM mesh: 4 directions (North=0, East=1, South=2, West=3)
    output l2_noc_req_t [3:0] l2_req_o,
    output logic        [3:0] l2_req_valid_o,
    input  logic        [3:0] l2_req_ready_i,
    input  l2_noc_req_t [3:0] l2_req_i,
    input  logic        [3:0] l2_req_valid_i,
    output logic        [3:0] l2_req_ready_o,
    output l2_noc_rsp_t [3:0] l2_rsp_o,
    output logic        [3:0] l2_rsp_valid_o,
    input  logic        [3:0] l2_rsp_ready_i,
    input  l2_noc_rsp_t [3:0] l2_rsp_i,
    input  logic        [3:0] l2_rsp_valid_i,
    output logic        [3:0] l2_rsp_ready_o,
    // Narrow L2 mesh (peripheral accesses, group configuration): same 4 directions
    output peri_noc_req_t [3:0] peri_req_o,
    output logic          [3:0] peri_req_valid_o,
    input  logic          [3:0] peri_req_ready_i,
    input  peri_noc_req_t [3:0] peri_req_i,
    input  logic          [3:0] peri_req_valid_i,
    output logic          [3:0] peri_req_ready_o,
    output peri_noc_rsp_t [3:0] peri_rsp_o,
    output logic          [3:0] peri_rsp_valid_o,
    input  logic          [3:0] peri_rsp_ready_i,
    input  peri_noc_rsp_t [3:0] peri_rsp_i,
    input  logic          [3:0] peri_rsp_valid_i,
    output logic          [3:0] peri_rsp_ready_o,
    // L2 mesh (wide and narrow): endpoint ID and source-routing table from floogen
    input  floo_cachepool_noc_pkg::id_t                                                     l2_id_i,
    input  floo_cachepool_noc_pkg::route_t [floo_cachepool_noc_pkg::RouteCfg.NumRoutes-1:0] l2_route_table_i,
    output icache_l1_events_t [NumCC-1:0]                                 icache_events_o,
    // Flush interlock from the cluster peripheral; the rest of the L1D/xbar configuration
    // arrives over the narrow L2 mesh at the group configuration register.
    input  logic              [NumTilesPerGroup-1:0]                      l1d_busy_i,
    input  impl_in_t          [NrSramCfg-1:0]                             impl_i,
    output logic                                                          error_o,
    // XY coordinates of this group in the inter-group mesh
    input  group_xy_id_t                                                  group_xy_id_i,
    // Inter-group req mesh: 4 directions (N=0,E=1,S=2,W=3)
    //   dim1: direction, dim2: tile*NumNoCPortsPerTile+channel
    output noc_group_req_t [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_req_o,
    output logic           [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_req_valid_o,
    input  logic           [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_req_ready_i,
    input  noc_group_req_t [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_req_i,
    input  logic           [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_req_valid_i,
    output logic           [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_req_ready_o,
    // Inter-group rsp mesh
    output noc_group_rsp_t [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_rsp_o,
    output logic           [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_rsp_valid_o,
    input  logic           [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_rsp_ready_i,
    input  noc_group_rsp_t [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_rsp_i,
    input  logic           [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_rsp_valid_i,
    output logic           [3:0][NumTilesPerGroup*NumNoCPortsPerTile-1:0] noc_rsp_ready_o,
    // Direct-wire barrier to cluster level (group-level barrier resolves
    // group-local rounds internally, only forwarding when needed), one per slot
    output logic                                    [NumBarrierSlots-1:0] group_barrier_o,
    input  logic                                    [NumBarrierSlots-1:0] barrier_done_i
  );


  // -------------------------------------------------------------------------
  // Localparams
  // -------------------------------------------------------------------------
  localparam int unsigned NumRemoteGroupPortTile  = (NumRemoteGroupPortCore == 0) ? 1
                                                    : NumRemoteGroupPortCore * NrTCDMPortsPerCore;
  localparam int unsigned NumRemoteGroupPortGroup = NumRemoteGroupPortTile * NumTilesPerGroup;
  localparam int unsigned NumNoCPortsGroup        = NumNoCPortsPerTile * NumTilesPerGroup;
  localparam int unsigned SlvXbarSelW             = (NumRemoteGroupPortGroup > 1) ? $clog2(NumRemoteGroupPortGroup) : 1;
  localparam int unsigned MstXbarSelW             = (NumNoCPortsGroup > 1) ? $clog2(NumNoCPortsGroup) : 1;

  // -- Struct / xbar field widths (always >= 1 to avoid zero-width ports) ------
  // Must match tcdm_cache_interco.sv's CacheBankBits: slices the same untouched address field.
  localparam int unsigned NocCacheBankBits  = $clog2(NumL1CtrlTile);
  localparam int unsigned NocAddrTileWidth  = (NumTilesPerGroup > 1) ? $clog2(NumTilesPerGroup) : 1;
  // Bit counts inside dst_tile_id (0 when that dimension is 1). Group id is row-major
  // (gy * NumGroupsX + gx), so dst_tile_id = {group_y, group_x, local_tile}.
  localparam int unsigned NocGroupOffset    = $clog2(NumTilesPerGroup);
  localparam int unsigned NocGroupBitsX     = (NumGroupsX > 1) ? $clog2(NumGroupsX) : 0;
  localparam int unsigned NocGroupBitsY     = (NumGroupsY > 1) ? $clog2(NumGroupsY) : 0;

  // Slot / flat port / NoC channel mapping: cachepool_pkg::{rg_slot, rg_flat_port, rg_noc_chan}.
`ifndef TARGET_SYNTHESIS
  // The slot is core_id % NumRemoteGroupPortCore: it must be uniform over the cores of a tile.
  // Bare `initial assert`: ASSERT_INIT expands to nothing (INC_ASSERT unset).
  initial assert (NumRemoteGroupPortCore == 0 || (NumCoresTile % NumRemoteGroupPortCore) == 0)
    else $fatal(1, "cachepool_group_noc_wrapper: NumCoresTile must be a multiple of NumRemoteGroupPortCore (slot = core_id %% NumRemoteGroupPortCore).");
`endif


  // -------------------------------------------------------------------------
  // Group ↔ wrapper boundary signals
  // -------------------------------------------------------------------------
  remote_group_req_t [NumRemoteGroupPortGroup-1:0] remote_group_req_to_group;
  remote_group_rsp_t [NumRemoteGroupPortGroup-1:0] remote_group_rsp_from_group;
  remote_group_req_t [NumRemoteGroupPortGroup-1:0] remote_group_req_from_group;
  remote_group_rsp_t [NumRemoteGroupPortGroup-1:0] remote_group_rsp_to_group;


  // Input cut on the flush interlock. The barrier link is not cut
  // here -- it is optionally cut inside cachepool_group itself, controlled
  // by RegisterBarrier, on top of the group_barrier FSM's own registered state.
  logic       [NumTilesPerGroup-1:0]      l1d_busy_d,       l1d_busy_q;

  `FF(l1d_busy_q,       l1d_busy_d,       '0, clk_i, rst_ni)

  assign l1d_busy_d            = l1d_busy_i;

  // L1D/xbar configuration of the tiles, held by the group configuration register (i_group_cfg)
  // and written by the cluster peripheral over the narrow L2 mesh.
  xbar_offset_t                           dynamic_offset_q;
  logic       [L1PrivWidth-1:0]           l1d_private_q;
  axi_addr_t                              private_start_addr_q;
  logic                                   l1d_bypass_q;
  logic                                   icache_prefetch_enable;
  cache_insn_t                            l1d_insn_q;
  logic                                   l1d_insn_valid_q;
  logic       [NumTilesPerGroup-1:0]      l1d_insn_ready;

  // -------------------------------------------------------------------------
  // Mesh signals [tile][ch][dir=3:0] and transposition to/from ports
  // -------------------------------------------------------------------------
  noc_group_req_t [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] req_mesh_out;
  logic           [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] req_mesh_out_valid;
  logic           [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] req_mesh_out_ready;
  noc_group_req_t [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] req_mesh_in;
  logic           [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] req_mesh_in_valid;
  logic           [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] req_mesh_in_ready;

  noc_group_rsp_t [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] rsp_mesh_out;
  logic           [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] rsp_mesh_out_valid;
  logic           [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] rsp_mesh_out_ready;
  noc_group_rsp_t [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] rsp_mesh_in;
  logic           [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] rsp_mesh_in_valid;
  logic           [NumTilesPerGroup-1:0][NumNoCPortsPerTile-1:0][3:0] rsp_mesh_in_ready;

  for (genvar t = 0; t < NumTilesPerGroup; t++) begin : gen_mesh_trans_t
    for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_mesh_trans_n
      for (genvar d = 0; d < 4; d++) begin : gen_mesh_trans_d
        // Mute the channel when not valid for debugging
        assign noc_req_o[d][t*NumNoCPortsPerTile+n]        = req_mesh_out_valid[t][n][d] ? req_mesh_out[t][n][d] : '0;
        assign noc_req_valid_o[d][t*NumNoCPortsPerTile+n]  = req_mesh_out_valid[t][n][d];
        assign req_mesh_out_ready[t][n][d]                 = noc_req_ready_i[d][t*NumNoCPortsPerTile+n];
        assign req_mesh_in[t][n][d]                        = noc_req_i[d][t*NumNoCPortsPerTile+n];
        assign req_mesh_in_valid[t][n][d]                  = noc_req_valid_i[d][t*NumNoCPortsPerTile+n];
        assign noc_req_ready_o[d][t*NumNoCPortsPerTile+n]  = req_mesh_in_ready[t][n][d];

        assign noc_rsp_o[d][t*NumNoCPortsPerTile+n]        = rsp_mesh_out_valid[t][n][d] ? rsp_mesh_out[t][n][d] : '0;
        assign noc_rsp_valid_o[d][t*NumNoCPortsPerTile+n]  = rsp_mesh_out_valid[t][n][d];
        assign rsp_mesh_out_ready[t][n][d]                 = noc_rsp_ready_i[d][t*NumNoCPortsPerTile+n];
        assign rsp_mesh_in[t][n][d]                        = noc_rsp_i[d][t*NumNoCPortsPerTile+n];
        assign rsp_mesh_in_valid[t][n][d]                  = noc_rsp_valid_i[d][t*NumNoCPortsPerTile+n];
        assign noc_rsp_ready_o[d][t*NumNoCPortsPerTile+n]  = rsp_mesh_in_ready[t][n][d];
      end
    end
  end


  if (NumRemoteGroupPortCore > 0) begin : gen_noc

    // -----------------------------------------------------------------------
    // Router inject/eject signals (flat 1D index noc_port = t*NumNoCPortsPerTile+n)
    // -----------------------------------------------------------------------
    noc_group_req_t [NumNoCPortsGroup-1:0] packed_req;
    logic           [NumNoCPortsGroup-1:0] packed_req_valid;
    logic           [NumNoCPortsGroup-1:0] packed_req_ready;

    noc_group_req_t [NumNoCPortsGroup-1:0] eject_req;
    logic           [NumNoCPortsGroup-1:0] eject_req_valid;
    logic           [NumNoCPortsGroup-1:0] eject_req_ready;

    // Narrow (one lane access per entry) request flits that feed the slave xbar. In a non-burst
    // build they are the eject flits; in a burst build they come out of the burst splitters.
    noc_group_nreq_t [NumNoCPortsGroup-1:0] slv_in_req;
    logic            [NumNoCPortsGroup-1:0] slv_in_req_valid;
    logic            [NumNoCPortsGroup-1:0] slv_in_req_ready;

    noc_group_rsp_t [NumNoCPortsGroup-1:0] inject_rsp;
    logic           [NumNoCPortsGroup-1:0] inject_rsp_valid;
    logic           [NumNoCPortsGroup-1:0] inject_rsp_ready;

    noc_group_rsp_t [NumNoCPortsGroup-1:0] eject_rsp;
    logic           [NumNoCPortsGroup-1:0] eject_rsp_valid;
    logic           [NumNoCPortsGroup-1:0] eject_rsp_ready;

    // Master xbar output (one concentrated req/rsp channel per tile/channel)
    noc_group_req_chan_t    [NumNoCPortsGroup-1:0] mst_xbar_req;
    logic                   [NumNoCPortsGroup-1:0] mst_xbar_req_valid;
    logic                   [NumNoCPortsGroup-1:0] mst_xbar_req_ready;

    // Slave xbar signals
    noc_group_nreq_t [NumRemoteGroupPortGroup-1:0] slv_xbar_mst_req;
    logic           [NumRemoteGroupPortGroup-1:0] slv_xbar_mst_req_valid;
    logic           [NumRemoteGroupPortGroup-1:0] slv_xbar_mst_req_ready;
    noc_group_rsp_t [NumRemoteGroupPortGroup-1:0] slv_xbar_mst_rsp;
    logic           [NumRemoteGroupPortGroup-1:0] slv_xbar_mst_rsp_valid;
    logic           [NumRemoteGroupPortGroup-1:0] slv_xbar_mst_rsp_ready;
    noc_group_rsp_t [NumNoCPortsGroup-1:0] slv_xbar_slv_rsp;
    logic           [NumNoCPortsGroup-1:0] slv_xbar_slv_rsp_valid;
    logic           [NumNoCPortsGroup-1:0] slv_xbar_slv_rsp_ready;

    logic [NumNoCPortsGroup-1:0][SlvXbarSelW-1:0]        slv_xbar_slv_sel;
    logic [NumRemoteGroupPortGroup-1:0][MstXbarSelW-1:0] slv_xbar_mst_sel;

`ifndef TARGET_SYNTHESIS
`ifdef NOC_DEBUG_COUNTERS
    // Per-link/per-port counters to localize long valid&&!ready stretches.
    logic [63:0] dbg_mst_slv_req_stall   [NumRemoteGroupPortGroup-1:0];
    logic [63:0] dbg_mst_slv_req_fire    [NumRemoteGroupPortGroup-1:0];
    logic [63:0] dbg_mst_req_stall       [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_mst_req_fire        [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_packed_req_stall    [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_packed_req_fire     [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_eject_req_stall     [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_eject_req_fire      [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_slv_mst_req_stall   [NumRemoteGroupPortGroup-1:0];
    logic [63:0] dbg_slv_mst_req_fire    [NumRemoteGroupPortGroup-1:0];

    always_ff @(posedge clk_i or negedge rst_ni) begin : proc_noc_debug_counters
      if (!rst_ni) begin
        dbg_mst_slv_req_stall <= '{default: '0};
        dbg_mst_slv_req_fire  <= '{default: '0};
        dbg_mst_req_stall     <= '{default: '0};
        dbg_mst_req_fire      <= '{default: '0};
        dbg_packed_req_stall  <= '{default: '0};
        dbg_packed_req_fire   <= '{default: '0};
        dbg_eject_req_stall   <= '{default: '0};
        dbg_eject_req_fire    <= '{default: '0};
        dbg_slv_mst_req_stall <= '{default: '0};
        dbg_slv_mst_req_fire  <= '{default: '0};
      end else begin
        for (int unsigned t = 0; t < NumTilesPerGroup; t++) begin
          for (int unsigned p = 0; p < NumRemoteGroupPortTile; p++) begin
            automatic int unsigned port = t * NumRemoteGroupPortTile + p;
            if (remote_group_req_from_group[port].q_valid && !remote_group_rsp_to_group[port].q_ready)
              dbg_mst_slv_req_stall[port] <= dbg_mst_slv_req_stall[port] + 64'd1;
            if (remote_group_req_from_group[port].q_valid && remote_group_rsp_to_group[port].q_ready)
              dbg_mst_slv_req_fire[port] <= dbg_mst_slv_req_fire[port] + 64'd1;

            if (slv_xbar_mst_req_valid[port] && !slv_xbar_mst_req_ready[port])
              dbg_slv_mst_req_stall[port] <= dbg_slv_mst_req_stall[port] + 64'd1;
            if (slv_xbar_mst_req_valid[port] && slv_xbar_mst_req_ready[port])
              dbg_slv_mst_req_fire[port] <= dbg_slv_mst_req_fire[port] + 64'd1;
          end

          for (int unsigned n = 0; n < NumNoCPortsPerTile; n++) begin
            automatic int unsigned noc_port = t * NumNoCPortsPerTile + n;
            if (mst_xbar_req_valid[noc_port] && !mst_xbar_req_ready[noc_port])
              dbg_mst_req_stall[noc_port] <= dbg_mst_req_stall[noc_port] + 64'd1;
            if (mst_xbar_req_valid[noc_port] && mst_xbar_req_ready[noc_port])
              dbg_mst_req_fire[noc_port] <= dbg_mst_req_fire[noc_port] + 64'd1;

            if (packed_req_valid[noc_port] && !packed_req_ready[noc_port])
              dbg_packed_req_stall[noc_port] <= dbg_packed_req_stall[noc_port] + 64'd1;
            if (packed_req_valid[noc_port] && packed_req_ready[noc_port])
              dbg_packed_req_fire[noc_port] <= dbg_packed_req_fire[noc_port] + 64'd1;

            if (eject_req_valid[noc_port] && !eject_req_ready[noc_port])
              dbg_eject_req_stall[noc_port] <= dbg_eject_req_stall[noc_port] + 64'd1;
            if (eject_req_valid[noc_port] && eject_req_ready[noc_port])
              dbg_eject_req_fire[noc_port] <= dbg_eject_req_fire[noc_port] + 64'd1;
          end
        end
      end
    end
`endif
`endif


    // -----------------------------------------------------------------------
    // Master-side per-tile concentration xbar + flit packing
    // -----------------------------------------------------------------------
    for (genvar t = 0; t < NumTilesPerGroup; t++) begin : gen_mst_t
      localparam int unsigned MstRspSelWidth = (NumRemoteGroupPortTile > 1)
                                              ? $clog2(NumRemoteGroupPortTile) : 1;

      remote_group_req_chan_t [NumRemoteGroupPortTile-1:0] mst_slv_req;
      logic                   [NumRemoteGroupPortTile-1:0] mst_slv_req_valid;
      logic                   [NumRemoteGroupPortTile-1:0] mst_slv_req_ready;
      remote_group_rsp_chan_t [NumRemoteGroupPortTile-1:0] mst_slv_rsp;
      logic                   [NumRemoteGroupPortTile-1:0] mst_slv_rsp_valid;
      logic                   [NumRemoteGroupPortTile-1:0] mst_slv_rsp_ready;
      remote_group_rsp_chan_t [NumNoCPortsPerTile-1:0]     eject_rsp_payload;
      logic [NumNoCPortsPerTile-1:0][MstRspSelWidth-1:0]   mst_xbar_mst_sel;
      logic [NumNoCPortsPerTile-1:0][MstRspSelWidth-1:0]   mst_xbar_slv_selected;

      for (genvar p = 0; p < NumRemoteGroupPortTile; p++) begin : gen_mst_port_p
        assign mst_slv_req[p]       = remote_group_req_from_group[t*NumRemoteGroupPortTile+p].q;
        assign mst_slv_req_valid[p] = remote_group_req_from_group[t*NumRemoteGroupPortTile+p].q_valid;
        assign remote_group_rsp_to_group[t*NumRemoteGroupPortTile+p].q_ready = mst_slv_req_ready[p];
        assign remote_group_rsp_to_group[t*NumRemoteGroupPortTile+p].p       = mst_slv_rsp[p];
        assign remote_group_rsp_to_group[t*NumRemoteGroupPortTile+p].p_valid = mst_slv_rsp_valid[p];
        assign mst_slv_rsp_ready[p] = remote_group_req_from_group[t*NumRemoteGroupPortTile+p].p_ready;
      end

      for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_mst_eject_n
        localparam int unsigned noc_port = t * NumNoCPortsPerTile + n;
        assign eject_rsp_payload[n]  = eject_rsp[noc_port].payload;
        assign mst_xbar_mst_sel[n]   = MstRspSelWidth'(
          rg_flat_port(eject_rsp_payload[n].user.core_id, eject_rsp[noc_port].hdr.src_port_id));
      end

      // Flat port layout: p = j + r * NrTCDMPortsPerCore, for slot r and lane/core index j.
      // When there are multiple remote slots per interco, the slot index must participate in the
      // channel mapping as well; otherwise all r>0 ports of the same lane collapse onto the same
      // NoC channel and the response path can no longer match the original request.
      // The scalar Snitch port shares the channel of lane 0 within its slot; the remaining data
      // lanes each have their own channel.
      localparam int unsigned NocMstSelWidth = (NumNoCPortsPerTile > 1)
                                               ? $clog2(NumNoCPortsPerTile) : 1;
      logic [NumRemoteGroupPortTile-1:0][NocMstSelWidth-1:0] noc_mst_sel;
      for (genvar p = 0; p < NumRemoteGroupPortTile; p++) begin : gen_noc_mst_sel
        localparam int unsigned j = p % NrTCDMPortsPerCore;
        localparam int unsigned r = p / NrTCDMPortsPerCore;
        assign noc_mst_sel[p] = NocMstSelWidth'(rg_noc_chan_jr(r, j));
      end

      // noc_mst_sel only ever produces channels r*NrSpatzVectorPorts + lane, i.e. at most
      // RgNumSlots * NrSpatzVectorPorts distinct channels. Any channel beyond that stays idle.
      // (Old config: 4 <= 1*4, new config: 16 <= 4*4, neither warns.)
      if (NumNoCPortsPerTile > RgNumSlots * NrSpatzVectorPorts) begin : gen_idle_channels
        initial $warning(
          "WARNING: NumNoCPortsPerTile (%0d) > NumRemoteGroupPortCore * NrSpatzVectorPorts (%0d); the surplus channels are never used",
          NumNoCPortsPerTile, RgNumSlots * NrSpatzVectorPorts
        );
      end

`ifdef RG_BURST_EN
      // -----------------------------------------------------------------------
      // Burst build: fuse in front of the master xbar, bypass the xbar for responses
      // -----------------------------------------------------------------------
      // Requests: the NrSpatzVectorPorts vector lanes of every slot go through
      // cachepool_rg_burst_pack (one wide request per cycle: every lane that hits the anchor
      // lane's block at its own word is fused, holes allowed, otherwise one single lane). That output and the slot's scalar port(s) are
      // arbitrated by the master xbar onto the slot's wide NoC channel, the lane-0 channel
      // rg_noc_chan_jr(r, 0). The other request channels of the tile stay idle.
      //
      // Responses are NOT fused. They return per lane over the narrow response network on the
      // channel of their lane (rg_noc_chan, as without bursts), so they no longer belong to an
      // output of the (wide) request xbar. Every response is routed straight to the flat port
      // (rg_flat_port) it was issued from. The slot's scalar port is told apart from lane 0 by
      // hdr.src_port_id, exactly as before.
      localparam int unsigned NumWideCh = NumNoCPortsPerTile / NrSpatzVectorPorts;
      localparam int unsigned WideSelW  = (NumWideCh > 1) ? $clog2(NumWideCh) : 1;
      localparam int unsigned NumMstInp = RgNumSlots * (1 + NumScalarPerCC);

      noc_group_req_chan_t [NumMstInp-1:0]               burst_inp_req;
      logic                [NumMstInp-1:0]               burst_inp_valid;
      logic                [NumMstInp-1:0]               burst_inp_ready;
      logic                [NumMstInp-1:0][WideSelW-1:0] burst_inp_sel;
      noc_group_req_chan_t [NumWideCh-1:0]               burst_out_req;
      logic                [NumWideCh-1:0]               burst_out_valid;
      logic                [NumWideCh-1:0]               burst_out_ready;

      for (genvar r = 0; r < RgNumSlots; r++) begin : gen_burst_slot
        localparam int unsigned PBase = r * NrTCDMPortsPerCore;
        localparam int unsigned IBase = r * (1 + NumScalarPerCC);

        cachepool_rg_burst_pack i_burst_pack (
          .clk_i,
          .rst_ni,
          .req_i         ( mst_slv_req      [PBase +: NrSpatzVectorPorts] ),
          .req_valid_i   ( mst_slv_req_valid[PBase +: NrSpatzVectorPorts] ),
          .req_ready_o   ( mst_slv_req_ready[PBase +: NrSpatzVectorPorts] ),
          .burst_o       ( burst_inp_req    [IBase]                       ),
          .burst_valid_o ( burst_inp_valid  [IBase]                       ),
          .burst_ready_i ( burst_inp_ready  [IBase]                       )
        );
        assign burst_inp_sel[IBase] = WideSelW'(rg_noc_chan_jr(r, 0) / NrSpatzVectorPorts);

        // Scalar port(s) of the slot: widened to a single (burst_mask = 0) wide request.
        for (genvar s = 0; s < NumScalarPerCC; s++) begin : gen_scalar
          localparam int unsigned P = PBase + NrSpatzVectorPorts + s;
          localparam int unsigned I = IBase + 1 + s;
          noc_group_req_chan_t scalar_chan;

          always_comb begin
            scalar_chan                           = '0;
            scalar_chan.addr                      = mst_slv_req[P].addr;
            scalar_chan.write                     = mst_slv_req[P].write;
            scalar_chan.amo                       = mst_slv_req[P].amo;
            scalar_chan.data[$bits(narrow_data_t)-1:0] = mst_slv_req[P].data;
            scalar_chan.strb[$bits(narrow_strb_t)-1:0] = mst_slv_req[P].strb;
            scalar_chan.size                      = mst_slv_req[P].size;
            scalar_chan.user                      = mst_slv_req[P].user;
            scalar_chan.user.burst_mask           = '0;
            scalar_chan.user.burst_req_id         = '0;
          end

          assign burst_inp_req  [I]   = scalar_chan;
          assign burst_inp_valid[I]   = mst_slv_req_valid[P];
          assign mst_slv_req_ready[P] = burst_inp_ready[I];
          assign burst_inp_sel  [I]   = WideSelW'(rg_noc_chan_jr(r, 0) / NrSpatzVectorPorts);
        end

        // Debug statistics of the slot (simulation only): lane statistics come from the packer,
        // the scalar (Snitch) port bypasses it and is counted here.
        //   scalar fire   : scalar requests accepted on the slot's wide channel
        //   scalar block  : of those, accepted while the packer output was waiting (the scalar
        //                   took the wide channel from the vector lanes)
`ifndef TARGET_SYNTHESIS
`ifdef NOC_DEBUG_COUNTERS
        if (`NOC_DEBUG_COUNTERS != 0) begin : gen_dbg
          logic [63:0] stat_scalar_fire, stat_scalar_block;

          always_ff @(posedge clk_i or negedge rst_ni) begin
            if (!rst_ni) begin
              stat_scalar_fire  <= '0;
              stat_scalar_block <= '0;
            end else begin
              for (int unsigned s = 0; s < NumScalarPerCC; s++) begin
                if (burst_inp_valid[IBase + 1 + s] && burst_inp_ready[IBase + 1 + s]) begin
                  stat_scalar_fire <= stat_scalar_fire + 64'd1;
                  if (burst_inp_valid[IBase] && !burst_inp_ready[IBase])
                    stat_scalar_block <= stat_scalar_block + 64'd1;
                end
              end
            end
          end

          final begin
            automatic string fires = "", waits = "";
            automatic logic [63:0] lane_total = '0;
            for (int unsigned k = 0; k < NrSpatzVectorPorts; k++) begin
              fires = {fires, $sformatf(" %0d=%0d", k + 1, i_burst_pack.gen_dbg.stat_fire_lanes[k])};
              waits = {waits, $sformatf(" %0d=%0d", k + 1, i_burst_pack.gen_dbg.stat_single_valid[k])};
              lane_total += (k + 1) * i_burst_pack.gen_dbg.stat_fire_lanes[k];
            end
            if (lane_total != 0 || stat_scalar_fire != 0) begin
              $display("[RG_BURST %m] lanes_per_req:%s | lane_singles_by_valid_lanes:%s | multi_valid_not_merged: locked=%0d misalign=%0d noncontig=%0d amo=%0d rwsize=%0d user=%0d portid=%0d | lane_reqs=%0d merged_lane_pct=%0.1f stall=%0d | scalar: fire=%0d block=%0d",
                fires, waits,
                i_burst_pack.gen_dbg.stat_nm_locked,   i_burst_pack.gen_dbg.stat_nm_misalign,
                i_burst_pack.gen_dbg.stat_nm_noncontig, i_burst_pack.gen_dbg.stat_nm_amo,
                i_burst_pack.gen_dbg.stat_nm_rwsize,   i_burst_pack.gen_dbg.stat_nm_user,
                i_burst_pack.gen_dbg.stat_nm_portid,
                lane_total,
                (lane_total != 0) ? 100.0 * real'(lane_total - i_burst_pack.gen_dbg.stat_fire_lanes[0])
                                          / real'(lane_total) : 0.0,
                i_burst_pack.gen_dbg.stat_stall,
                stat_scalar_fire, stat_scalar_block);
            end
          end
        end
`endif
`endif
      end

      // Request-only use of reqrsp_xbar: its response side is not used (tied off).
      reqrsp_xbar #(
        .NumInp          ( NumMstInp               ),
        .NumOut          ( NumWideCh               ),
        .tcdm_req_chan_t ( noc_group_req_chan_t    ),
        .tcdm_rsp_chan_t ( remote_group_rsp_chan_t )
      ) i_noc_mst_xbar (
        .clk_i,
        .rst_ni,
        .slv_req_i       ( burst_inp_req   ),
        .slv_rr_i        ( '0              ),
        .slv_req_valid_i ( burst_inp_valid ),
        .slv_req_ready_o ( burst_inp_ready ),
        .slv_rsp_o       (                 ),
        .slv_rsp_valid_o (                 ),
        .slv_rsp_ready_i ( '1              ),
        .slv_sel_i       ( burst_inp_sel   ),
        .slv_selected_o  (                 ),
        .mst_req_o       ( burst_out_req   ),
        .mst_req_valid_o ( burst_out_valid ),
        .mst_req_ready_i ( burst_out_ready ),
        .mst_rsp_i       ( '0              ),
        .mst_rr_i        ( '0              ),
        .mst_rsp_valid_i ( '0              ),
        .mst_rsp_ready_o (                 ),
        .mst_sel_i       ( '0              )
      );

      // Wide channels -> NoC channel n = g * NrSpatzVectorPorts; the rest of the group is idle.
      for (genvar g = 0; g < NumWideCh; g++) begin : gen_wide_ch
        localparam int unsigned wide_port = t * NumNoCPortsPerTile + g * NrSpatzVectorPorts;
        assign mst_xbar_req      [wide_port] = burst_out_req  [g];
        assign mst_xbar_req_valid[wide_port] = burst_out_valid[g];
        assign burst_out_ready[g]            = mst_xbar_req_ready[wide_port];
        for (genvar m = 1; m < NrSpatzVectorPorts; m++) begin : gen_idle_ch
          assign mst_xbar_req      [wide_port + m] = '0;
          assign mst_xbar_req_valid[wide_port + m] = 1'b0;
        end
      end

      // Response demux: response on channel n goes to flat port mst_xbar_mst_sel[n]
      // (= rg_flat_port(core_id, hdr.src_port_id), see gen_mst_eject_n). Port p is only ever
      // reached from the channel rg_noc_chan of that port, so no arbitration is needed.
      for (genvar p = 0; p < NumRemoteGroupPortTile; p++) begin : gen_burst_rsp_p
        logic [NumNoCPortsPerTile-1:0] hit;
        remote_group_rsp_chan_t        rsp_mux;

        for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_hit
          assign hit[n] = eject_rsp_valid[t*NumNoCPortsPerTile+n]
                          && (int'(mst_xbar_mst_sel[n]) == p);
        end

        always_comb begin
          rsp_mux = '0;
          for (int unsigned n = 0; n < NumNoCPortsPerTile; n++) begin
            if (hit[n]) rsp_mux = eject_rsp_payload[n];
          end
        end

        assign mst_slv_rsp      [p] = rsp_mux;
        assign mst_slv_rsp_valid[p] = |hit;

        `ASSERT(BurstRspOneHot, $onehot0(hit), clk_i, !rst_ni,
                "cachepool_group_noc_wrapper: two response channels target the same port")
      end

      for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_burst_rsp_rdy
        // Bounds guard: while no response is ejected the select is derived from a zero/stale
        // payload and may point past the last port (X in simulation).
        assign eject_rsp_ready[t*NumNoCPortsPerTile+n] =
          (int'(mst_xbar_mst_sel[n]) < NumRemoteGroupPortTile) ? mst_slv_rsp_ready[mst_xbar_mst_sel[n]]
                                                                : 1'b0;
      end
`else
      reqrsp_xbar #(
        .NumInp          ( NumRemoteGroupPortTile   ),
        .NumOut          ( NumNoCPortsPerTile       ),
        .tcdm_req_chan_t ( remote_group_req_chan_t  ),
        .tcdm_rsp_chan_t ( remote_group_rsp_chan_t  )
      ) i_noc_mst_xbar (
        .clk_i,
        .rst_ni,
        .slv_req_i       ( mst_slv_req                                ),
        .slv_rr_i        ( '0                                         ),
        .slv_req_valid_i ( mst_slv_req_valid                          ),
        .slv_req_ready_o ( mst_slv_req_ready                          ),
        .slv_rsp_o       ( mst_slv_rsp                                ),
        .slv_rsp_valid_o ( mst_slv_rsp_valid                          ),
        .slv_rsp_ready_i ( mst_slv_rsp_ready                          ),
        .slv_sel_i       ( noc_mst_sel                                ),
        .slv_selected_o  ( mst_xbar_slv_selected                      ),
        .mst_req_o       ( mst_xbar_req      [t*NumNoCPortsPerTile+:NumNoCPortsPerTile] ),
        .mst_req_valid_o ( mst_xbar_req_valid[t*NumNoCPortsPerTile+:NumNoCPortsPerTile] ),
        .mst_req_ready_i ( mst_xbar_req_ready[t*NumNoCPortsPerTile+:NumNoCPortsPerTile] ),
        .mst_rsp_i       ( eject_rsp_payload                          ),
        .mst_rr_i        ( '0                                         ),
        .mst_rsp_valid_i ( eject_rsp_valid   [t*NumNoCPortsPerTile+:NumNoCPortsPerTile] ),
        .mst_rsp_ready_o ( eject_rsp_ready   [t*NumNoCPortsPerTile+:NumNoCPortsPerTile] ),
        .mst_sel_i       ( mst_xbar_mst_sel                           )
      );
`endif

      for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_pack_n
        localparam int unsigned noc_port = t * NumNoCPortsPerTile + n;
        assign packed_req[noc_port].hdr.collective_op   = '0;
        assign packed_req[noc_port].hdr.src_id          = group_xy_id_i;
        // Flat group_id = gy * NumGroupsX + gx (row-major), so in the
        // dst_tile_id bit field the lower group bits are X and the upper are Y:
        //   dst_tile_id = [ gy (NocGroupBitsY) | gx (NocGroupBitsX) | local_tile ]
        if (NumGroupsX > 1) begin : gen_dst_x
          assign packed_req[noc_port].hdr.dst_id.x =
            mst_xbar_req[noc_port].user.dst_tile_id[NocGroupOffset +: NocGroupBitsX];
        end else begin : gen_dst_x
          assign packed_req[noc_port].hdr.dst_id.x = '0;
        end
        if (NumGroupsY > 1) begin : gen_dst_y
          assign packed_req[noc_port].hdr.dst_id.y =
            mst_xbar_req[noc_port].user.dst_tile_id[(NocGroupOffset + NocGroupBitsX) +: NocGroupBitsY];
        end else begin : gen_dst_y
          assign packed_req[noc_port].hdr.dst_id.y = '0;
        end
        assign packed_req[noc_port].hdr.dst_id.port_id  = '0;
        assign packed_req[noc_port].hdr.src_tile_id     = group_tile_sel_t'(t);
        // The tile already stamps the lane j into user.port_id: no runtime "% 5" needed.
        assign packed_req[noc_port].hdr.src_port_id     =
          mst_xbar_req[noc_port].user.port_id;
        assign packed_req[noc_port].hdr.last            = 1'b1;
        assign packed_req[noc_port].payload             = mst_xbar_req[noc_port];
        assign packed_req_valid[noc_port]               = mst_xbar_req_valid[noc_port];
        assign mst_xbar_req_ready[noc_port]             = packed_req_ready[noc_port];

`ifdef RG_BURST_EN
        // A burst must be a legal one: at least two lanes, base lane 0 (never the scalar port).
        `ASSERT(BurstMaskLegal,
                packed_req_valid[noc_port] |->
                  (mst_xbar_req[noc_port].user.burst_mask == '0) ||
                  ($countones(mst_xbar_req[noc_port].user.burst_mask) > 1 &&
                   mst_xbar_req[noc_port].user.port_id == '0),
                clk_i, !rst_ni,
                "cachepool_group_noc_wrapper: illegal burst mask/base lane on inter-group request")
`endif

      end

    end : gen_mst_t


    // -----------------------------------------------------------------------
    // Per-tile per-channel req floo_router
    // -----------------------------------------------------------------------
    for (genvar t = 0; t < NumTilesPerGroup; t++) begin : gen_req_router_t
      for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_req_router_n
        localparam int unsigned noc_port = t * NumNoCPortsPerTile + n;
        if (rg_req_chan_used(n)) begin : gen_req_active
        floo_router #(
          .NumRoutes       ( 5                    ),
          .NumVirtChannels ( 1                    ),
          .InFifoDepth     ( 2                    ),
          .OutFifoDepth    ( 2                    ),
          .RouteAlgo       ( XYRouting            ),
          .IdWidth         ( $bits(group_xy_id_t) ),
          .id_t            ( group_xy_id_t        ),
          .NumAddrRules    ( 1                    ),
          .addr_rule_t     ( logic                ),
          .flit_t          ( noc_group_req_t      ),
          .hdr_t           ( noc_group_hdr_t      )
        ) i_req_router (
          .clk_i,
          .rst_ni,
          .test_enable_i  ( 1'b0                            ),
          .xy_id_i        ( group_xy_id_i                   ),
          .id_route_map_i ( '0                              ),
          .valid_i        ( {packed_req_valid[noc_port],
                             req_mesh_in_valid[t][n][3:0]}  ),
          .ready_o        ( {packed_req_ready[noc_port],
                             req_mesh_in_ready[t][n][3:0]}  ),
          .data_i         ( {packed_req[noc_port],
                             req_mesh_in[t][n][3:0]}        ),
          .credit_o       (                                 ),
          .valid_o        ( {eject_req_valid[noc_port],
                             req_mesh_out_valid[t][n][3:0]} ),
          .ready_i        ( {eject_req_ready[noc_port],
                             req_mesh_out_ready[t][n][3:0]} ),
          .data_o         ( {eject_req[noc_port],
                             req_mesh_out[t][n][3:0]}       ),
          .credit_i       ( '1                              ),
          .offload_req_o  (                                 ),
          .offload_rsp_i  ( '0                              )
        );
        end else begin : gen_req_idle
          // Burst build: this channel carries no request flit (see rg_req_chan_used).
          assign req_mesh_out      [t][n]     = '0;
          assign req_mesh_out_valid[t][n]     = '0;
          assign req_mesh_in_ready [t][n]     = '0;
          assign packed_req_ready  [noc_port] = 1'b0;
          assign eject_req         [noc_port] = '0;
          assign eject_req_valid   [noc_port] = 1'b0;
          assign eject_req_ready   [noc_port] = 1'b0;
        end
      end
    end


    // -----------------------------------------------------------------------
    // Per-tile per-channel rsp floo_router
    // -----------------------------------------------------------------------
    for (genvar t = 0; t < NumTilesPerGroup; t++) begin : gen_rsp_router_t
      for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_rsp_router_n
        localparam int unsigned noc_port = t * NumNoCPortsPerTile + n;
        floo_router #(
          .NumRoutes       ( 5                    ),
          .NumVirtChannels ( 1                    ),
          .InFifoDepth     ( 2                    ),
          .OutFifoDepth    ( 2                    ),
          .RouteAlgo       ( XYRouting            ),
          .IdWidth         ( $bits(group_xy_id_t) ),
          .id_t            ( group_xy_id_t        ),
          .NumAddrRules    ( 1                    ),
          .addr_rule_t     ( logic                ),
          .flit_t          ( noc_group_rsp_t      ),
          .hdr_t           ( noc_group_hdr_t      )
        ) i_rsp_router (
          .clk_i,
          .rst_ni,
          .test_enable_i  ( 1'b0                            ),
          .xy_id_i        ( group_xy_id_i                   ),
          .id_route_map_i ( '0                              ),
          .valid_i        ( {inject_rsp_valid[noc_port],
                             rsp_mesh_in_valid[t][n][3:0]}  ),
          .ready_o        ( {inject_rsp_ready[noc_port],
                             rsp_mesh_in_ready[t][n][3:0]}  ),
          .data_i         ( {inject_rsp[noc_port],
                             rsp_mesh_in[t][n][3:0]}        ),
          .credit_o       (                                 ),
          .valid_o        ( {eject_rsp_valid[noc_port],
                             rsp_mesh_out_valid[t][n][3:0]} ),
          .ready_i        ( {eject_rsp_ready[noc_port],
                             rsp_mesh_out_ready[t][n][3:0]} ),
          .data_o         ( {eject_rsp[noc_port],
                             rsp_mesh_out[t][n][3:0]}       ),
          .credit_i       ( '1                              ),
          .offload_req_o  (                                 ),
          .offload_rsp_i  ( '0                              )
        );
      end
    end


    // -----------------------------------------------------------------------
    // Slave xbar selection signals + inject_rsp ↔ slv_xbar_slv_rsp
    // -----------------------------------------------------------------------
    for (genvar noc_port = 0; noc_port < NumNoCPortsGroup; noc_port++) begin : gen_slv_sel
      // Destination tile from the address (untouched routing bits), entry port (slot, lane) from IDs.
      logic [NocAddrTileWidth-1:0] dst_tile;
      assign dst_tile = (NumTilesPerGroup == 1) ? '0
        : slv_in_req[noc_port].payload.addr[(dynamic_offset_q + NocCacheBankBits) +: NocAddrTileWidth];
      assign slv_xbar_slv_sel[noc_port] = SlvXbarSelW'(
          int'(dst_tile) * NumRemoteGroupPortTile
        + rg_flat_port(slv_in_req[noc_port].payload.user.core_id,
                       slv_in_req[noc_port].hdr.src_port_id));
    end

    // -----------------------------------------------------------------------
    // Narrow feed of the slave xbar (slv_in_*)
    // -----------------------------------------------------------------------
`ifdef RG_BURST_EN
`ifndef TARGET_SYNTHESIS
    // Wide channels sit at n % NrSpatzVectorPorts == 0 and own the NrSpatzVectorPorts narrow
    // lane channels n .. n+NrSpatzVectorPorts-1 (= slave xbar inputs, = response planes).
    initial assert ((NrSpatzVectorPorts >= 2)
                    && ((NrSpatzVectorPorts & (NrSpatzVectorPorts - 1)) == 0)
                    && ((NumNoCPortsPerTile % NrSpatzVectorPorts) == 0))
      else $fatal(1, "cachepool_group_noc_wrapper: RG_BURST_EN needs a power-of-two NrSpatzVectorPorts >= 2 and NumNoCPortsPerTile as a multiple of it.");
`endif
    for (genvar t = 0; t < NumTilesPerGroup; t++) begin : gen_split_t
      for (genvar g = 0; g < NumNoCPortsPerTile / NrSpatzVectorPorts; g++) begin : gen_split_g
        localparam int unsigned WPort = t * NumNoCPortsPerTile + g * NrSpatzVectorPorts;

        cachepool_rg_burst_split i_burst_split (
          .clk_i,
          .rst_ni,
          .req_i       ( eject_req       [WPort]                       ),
          .req_valid_i ( eject_req_valid [WPort]                       ),
          .req_ready_o ( eject_req_ready [WPort]                       ),
          .req_o       ( slv_in_req      [WPort +: NrSpatzVectorPorts] ),
          .req_valid_o ( slv_in_req_valid[WPort +: NrSpatzVectorPorts] ),
          .req_ready_i ( slv_in_req_ready[WPort +: NrSpatzVectorPorts] )
        );
      end
    end
`else
    assign slv_in_req       = eject_req;
    assign slv_in_req_valid = eject_req_valid;
    assign eject_req_ready  = slv_in_req_ready;
`endif

    assign inject_rsp             = slv_xbar_slv_rsp;
    assign inject_rsp_valid       = slv_xbar_slv_rsp_valid;
    assign slv_xbar_slv_rsp_ready = inject_rsp_ready;


    // -----------------------------------------------------------------------
    // Slave-side group-wide dispatch xbar
    // -----------------------------------------------------------------------
    reqrsp_xbar #(
      .NumInp          ( NumNoCPortsGroup       ),
      .NumOut          ( NumRemoteGroupPortGroup),
      .tcdm_req_chan_t ( noc_group_nreq_t       ),
      .tcdm_rsp_chan_t ( noc_group_rsp_t        )
    ) i_noc_slv_xbar (
      .clk_i,
      .rst_ni,
      .slv_req_i       ( slv_in_req             ),
      .slv_rr_i        ( '0                     ),
      .slv_req_valid_i ( slv_in_req_valid       ),
      .slv_req_ready_o ( slv_in_req_ready       ),
      .slv_rsp_o       ( slv_xbar_slv_rsp       ),
      .slv_rsp_valid_o ( slv_xbar_slv_rsp_valid ),
      .slv_rsp_ready_i ( slv_xbar_slv_rsp_ready ),
      .slv_sel_i       ( slv_xbar_slv_sel       ),
      .slv_selected_o  (                        ),
      .mst_req_o       ( slv_xbar_mst_req       ),
      .mst_req_valid_o ( slv_xbar_mst_req_valid ),
      .mst_req_ready_i ( slv_xbar_mst_req_ready ),
      .mst_rsp_i       ( slv_xbar_mst_rsp       ),
      .mst_rr_i        ( '0                     ),
      .mst_rsp_valid_i ( slv_xbar_mst_rsp_valid ),
      .mst_rsp_ready_o ( slv_xbar_mst_rsp_ready ),
      .mst_sel_i       ( slv_xbar_mst_sel       )
    );


    // -----------------------------------------------------------------------
    // Slave delivery: unpack xbar output → group slave ports + rsp packing
    // -----------------------------------------------------------------------
    for (genvar t = 0; t < NumTilesPerGroup; t++) begin : gen_slv_deliver_t
      for (genvar p = 0; p < NumRemoteGroupPortTile; p++) begin : gen_slv_deliver_p
        localparam int unsigned port = t * NumRemoteGroupPortTile + p;

        assign slv_xbar_mst_sel[port] = MstXbarSelW'(
            remote_group_rsp_from_group[port].p.user.tile_id[NocGroupOffset-1:0]
          * NumNoCPortsPerTile
          + rg_noc_chan(remote_group_rsp_from_group[port].p.user.core_id,
                        remote_group_rsp_from_group[port].p.user.port_id)
        );

        always_comb begin : proc_req_unpack
          remote_group_req_to_group[port].q                  = slv_xbar_mst_req[port].payload;
          remote_group_req_to_group[port].q.user.src_group_x =
            slv_xbar_mst_req[port].hdr.src_id.x;
          remote_group_req_to_group[port].q.user.src_group_y =
            slv_xbar_mst_req[port].hdr.src_id.y;
        end

        assign remote_group_req_to_group[port].q_valid    = slv_xbar_mst_req_valid[port];
        assign slv_xbar_mst_req_ready[port]               =
          remote_group_rsp_from_group[port].q_ready;
        assign remote_group_req_to_group[port].p_ready    = slv_xbar_mst_rsp_ready[port];


        assign slv_xbar_mst_rsp[port].payload             =
          remote_group_rsp_from_group[port].p;
        assign slv_xbar_mst_rsp[port].hdr.collective_op   = '0;
        assign slv_xbar_mst_rsp[port].hdr.src_id          = group_xy_id_i;
        // Row-major: lower group bits are X, upper are Y
        if (NumGroupsX > 1) begin : gen_rsp_dst_x
          assign slv_xbar_mst_rsp[port].hdr.dst_id.x      =
            remote_group_rsp_from_group[port].p.user.tile_id[NocGroupOffset +: NocGroupBitsX];
        end else begin : gen_rsp_dst_x
          assign slv_xbar_mst_rsp[port].hdr.dst_id.x      = '0;
        end
        if (NumGroupsY > 1) begin : gen_rsp_dst_y
          assign slv_xbar_mst_rsp[port].hdr.dst_id.y      =
            remote_group_rsp_from_group[port].p.user.tile_id[(NocGroupOffset + NocGroupBitsX) +: NocGroupBitsY];
        end else begin : gen_rsp_dst_y
          assign slv_xbar_mst_rsp[port].hdr.dst_id.y      = '0;
        end
        assign slv_xbar_mst_rsp[port].hdr.dst_id.port_id  = '0;
        assign slv_xbar_mst_rsp[port].hdr.src_tile_id     = group_tile_sel_t'(t);
        assign slv_xbar_mst_rsp[port].hdr.src_port_id     = remote_group_rsp_from_group[port].p.user.port_id;
        assign slv_xbar_mst_rsp[port].hdr.last            = 1'b1;
        assign slv_xbar_mst_rsp_valid[port]               =
          remote_group_rsp_from_group[port].p_valid;
      end
    end


  end else begin : gen_noc_disabled

    assign remote_group_req_to_group = '0;
    assign remote_group_rsp_to_group = '0;
    assign req_mesh_out              = '0;
    assign req_mesh_out_valid        = '0;
    assign req_mesh_in_ready         = '0;
    assign rsp_mesh_out              = '0;
    assign rsp_mesh_out_valid        = '0;
    assign rsp_mesh_in_ready         = '0;

  end


  // -------------------------------------------------------------------------
  // L2 path: floo_tcdm_chimney (MgrPort) + floo_router (source routing)
  // -------------------------------------------------------------------------
  // Chimney: address -> destination ID (SAM) -> source route; two floo_routers form the mesh.
  // It only carries the group's own refills (no subordinate port); peripherals use the narrow mesh.

  // Internal L2 reqrsp between group and chimney
  l2_req_t l2_group_req;
  l2_rsp_t l2_group_rsp;

  // Router port signals [Eject:North] = [4:0]
  l2_noc_req_t [floo_pkg::Eject:floo_pkg::North] l2_router_req_in;
  logic        [floo_pkg::Eject:floo_pkg::North] l2_router_req_valid_in;
  logic        [floo_pkg::Eject:floo_pkg::North] l2_router_req_ready_out;
  l2_noc_req_t [floo_pkg::Eject:floo_pkg::North] l2_router_req_out;
  logic        [floo_pkg::Eject:floo_pkg::North] l2_router_req_valid_out;
  logic        [floo_pkg::Eject:floo_pkg::North] l2_router_req_ready_in;

  l2_noc_rsp_t [floo_pkg::Eject:floo_pkg::North] l2_router_rsp_in;
  logic        [floo_pkg::Eject:floo_pkg::North] l2_router_rsp_valid_in;
  logic        [floo_pkg::Eject:floo_pkg::North] l2_router_rsp_ready_out;
  l2_noc_rsp_t [floo_pkg::Eject:floo_pkg::North] l2_router_rsp_out;
  logic        [floo_pkg::Eject:floo_pkg::North] l2_router_rsp_valid_out;
  logic        [floo_pkg::Eject:floo_pkg::North] l2_router_rsp_ready_in;

  // Chimney at the router Eject port: manager for the group's REQRSP.
  floo_tcdm_chimney #(
    .RouteCfg   ( floo_cachepool_noc_pkg::RouteCfg    ),
    .EnMgrPort  ( 1'b1                                ),
    .EnSbrPort  ( 1'b0                                ),
    .id_t       ( floo_cachepool_noc_pkg::id_t        ),
    .route_t    ( floo_cachepool_noc_pkg::route_t     ),
    .dst_t      ( floo_cachepool_noc_pkg::route_t     ),
    .hdr_t      ( l2_noc_hdr_t                        ),
    .req_chan_t  ( cache_trans_req_chan_t             ),
    .rsp_chan_t  ( cache_trans_rsp_chan_t             ),
    .floo_req_t ( l2_noc_req_t                        ),
    .floo_rsp_t ( l2_noc_rsp_t                        ),
    .addr_t     ( axi_addr_t                          ),
    .sam_rule_t ( floo_cachepool_noc_pkg::sam_rule_t  ),
    .Sam        ( floo_cachepool_noc_pkg::Sam         )
  ) i_l2_mgr_chimney (
    .clk_i            ( clk_i                                    ),
    .rst_ni           ( rst_ni                                   ),
    .test_enable_i    ( 1'b0                                     ),
    // Manager port: group REQRSP
    .mgr_req_i        ( l2_group_req.q                           ),
    .mgr_req_valid_i  ( l2_group_req.q_valid                     ),
    .mgr_req_ready_o  ( l2_group_rsp.q_ready                     ),
    .mgr_rsp_o        ( l2_group_rsp.p                           ),
    .mgr_rsp_valid_o  ( l2_group_rsp.p_valid                     ),
    .mgr_rsp_ready_i  ( l2_group_req.p_ready                     ),
    // Subordinate port: unused
    .sbr_req_o        (                                          ),
    .sbr_req_valid_o  (                                          ),
    .sbr_req_ready_i  ( 1'b0                                     ),
    .sbr_rsp_i        ( '0                                       ),
    .sbr_rsp_valid_i  ( 1'b0                                     ),
    .sbr_rsp_ready_o  (                                          ),
    .sbr_txn_id_i     ( '0                                       ),
    // Routing
    .id_i             ( l2_id_i                                  ),
    .route_table_i    ( l2_route_table_i                         ),
    // Request flit: inject into request router Eject port
    .floo_req_o       ( l2_router_req_in[floo_pkg::Eject]        ),
    .floo_req_valid_o ( l2_router_req_valid_in[floo_pkg::Eject]  ),
    .floo_req_ready_i ( l2_router_req_ready_out[floo_pkg::Eject] ),
    // Request flit: eject from request router (none expected, drained)
    .floo_req_i       ( l2_router_req_out[floo_pkg::Eject]       ),
    .floo_req_valid_i ( l2_router_req_valid_out[floo_pkg::Eject] ),
    .floo_req_ready_o ( l2_router_req_ready_in[floo_pkg::Eject]  ),
    // Response flit: no subordinate port, nothing injected
    .floo_rsp_o       ( l2_router_rsp_in[floo_pkg::Eject]        ),
    .floo_rsp_valid_o ( l2_router_rsp_valid_in[floo_pkg::Eject]  ),
    .floo_rsp_ready_i ( l2_router_rsp_ready_out[floo_pkg::Eject] ),
    // Response flit: eject from response router
    .floo_rsp_i       ( l2_router_rsp_out[floo_pkg::Eject]       ),
    .floo_rsp_valid_i ( l2_router_rsp_valid_out[floo_pkg::Eject] ),
    .floo_rsp_ready_o ( l2_router_rsp_ready_in[floo_pkg::Eject]  )
  );

  `ASSERT(L2NoReqEject, !l2_router_req_valid_out[floo_pkg::Eject], clk_i, !rst_ni,
      "cachepool_group_noc_wrapper: request ejected on the wide L2 mesh")

  // Request router (source routing, 5 ports: N/E/S/W/Eject)
  floo_router #(
    .NumRoutes      ( 5                           ),
    .NumVirtChannels( 1                           ),
    .InFifoDepth    ( 2                           ),
    .OutFifoDepth   ( 2                           ),
    .RouteAlgo      ( floo_pkg::SourceRouting     ),
    .id_t           ( floo_cachepool_noc_pkg::id_t),
    .flit_t         ( l2_noc_req_t                ),
    .hdr_t          ( l2_noc_hdr_t                ),
    .addr_rule_t    ( logic                       ),
    .red_req_t      ( logic                       ),
    .red_rsp_t      ( logic                       )
  ) i_l2_req_router (
    .clk_i          ( clk_i                       ),
    .rst_ni         ( rst_ni                      ),
    .test_enable_i  ( 1'b0                        ),
    .xy_id_i        ( '0                          ),
    .id_route_map_i ( '0                          ),
    .valid_i        ( l2_router_req_valid_in      ),
    .ready_o        ( l2_router_req_ready_out     ),
    .data_i         ( l2_router_req_in            ),
    .credit_o       (                             ),
    .valid_o        ( l2_router_req_valid_out     ),
    .ready_i        ( l2_router_req_ready_in      ),
    .data_o         ( l2_router_req_out           ),
    .credit_i       ( '0                          ),
    .offload_req_o  (                             ),
    .offload_rsp_i  ( '0                          )
  );

  // Response router (source routing, 5 ports: N/E/S/W/Eject)
  floo_router #(
    .NumRoutes      ( 5                           ),
    .NumVirtChannels( 1                           ),
    .InFifoDepth    ( 2                           ),
    .OutFifoDepth   ( 2                           ),
    .RouteAlgo      ( floo_pkg::SourceRouting     ),
    .id_t           ( floo_cachepool_noc_pkg::id_t),
    .flit_t         ( l2_noc_rsp_t                ),
    .hdr_t          ( l2_noc_hdr_t                ),
    .addr_rule_t    ( logic                       ),
    .red_req_t      ( logic                       ),
    .red_rsp_t      ( logic                       )
  ) i_l2_rsp_router (
    .clk_i          ( clk_i                       ),
    .rst_ni         ( rst_ni                      ),
    .test_enable_i  ( 1'b0                        ),
    .xy_id_i        ( '0                          ),
    .id_route_map_i ( '0                          ),
    .valid_i        ( l2_router_rsp_valid_in      ),
    .ready_o        ( l2_router_rsp_ready_out     ),
    .data_i         ( l2_router_rsp_in            ),
    .credit_o       (                             ),
    .valid_o        ( l2_router_rsp_valid_out     ),
    .ready_i        ( l2_router_rsp_ready_in      ),
    .data_o         ( l2_router_rsp_out           ),
    .credit_i       ( '0                          ),
    .offload_req_o  (                             ),
    .offload_rsp_i  ( '0                          )
  );

  // Expose [West:North] router ports (indices 3:0) to cluster for mesh wiring
  for (genvar d = 0; d < 4; d++) begin : gen_l2_mesh_ports
    assign l2_req_o[d]                              = l2_router_req_out[d];
    assign l2_req_valid_o[d]                        = l2_router_req_valid_out[d];
    assign l2_router_req_ready_in[d]                = l2_req_ready_i[d];
    assign l2_router_req_in[d]                      = l2_req_i[d];
    assign l2_router_req_valid_in[d]                = l2_req_valid_i[d];
    assign l2_req_ready_o[d]                        = l2_router_req_ready_out[d];

    assign l2_rsp_o[d]                              = l2_router_rsp_out[d];
    assign l2_rsp_valid_o[d]                        = l2_router_rsp_valid_out[d];
    assign l2_router_rsp_ready_in[d]                = l2_rsp_ready_i[d];
    assign l2_router_rsp_in[d]                      = l2_rsp_i[d];
    assign l2_router_rsp_valid_in[d]                = l2_rsp_valid_i[d];
    assign l2_rsp_ready_o[d]                        = l2_router_rsp_ready_out[d];
  end

  // -------------------------------------------------------------------------
  // Narrow L2 path: floo_tcdm_chimney (MgrPort + SbrPort) + floo_router pair
  // -------------------------------------------------------------------------
  // Same topology, IDs and routes as the wide mesh. Manager port: the group's core accesses to
  // the cluster peripheral; subordinate port: its writes to the group configuration register.

  // Narrow reqrsp between group and chimney
  peri_narrow_req_t   periph_group_req;
  peri_narrow_rsp_t   periph_group_rsp;
  peri_noc_req_chan_t periph_mgr_req;

  // Router port signals [Eject:North] = [4:0]
  peri_noc_req_t [floo_pkg::Eject:floo_pkg::North] peri_router_req_in;
  logic          [floo_pkg::Eject:floo_pkg::North] peri_router_req_valid_in;
  logic          [floo_pkg::Eject:floo_pkg::North] peri_router_req_ready_out;
  peri_noc_req_t [floo_pkg::Eject:floo_pkg::North] peri_router_req_out;
  logic          [floo_pkg::Eject:floo_pkg::North] peri_router_req_valid_out;
  logic          [floo_pkg::Eject:floo_pkg::North] peri_router_req_ready_in;

  peri_noc_rsp_t [floo_pkg::Eject:floo_pkg::North] peri_router_rsp_in;
  logic          [floo_pkg::Eject:floo_pkg::North] peri_router_rsp_valid_in;
  logic          [floo_pkg::Eject:floo_pkg::North] peri_router_rsp_ready_out;
  peri_noc_rsp_t [floo_pkg::Eject:floo_pkg::North] peri_router_rsp_out;
  logic          [floo_pkg::Eject:floo_pkg::North] peri_router_rsp_valid_out;
  logic          [floo_pkg::Eject:floo_pkg::North] peri_router_rsp_ready_in;

  // Group configuration register on the chimney's subordinate port
  peri_noc_req_chan_t    cfg_sbr_req;
  logic                  cfg_sbr_req_valid;
  logic                  cfg_sbr_req_ready;
  peri_narrow_rsp_chan_t cfg_sbr_rsp;
  logic                  cfg_sbr_rsp_valid;
  logic                  cfg_sbr_rsp_ready;

  // The flit has no AMO field (checked in cachepool_group)
  assign periph_mgr_req = '{
    addr:  periph_group_req.q.addr,
    write: periph_group_req.q.write,
    data:  periph_group_req.q.data,
    strb:  periph_group_req.q.strb,
    size:  periph_group_req.q.size,
    user:  periph_group_req.q.user
  };

  floo_tcdm_chimney #(
    .RouteCfg   ( PeriCoreRouteCfg                    ),
    .EnMgrPort  ( 1'b1                                ),
    .EnSbrPort  ( 1'b1                                ),
    .id_t       ( floo_cachepool_noc_pkg::id_t        ),
    .route_t    ( floo_cachepool_noc_pkg::route_t     ),
    .dst_t      ( floo_cachepool_noc_pkg::route_t     ),
    .hdr_t      ( l2_noc_hdr_t                        ),
    .req_chan_t ( peri_noc_req_chan_t                 ),
    .rsp_chan_t ( peri_narrow_rsp_chan_t              ),
    .floo_req_t ( peri_noc_req_t                      ),
    .floo_rsp_t ( peri_noc_rsp_t                      ),
    .addr_t     ( axi_addr_t                          ),
    .sam_rule_t ( floo_cachepool_noc_pkg::sam_rule_t  ),
    .Sam        ( PeriCoreSam                         )
  ) i_peri_chimney (
    .clk_i            ( clk_i                                      ),
    .rst_ni           ( rst_ni                                     ),
    .test_enable_i    ( 1'b0                                       ),
    // Manager port: group core accesses
    .mgr_req_i        ( periph_mgr_req                             ),
    .mgr_req_valid_i  ( periph_group_req.q_valid                   ),
    .mgr_req_ready_o  ( periph_group_rsp.q_ready                   ),
    .mgr_rsp_o        ( periph_group_rsp.p                         ),
    .mgr_rsp_valid_o  ( periph_group_rsp.p_valid                   ),
    .mgr_rsp_ready_i  ( periph_group_req.p_ready                   ),
    // Subordinate port: group configuration register, responses return to the requester
    .sbr_req_o        ( cfg_sbr_req                                ),
    .sbr_req_valid_o  ( cfg_sbr_req_valid                          ),
    .sbr_req_ready_i  ( cfg_sbr_req_ready                          ),
    .sbr_rsp_i        ( cfg_sbr_rsp                                ),
    .sbr_rsp_valid_i  ( cfg_sbr_rsp_valid                          ),
    .sbr_rsp_ready_o  ( cfg_sbr_rsp_ready                          ),
    .sbr_txn_id_i     ( cfg_sbr_rsp.user.l2_src_id                 ),
    // Routing
    .id_i             ( l2_id_i                                    ),
    .route_table_i    ( l2_route_table_i                           ),
    // Request flits
    .floo_req_o       ( peri_router_req_in[floo_pkg::Eject]        ),
    .floo_req_valid_o ( peri_router_req_valid_in[floo_pkg::Eject]  ),
    .floo_req_ready_i ( peri_router_req_ready_out[floo_pkg::Eject] ),
    .floo_req_i       ( peri_router_req_out[floo_pkg::Eject]       ),
    .floo_req_valid_i ( peri_router_req_valid_out[floo_pkg::Eject] ),
    .floo_req_ready_o ( peri_router_req_ready_in[floo_pkg::Eject]  ),
    // Response flits
    .floo_rsp_o       ( peri_router_rsp_in[floo_pkg::Eject]        ),
    .floo_rsp_valid_o ( peri_router_rsp_valid_in[floo_pkg::Eject]  ),
    .floo_rsp_ready_i ( peri_router_rsp_ready_out[floo_pkg::Eject] ),
    .floo_rsp_i       ( peri_router_rsp_out[floo_pkg::Eject]       ),
    .floo_rsp_valid_i ( peri_router_rsp_valid_out[floo_pkg::Eject] ),
    .floo_rsp_ready_o ( peri_router_rsp_ready_in[floo_pkg::Eject]  )
  );

  cachepool_group_cfg #(
    .req_chan_t ( peri_noc_req_chan_t    ),
    .rsp_chan_t ( peri_narrow_rsp_chan_t ),
    .user_t     ( peri_narrow_user_t     )
  ) i_group_cfg (
    .clk_i                    ( clk_i                  ),
    .rst_ni                   ( rst_ni                 ),
    .req_i                    ( cfg_sbr_req            ),
    .req_valid_i              ( cfg_sbr_req_valid      ),
    .req_ready_o              ( cfg_sbr_req_ready      ),
    .rsp_o                    ( cfg_sbr_rsp            ),
    .rsp_valid_o              ( cfg_sbr_rsp_valid      ),
    .rsp_ready_i              ( cfg_sbr_rsp_ready      ),
    .dynamic_offset_o         ( dynamic_offset_q       ),
    .l1d_private_o            ( l1d_private_q          ),
    .private_start_addr_o     ( private_start_addr_q   ),
    .l1d_bypass_o             ( l1d_bypass_q           ),
    .icache_prefetch_enable_o ( icache_prefetch_enable ),
    .l1d_insn_o               ( l1d_insn_q             ),
    .l1d_insn_valid_o         ( l1d_insn_valid_q       ),
    .l1d_insn_ready_i         ( l1d_insn_ready         )
  );

  // Narrow request router (source routing, 5 ports: N/E/S/W/Eject)
  floo_router #(
    .NumRoutes      ( 5                           ),
    .NumVirtChannels( 1                           ),
    .InFifoDepth    ( 2                           ),
    .OutFifoDepth   ( 2                           ),
    .RouteAlgo      ( floo_pkg::SourceRouting     ),
    .id_t           ( floo_cachepool_noc_pkg::id_t),
    .flit_t         ( peri_noc_req_t              ),
    .hdr_t          ( l2_noc_hdr_t                ),
    .addr_rule_t    ( logic                       ),
    .red_req_t      ( logic                       ),
    .red_rsp_t      ( logic                       )
  ) i_peri_req_router (
    .clk_i          ( clk_i                       ),
    .rst_ni         ( rst_ni                      ),
    .test_enable_i  ( 1'b0                        ),
    .xy_id_i        ( '0                          ),
    .id_route_map_i ( '0                          ),
    .valid_i        ( peri_router_req_valid_in    ),
    .ready_o        ( peri_router_req_ready_out   ),
    .data_i         ( peri_router_req_in          ),
    .credit_o       (                             ),
    .valid_o        ( peri_router_req_valid_out   ),
    .ready_i        ( peri_router_req_ready_in    ),
    .data_o         ( peri_router_req_out         ),
    .credit_i       ( '0                          ),
    .offload_req_o  (                             ),
    .offload_rsp_i  ( '0                          )
  );

  // Narrow response router (source routing, 5 ports: N/E/S/W/Eject)
  floo_router #(
    .NumRoutes      ( 5                           ),
    .NumVirtChannels( 1                           ),
    .InFifoDepth    ( 2                           ),
    .OutFifoDepth   ( 2                           ),
    .RouteAlgo      ( floo_pkg::SourceRouting     ),
    .id_t           ( floo_cachepool_noc_pkg::id_t),
    .flit_t         ( peri_noc_rsp_t              ),
    .hdr_t          ( l2_noc_hdr_t                ),
    .addr_rule_t    ( logic                       ),
    .red_req_t      ( logic                       ),
    .red_rsp_t      ( logic                       )
  ) i_peri_rsp_router (
    .clk_i          ( clk_i                       ),
    .rst_ni         ( rst_ni                      ),
    .test_enable_i  ( 1'b0                        ),
    .xy_id_i        ( '0                          ),
    .id_route_map_i ( '0                          ),
    .valid_i        ( peri_router_rsp_valid_in    ),
    .ready_o        ( peri_router_rsp_ready_out   ),
    .data_i         ( peri_router_rsp_in          ),
    .credit_o       (                             ),
    .valid_o        ( peri_router_rsp_valid_out   ),
    .ready_i        ( peri_router_rsp_ready_in    ),
    .data_o         ( peri_router_rsp_out         ),
    .credit_i       ( '0                          ),
    .offload_req_o  (                             ),
    .offload_rsp_i  ( '0                          )
  );

  // Expose [West:North] narrow router ports (indices 3:0) to cluster for mesh wiring
  for (genvar d = 0; d < 4; d++) begin : gen_peri_mesh_ports
    assign peri_req_o[d]                = peri_router_req_out[d];
    assign peri_req_valid_o[d]          = peri_router_req_valid_out[d];
    assign peri_router_req_ready_in[d]  = peri_req_ready_i[d];
    assign peri_router_req_in[d]        = peri_req_i[d];
    assign peri_router_req_valid_in[d]  = peri_req_valid_i[d];
    assign peri_req_ready_o[d]          = peri_router_req_ready_out[d];

    assign peri_rsp_o[d]                = peri_router_rsp_out[d];
    assign peri_rsp_valid_o[d]          = peri_router_rsp_valid_out[d];
    assign peri_router_rsp_ready_in[d]  = peri_rsp_ready_i[d];
    assign peri_router_rsp_in[d]        = peri_rsp_i[d];
    assign peri_router_rsp_valid_in[d]  = peri_rsp_valid_i[d];
    assign peri_rsp_ready_o[d]          = peri_router_rsp_ready_out[d];
  end

  // -------------------------------------------------------------------------
  // Group instantiation
  // -------------------------------------------------------------------------
  cachepool_group #(
    .AxiAddrWidth             ( AxiAddrWidth             ),
    .AxiDataWidth             ( AxiDataWidth             ),
    .AxiIdWidthIn             ( AxiIdWidthIn             ),
    .AxiIdWidthOut            ( AxiIdWidthOut            ),
    .AxiUserWidth             ( AxiUserWidth             ),
    .BootAddr                 ( BootAddr                 ),
    .UartAddr                 ( UartAddr                 ),
    .ClusterPeriphSize        ( ClusterPeriphSize        ),
    .NumCC                    ( NumCC                    ),
    .TCDMDepth                ( TCDMDepth                ),
    .NrBanks                  ( NrBanks                  ),
    .ICacheLineWidth          ( ICacheLineWidth          ),
    .ICacheLineCount          ( ICacheLineCount          ),
    .ICacheSets               ( ICacheSets               ),
    .FPUImplementation        ( FPUImplementation        ),
    .NumSpatzFPUs             ( NumSpatzFPUs             ),
    .NumSpatzIPUs             ( NumSpatzIPUs             ),
    .SnitchPMACfg             ( SnitchPMACfg             ),
    .NumIntOutstandingLoads   ( NumIntOutstandingLoads   ),
    .NumIntOutstandingMem     ( NumIntOutstandingMem     ),
    .NumSpatzOutstandingLoads ( NumSpatzOutstandingLoads ),
    .axi_out_req_t            ( axi_out_req_t            ),
    .axi_out_resp_t           ( axi_out_resp_t           ),
    .RegisterOffloadRsp       ( RegisterOffloadRsp       ),
    .RegisterOffloadReq       ( RegisterOffloadReq       ),
    .RegisterCoreReq          ( RegisterCoreReq          ),
    .RegisterCoreRsp          ( RegisterCoreRsp          ),
    .RegisterTCDMCuts         ( RegisterTCDMCuts         ),
    .RegisterExt              ( RegisterExt              ),
    .RegisterBarrier          ( RegisterBarrier          ),
    .XbarLatency              ( XbarLatency              ),
    .MaxMstTrans              ( MaxMstTrans              ),
    .MaxSlvTrans              ( MaxSlvTrans              ),
    .UseFoldedDataBanks       ( UseFoldedDataBanks       ),
    .FoldWayGroup             ( FoldWayGroup             ),
    .UseHashWaySelect         ( UseHashWaySelect         ),
    .UseForwardingBuffer      ( UseForwardingBuffer      )
  ) i_group (
    .clk_i,
    .rst_ni,
    .impl_i                   ( impl_i                      ),
    .error_o                  ( error_o                     ),
    .debug_req_i              ( debug_req_i                 ),
    .meip_i                   ( meip_i                      ),
    .mtip_i                   ( mtip_i                      ),
    .msip_i                   ( msip_i                      ),
    .hart_base_id_i           ( hart_base_id_i              ),
    .tile_base_id_i           ( tile_base_id_i              ),
    .cluster_base_addr_i      ( cluster_base_addr_i         ),
    .private_start_addr_i     ( private_start_addr_q        ),
    .l1d_bypass_i             ( l1d_bypass_q                ),
    .l2_req_o                 ( l2_group_req                ),
    .l2_rsp_i                 ( l2_group_rsp                ),
    .l2_group_id_i            ( l2_id_i                     ),
    .periph_req_o             ( periph_group_req            ),
    .periph_rsp_i             ( periph_group_rsp            ),
    .remote_group_req_o       ( remote_group_req_from_group ),
    .remote_group_rsp_i       ( remote_group_rsp_to_group   ),
    .remote_group_req_i       ( remote_group_req_to_group   ),
    .remote_group_rsp_o       ( remote_group_rsp_from_group ),
    .group_barrier_o          ( group_barrier_o             ),
    .barrier_done_i           ( barrier_done_i              ),
    .icache_events_o          ( icache_events_o             ),
    .icache_prefetch_enable_i ( icache_prefetch_enable      ),
    .dynamic_offset_i         ( dynamic_offset_q            ),
    .l1d_private_i            ( l1d_private_q               ),
    .l1d_insn_i               ( l1d_insn_q                  ),
    .l1d_insn_valid_i         ( l1d_insn_valid_q            ),
    .l1d_insn_ready_o         ( l1d_insn_ready              ),
    .l1d_busy_i               ( l1d_busy_q                  )
  );

endmodule
