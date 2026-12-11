// Copyright 2025 ETH Zurich and University of Bologna.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

// Description: Wrapper around cachepool_group that handles inter-group
// interconnection: master-side concentration xbar, flit packing, floo_router
// instances (req + rsp), and a slave-side dispatch xbar.
//
// Burst build (RG_BURST_EN): NumNoCPortsPerTile wide (NrSpatzVectorPorts x 32b) request and
// response routers per tile. The slave xbar dispatches every ejected request straight to its
// target cache controller (cachepool_rg_ctrl_port inside the tile) and returns the controller's
// wide responses; the interco of the destination tile is bypassed. Vector flits also bypass the
// controller's coalescer: they enter the cache through the controller's remote port
// (hardware/src/override/cachepool_cache_ctrl.sv) as one access and return as one response.
// See cachepool_pkg (burst extension) for the flit format.
//
// The helper modules below (cachepool_rg_*) belong to the burst build; cachepool_rg_ctrl_port
// is instantiated inside cachepool_tile.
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
// merge_en_i = 0 forces singles: a burst block must map to ONE cache controller of the
// destination, i.e. the interco bank field must lie above the block bits (RgBurstAlignBits).
module cachepool_rg_burst_pack
  import cachepool_pkg::*;
(
  input  logic                                            clk_i,
  input  logic                                            rst_ni,
  input  logic                                            merge_en_i,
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
    merge_comb = merge_en_i && cand[first_comb]
              && ((cand & ~(lane_mask_t'(1) << first_comb)) != '0);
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
// Source-side response splitter (inter-group NoC), one per wide response channel
// ---------------------------------------------------------------------------
// Turns a wide response flit back into the narrow per-port responses the tile expects:
//   burst  (burst_mask != 0): one response on every lane m with burst_mask[m] set, word m,
//          user.req_id = req_id (m = 0) or burst_req_id[m-1]
//   single (burst_mask == 0): one response on port user.port_id (vector lane or scalar), word 0
// user.port_id is the output port, burst_mask / burst_req_id are cleared, so the tile sees the
// same narrow responses as in a build without bursts. Output port m is the lane / port index
// inside the slot; the wrapper maps it to the flat port of the slot (rg_slot(core_id)).
// The flit is consumed once every wanted port has accepted it (per-port done bits).
module cachepool_rg_rsp_split
  import cachepool_pkg::*;
(
  input  logic                                            clk_i,
  input  logic                                            rst_ni,
  input  noc_group_rsp_chan_t                             rsp_i,
  input  logic                                            rsp_valid_i,
  output logic                                            rsp_ready_o,
  output remote_group_rsp_chan_t [NrTCDMPortsPerCore-1:0] rsp_o,
  output logic                   [NrTCDMPortsPerCore-1:0] rsp_valid_o,
  input  logic                   [NrTCDMPortsPerCore-1:0] rsp_ready_i
);

  localparam int unsigned NumPorts = NrTCDMPortsPerCore;
  localparam int unsigned NumLanes = NrSpatzVectorPorts;
  localparam int unsigned DataW    = $bits(narrow_data_t);

  typedef logic [NumPorts-1:0] port_mask_t;

  logic       is_burst;
  port_mask_t want, fire, done_q, done_d;
  logic       all_done;

  assign is_burst = rg_is_burst(rsp_i.user.burst_mask);
  assign want     = is_burst ? port_mask_t'(rsp_i.user.burst_mask)
                             : (port_mask_t'(1) << rsp_i.user.port_id);

  for (genvar m = 0; m < NumPorts; m++) begin : gen_port
    always_comb begin
      rsp_o[m]                   = '0;
      rsp_o[m].error             = rsp_i.error;
      rsp_o[m].write             = rsp_i.write;
      rsp_o[m].user              = rsp_i.user;
      rsp_o[m].user.port_id      = portid_t'(m);
      rsp_o[m].user.burst_mask   = '0;
      rsp_o[m].user.burst_req_id = '0;
      rsp_o[m].data              = rsp_i.data[DataW-1:0];
      if (m < NumLanes && is_burst) begin
        rsp_o[m].data = rsp_i.data[((m < NumLanes) ? m : 0)*DataW +: DataW];
        if (m > 0) rsp_o[m].user.req_id = rsp_i.user.burst_req_id[(m > 0 && m < NumLanes) ? m - 1 : 0];
      end
    end

    assign rsp_valid_o[m] = rsp_valid_i && want[m] && !done_q[m];
    assign fire[m]        = rsp_valid_o[m] && rsp_ready_i[m];
  end

  assign all_done    = &(~want | done_q | fire);
  assign rsp_ready_o = rsp_valid_i && all_done;

  always_comb begin
    done_d = done_q | fire;
    if (rsp_valid_i && all_done) done_d = '0;
  end

  `FF(done_q, done_d, '0, clk_i, rst_ni)

  `ASSERT(RspSplitPortLegal,
          rsp_valid_i && !is_burst |-> (int'(rsp_i.user.port_id) < NumPorts),
          clk_i, !rst_ni,
          "cachepool_rg_rsp_split: single response for a port that does not exist")

endmodule : cachepool_rg_rsp_split


// ---------------------------------------------------------------------------
// Inter-group port of ONE cache controller (instantiated inside cachepool_tile)
// ---------------------------------------------------------------------------
// Receives the wide flits the group's slave xbar delivers to this controller (registered at the
// tile boundary, i_req_cut) and returns its responses (i_rsp_cut).
//
// Vector flits (bursts and single vector lanes): the flit already is one coalesced access, so it
//   bypasses the interco, the controller ports and the coalescer. It is handed to the
//   controller's remote port (cachepool_cache_ctrl override, RemotePortEn) in the coalescer's
//   downstream format: rotated window address, window data / byte mask, and per lane the hit,
//   the window word and the metadata. The response comes back from the same port as ONE window
//   response and leaves as ONE wide flit (lane k = word ofsts[k] of the window).
//   The interco address rotation is computed in front of i_req_cut, so between i_req_cut and
//   the cache there is only the controller's input arbitration (coalescer / Snitch / remote,
//   round robin). Data placement is combinational on both sides, as in the coalescer.
//
// Scalar flits (Snitch, incl. AMO / LR / SC): port user.port_id of the controller, in the
//   interco's form, in front of the flush gate and the AMO unit. The flit competes with the
//   interco on that port only (weighted round robin: LocalWeight interco wins per remote win).
//   Responses on a scalar port whose user.tile_id lies in another group are diverted from the
//   interco (inter-group requests reach a controller only through this port, the inter-group
//   receive ports of the interco are tied off).
//
// Flush (l1d_busy_i): no new access is started and no response is sent to the NoC, as on the
// interco path. An access already presented to the controller stays until it is accepted.
module cachepool_rg_ctrl_port
  import cachepool_pkg::*;
#(
  /// Index of this controller inside the tile (checks only)
  parameter int unsigned CtrlIdx     = 0,
  /// Width of the rotation amount / bank offset
  parameter int unsigned RotWidth    = 1,
  parameter int unsigned OfstWidth   = 1,
  /// Coalescer window of the controller in bits (CoalescerDataWidth) and its hit map width
  parameter int unsigned WinWidth    = 128,
  parameter int unsigned CoalPorts   = NrSpatzVectorPorts,
  /// Interco wins per remote win when both want the same (scalar) controller port
  parameter int unsigned LocalWeight = RgCtrlLocalWeight,
  /// Entries of the response cut (latency 1 cycle, independent of the depth)
  parameter int unsigned RspCutDepth = 4,
  /// Dependent parameter, do not override: window word index width
  parameter int unsigned WinOfstW    = (WinWidth > $bits(narrow_data_t)) ?
                                       $clog2(WinWidth / $bits(narrow_data_t)) : 1
) (
  input  logic                                         clk_i,
  input  logic                                         rst_ni,
  /// Global id of this tile ({group, local tile})
  input  logic                [TileIDWidth-1:0]        tile_id_i,
  /// Interco bank offset and the address rotation of this controller
  input  logic                [OfstWidth-1:0]          ofst_i,
  input  logic                [RotWidth-1:0]           rot_bits_i,
  /// Private controllers of the tile (checks only)
  input  logic                [L1PrivPartWidth-1:0]    num_private_i,
  /// Flush in progress
  input  logic                                         l1d_busy_i,
  /// Wide inter-group port
  input  noc_group_req_chan_t                          rg_req_i,
  input  logic                                         rg_req_valid_i,
  output logic                                         rg_req_ready_o,
  output noc_group_rsp_chan_t                          rg_rsp_o,
  output logic                                         rg_rsp_valid_o,
  input  logic                                         rg_rsp_ready_i,
  /// Interco side: output of interco plane j towards this controller
  input  tcdm_req_t           [NrTCDMPortsPerCore-1:0] xbar_req_i,
  output tcdm_rsp_t           [NrTCDMPortsPerCore-1:0] xbar_rsp_o,
  input  logic                [NrTCDMPortsPerCore-1:0] xbar_rsp_ready_i,
  /// Controller side: port j of the controller (in front of the flush gate)
  output tcdm_req_t           [NrTCDMPortsPerCore-1:0] ctrl_req_o,
  input  tcdm_rsp_t           [NrTCDMPortsPerCore-1:0] ctrl_rsp_i,
  output logic                [NrTCDMPortsPerCore-1:0] ctrl_rsp_ready_o,
  /// Controller side: remote port (vector flits)
  output logic                                         rmt_req_valid_o,
  input  logic                                         rmt_req_ready_i,
  output narrow_addr_t                                 rmt_req_addr_o,
  output logic                                         rmt_req_write_o,
  output logic                [WinWidth-1:0]           rmt_req_wdata_o,
  output logic                [WinWidth/8-1:0]         rmt_req_wmask_o,
  output logic                [CoalPorts-1:0]          rmt_req_hitmap_o,
  output logic                [CoalPorts-1:0][WinOfstW-1:0] rmt_req_ofsts_o,
  output tcdm_user_t          [CoalPorts-1:0]          rmt_req_infos_o,
  input  logic                                         rmt_rsp_valid_i,
  output logic                                         rmt_rsp_ready_o,
  input  logic                                         rmt_rsp_write_i,
  input  logic                [WinWidth-1:0]           rmt_rsp_data_i,
  input  logic                [CoalPorts-1:0]          rmt_rsp_hitmap_i,
  input  logic                [CoalPorts-1:0][WinOfstW-1:0] rmt_rsp_ofsts_i,
  input  tcdm_user_t          [CoalPorts-1:0]          rmt_rsp_infos_i
);

  localparam int unsigned NumPorts = NrTCDMPortsPerCore;
  localparam int unsigned NumLanes = NrSpatzVectorPorts;
  localparam int unsigned DataW    = $bits(narrow_data_t);
  localparam int unsigned ByteW    = DataW / 8;
  localparam int unsigned WinBytes = WinWidth / 8;
  localparam int unsigned PortIdxW = (NumPorts > 1) ? $clog2(NumPorts) : 1;
  localparam int unsigned WinsW    = (LocalWeight > 1) ? $clog2(LocalWeight) : 1;

  typedef logic [NumPorts-1:0] port_mask_t;
  typedef logic [NumLanes-1:0] lane_mask_t;
  typedef logic [PortIdxW-1:0] port_idx_t;
  typedef logic [WinOfstW-1:0] win_ofst_t;

  // =========================================================================
  // Request cut: the flit and its rotated address (rotation in front of the register)
  // =========================================================================
  typedef struct packed {
    noc_group_req_chan_t flit;
    narrow_addr_t        rot_addr;
  } cut_t;

  cut_t                cut_in, cut;
  noc_group_req_chan_t flit;
  logic                flit_valid, flit_ready;

  assign cut_in.flit     = rg_req_i;
  assign cut_in.rot_addr = rg_addr_rotate(rg_req_i.addr, int'(ofst_i), int'(rot_bits_i));

  // Cut at the tile boundary.
  spill_register #(
    .T      ( cut_t ),
    .Bypass ( 1'b0  )
  ) i_req_cut (
    .clk_i,
    .rst_ni,
    .valid_i ( rg_req_valid_i ),
    .ready_o ( rg_req_ready_o ),
    .data_i  ( cut_in         ),
    .valid_o ( flit_valid     ),
    .ready_i ( flit_ready     ),
    .data_o  ( cut            )
  );

  assign flit = cut.flit;

  logic is_burst, is_vec;
  assign is_burst = rg_is_burst(flit.user.burst_mask);
  assign is_vec   = is_burst || (int'(flit.user.port_id) < NumLanes);

  // =========================================================================
  // Vector flits: remote port of the controller
  // =========================================================================
  lane_mask_t   vmask;
  win_ofst_t    win_word;
  narrow_addr_t win_base;
  logic         rmt_lock_q, rmt_fire;

  // Lanes of the flit: a burst its mask, a single vector lane its port.
  assign vmask    = is_burst ? lane_mask_t'(flit.user.burst_mask)
                             : (lane_mask_t'(1) << flit.user.port_id);
  // Window word of the flit address (a burst: of lane 0; burst bases are block aligned and the
  // bank offset lies above the block, so the rotation leaves lane k at word win_word + k).
  assign win_word = cut.rot_addr[$clog2(ByteW) +: WinOfstW];
  assign win_base = cut.rot_addr & ~narrow_addr_t'(WinBytes - 1);

  always_comb begin : proc_rmt_req
    automatic logic      first_found = 1'b0;
    automatic win_ofst_t first_ofst  = '0;
    rmt_req_wdata_o  = '0;
    rmt_req_wmask_o  = '0;
    rmt_req_hitmap_o = '0;
    rmt_req_ofsts_o  = '0;
    rmt_req_infos_o  = '0;
    for (int unsigned k = 0; k < NumLanes; k++) begin
      if (vmask[k]) begin
        automatic win_ofst_t w = is_burst ? win_ofst_t'(win_word + k) : win_word;
        automatic int unsigned src = is_burst ? k : 0;
        if (!first_found) begin
          first_found = 1'b1;
          first_ofst  = w;
        end
        rmt_req_hitmap_o[k]              = 1'b1;
        rmt_req_ofsts_o[k]               = w;
        rmt_req_wdata_o[w*DataW +: DataW] = flit.data[src*DataW +: DataW];
        if (flit.write) rmt_req_wmask_o[w*ByteW +: ByteW] = flit.strb[src*ByteW +: ByteW];
        rmt_req_infos_o[k].core_id = flit.user.core_id;
        rmt_req_infos_o[k].tile_id = flit.user.tile_id;
        rmt_req_infos_o[k].is_fpu  = flit.user.is_fpu;
        rmt_req_infos_o[k].req_id  = (is_burst && k > 0) ?
                                     flit.user.burst_req_id[(k > 0) ? k - 1 : 0] : flit.user.req_id;
      end
    end
    // Coalescer convention: window base | word of the first hit lane
    rmt_req_addr_o = win_base | (narrow_addr_t'(first_ofst) << $clog2(ByteW));
  end

  assign rmt_req_write_o = flit.write;
  // Start only outside a flush; once presented, hold until accepted (no retraction).
  assign rmt_req_valid_o = flit_valid && is_vec && (rmt_lock_q || !l1d_busy_i);
  assign rmt_fire        = rmt_req_valid_o && rmt_req_ready_i;

  `FF(rmt_lock_q, rmt_req_valid_o && !rmt_req_ready_i, 1'b0, clk_i, rst_ni)

  // =========================================================================
  // Scalar flits: controller port user.port_id (interco form, AMO unit behind)
  // =========================================================================
  port_mask_t   want, pend, done_q, done_d;
  port_mask_t   local_valid, use_remote, fire_remote, fire_local;
  logic         s_valid, conflict, remote_go, flit_done;
  logic         lock_q, lock_d, prio_q, prio_d;
  logic [WinsW-1:0] wins_q, wins_d;

  assign s_valid = flit_valid && !is_vec;
  assign want    = port_mask_t'(1) << flit.user.port_id;
  // The scalar port of the current flit, until it is accepted.
  assign pend    = s_valid ? (want & ~done_q) : '0;

  for (genvar j = 0; j < NumPorts; j++) begin : gen_req_port
    tcdm_req_chan_t lane_req;

    always_comb begin
      lane_req              = '0;
      lane_req.addr         = cut.rot_addr;
      lane_req.write        = flit.write;
      lane_req.amo          = flit.amo;
      lane_req.data         = flit.data[DataW-1:0];
      lane_req.strb         = flit.strb[ByteW-1:0];
      lane_req.user.core_id = flit.user.core_id;
      lane_req.user.tile_id = flit.user.tile_id;
      lane_req.user.req_id  = flit.user.req_id;
      lane_req.user.is_fpu  = flit.user.is_fpu;
    end

    assign local_valid[j]        = xbar_req_i[j].q_valid;
    assign ctrl_req_o[j].q       = use_remote[j] ? lane_req : xbar_req_i[j].q;
    assign ctrl_req_o[j].q_valid = use_remote[j] || xbar_req_i[j].q_valid;
    assign xbar_rsp_o[j].q_ready = ctrl_rsp_i[j].q_ready && !use_remote[j];
    assign fire_remote[j]        = use_remote[j] && ctrl_rsp_i[j].q_ready;
    assign fire_local[j]         = xbar_req_i[j].q_valid && !use_remote[j] && ctrl_rsp_i[j].q_ready;
  end

  // The interco wants the port of the flit.
  assign conflict   = |(local_valid & pend);
  // The flit goes if it already started (locked), has priority, or does not disturb the interco.
  assign remote_go  = s_valid && (lock_q || prio_q || !conflict);
  assign use_remote = remote_go ? pend : '0;
  assign flit_done  = remote_go && ((pend & ~fire_remote) == '0);

  assign flit_ready = is_vec ? rmt_fire : flit_done;

  always_comb begin
    done_d = flit_done ? '0 : (done_q | fire_remote);
    lock_d = remote_go && !flit_done;
    prio_d = prio_q;
    wins_d = wins_q;
    if (flit_done) begin
      // Remote served: the interco has priority on the next conflicts.
      prio_d = 1'b0;
      wins_d = '0;
    end else if (conflict && !remote_go && ((fire_local & pend) != '0)) begin
      // The interco won a conflict.
      if (int'(wins_q) >= int'(LocalWeight) - 1) begin
        prio_d = 1'b1;
        wins_d = '0;
      end else begin
        wins_d = wins_q + WinsW'(1);
      end
    end
  end

  `FF(done_q, done_d, '0,   clk_i, rst_ni)
  `FF(lock_q, lock_d, 1'b0, clk_i, rst_ni)
  `FF(prio_q, prio_d, 1'b0, clk_i, rst_ni)
  `FF(wins_q, wins_d, '0,   clk_i, rst_ni)

  // =========================================================================
  // Responses
  // =========================================================================
  // Vector: the remote port's window response -> one wide flit.
  noc_group_rsp_chan_t vec_rsp;
  logic                vec_valid;

  always_comb begin : proc_vec_rsp
    automatic logic first_found = 1'b0;
    vec_rsp       = '0;
    vec_rsp.write = rmt_rsp_write_i;
    for (int unsigned k = 0; k < NumLanes; k++) begin
      if (rmt_rsp_hitmap_i[k]) begin
        if (!first_found) begin
          first_found          = 1'b1;
          vec_rsp.user.core_id = rmt_rsp_infos_i[k].core_id;
          vec_rsp.user.tile_id = rmt_rsp_infos_i[k].tile_id;
          vec_rsp.user.is_fpu  = rmt_rsp_infos_i[k].is_fpu;
        end
        vec_rsp.data[k*DataW +: DataW] = rmt_rsp_data_i[rmt_rsp_ofsts_i[k]*DataW +: DataW];
        if (k == 0) vec_rsp.user.req_id = rmt_rsp_infos_i[k].req_id;
        else        vec_rsp.user.burst_req_id[(k > 0) ? k - 1 : 0] = rmt_rsp_infos_i[k].req_id;
      end
    end
    vec_rsp.user.burst_mask = rg_burst_mask_t'(rmt_rsp_hitmap_i[NumLanes-1:0]);
  end

  assign vec_valid = rmt_rsp_valid_i && !l1d_busy_i;

  // Scalar: responses to another group on a scalar port, round robin among the scalar ports.
  port_mask_t rsp_foreign, s_rsp_valid;
  port_idx_t  s_rr_q, s_rr_d, s_anchor;

  for (genvar j = 0; j < NumPorts; j++) begin : gen_rsp_port
    if (j < NumLanes) begin : gen_vec_port
      // Vector ports only carry local responses now.
      assign rsp_foreign[j] = 1'b0;
    end else begin : gen_scalar_port
      assign rsp_foreign[j] = rg_foreign_group(ctrl_rsp_i[j].p.user.tile_id, tile_id_i);
    end
    assign xbar_rsp_o[j].p       = ctrl_rsp_i[j].p;
    assign xbar_rsp_o[j].p_valid = ctrl_rsp_i[j].p_valid && !rsp_foreign[j];
    assign s_rsp_valid[j]        = ctrl_rsp_i[j].p_valid && rsp_foreign[j] && !l1d_busy_i;
  end

  always_comb begin
    s_anchor = '0;
    for (int unsigned i = NumPorts; i > 0; i--) begin
      automatic port_idx_t idx = port_idx_t'((int'(s_rr_q) + i - 1) % NumPorts);
      if (s_rsp_valid[idx]) s_anchor = idx;
    end
  end

  noc_group_rsp_chan_t s_rsp;
  always_comb begin
    s_rsp                 = '0;
    s_rsp.write           = ctrl_rsp_i[s_anchor].p.write;
    s_rsp.user.core_id    = ctrl_rsp_i[s_anchor].p.user.core_id;
    s_rsp.user.tile_id    = ctrl_rsp_i[s_anchor].p.user.tile_id;
    s_rsp.user.is_fpu     = ctrl_rsp_i[s_anchor].p.user.is_fpu;
    s_rsp.user.req_id     = ctrl_rsp_i[s_anchor].p.user.req_id;
    s_rsp.user.port_id    = portid_t'(s_anchor);
    s_rsp.data[DataW-1:0] = ctrl_rsp_i[s_anchor].p.data;
  end

  // Vector vs. scalar: alternate when both are waiting.
  noc_group_rsp_chan_t pack;
  logic                pack_valid, pack_ready, s_valid_any, take_vec, take_s, last_vec_q;

  assign s_valid_any = |s_rsp_valid;
  assign take_vec    = vec_valid && (!s_valid_any || !last_vec_q);
  assign pack        = take_vec ? vec_rsp : s_rsp;
  assign pack_valid  = vec_valid || s_valid_any;
  assign take_s      = pack_valid && pack_ready && !take_vec;

  assign rmt_rsp_ready_o = take_vec && pack_ready;
  for (genvar j = 0; j < NumPorts; j++) begin : gen_rsp_ready
    assign ctrl_rsp_ready_o[j] = rsp_foreign[j] ? (take_s && (s_anchor == port_idx_t'(j)))
                                                : xbar_rsp_ready_i[j];
  end

  always_comb begin
    s_rr_d = s_rr_q;
    if (take_s) s_rr_d = port_idx_t'((int'(s_anchor) + 1) % NumPorts);
  end

  `FF(s_rr_q,     s_rr_d, '0, clk_i, rst_ni)
  `FF(last_vec_q, (pack_valid && pack_ready) ? take_vec : last_vec_q, 1'b0, clk_i, rst_ni)

  // Cut at the tile boundary: a FIFO instead of a spill register (same 1 cycle latency), so the
  // controller's single response output is not stopped as soon as the response NoC backs up.
  stream_fifo_optimal_wrap #(
    .Depth  ( RspCutDepth          ),
    .type_t ( noc_group_rsp_chan_t )
  ) i_rsp_cut (
    .clk_i,
    .rst_ni,
    .flush_i    ( 1'b0           ),
    .testmode_i ( 1'b0           ),
    .usage_o    (                ),
    .data_i     ( pack           ),
    .valid_i    ( pack_valid     ),
    .ready_o    ( pack_ready     ),
    .data_o     ( rg_rsp_o       ),
    .valid_o    ( rg_rsp_valid_o ),
    .ready_i    ( rg_rsp_ready_i )
  );

  // =========================================================================
  // Checks
  // =========================================================================
  `ASSERT(RgCtrlIsRemote, flit_valid |-> rg_foreign_group(flit.user.tile_id, tile_id_i),
          clk_i, !rst_ni, "cachepool_rg_ctrl_port: request from the own group")
  `ASSERT(RgCtrlTarget,
          flit_valid |-> (rg_dst_tile(flit.addr, int'(ofst_i)) == (int'(tile_id_i) % NumTilesPerGroup))
                      && (rg_dst_ctrl(flit.addr, int'(ofst_i), int'(num_private_i)) == CtrlIdx),
          clk_i, !rst_ni, "cachepool_rg_ctrl_port: request delivered to the wrong tile / controller")
  `ASSERT(RgCtrlBurstAligned,
          flit_valid && is_burst |-> (flit.addr[RgBurstAlignBits-1:0] == '0)
                                  && (int'(ofst_i) >= RgBurstAlignBits)
                                  && (flit.amo == reqrsp_pkg::AMONone),
          clk_i, !rst_ni, "cachepool_rg_ctrl_port: illegal burst (alignment, bank offset or AMO)")
  `ASSERT(RgCtrlBurstInWindow,
          flit_valid && is_burst |-> (int'(win_word) + NumLanes <= WinWidth / DataW),
          clk_i, !rst_ni, "cachepool_rg_ctrl_port: burst crosses the coalescer window")
  `ASSERT(RgCtrlVecNoAmo, flit_valid && is_vec |-> (flit.amo == reqrsp_pkg::AMONone),
          clk_i, !rst_ni, "cachepool_rg_ctrl_port: AMO on a vector lane")
  `ASSERT(RgCtrlSinglePort, flit_valid && !is_burst |-> (int'(flit.user.port_id) < NumPorts),
          clk_i, !rst_ni, "cachepool_rg_ctrl_port: single for a port that does not exist")
  `ASSERT(RgCtrlNoRetract, lock_q |-> s_valid, clk_i, !rst_ni,
          "cachepool_rg_ctrl_port: started scalar flit disappeared")
  `ASSERT(RgCtrlRmtNoRetract, rmt_lock_q |-> rmt_req_valid_o, clk_i, !rst_ni,
          "cachepool_rg_ctrl_port: presented vector flit disappeared")
  `ASSERT(RgCtrlRmtRsp,
          rmt_rsp_valid_i |-> (rmt_rsp_hitmap_i[NumLanes-1:0] != '0)
                           && ((rmt_rsp_hitmap_i >> NumLanes) == '0)
                           && rg_foreign_group(vec_rsp.user.tile_id, tile_id_i),
          clk_i, !rst_ni, "cachepool_rg_ctrl_port: remote port response without a remote vector lane")

  // =========================================================================
  // Debug statistics (simulation only, NOC_DEBUG_COUNTERS != 0), printed by cachepool_tile
  // =========================================================================
  //   stat_req_flits / stat_req_lanes : accepted request flits / lanes they carried
  //   stat_req_wait                   : cycles a scalar flit waited for the interco
  //   stat_rsp_lanes[k-1]             : vector response flits that carried k lanes
  //   stat_rsp_scalar                 : scalar response flits
  //   stat_rsp_stall                  : cycles a response flit waited for the NoC
`ifndef TARGET_SYNTHESIS
`ifdef NOC_DEBUG_COUNTERS
  if (`NOC_DEBUG_COUNTERS != 0) begin : gen_dbg
    logic [63:0] stat_req_flits, stat_req_lanes, stat_req_wait;
    logic [63:0] stat_rsp_lanes [NumLanes];
    logic [63:0] stat_rsp_scalar, stat_rsp_stall;

    always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
        stat_req_flits  <= '0;
        stat_req_lanes  <= '0;
        stat_req_wait   <= '0;
        stat_rsp_lanes  <= '{default: '0};
        stat_rsp_scalar <= '0;
        stat_rsp_stall  <= '0;
      end else begin
        if (flit_valid && flit_ready) begin
          stat_req_flits <= stat_req_flits + 64'd1;
          stat_req_lanes <= stat_req_lanes + (is_vec ? 64'($countones(vmask)) : 64'd1);
        end
        if (s_valid && !remote_go) stat_req_wait <= stat_req_wait + 64'd1;
        if (pack_valid && pack_ready) begin
          if (take_vec)
            stat_rsp_lanes[$countones(rmt_rsp_hitmap_i[NumLanes-1:0]) - 1] <=
              stat_rsp_lanes[$countones(rmt_rsp_hitmap_i[NumLanes-1:0]) - 1] + 64'd1;
          else
            stat_rsp_scalar <= stat_rsp_scalar + 64'd1;
        end
        if (rg_rsp_valid_o && !rg_rsp_ready_i) stat_rsp_stall <= stat_rsp_stall + 64'd1;
      end
    end
  end
`endif
`endif

endmodule : cachepool_rg_ctrl_port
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
  // Cache controllers of the group (burst build: outputs of the slave xbar)
  localparam int unsigned NumCtrlGroup            = NumL1CtrlTile * NumTilesPerGroup;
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

  // Slot / flat port / NoC channel mapping: cachepool_pkg::{rg_slot, rg_flat_port, rg_noc_chan,
  // rg_wide_chan}.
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

  // Burst build: wide inter-group port of every cache controller, index t * NumL1CtrlTile + cb.
  // Tied off in a non-burst build.
  noc_group_req_chan_t [NumCtrlGroup-1:0] rg_ctrl_req;
  logic                [NumCtrlGroup-1:0] rg_ctrl_req_valid;
  logic                [NumCtrlGroup-1:0] rg_ctrl_req_ready;
  noc_group_rsp_chan_t [NumCtrlGroup-1:0] rg_ctrl_rsp;
  logic                [NumCtrlGroup-1:0] rg_ctrl_rsp_valid;
  logic                [NumCtrlGroup-1:0] rg_ctrl_rsp_ready;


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

    noc_group_rsp_t [NumNoCPortsGroup-1:0] inject_rsp;
    logic           [NumNoCPortsGroup-1:0] inject_rsp_valid;
    logic           [NumNoCPortsGroup-1:0] inject_rsp_ready;

    noc_group_rsp_t [NumNoCPortsGroup-1:0] eject_rsp;
    logic           [NumNoCPortsGroup-1:0] eject_rsp_valid;
    logic           [NumNoCPortsGroup-1:0] eject_rsp_ready;

    // Master xbar output (one concentrated req channel per tile/channel)
    noc_group_req_chan_t    [NumNoCPortsGroup-1:0] mst_xbar_req;
    logic                   [NumNoCPortsGroup-1:0] mst_xbar_req_valid;
    logic                   [NumNoCPortsGroup-1:0] mst_xbar_req_ready;

`ifndef RG_BURST_EN
    // Slave xbar signals (non-burst: dispatch to the inter-group receive ports of the intercos)
    noc_group_nreq_t [NumNoCPortsGroup-1:0] slv_in_req;
    logic            [NumNoCPortsGroup-1:0] slv_in_req_valid;
    logic            [NumNoCPortsGroup-1:0] slv_in_req_ready;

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
`else
    // Bursts only while one burst block always maps to ONE cache controller (the interco bank
    // field lies above the block bits); otherwise every lane travels as a single.
    logic burst_merge_en;
    assign burst_merge_en = (int'(dynamic_offset_q) >= RgBurstAlignBits);
`endif

`ifndef TARGET_SYNTHESIS
`ifdef NOC_DEBUG_COUNTERS
    // Per-link/per-port counters to localize long valid&&!ready stretches.
    //   mst_slv : tile inter-group output ports        mst / packed : master xbar out / inject
    //   eject   : request eject                        slv_mst      : slave xbar outputs
    //   (burst build: slv_mst = cache controller ports, index t * NumL1CtrlTile + cb)
    //   inject_rsp / eject_rsp : response inject / eject
`ifdef RG_BURST_EN
    localparam int unsigned NumDbgSlvOut = NumCtrlGroup;
`else
    localparam int unsigned NumDbgSlvOut = NumRemoteGroupPortGroup;
`endif
    logic [63:0] dbg_mst_slv_req_stall   [NumRemoteGroupPortGroup-1:0];
    logic [63:0] dbg_mst_slv_req_fire    [NumRemoteGroupPortGroup-1:0];
    logic [63:0] dbg_mst_req_stall       [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_mst_req_fire        [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_packed_req_stall    [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_packed_req_fire     [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_eject_req_stall     [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_eject_req_fire      [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_slv_mst_req_stall   [NumDbgSlvOut-1:0];
    logic [63:0] dbg_slv_mst_req_fire    [NumDbgSlvOut-1:0];
    logic [63:0] dbg_inject_rsp_stall    [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_inject_rsp_fire     [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_eject_rsp_stall     [NumNoCPortsGroup-1:0];
    logic [63:0] dbg_eject_rsp_fire      [NumNoCPortsGroup-1:0];

    logic [NumDbgSlvOut-1:0] dbg_slv_out_valid, dbg_slv_out_ready;
`ifdef RG_BURST_EN
    assign dbg_slv_out_valid = rg_ctrl_req_valid;
    assign dbg_slv_out_ready = rg_ctrl_req_ready;
`else
    assign dbg_slv_out_valid = slv_xbar_mst_req_valid;
    assign dbg_slv_out_ready = slv_xbar_mst_req_ready;
`endif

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
        dbg_inject_rsp_stall  <= '{default: '0};
        dbg_inject_rsp_fire   <= '{default: '0};
        dbg_eject_rsp_stall   <= '{default: '0};
        dbg_eject_rsp_fire    <= '{default: '0};
      end else begin
        for (int unsigned port = 0; port < NumRemoteGroupPortGroup; port++) begin
          if (remote_group_req_from_group[port].q_valid && !remote_group_rsp_to_group[port].q_ready)
            dbg_mst_slv_req_stall[port] <= dbg_mst_slv_req_stall[port] + 64'd1;
          if (remote_group_req_from_group[port].q_valid && remote_group_rsp_to_group[port].q_ready)
            dbg_mst_slv_req_fire[port] <= dbg_mst_slv_req_fire[port] + 64'd1;
        end
        for (int unsigned o = 0; o < NumDbgSlvOut; o++) begin
          if (dbg_slv_out_valid[o] && !dbg_slv_out_ready[o])
            dbg_slv_mst_req_stall[o] <= dbg_slv_mst_req_stall[o] + 64'd1;
          if (dbg_slv_out_valid[o] && dbg_slv_out_ready[o])
            dbg_slv_mst_req_fire[o] <= dbg_slv_mst_req_fire[o] + 64'd1;
        end
        for (int unsigned noc_port = 0; noc_port < NumNoCPortsGroup; noc_port++) begin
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

          if (inject_rsp_valid[noc_port] && !inject_rsp_ready[noc_port])
            dbg_inject_rsp_stall[noc_port] <= dbg_inject_rsp_stall[noc_port] + 64'd1;
          if (inject_rsp_valid[noc_port] && inject_rsp_ready[noc_port])
            dbg_inject_rsp_fire[noc_port] <= dbg_inject_rsp_fire[noc_port] + 64'd1;

          if (eject_rsp_valid[noc_port] && !eject_rsp_ready[noc_port])
            dbg_eject_rsp_stall[noc_port] <= dbg_eject_rsp_stall[noc_port] + 64'd1;
          if (eject_rsp_valid[noc_port] && eject_rsp_ready[noc_port])
            dbg_eject_rsp_fire[noc_port] <= dbg_eject_rsp_fire[noc_port] + 64'd1;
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

      for (genvar p = 0; p < NumRemoteGroupPortTile; p++) begin : gen_mst_port_p
        assign mst_slv_req[p]       = remote_group_req_from_group[t*NumRemoteGroupPortTile+p].q;
        assign mst_slv_req_valid[p] = remote_group_req_from_group[t*NumRemoteGroupPortTile+p].q_valid;
        assign remote_group_rsp_to_group[t*NumRemoteGroupPortTile+p].q_ready = mst_slv_req_ready[p];
        assign remote_group_rsp_to_group[t*NumRemoteGroupPortTile+p].p       = mst_slv_rsp[p];
        assign remote_group_rsp_to_group[t*NumRemoteGroupPortTile+p].p_valid = mst_slv_rsp_valid[p];
        assign mst_slv_rsp_ready[p] = remote_group_req_from_group[t*NumRemoteGroupPortTile+p].p_ready;
      end

`ifdef RG_BURST_EN
      // -----------------------------------------------------------------------
      // Burst build: one wide request channel and one wide response channel per slot
      // -----------------------------------------------------------------------
      // Requests: the NrSpatzVectorPorts vector lanes of every slot go through
      // cachepool_rg_burst_pack (one wide request per cycle: every lane that hits the anchor
      // lane's block at its own word is fused, holes allowed, otherwise one single lane). That
      // output and the slot's scalar port(s) are arbitrated by the master xbar onto the slot's
      // channel rg_wide_chan(r); every channel has its own wide request router.
      // Responses: the wide response of channel n is split per port (cachepool_rg_rsp_split)
      // and delivered to the flat port rg_flat_port(core_id, port) of its slot. A slot only ever
      // receives on rg_wide_chan(r), so no arbitration is needed.
      localparam int unsigned NumMstInp = RgNumSlots * (1 + NumScalarPerCC);
      localparam int unsigned ChanSelW  = (NumNoCPortsPerTile > 1) ? $clog2(NumNoCPortsPerTile) : 1;

      noc_group_req_chan_t [NumMstInp-1:0]               burst_inp_req;
      logic                [NumMstInp-1:0]               burst_inp_valid;
      logic                [NumMstInp-1:0]               burst_inp_ready;
      logic                [NumMstInp-1:0][ChanSelW-1:0] burst_inp_sel;

      // Channels no slot maps to stay idle.
      if (NumNoCPortsPerTile > RgNumSlots) begin : gen_idle_channels
        initial $warning(
          "WARNING: NumNoCPortsPerTile (%0d) > NumRemoteGroupPortCore (%0d); with bursts every slot owns one channel, the surplus channels are never used",
          NumNoCPortsPerTile, RgNumSlots
        );
      end

      for (genvar r = 0; r < RgNumSlots; r++) begin : gen_burst_slot
        localparam int unsigned PBase = r * NrTCDMPortsPerCore;
        localparam int unsigned IBase = r * (1 + NumScalarPerCC);

        cachepool_rg_burst_pack i_burst_pack (
          .clk_i,
          .rst_ni,
          .merge_en_i    ( burst_merge_en                                 ),
          .req_i         ( mst_slv_req      [PBase +: NrSpatzVectorPorts] ),
          .req_valid_i   ( mst_slv_req_valid[PBase +: NrSpatzVectorPorts] ),
          .req_ready_o   ( mst_slv_req_ready[PBase +: NrSpatzVectorPorts] ),
          .burst_o       ( burst_inp_req    [IBase]                       ),
          .burst_valid_o ( burst_inp_valid  [IBase]                       ),
          .burst_ready_i ( burst_inp_ready  [IBase]                       )
        );
        assign burst_inp_sel[IBase] = ChanSelW'(rg_wide_chan(r));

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
          assign burst_inp_sel  [I]   = ChanSelW'(rg_wide_chan(r));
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
        .NumOut          ( NumNoCPortsPerTile      ),
        .tcdm_req_chan_t ( noc_group_req_chan_t    ),
        .tcdm_rsp_chan_t ( remote_group_rsp_chan_t )
      ) i_noc_mst_xbar (
        .clk_i,
        .rst_ni,
        .slv_req_i       ( burst_inp_req                                            ),
        .slv_rr_i        ( '0                                                       ),
        .slv_req_valid_i ( burst_inp_valid                                          ),
        .slv_req_ready_o ( burst_inp_ready                                          ),
        .slv_rsp_o       (                                                          ),
        .slv_rsp_valid_o (                                                          ),
        .slv_rsp_ready_i ( '1                                                       ),
        .slv_sel_i       ( burst_inp_sel                                            ),
        .slv_selected_o  (                                                          ),
        .mst_req_o       ( mst_xbar_req      [t*NumNoCPortsPerTile+:NumNoCPortsPerTile] ),
        .mst_req_valid_o ( mst_xbar_req_valid[t*NumNoCPortsPerTile+:NumNoCPortsPerTile] ),
        .mst_req_ready_i ( mst_xbar_req_ready[t*NumNoCPortsPerTile+:NumNoCPortsPerTile] ),
        .mst_rsp_i       ( '0                                                       ),
        .mst_rr_i        ( '0                                                       ),
        .mst_rsp_valid_i ( '0                                                       ),
        .mst_rsp_ready_o (                                                          ),
        .mst_sel_i       ( '0                                                       )
      );

      // Responses: split per channel, then to the flat port of the slot.
      remote_group_rsp_chan_t [NumNoCPortsPerTile-1:0][NrTCDMPortsPerCore-1:0] split_rsp;
      logic                   [NumNoCPortsPerTile-1:0][NrTCDMPortsPerCore-1:0] split_valid;
      logic                   [NumNoCPortsPerTile-1:0][NrTCDMPortsPerCore-1:0] split_ready;

      for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_rsp_split
        localparam int unsigned noc_port = t * NumNoCPortsPerTile + n;

        cachepool_rg_rsp_split i_rsp_split (
          .clk_i,
          .rst_ni,
          .rsp_i       ( eject_rsp      [noc_port].payload ),
          .rsp_valid_i ( eject_rsp_valid[noc_port]         ),
          .rsp_ready_o ( eject_rsp_ready[noc_port]         ),
          .rsp_o       ( split_rsp      [n]                ),
          .rsp_valid_o ( split_valid    [n]                ),
          .rsp_ready_i ( split_ready    [n]                )
        );

        `ASSERT(RspOnSlotChannel,
                eject_rsp_valid[noc_port] |->
                  (rg_wide_chan(rg_slot(eject_rsp[noc_port].payload.user.core_id)) == n),
                clk_i, !rst_ni,
                "cachepool_group_noc_wrapper: response ejected on a channel its slot does not own")
      end

      for (genvar p = 0; p < NumRemoteGroupPortTile; p++) begin : gen_burst_rsp_p
        localparam int unsigned r = p / NrTCDMPortsPerCore;
        localparam int unsigned j = p % NrTCDMPortsPerCore;
        localparam int unsigned n = rg_wide_chan(r);

        assign mst_slv_rsp      [p] = split_rsp[n][j];
        assign mst_slv_rsp_valid[p] = split_valid[n][j]
                                      && (rg_slot(split_rsp[n][j].user.core_id) == r);
      end

      always_comb begin : proc_rsp_split_ready
        split_ready = '0;
        for (int unsigned r = 0; r < RgNumSlots; r++) begin
          for (int unsigned j = 0; j < NrTCDMPortsPerCore; j++) begin
            if (rg_slot(split_rsp[rg_wide_chan(r)][j].user.core_id) == r) begin
              split_ready[rg_wide_chan(r)][j] = mst_slv_rsp_ready[r * NrTCDMPortsPerCore + j];
            end
          end
        end
      end
`else
      remote_group_rsp_chan_t [NumNoCPortsPerTile-1:0]     eject_rsp_payload;
      logic [NumNoCPortsPerTile-1:0][MstRspSelWidth-1:0]   mst_xbar_mst_sel;
      logic [NumNoCPortsPerTile-1:0][MstRspSelWidth-1:0]   mst_xbar_slv_selected;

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
      if (NumNoCPortsPerTile > RgNumSlots * NrSpatzVectorPorts) begin : gen_idle_channels
        initial $warning(
          "WARNING: NumNoCPortsPerTile (%0d) > NumRemoteGroupPortCore * NrSpatzVectorPorts (%0d); the surplus channels are never used",
          NumNoCPortsPerTile, RgNumSlots * NrSpatzVectorPorts
        );
      end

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
        // Requests of slot r stay on its channel (keeps their order through the NoC).
        `ASSERT(ReqOnSlotChannel,
                packed_req_valid[noc_port] |->
                  (rg_wide_chan(rg_slot(mst_xbar_req[noc_port].user.core_id)) == n),
                clk_i, !rst_ni,
                "cachepool_group_noc_wrapper: request injected on a channel its slot does not own")
`endif

      end

    end : gen_mst_t


    // -----------------------------------------------------------------------
    // Per-tile per-channel req floo_router
    // -----------------------------------------------------------------------
    for (genvar t = 0; t < NumTilesPerGroup; t++) begin : gen_req_router_t
      for (genvar n = 0; n < NumNoCPortsPerTile; n++) begin : gen_req_router_n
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


`ifdef RG_BURST_EN
    // -----------------------------------------------------------------------
    // Slave side (burst build): ejected requests straight to the cache controllers
    // -----------------------------------------------------------------------
    // Inputs: the eject port of every request router (plane (s, n): s = local index of the
    // requesting tile in its group, n = channel). Outputs: the wide inter-group port of every
    // cache controller of the group (cachepool_rg_ctrl_port, index t * NumL1CtrlTile + cb), chosen
    // from the address exactly like tcdm_cache_interco routes a shared line. Each output
    // arbitrates round robin among the planes. A response returns to the plane of its requester:
    // s = user.tile_id % NumTilesPerGroup, n = rg_wide_chan(rg_slot(user.core_id)).
    // The inter-group receive ports of the intercos are unused: tied off, so they reduce to
    // constants without touching tcdm_cache_interco.
    assign remote_group_req_to_group = '0;

    localparam int unsigned CtrlSelW = (NumCtrlGroup > 1) ? $clog2(NumCtrlGroup) : 1;

    noc_group_req_chan_t [NumNoCPortsGroup-1:0]               eject_payload;
    logic                [NumNoCPortsGroup-1:0][CtrlSelW-1:0] slv_xbar_slv_sel;
    noc_group_rsp_t      [NumCtrlGroup-1:0]                   ctrl_rsp_flit;
    logic                [NumCtrlGroup-1:0][MstXbarSelW-1:0]  slv_xbar_mst_sel;

    for (genvar i = 0; i < NumNoCPortsGroup; i++) begin : gen_slv_sel
      assign eject_payload[i]    = eject_req[i].payload;
      assign slv_xbar_slv_sel[i] = CtrlSelW'(
          rg_dst_tile(eject_req[i].payload.addr, int'(dynamic_offset_q)) * NumL1CtrlTile
        + rg_dst_ctrl(eject_req[i].payload.addr, int'(dynamic_offset_q),
                      int'(l1d_private_q[L1PrivPartWidth-1:0])));

      // A request ejected here must target this group.
      `ASSERT(ReqEjectOwnGroup,
              eject_req_valid[i] |-> (eject_req[i].hdr.dst_id.x == group_xy_id_i.x) &&
                                     (eject_req[i].hdr.dst_id.y == group_xy_id_i.y),
              clk_i, !rst_ni,
              "cachepool_group_noc_wrapper: request ejected in the wrong group")
    end

    for (genvar o = 0; o < NumCtrlGroup; o++) begin : gen_ctrl_rsp
      localparam int unsigned t = o / NumL1CtrlTile;

      assign ctrl_rsp_flit[o].payload           = rg_ctrl_rsp[o];
      assign ctrl_rsp_flit[o].hdr.collective_op = '0;
      assign ctrl_rsp_flit[o].hdr.src_id        = group_xy_id_i;
      // Row-major: lower group bits are X, upper are Y
      if (NumGroupsX > 1) begin : gen_rsp_dst_x
        assign ctrl_rsp_flit[o].hdr.dst_id.x =
          rg_ctrl_rsp[o].user.tile_id[NocGroupOffset +: NocGroupBitsX];
      end else begin : gen_rsp_dst_x
        assign ctrl_rsp_flit[o].hdr.dst_id.x = '0;
      end
      if (NumGroupsY > 1) begin : gen_rsp_dst_y
        assign ctrl_rsp_flit[o].hdr.dst_id.y =
          rg_ctrl_rsp[o].user.tile_id[(NocGroupOffset + NocGroupBitsX) +: NocGroupBitsY];
      end else begin : gen_rsp_dst_y
        assign ctrl_rsp_flit[o].hdr.dst_id.y = '0;
      end
      assign ctrl_rsp_flit[o].hdr.dst_id.port_id = '0;
      assign ctrl_rsp_flit[o].hdr.src_tile_id    = group_tile_sel_t'(t);
      assign ctrl_rsp_flit[o].hdr.src_port_id    = rg_ctrl_rsp[o].user.port_id;
      assign ctrl_rsp_flit[o].hdr.last           = 1'b1;

      assign slv_xbar_mst_sel[o] = MstXbarSelW'(
          rg_ctrl_rsp[o].user.tile_id[NocGroupOffset-1:0] * NumNoCPortsPerTile
        + rg_wide_chan(rg_slot(rg_ctrl_rsp[o].user.core_id)));
    end

    reqrsp_xbar #(
      .NumInp          ( NumNoCPortsGroup     ),
      .NumOut          ( NumCtrlGroup         ),
      .tcdm_req_chan_t ( noc_group_req_chan_t ),
      .tcdm_rsp_chan_t ( noc_group_rsp_t      )
    ) i_noc_slv_xbar (
      .clk_i,
      .rst_ni,
      .slv_req_i       ( eject_payload     ),
      .slv_rr_i        ( '0                ),
      .slv_req_valid_i ( eject_req_valid   ),
      .slv_req_ready_o ( eject_req_ready   ),
      .slv_rsp_o       ( inject_rsp        ),
      .slv_rsp_valid_o ( inject_rsp_valid  ),
      .slv_rsp_ready_i ( inject_rsp_ready  ),
      .slv_sel_i       ( slv_xbar_slv_sel  ),
      .slv_selected_o  (                   ),
      .mst_req_o       ( rg_ctrl_req       ),
      .mst_req_valid_o ( rg_ctrl_req_valid ),
      .mst_req_ready_i ( rg_ctrl_req_ready ),
      .mst_rsp_i       ( ctrl_rsp_flit     ),
      .mst_rr_i        ( '0                ),
      .mst_rsp_valid_i ( rg_ctrl_rsp_valid ),
      .mst_rsp_ready_o ( rg_ctrl_rsp_ready ),
      .mst_sel_i       ( slv_xbar_mst_sel  )
    );

`else
    // Non-burst build: the cache controller ports are unused.
    assign rg_ctrl_req       = '0;
    assign rg_ctrl_req_valid = '0;
    assign rg_ctrl_rsp_ready = '1;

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

    assign slv_in_req       = eject_req;
    assign slv_in_req_valid = eject_req_valid;
    assign eject_req_ready  = slv_in_req_ready;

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
`endif


  end else begin : gen_noc_disabled

    assign remote_group_req_to_group = '0;
    assign remote_group_rsp_to_group = '0;
    assign req_mesh_out              = '0;
    assign req_mesh_out_valid        = '0;
    assign req_mesh_in_ready         = '0;
    assign rsp_mesh_out              = '0;
    assign rsp_mesh_out_valid        = '0;
    assign rsp_mesh_in_ready         = '0;
    assign rg_ctrl_req               = '0;
    assign rg_ctrl_req_valid         = '0;
    assign rg_ctrl_rsp_ready         = '1;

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
    .rg_ctrl_req_i            ( rg_ctrl_req                 ),
    .rg_ctrl_req_valid_i      ( rg_ctrl_req_valid           ),
    .rg_ctrl_req_ready_o      ( rg_ctrl_req_ready           ),
    .rg_ctrl_rsp_o            ( rg_ctrl_rsp                 ),
    .rg_ctrl_rsp_valid_o      ( rg_ctrl_rsp_valid           ),
    .rg_ctrl_rsp_ready_i      ( rg_ctrl_rsp_ready           ),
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
