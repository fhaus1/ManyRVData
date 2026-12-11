# Copyright 2026 ETH Zurich and University of Bologna.
# Solderpad Hardware License, Version 0.51, see LICENSE for details.
# SPDX-License-Identifier: SHL-0.51

onerror {resume}
quietly WaveActivateNextPane {} 0

# --- Configuration Variables ---
quietly set cluster_path    /tb_cachepool/i_cluster_wrapper/i_cluster
quietly set NUM_TILES       4  ;# Tiles per group
quietly set NUM_CORES       4  ;# Cores per tile

# Add the cluster probe
add wave /tb_cachepool/cluster_probe

# Cluster
do sim/scripts/vsim_cluster.tcl ${cluster_path}

# Group mesh size, probed from the design: cachepool_cluster instantiates
# gen_group_y[gy]/gen_group_x[gx]/i_group for every group.
quietly set NUM_GROUPS_X 0
while {[llength [find instances -nodu ${cluster_path}/gen_group_y[0]/gen_group_x[${NUM_GROUPS_X}]/i_group]] > 0} {
    incr NUM_GROUPS_X
}
quietly set NUM_GROUPS_Y 0
while {[llength [find instances -nodu ${cluster_path}/gen_group_y[${NUM_GROUPS_Y}]/gen_group_x[0]/i_group]] > 0} {
    incr NUM_GROUPS_Y
}
quietly set NUM_GROUPS [expr {$NUM_GROUPS_X * $NUM_GROUPS_Y}]

# L1 NoC ports per direction = tiles x channels per tile (NumNoCPortsPerTile), probed from the
# request routers of group (0,0): gen_req_router_t[t]/gen_req_router_n[n]/i_req_router.
# Both stay 0 when the build has no inter-group NoC (gen_noc_disabled).
quietly set noc0_path ${cluster_path}/gen_group_y[0]/gen_group_x[0]/i_group/gen_noc
quietly set NOC_TILES 0
while {[llength [find instances -nodu ${noc0_path}/gen_req_router_t[${NOC_TILES}]/gen_req_router_n[0]/i_req_router]] > 0} {
    incr NOC_TILES
}
quietly set NOC_CH 0
while {[llength [find instances -nodu ${noc0_path}/gen_req_router_t[0]/gen_req_router_n[${NOC_CH}]/i_req_router]] > 0} {
    incr NOC_CH
}
echo "vsim_wave.tcl: group mesh ${NUM_GROUPS_X} x ${NUM_GROUPS_Y} (X x Y), L1 NoC ${NOC_TILES} tiles x ${NOC_CH} channels"

# Inter-group L1 NoC links of one group: the wrapper ports noc_{req,rsp}_{o,i} with valid/ready,
# indexed [dir][tile * NumNoCPortsPerTile + ch]. One wave group per signal and direction, one
# labelled entry per port, e.g. noc_req_o > East[1] > Tile1_ch2[6].
# Added by name: the flit ports are larger than Questa's WildcardSizeThreshold (8192 bits), so
# ".../*" skips them and "log -r /*" does not record them.
proc add_noc_links {wp_path gwp_name num_tiles num_ch} {
    set sigs {noc_req_o noc_req_valid_o noc_req_ready_i
              noc_req_i noc_req_valid_i noc_req_ready_o
              noc_rsp_o noc_rsp_valid_o noc_rsp_ready_i
              noc_rsp_i noc_rsp_valid_i noc_rsp_ready_o}
    if {$num_tiles == 0 || $num_ch == 0} {
        # No inter-group NoC: the ports exist but are tied off, add them unlabelled.
        foreach sig $sigs {
            add wave -noupdate -group $gwp_name -group L1NoC -group Links ${wp_path}/${sig}
        }
        return
    }
    set dirs {North East South West}  ;# floo_pkg::route_direction_e 0..3
    foreach sig $sigs {
        for {set d 0} {$d < 4} {incr d} {
            set objs {}
            for {set t 0} {$t < $num_tiles} {incr t} {
                for {set n 0} {$n < $num_ch} {incr n} {
                    set p [expr {$t * $num_ch + $n}]
                    lappend objs -label "Tile${t}_ch${n}\[${p}\]" "${wp_path}/${sig}\[${d}\]\[${p}\]"
                }
            }
            add wave -noupdate -group $gwp_name -group L1NoC -group Links -group $sig \
                -group "[lindex $dirs $d]\[${d}\]" {*}$objs
        }
    }
}

# Iterate through all groups, flat index row-major as in cachepool_cluster (g = gy * NumGroupsX + gx)
for {set g 0} {$g < $NUM_GROUPS} {incr g} {
    quietly set gy [expr {$g / $NUM_GROUPS_X}]
    quietly set gx [expr {$g % $NUM_GROUPS_X}]
    quietly set group_wp_path   ${cluster_path}/gen_group_y[${gy}]/gen_group_x[${gx}]/i_group
    quietly set group_path      ${group_wp_path}/i_group
    quietly set gwp_name        "GroupWP_Y${gy}_X${gx}"

    # 1. Plot GroupWP signals for this group
    add wave -noupdate -group "${gwp_name}" -group L2Mesh -group Chimney ${group_wp_path}/i_l2_mgr_chimney/*
    add wave -noupdate -group "${gwp_name}" -group L2Mesh -group ReqRouter ${group_wp_path}/i_l2_req_router/*
    add wave -noupdate -group "${gwp_name}" -group L2Mesh -group RspRouter ${group_wp_path}/i_l2_rsp_router/*

    quietly set tile 0
    while {[llength [find instances -nodu ${group_wp_path}/gen_noc/gen_mst_t[${tile}]/i_noc_mst_xbar]] > 0} {
        add wave -noupdate -group "${gwp_name}" -group L1NoC -group MstXbar -group tile[${tile}] ${group_wp_path}/gen_noc/gen_mst_t[${tile}]/i_noc_mst_xbar/*

        quietly set ch 0
        while {[llength [find instances -nodu ${group_wp_path}/gen_noc/gen_rsp_router_t[${tile}]/gen_rsp_router_n[${ch}]/i_rsp_router]] > 0} {
            add wave -noupdate -group "${gwp_name}" -group L1NoC -group ReqRouter -group tile[${tile}] -group ch[${ch}] ${group_wp_path}/gen_noc/gen_req_router_t[${tile}]/gen_req_router_n[${ch}]/i_req_router/*
            add wave -noupdate -group "${gwp_name}" -group L1NoC -group RspRouter -group tile[${tile}] -group ch[${ch}] ${group_wp_path}/gen_noc/gen_rsp_router_t[${tile}]/gen_rsp_router_n[${ch}]/i_rsp_router/*
            incr ch
        }
        incr tile
    }

    add wave -noupdate -group "${gwp_name}" -group L1NoC -group SlvXbar ${group_wp_path}/gen_noc/i_noc_slv_xbar/*

    # Inter-group links (see add_noc_links)
    add_noc_links ${group_wp_path} ${gwp_name} ${NOC_TILES} ${NOC_CH}

    # Remaining wrapper ports (sorted by name; the noc_* ports are only in L1NoC/Links), then the
    # wrapper-internal signals in declaration order.
    quietly set wp_ports {}
    foreach sig [lsort -dictionary [find signals -ports ${group_wp_path}/*]] {
        if {![regexp {/noc_(req|rsp)_(valid_|ready_)?[io]$} $sig]} {
            lappend wp_ports $sig
        }
    }
    if {[llength $wp_ports] > 0} {
        add wave -noupdate -group "${gwp_name}" -group WP_Internal {*}$wp_ports
    }
    add wave -noupdate -group "${gwp_name}" -group WP_Internal -internal ${group_wp_path}/*
    # Mesh flit arrays [tile][ch][dir] (their valid/ready come with the internal signals above).
    # Added by name for the same reason as the noc_* ports (larger than WildcardSizeThreshold).
    # *_mesh_in equals noc_*_i; *_mesh_out is noc_*_o before the mute to 0 while not valid.
    quietly set mesh_flits {}
    foreach sig {req_mesh_out req_mesh_in rsp_mesh_out rsp_mesh_in} {
        lappend mesh_flits ${group_wp_path}/${sig}
    }
    add wave -noupdate -group "${gwp_name}" -group WP_Internal {*}$mesh_flits


    # 2. Plot Group-level signals nested inside GroupWP (always, all groups)
    do sim/scripts/vsim_group.tcl ${group_path} 5 "${gwp_name}"

    # 3. Plot all tiles and cores for the diagonal groups: (0,0) always,
    #    and (1,1) if the mesh has at least 2 columns and 2 rows
    if {($gx == 0 && $gy == 0) || ($gx == 0 && $gy == 1 && $NUM_GROUPS_X >= 2)} {
        for {set tile 0} {$tile < $NUM_TILES} {incr tile} {
            quietly set tile_path ${group_path}/gen_tiles[${tile}]/gen_tile
            do sim/scripts/vsim_tile.tcl $tile $g ${tile_path} "${gwp_name}"

            # 4. Plot all cores grouped under their tile
            for {set core 0} {$core < $NUM_CORES} {incr core} {
                quietly set core_path ${tile_path}/i_tile/gen_cc[${core}]
                do sim/scripts/vsim_core.tcl $g $tile $core ${core_path} "${gwp_name}" "tile[${tile}]"
            }
        }
    }
}

# Add DRAM waves once at the end
for {set ch 0} {$ch < 4} {incr ch} {
    add wave -noupdate -group "DramSys_$ch" /tb_cachepool/gen_dram[$ch]/i_axi_dram_sim/*
}
