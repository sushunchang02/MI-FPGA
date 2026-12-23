set_param general.maxThreads 4
create_project ddr ./project -part xc7vx485tffg1761-2 -force
create_ip -name mig_7series -vendor xilinx.com -library ip -module_name ddr_mig
set_property CONFIG.XML_INPUT_FILE [file normalize native.prj] [get_ips ddr_mig]
generate_target all [get_ips ddr_mig]
set_property generate_synth_checkpoint false [get_files ddr_mig.xci]
close_project
set xdc [lindex [glob project/ddr.gen/sources_1/ip/ddr_mig/ddr_mig/user_design/constraints/ddr_mig.xdc] 0]
set f [open $xdc r]
fconfigure $f -translation binary
set data [read $f]
close $f
set data [string map {gen_ui_extra_clocks.mmcm_i gen_mmcm.mmcm_i} $data]
if {[string first "gen_mmcm.mmcm_i" $data]<0} {error "MIG clock constraint missing"}
set f [open $xdc w]
fconfigure $f -translation binary
puts -nonewline $f $data
close $f
open_project project/ddr.xpr
set_property XPM_LIBRARIES XPM_CDC [current_project]
read_verilog {cache.v mig_bridge.v}

set_property target_language Verilog [current_project]
foreach f [glob -nocomplain rtl/*_ip.tcl] {source $f}
read_verilog [glob rtl/*.v]
foreach f [glob -nocomplain rtl/*.dat] {add_files $f}
read_xdc board.xdc
read_xdc rail.xdc
synth_design -top label_learning_board -part xc7vx485tffg1761-2
report_utilization -file board_synthesis_utilization.rpt
opt_design
place_design
phys_opt_design
route_design
report_utilization -file board_routed_utilization.rpt
report_timing_summary -report_unconstrained -file board_routed_timing.rpt
report_drc -file board_drc.rpt
report_cdc -details -file board_cdc.rpt
report_clock_networks -file board_clock_networks.rpt

set setup_slack [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set hold_slack [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
if {$setup_slack < 0 || $hold_slack < 0} {error "Reject timing-violating board image"}
if {[llength [get_drc_violations -quiet -filter {SEVERITY == Error}]] > 0} {error "Reject board DRC errors"}
set m [get_cells -hier -filter {NAME =~ */u_ddr3_infrastructure/gen_mmcm.mmcm_i}]
if {[llength $m] != 1} {error "Missing native UI MMCM"}
puts "UI_MMCM $m [get_property LOC $m]"
foreach c [get_cells -hier -filter {REF_NAME == MMCME2_ADV}] {puts "CLOCK_CELL $c [get_property LOC $c]"}
report_route_status -file route_status.rpt
report_clocks -file clocks.rpt
report_methodology -file methodology.rpt
report_drc -file final_drc.rpt
set ws [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set wh [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
puts "MARGINS $ws $wh"
# Placement is a function of the locked MIG pinout (VC707 1.5 preset, native interface).
# Verified site for the current locked sources (routed 2026-12-16, WNS +0.113).
if {[get_property LOC $m] ne "MMCME2_ADV_X1Y5"} {error "Unexpected UI MMCM placement"}
if {$ws < 0 || $wh < 0 || $ws eq "" || $wh eq ""} {error "Timing failure"}
foreach check [get_drc_violations -quiet] {
 set sev [get_property SEVERITY $check]
 if {$sev eq "Error" || $sev eq "Critical Warning"} {error "DRC failure $check"}
}
set f [open route_status.rpt]
set route [read $f]
close $f
if {![regexp {nets with routing errors[^:]*:\s+0\s} $route]} {error "Review routing errors"}
puts "AUDIT PASS"

write_bitstream -force label_learning_board.bit

puts "CMP_IMAGE_ACCEPTED"
exit
