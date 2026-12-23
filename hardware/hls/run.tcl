# Run from a fresh build directory. Set MI_METHOD explicitly.
set method $::env(MI_METHOD)
if {$method ni {pulse bptt opzo ppprop}} {error "Unknown method"}
set src [file dirname [file normalize [info script]]]
set name $method
if {$method in {opzo ppprop}} {set name local_baselines}
open_project kernel_$method
set_top train
add_files [file join $src $name.cpp] -cflags "-std=c++14 -D[string toupper $method]"
open_solution solution1 -flow_target vivado
set_part {xc7vx485tffg1761-2}
create_clock -period 8 -name default
config_compile -pipeline_loops 0
if {[file exists fixture.bin]} {
    add_files -tb fixture.bin
    csim_design -O
}
csynth_design
exit
