# VC707 research core

Source snapshots were selected by comparing the SHA-256 of core.cpp with the archived DDR protocol for each method. See hls/versions.json. pulse and bptt use target54. opzo and ppprop share the full42 kernel with distinct macros. Do not interchange configurations. The RTL directory contains the shared project wrapper adapted from the pulse build. Port and timing compatibility must be reviewed for each separately generated core.

## HLS and reference

Use the original 2026.1 toolchain with a fresh build folder per method. Set the PowerShell environment variable $env:MI_METHOD to pulse, bptt, opzo or ppprop. Invoke vitis-run --mode hls --tcl /path/to/hardware/hls/run.tcl. Target xc7vx485tffg1761-2 at 8 ns. The script skips C simulation if no local fixture.bin exists. For a standalone host build use g++ -O2 -ffp-contract=off -std=c++14 -DPULSE pulse.cpp -o core.exe with the matching source and macro. The testbench reads fixture.bin from its working directory and writes oracle.bin. Run python /path/to/hardware/reference.py pulse from that directory to compare the first 12 updates and check the frozen evaluation state.

Fixture layout in order, little endian

- Three unpacked uint8 spike tensors, each 8 × 62 × 401, followed by 3072 float32 state words and three int32 labels.
- State [0,1280) contains weight codes. [1280,2560) contains residuals. [2560,2978) carries the two BN gain/bias/leak triplets, depthwise weights, head biases and feedback matrices. [2978,3042) holds feedback memory. [3042,3044) holds demand states. [3044,3046) holds scores. [3046,3049) holds weight scales. Remaining words are reserved.
- Host training labels are 0 and 1. Label 2 requests evaluation. USB transport packs the spikes least-significant bit first into 24862 bytes. host.py provides the frame codec, CRC, DDR cache wrapper and VCCINT telemetry integration. It neither selects a serial port nor programs hardware.

## Implementation dependencies

Copy vc707 into an empty disposable build folder. Supply the VC707 MIG 7-series native project configuration native.prj, generated HLS Verilog and IP scripts under rtl/, and a matching state.hex with one 32-bit word per line. Review board.xdc, rail.xdc, clock constraints and the memory interface before using Vivado batch mode with build.tcl. The script recreates a project in its working directory. No generated AMD IP, compiled libraries, device images, fixture, private initial state, or automatic programming scripts are included. Building a board image requires the local inputs listed above.

## Independent replay

replay/independent.cpp targets the two checked methods only. Build Windows shared libraries pulse.dll with -DPULSE and bptt.dll without it next to replay/check.py. Disable contraction and fast math and link the licensed Xilinx Floating-Point v7.1 model exporting xip_fpo_exp_flt. Set MI_FPO to its DLL directory, MI_INPUTS to the private original HLS archive containing spikes.bin, labels.npy, order.npy and the method subdirectories with original core.cpp, run.tcl, fixture.bin and state.hex. MI_RECORDS points to the archive containing data/<method>/protocol.json, ddr_protocol.json and stepNNNNNN.npz. Use python replay/check.py pulse or bptt. The adapted checker compares 1000 consecutive blocks without state reset. Full replay needs the private records. The NumPy oracle is a separate numerical check.

Energy is the single-run VCCINT estimate over training windows. Host preprocessing, first-layer encoding and whole-board power are outside that estimate. Total port writes include auxiliary words. Synaptic writes sum weight and residual writes only.
