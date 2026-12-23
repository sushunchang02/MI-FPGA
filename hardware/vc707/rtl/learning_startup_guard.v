// One session per FPGA configuration. A button press/clock loss faults the session;
// control reset never pretends that learned BRAM contents have been reinitialized.
module learning_startup_guard #(parameter integer STABLE_CYCLES=32)(
 input wire clk,pll_locked,reset_request,output wire core_reset,
 output reg session_started=0,session_fault=0);
 localparam CW=$clog2(STABLE_CYCLES+1);
 (* ASYNC_REG="TRUE" *)reg lock_meta=0,lock_sync=0,reset_meta=1,reset_sync=1;
 reg lock_lost=1;reg[CW-1:0] stable_count=0;
 assign core_reset=!session_started;
 // Asynchronous capture prevents a short lock-loss pulse between clock edges being missed.
 always @(posedge clk or negedge pll_locked)
  if(!pll_locked)lock_lost<=1;else if(!session_started)lock_lost<=0;
 always @(posedge clk)begin
  lock_meta<=pll_locked;lock_sync<=lock_meta;
  reset_meta<=reset_request;reset_sync<=reset_meta;
  if(!session_started)begin
   if(!lock_sync || lock_lost || reset_sync)stable_count<=0;
   else if(stable_count==STABLE_CYCLES-1)session_started<=1;
   else stable_count<=stable_count+1;
  end else if(lock_lost || !lock_sync || reset_sync)session_fault<=1;
 end
endmodule
