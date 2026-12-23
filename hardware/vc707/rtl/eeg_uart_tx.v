// 8N1 transmitter; byte_ready only when the full prior stop bit has completed.
module eeg_uart_tx #(parameter integer CLK_DIV=136)(input wire clk,rst,byte_valid,input wire[7:0] byte_data,
 output wire byte_ready,output reg tx_pin,output reg busy);
 localparam CW=$clog2(CLK_DIV+1);reg[CW-1:0] timer;reg[9:0] shift;reg[3:0] bit_index;
 assign byte_ready=!busy;
 always @(posedge clk)begin
  if(rst)begin busy<=0;tx_pin<=1;timer<=0;shift<=10'h3ff;bit_index<=0;end
  else if(!busy)begin
   if(byte_valid)begin busy<=1;shift<={1'b1,byte_data,1'b0};tx_pin<=0;timer<=CLK_DIV-1;bit_index<=0;end
  end else if(timer!=0)timer<=timer-1;
  else if(bit_index==9)begin busy<=0;tx_pin<=1;end
  else begin bit_index<=bit_index+1;tx_pin<=shift[bit_index+1];timer<=CLK_DIV-1;end
 end
endmodule
