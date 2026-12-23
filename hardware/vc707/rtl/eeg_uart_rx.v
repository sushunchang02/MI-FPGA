// 8N1 UART; divisor136 at125MHz is919117.6baud. Digital synchronization only.
module eeg_uart_rx #(parameter integer CLK_DIV=136)(
 input wire clk,rst,rx_pin,output reg byte_valid,output reg[7:0] byte_data,output reg framing_error);
 localparam CW=$clog2(CLK_DIV+1);
 (* ASYNC_REG="TRUE" *)reg rx_meta,rx_sync;
 reg[2:0] state,bit_index;reg[CW-1:0] timer;reg[7:0] shift;
 localparam IDLE=0,START=1,DATA=2,STOP=3,RECOVER=4;
 always @(posedge clk)if(rst)begin rx_meta<=1;rx_sync<=1;end else begin rx_meta<=rx_pin;rx_sync<=rx_meta;end
 always @(posedge clk)begin
  if(rst)begin state<=IDLE;timer<=0;bit_index<=0;shift<=0;byte_data<=0;byte_valid<=0;framing_error<=0;end
  else begin
   byte_valid<=0;framing_error<=0;
   case(state)
    IDLE:if(!rx_sync)begin timer<=CLK_DIV/2-1;state<=START;end
    START:if(timer!=0)timer<=timer-1;else if(rx_sync)state<=IDLE;else begin timer<=CLK_DIV-1;bit_index<=0;state<=DATA;end
    DATA:if(timer!=0)timer<=timer-1;else begin shift[bit_index]<=rx_sync;timer<=CLK_DIV-1;if(bit_index==7)state<=STOP;else bit_index<=bit_index+1;end
    STOP:if(timer!=0)timer<=timer-1;else if(rx_sync)begin byte_data<=shift;byte_valid<=1;state<=IDLE;end else begin framing_error<=1;state<=RECOVER;end
    RECOVER:if(rx_sync)state<=IDLE;
    default:state<=IDLE;
   endcase
  end
 end
endmodule
