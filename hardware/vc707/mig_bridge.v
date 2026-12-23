module mig_bridge(input clk,rst,req,wr,input [27:0] addr,input [511:0] wd,
 output done,output [511:0] rd,input ui,reset_ui,
 output [27:0] app_addr,output [2:0] app_cmd,output app_en,app_wdf_wren,
 output [511:0] app_wdf_data,input app_rdy,app_wdf_rdy,app_rd_data_valid,input [511:0] app_rd_data);
 wire received,arrived,returned;
 reg sending=0,outstanding=0;
 always @(posedge clk)begin
  if(rst)begin sending<=0;outstanding<=0;end
  else begin
   if(received)sending<=0;
   if(req && !outstanding && !received && !sending)begin sending<=1;outstanding<=1;end
   if(done)outstanding<=0;
  end
 end
 wire write;
 xpm_cdc_handshake #(.WIDTH(541),.DEST_EXT_HSK(0),.INIT_SYNC_FF(1)) forward(
 .src_clk(clk),.src_in({wr,addr,wd}),.src_send(sending),.src_rcv(received),
 .dest_clk(ui),.dest_req(arrived),.dest_out({write,app_addr,app_wdf_data}),.dest_ack(1'b0));
 reg pending=0,reply=0,waiting=0;
 reg [511:0] result;
 assign app_cmd=write?3'b000:3'b001;
 // Issue command and data together. One burst outstanding, no split acceptance.
 assign app_en=pending && app_rdy && (!write || app_wdf_rdy) && !reply && !returned;
 assign app_wdf_wren=app_en && write;
 always @(posedge ui)begin
  if(reset_ui)begin pending<=0;reply<=0;waiting<=0;end
  else begin
   if(arrived)pending<=1;
   if(returned)reply<=0;
   if(app_en)begin pending<=0;if(write)reply<=1;else waiting<=1;end
   if(waiting && app_rd_data_valid)begin result<=app_rd_data;waiting<=0;reply<=1;end
  end
 end
 xpm_cdc_handshake #(.WIDTH(512),.DEST_EXT_HSK(0),.INIT_SYNC_FF(1)) reverse_data(
 .src_clk(ui),.src_in(result),.src_send(reply),.src_rcv(returned),
 .dest_clk(clk),.dest_req(done),.dest_out(rd),.dest_ack(1'b0));
endmodule
