// VC707 real label-only learning design; one recorded session per configuration.
// A reset-button request after start faults the session; weights are never silently treated as fresh.
module label_learning_board(inout wire PMBUS_CLK_LS,PMBUS_DATA_LS,input wire sys_clk_p,sys_clk_n,
 inout [63:0] ddr3_dq,inout [7:0] ddr3_dqs_p,ddr3_dqs_n,
 output [13:0] ddr3_addr,output [2:0] ddr3_ba,output [7:0] ddr3_dm,
 output ddr3_ras_n,ddr3_cas_n,ddr3_we_n,ddr3_reset_n,ddr3_ck_p,ddr3_ck_n,ddr3_cke,ddr3_cs_n,ddr3_odt,
 input wire CPU_RESET,USB_UART_RX,
 output wire USB_UART_TX,GPIO_LED_0,GPIO_LED_1);
 wire clk200_raw,clk200,fb_raw,fb,clk125_raw,clk125,locked;

 wire cal,ui_reset,req,dd_wr,dd_done,en,wren,rdy,wrdy,valid;
 wire [27:0] dd_addr,ma;wire[2:0] op;wire [511:0] dd_wd,dd_rd,mw,mr;
 wire memory_ok;
 xpm_cdc_single #(.DEST_SYNC_FF(4),.INIT_SYNC_FF(1),.SRC_INPUT_REG(1)) sync_ready(
 .src_clk(clk200),.src_in(cal && !ui_reset),.dest_clk(clk125),.dest_out(memory_ok));
 ddr_mig memory(
.sys_clk_p(sys_clk_p),.sys_clk_n(sys_clk_n),.ddr3_dq(ddr3_dq),.ddr3_dqs_p(ddr3_dqs_p),.ddr3_dqs_n(ddr3_dqs_n),.ddr3_addr(ddr3_addr),.ddr3_ba(ddr3_ba),.ddr3_dm(ddr3_dm),.ddr3_ras_n(ddr3_ras_n),.ddr3_cas_n(ddr3_cas_n),.ddr3_we_n(ddr3_we_n),.ddr3_reset_n(ddr3_reset_n),.ddr3_ck_p(ddr3_ck_p),.ddr3_ck_n(ddr3_ck_n),.ddr3_cke(ddr3_cke),.ddr3_cs_n(ddr3_cs_n),.ddr3_odt(ddr3_odt),
 .sys_rst(1'b0),.ui_clk(clk200),.ui_clk_sync_rst(ui_reset),.init_calib_complete(cal),
 .app_addr(ma),.app_cmd(op),.app_en(en),.app_wdf_data(mw),.app_wdf_end(wren),.app_wdf_mask(64'b0),
 .app_wdf_wren(wren),.app_rdy(rdy),.app_wdf_rdy(wrdy),.app_rd_data_valid(valid),.app_rd_data(mr),
 .app_sr_req(1'b0),.app_ref_req(1'b0),.app_zq_req(1'b0));
 BUFG fbuf(.I(fb_raw),.O(fb));
 MMCME2_BASE #(.CLKIN1_PERIOD(5.0),.DIVCLK_DIVIDE(1),.CLKFBOUT_MULT_F(5.0),.CLKOUT0_DIVIDE_F(8.0))
 mmcm(.CLKIN1(clk200),.CLKFBIN(fb),.CLKFBOUT(fb_raw),.CLKOUT0(clk125_raw),.LOCKED(locked),.PWRDWN(1'b0),.RST(1'b0));
 BUFG obuf(.I(clk125_raw),.O(clk125));

 mig_bridge bridge(clk125,rst,req,dd_wr,dd_addr,dd_wd,dd_done,dd_rd,clk200,ui_reset,ma,op,en,wren,mw,rdy,wrdy,valid,mr);
 wire raw_valid,raw_error,cache_error;
 wire[7:0] raw_byte;
  wire clk=clk125; wire rst,started,fault;
 learning_startup_guard guard(clk125,locked && memory_ok,CPU_RESET,rst,started,fault);
 wire rxv,rxe,ready,txbusy; wire[7:0] rx;
 eeg_uart_rx uart_in(clk,rst,USB_UART_RX,raw_valid,raw_byte,raw_error);
 spike_cache cache(clk,rst,raw_valid,raw_byte,rxv,rx,cache_error,req,dd_wr,dd_addr,dd_wd,dd_done,dd_rd);
 assign rxe=raw_error||cache_error;
 reg [3:0] phase=0;
 reg [31:0] trial=0,lab=0,ticks=0,reads=0,writes=0,wr=0,rr=0,inputs=0,ww=0,rw=0,mm=0;
 wire start=phase==1;
 wire done,xc,ce,we;
 wire [17:0] xa;wire[11:0] addr;wire[31:0] wd;
 reg[11:0] idx=0;

 (* ram_style="block" *) reg[7:0] spikes[0:24861];
 (* ram_style="block" *) reg[31:0] st[0:3071];
 initial $readmemh("state.hex",st);
 reg[7:0] raw;reg[31:0]rd;reg[2:0] bitidx;
 reg[15:0] count=0;
 reg[31:0] crc=0,chunk=0;
 function [31:0] crcnext;
 input [31:0] c; input [7:0] v;
 integer j;reg[31:0] u;
 begin
  u=c^{24'b0,v};
  for(j=0;j<8;j=j+1)u=(u>>1)^(u[0]?32'hedb88320:0);
  crcnext=u;
 end endfunction
 wire running=start||phase==2;
 wire restoring=phase==6 && lab==3 && rxv && count<12288 && count[1:0]==3;
 wire[11:0] address=running?addr:(restoring?count[13:2]:idx);
 always @(posedge clk)begin
  if(phase==6 && rxv && lab<3 && count<24862)spikes[count[14:0]]<=rx;
  if(xc)begin raw<=spikes[xa[17:3]];bitidx<=xa[2:0];end
  if((running&&ce)||(!running&&idx<3072)||restoring)begin
   if(restoring)st[address]<={rx,chunk[31:8]};
   else if(running&&ce&&we)st[address]<=wd;
   rd<=st[address];
  end
 end
 train dut(.ap_clk(clk),.ap_rst(rst),.ap_start(start),.ap_done(done),.ap_idle(),.ap_ready(),
  .x_address0(xa),.x_ce0(xc),.x_q0({7'b0,raw[bitidx]}),.state_address0(addr),.state_ce0(ce),
  .state_we0(we),.state_d0(wd),.state_q0(rd),.label_r(lab),.sample(trial));
 wire[63:0] rail;
 reg enable=0,bad=0;
 wire[11:0] offset=idx-3084;
 wire[11:0] rid=idx<3084?2563:2563+(offset>>1);
 rail_meter meter(clk,rst,enable,start,done,rid,PMBUS_CLK_LS,PMBUS_DATA_LS,rail);
 reg[1:0] pos=0;reg[31:0] shift=0,hash=0;
 reg[31:0] value;
 always @* begin
  case(idx)
   3072:value=32'h45454731;
   3073:value=trial;
   3074:value=ticks;
   3075:value=inputs;
   3076:value=reads;
   3077:value=writes;
   3078:value=wr;
   3079:value=rr;
   3080:value=ww;
   3081:value=rw;
   3082:value=mm;
   3083:value={bad,lab[30:0]};
   3406:value=hash;
   default:value=idx<3072?rd:(idx[0]?rail[63:32]:rail[31:0]);
  endcase
 end
 eeg_uart_tx uart_out(clk,rst,phase==5,shift[7:0],ready,USB_UART_TX,txbusy);
 assign GPIO_LED_0=started&&phase==0;
 assign GPIO_LED_1=bad||fault;
 always @(posedge clk)begin
  if(rst)begin phase<=0;trial<=0;enable<=0;bad<=0;end
  else begin
   if(fault||rxe)bad<=1;
   if(phase==0&&rxv&&rx==8'haa)enable<=1;
   if(phase==0&&rxv&&rx==8'hbb)enable<=0;
   if(running)begin
    ticks<=ticks+1;
    if(xc)inputs<=inputs+1;
    if(ce)begin
     if(we)begin
      writes<=writes+1;
      if(addr<1280)ww<=ww+1;
      else if(addr<2560)rw<=rw+1;
      else mm<=mm+1;
     end else begin
      reads<=reads+1;
      if(addr<1280)wr<=wr+1;
      else if(addr<2560)rr<=rr+1;
     end
    end
   end
   case(phase)

    0:if(rxv&&rx>=8'ha1&&rx<=8'ha4&&!bad)begin
     lab<=rx-8'ha1;count<=0;crc<=crcnext(32'hffffffff,rx);phase<=6;
     ticks<=0;inputs<=0;reads<=0;writes<=0;wr<=0;rr<=0;ww<=0;rw<=0;mm<=0;hash<=0;
    end else if(rxv&&rx==8'ha5&&!bad)begin
     idx<=0;hash<=0;phase<=3;lab<=4;
    end
    6:if(rxv)begin
      count<=count+1;
      chunk<={rx,chunk[31:8]};
      crc<=crcnext(crc,rx);
      if(lab==3 && count==12291) trial<={rx,chunk[31:8]};
      if(count==(lab==3?12295:24865))begin
       if(crcnext(crc,rx)!=32'hdebb20e3||bad)begin bad<=1;phase<=0;end
       else if(lab==3)begin idx<=0;phase<=3;end
       else phase<=1;
      end
    end
    1:phase<=2;
    2:if(done)begin phase<=3;idx<=3044;end
    3:phase<=4;
    4:begin shift<=value;pos<=0;phase<=5;end
    5:if(ready)begin
     hash<=crcnext(hash,shift[7:0]);shift<=shift>>8;pos<=pos+1;
     if(pos==3)begin
      if(idx==3406)begin if(lab<3)trial<=trial+1;phase<=0;end
      else begin idx<=idx+1;phase<=3;end
     end
    end
   endcase
  end
 end
endmodule
