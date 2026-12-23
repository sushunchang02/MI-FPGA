// Open drain, fixed address 0x34. Only PAGE byte read, READ_VOUT and READ_POUT word reads.
// No page changes, configuration, voltage commands or data writes.
module rail_reader(input clk,rst,go,input [7:0] cmd,inout scl,sda,output reg busy=0,ok=0,output reg [15:0] sample=0);
 reg [1:0] cs=3,ds=3;
 always @(posedge clk)begin cs<={cs[0],scl};ds<={ds[0],sda};end
 reg lowc=0,lowd=0;
 assign scl=lowc?1'b0:1'bz;
 assign sda=lowd?1'b0:1'bz;
 reg[8:0] timer=0;reg[5:0] state=0;reg[2:0] oct=0;reg[3:0] b=0;reg [7:0] tx=0,command=0;
 reg[21:0] timeout=0;reg bad=0;
 reg [13:0] quiet=0;
 reg [3:0] pulses=0;
 reg tried=0;
 wire last=(oct==4)||(oct==3 && command==0);
 always @(posedge clk)begin
  if(rst)begin lowc<=0;lowd<=0;busy<=0;ok<=0;state<=0;end
  else if(!busy)begin
   if(go)begin busy<=1;ok<=0;bad<=0;sample<=0;timeout<=0;timer<=0;state<=0;command<=cmd;end
  end else if(timeout==3000000)begin lowc<=0;lowd<=0;busy<=0;ok<=0;end
  else begin
   timeout<=timeout+1;
   if(timer<399)timer<=timer+1;
   else begin
    timer<=0;
    case(state)
    0:if(cs[1]&&ds[1])begin quiet<=0;state<=1;end
    else if(cs[1] && !ds[1] && command==0 && !tried)begin
     // Only when SDA has stayed low with SCL high for 6.4 ms before first PAGE.
     if(quiet==1999)begin tried<=1;state<=14;lowc<=1;end
     else quiet<=quiet+1;
    end else quiet<=0;
    14:state<=15;
    15:begin lowc<=0;state<=16;end
    16:if(cs[1])state<=17;
    17:if(cs[1])begin
     if(pulses==8)state<=0;
     else begin pulses<=pulses+1;lowc<=1;state<=14;end
    end
    1:if(cs[1]&&ds[1])begin lowd<=1;oct<=0;tx<=8'h68;state<=2;end else state<=0;
    2:begin lowc<=1;b<=0;state<=3;end
    3:begin lowd<=(b==8)?(oct>=3 && !last):(oct<3 && !tx[7]);state<=4;end
    4:begin lowc<=0;state<=5;end
    5:if(cs[1])begin
     if(oct<3 && b==8 && ds[1])bad<=1;
     if(oct<3 && b<8 && tx[7] && !ds[1])begin lowd<=0;busy<=0;ok<=0;end
     if(oct==3 && b<8)sample[7:0]<={sample[6:0],ds[1]};
     if(oct==4 && b<8)sample[15:8]<={sample[14:8],ds[1]};
     state<=6;
    end
    6:begin
     lowc<=1;
     if(b<8)begin b<=b+1;tx<=tx<<1;state<=3;end
     else if(last||bad)state<=10;
     else begin
      b<=0;oct<=oct+1;
      if(oct==0)tx<=command;
      if(oct==1)begin lowd<=0;state<=7;tx<=8'h69;end
      else state<=3;
     end
    end
    7:begin lowd<=0;state<=8;end
    8:begin lowc<=0;state<=9;end
    9:if(cs[1])begin lowd<=1;state<=2;end
    10:begin lowd<=1;state<=11;end
    11:begin lowc<=0;state<=12;end
    12:if(cs[1])begin lowd<=0;state<=13;end
    13:begin busy<=0;ok<=!bad && ds[1];end
    default:begin busy<=0;lowd<=0;lowc<=0;end
    endcase
   end
  end
 end
endmodule

module rail_meter(input clk,rst,enable,start,finish,input[11:0] idx,inout scl,sda,output [63:0] data);
 integer k;reg go=0,prev=0,active=0,failed=0,over=0;
 reg[1:0] stage=0;
 reg[15:0] page=16'hffff,volt=0;
 wire[15:0] val;wire busy,ok;
 reg[18:0] delay=0;
 reg[31:0] elapsed=0;
 reg[7:0] n=0;reg[4:0] idp=0;reg[5:0] idn=0;
 reg[47:0] samples[0:127];
 reg[15:0] idle[0:31];reg[15:0] baseline[0:31];
 reg[5:0] saved=0;reg sampled=0;reg[31:0] begin_time=0;
 rail_reader bus(clk,rst,go,stage==0?8'h00:(stage==1?8'h8b:8'h96),scl,sda,busy,ok,val);
 always @(posedge clk)begin
  prev<=busy;go<=0;
  if(rst)begin stage<=0;failed<=0;delay<=0;active<=0;idp<=0;idn<=0;n<=0;over<=0;saved<=0;sampled<=0;end
  else begin
   if(start)begin active<=1;elapsed<=0;n<=0;over<=0;saved<=idn;
    for(k=0;k<32;k=k+1)baseline[k]<=idle[k];
   end else if(active)begin elapsed<=elapsed+1;if(finish)active<=0;end
   if(delay!=0)delay<=delay-1;
   else if(enable && !busy && !go && !prev && !failed)begin
    go<=1;delay<=312499;sampled<=active;begin_time<=elapsed;
   end
   if(prev && !busy)begin
    if(!ok)failed<=1;
    else if(stage==0)begin page<=val;stage<=1;end
    else if(stage==1)begin volt<=val;stage<=2;end
    else if(sampled && active && !start && !finish)begin
     if(n<128)begin samples[n[6:0]]<={begin_time,val};n<=n+1;end else over<=1;
    end else if(!sampled && !active && !start)begin
     idle[idp]<=val;idp<=idp+1;if(idn<32)idn<=idn+1;
    end
   end
  end
 end
 assign data=idx==2563 ? {14'd0,stage,failed,over,saved,n,page,volt} :
 (idx<2692 ? {16'd0,samples[idx-2564]} : {48'd0,baseline[idx-2692]});
endmodule
