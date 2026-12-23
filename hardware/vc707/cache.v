module spike_cache(input clk,rst,valid,input [7:0] din,
 output reg emit=0, output reg[7:0] byte_out=0,output reg fault=0,
 output req,wr,output[27:0] addr,output[511:0] wd,input done,input[511:0] rd);
 localparam IDLE=0,LO=1,HI=2,LOAD=3,WRITE=4,SENDCRC=5,GETCRC=6,FETCH=7,STREAM=8,TAIL=9,RESTORE=10;
 reg [3:0] state=0;
 reg[13:0] slot=0;
 reg[8:0] line_no=0;
 reg[5:0] pos=0;
 reg[511:0] line=0;
 reg[31:0] trailer=0;
 reg[13:0] left=0;
 reg hit=0;
 wire last=line_no==388;
 wire boundary=pos==(last?29:63);
 assign req=(state==WRITE||state==FETCH)&&!fault;
 assign wr=state==WRITE;
 assign addr={2'b0,slot,line_no,3'b0};
 assign wd=line;
 always @(posedge clk)begin
  emit<=0;
  if(rst)begin state<=IDLE;fault<=0;end
  else if(!fault)begin
   if(valid&&(state==WRITE||state==FETCH||state==STREAM||state==TAIL))fault<=1;
   case(state)
    IDLE:if(valid)begin
     emit<=1;byte_out<=din;
     if((din[7:4]==12||din[7:4]==13)&&din[3:0]>=1&&din[3:0]<=3)begin
      byte_out<={4'ha,din[3:0]};hit<=din[4];state<=LO;line_no<=0;pos<=0;line<=0;
     end else if(din==8'ha4)begin state<=RESTORE;left<=12296;end
     else if(din!=8'ha5&&din!=8'haa&&din!=8'hbb)begin fault<=1;emit<=0;end
    end
    RESTORE:if(valid)begin emit<=1;byte_out<=din;left<=left-1;if(left==1)state<=IDLE;end
    LO:if(valid)begin slot[7:0]<=din;state<=HI;end
    HI:if(valid)begin slot[13:8]<=din[5:0];if({din,slot[7:0]}>=9200)fault<=1;state<=hit?GETCRC:LOAD;end
    LOAD:if(valid)begin
      emit<=1;byte_out<=din;line<={din,line[511:8]};pos<=pos+1;
      if(boundary)begin state<=WRITE;pos<=0;end
    end
    WRITE:if(done)begin line_no<=line_no+1;state<=last?SENDCRC:LOAD;end
    SENDCRC:if(valid)begin emit<=1;byte_out<=din;pos<=pos+1;if(pos==3)state<=IDLE;end
    GETCRC:if(valid)begin trailer<={din,trailer[31:8]};pos<=pos+1;if(pos==3)begin state<=FETCH;pos<=0;end end
    FETCH:if(done)begin state<=STREAM;line<=last?(rd>>272):rd;end
    STREAM:begin
      emit<=1;byte_out<=line[7:0];line<=line>>8;pos<=pos+1;
      if(boundary)begin pos<=0;line_no<=line_no+1;state<=last?TAIL:FETCH;end
    end
    TAIL:begin emit<=1;byte_out<=trailer[7:0];trailer<=trailer>>8;pos<=pos+1;if(pos==3)state<=IDLE;end
    default:fault<=1;
   endcase
  end
 end
endmodule
