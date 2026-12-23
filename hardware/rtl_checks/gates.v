module accum(input clk,rst,en,cls,input [8:0] q,output reg fire);
 reg [7:0] a,b;
 wire [8:0] sum={1'b0,cls?b:a}+q;
 always @(posedge clk)
 if(rst) begin a<=0;b<=0;fire<=0;end
 else if(en) begin
   if(cls)b<=sum[7:0];else a<=sum[7:0];
   fire<=sum[8];
 end
endmodule

module shared(input clk,rst,en,input [8:0] q,input [7:0] u,output reg fire);
 always @(posedge clk) if(rst)fire<=0;else if(en)fire<=({1'b0,u}<q);
endmodule

module lfsr16(input clk,rst,en,input [8:0] q,output reg fire);
 reg [15:0] r;
 always @(posedge clk)
 if(rst)begin r<=16'h1;fire<=0;end
 else if(en)begin
  r<={r[14:0],r[15]^r[13]^r[12]^r[10]};
  fire<=({1'b0,r[15:8]}<q);
 end
endmodule

module xs32(input clk,rst,en,input [8:0] q,output reg fire);
 reg [31:0] r;
 wire [31:0] a=r^(r<<13);
 wire [31:0] b=a^(a>>17);
 always @(posedge clk)
 if(rst)begin r<=32'h12345678;fire<=0;end
 else if(en)begin
  r<=b^(b<<5);
  fire<=({1'b0,r[31:24]}<q);
 end
endmodule
