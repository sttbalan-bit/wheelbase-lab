// 8 parallel Hamming(7,4) decoders: each clock takes 8 codewords (56 bits), corrects any
// single-bit error in each, and registers the 8 data nibbles plus a per-codeword "fixed" flag.
// Codeword bit k = position k+1; parity at positions 1,2,4; data d0..d3 at positions 3,5,6,7.
module hamming74x8 (
    input  wire        clk,
    input  wire [55:0] code,
    output reg  [31:0] data,
    output reg  [7:0]  fixed
);
  function [4:0] dec(input [6:0] c);  // {fixed, d3, d2, d1, d0}
    reg [2:0] s;
    reg [6:0] x;
    begin
      s = {c[3] ^ c[4] ^ c[5] ^ c[6], c[1] ^ c[2] ^ c[5] ^ c[6], c[0] ^ c[2] ^ c[4] ^ c[6]};
      x = (s != 3'd0) ? (c ^ (7'd1 << (s - 3'd1))) : c;
      dec = {s != 3'd0, x[6], x[5], x[4], x[2]};
    end
  endfunction

  genvar i;
  generate
    for (i = 0; i < 8; i = i + 1) begin : g
      wire [4:0] r = dec(code[7*i +: 7]);
      always @(posedge clk) begin
        data[4*i +: 4] <= r[3:0];
        fixed[i]       <= r[4];
      end
    end
  endgenerate
endmodule
