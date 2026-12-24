// IEEE 802.11-style scrambler, polynomial x^7 + x^4 + 1, one byte per clock (bit 0 first).
// rst loads the 7-bit seed; each clock with en=1 scrambles one byte; dout holds otherwise.
module scrambler (
    input  wire       clk, rst, en,
    input  wire [6:0] seed,
    input  wire [7:0] din,
    output reg  [7:0] dout
);
  reg [6:0] s;

  function [14:0] step8(input [6:0] st, input [7:0] d);  // {next state, out byte}
    integer k;
    reg [6:0] x;
    reg [7:0] o;
    reg fb;
    begin
      x = st;
      for (k = 0; k < 8; k = k + 1) begin
        fb   = x[6] ^ x[3];
        o[k] = d[k] ^ fb;
        x    = {x[5:0], fb};
      end
      step8 = {x, o};
    end
  endfunction

  wire [14:0] nx = step8(s, din);
  always @(posedge clk)
    if (rst)     begin s <= seed;      dout <= 8'd0;     end
    else if (en) begin s <= nx[14:8];  dout <= nx[7:0];  end
endmodule
