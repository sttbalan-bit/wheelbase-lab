// 8-tap programmable FIR filter: signed 8-bit samples and coefficients, 20-bit output.
// Each clock shifts x into the delay line; y = sum_k coef[k] * x[n-k] (two's complement).
module fir8 (
    input  wire        clk, rst,
    input  wire [7:0]  x,
    input  wire [31:0] coef_lo, coef_hi,  // 8 signed coefficients, coef k at bits 8k (ports <= 63 bits)
    output wire [19:0] y
);
  wire [63:0] coef = {coef_hi, coef_lo};
  reg  [63:0] t;
  always @(posedge clk) t <= rst ? 64'd0 : {t[55:0], x};

  wire signed [19:0] p [0:7];
  genvar k;
  generate
    for (k = 0; k < 8; k = k + 1) begin : g
      assign p[k] = $signed(t[8*k +: 8]) * $signed(coef[8*k +: 8]);
    end
  endgenerate
  assign y = p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7];
endmodule
