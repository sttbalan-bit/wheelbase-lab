// Baseline without the skid buffer: same Doppler NCO, producer wired straight to the consumer,
// so every dropped consumer cycle stalls the producer.
module doppler_nobuf #(
    parameter int DATA_W = 32,
    parameter int ACC_W  = 16
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic [ACC_W-1:0]  skew_step_i,
    input  logic              prod_valid_i,
    output logic              prod_ready_o,
    input  logic [DATA_W-1:0] prod_data_i,
    output logic              cons_valid_o,
    input  logic              cons_ready_i,
    output logic [DATA_W-1:0] cons_data_o,
    output logic              doppler_stall_o
);
    logic [ACC_W-1:0] acc_q;
    logic [ACC_W:0]   acc_next;
    assign acc_next        = {1'b0, acc_q} + {1'b0, skew_step_i};
    assign doppler_stall_o = acc_next[ACC_W];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) acc_q <= '0;
        else        acc_q <= acc_next[ACC_W-1:0];
    end
    assign prod_ready_o = cons_ready_i && !doppler_stall_o;
    assign cons_valid_o = prod_valid_i;
    assign cons_data_o  = prod_data_i;
endmodule
