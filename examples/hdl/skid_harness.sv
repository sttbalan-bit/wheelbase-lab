// Synthesizable test harness (replaces the Icarus testbench): a producer that sends burst_i
// words numbered 0,1,2,..., an always-ready consumer, and a scoreboard that checks every
// popped word arrives in order. NOBUF=1 swaps in the no-buffer baseline; RETIMED=1 uses the
// retimed design (doppler_wheelbase_skid_min).
module skid_harness #(
    parameter int DEPTH_LOG2 = 3,
    parameter int NOBUF      = 0,
    parameter int RETIMED    = 0
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic [15:0]         skew_step_i,
    input  logic [15:0]         burst_i,
    output logic [15:0]         sent_o,
    output logic [15:0]         recv_o,
    output logic                err_o,
    output logic                bp_o,
    output logic [DEPTH_LOG2:0] occ_o
);
    logic [15:0] sent_q, recv_q;
    logic        err_q, pv, pr, cv, stall;
    logic [31:0] cd;

    assign pv = sent_q < burst_i;
    generate
        if (NOBUF) begin : nb
            doppler_nobuf dut (
                .clk(clk), .rst_n(rst_n), .skew_step_i(skew_step_i),
                .prod_valid_i(pv), .prod_ready_o(pr), .prod_data_i({16'd0, sent_q}),
                .cons_valid_o(cv), .cons_ready_i(1'b1), .cons_data_o(cd), .doppler_stall_o(stall));
            assign bp_o  = pv && !pr;
            assign occ_o = '0;
        end else if (RETIMED) begin : r
            doppler_wheelbase_skid_min #(.DEPTH_LOG2(DEPTH_LOG2)) dut (
                .clk(clk), .rst_n(rst_n), .skew_step_i(skew_step_i),
                .prod_valid_i(pv), .prod_ready_o(pr), .prod_data_i({16'd0, sent_q}),
                .cons_valid_o(cv), .cons_ready_i(1'b1), .cons_data_o(cd),
                .occupancy_o(occ_o), .doppler_stall_o(stall), .backpressure_o(bp_o));
        end else begin : b
            doppler_wheelbase_skid #(.DEPTH_LOG2(DEPTH_LOG2)) dut (
                .clk(clk), .rst_n(rst_n), .skew_step_i(skew_step_i),
                .prod_valid_i(pv), .prod_ready_o(pr), .prod_data_i({16'd0, sent_q}),
                .cons_valid_o(cv), .cons_ready_i(1'b1), .cons_data_o(cd),
                .occupancy_o(occ_o), .doppler_stall_o(stall), .backpressure_o(bp_o));
        end
    endgenerate

    wire push = pv && pr;
    wire pop  = cv && !stall;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sent_q <= '0; recv_q <= '0; err_q <= 1'b0;
        end else begin
            if (push) sent_q <= sent_q + 1'b1;
            if (pop) begin
                recv_q <= recv_q + 1'b1;
                if (cd != {16'd0, recv_q}) err_q <= 1'b1;
            end
        end
    end
    assign sent_o = sent_q;
    assign recv_o = recv_q;
    assign err_o  = err_q;
endmodule
