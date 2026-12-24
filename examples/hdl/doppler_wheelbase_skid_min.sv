// User's retimed design (gysim_doppler_wheelbase_fusion.py, 2026-12-13), unchanged: the NCO carry is
// registered (doppler_drop_q), so each dropped consumer cycle lands one cycle later.
module doppler_wheelbase_skid_min #(
    parameter int DATA_W     = 32,
    parameter int DEPTH_LOG2 = 3,
    parameter int ACC_W      = 16
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic [ACC_W-1:0]      skew_step_i,
    input  logic                  prod_valid_i,
    output logic                  prod_ready_o,
    input  logic [DATA_W-1:0]     prod_data_i,
    output logic                  cons_valid_o,
    input  logic                  cons_ready_i,
    output logic [DATA_W-1:0]     cons_data_o,
    output logic [DEPTH_LOG2:0]   occupancy_o,
    output logic                  doppler_stall_o,
    output logic                  backpressure_o
);
    localparam int WHEELBASE_L = (1 << DEPTH_LOG2);

    // 1. Retimed Doppler NCO (registered carry-out isolates 16-bit adder)
    logic [ACC_W-1:0] acc_q;
    logic [ACC_W:0]   acc_next;
    logic             doppler_drop;
    logic             doppler_drop_q;

    assign acc_next     = {1'b0, acc_q} + {1'b0, skew_step_i};
    assign doppler_drop = acc_next[ACC_W];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_q          <= '0;
            doppler_drop_q <= 1'b0;
        end else begin
            acc_q          <= acc_next[ACC_W-1:0];
            doppler_drop_q <= doppler_drop;
        end
    end

    assign doppler_stall_o = doppler_drop_q;
    logic eff_cons_ready;
    assign eff_cons_ready = cons_ready_i && !doppler_drop_q;

    // 2. Lean Wheelbase Skid Buffer (FWFT)
    logic [DATA_W-1:0]   mem [0:WHEELBASE_L-1];
    logic [DEPTH_LOG2:0] wr_ptr_q, rd_ptr_q;
    logic full, empty, do_push, do_pop;

    assign empty = (wr_ptr_q == rd_ptr_q);
    assign full  = (wr_ptr_q[DEPTH_LOG2] != rd_ptr_q[DEPTH_LOG2]) &&
                   (wr_ptr_q[DEPTH_LOG2-1:0] == rd_ptr_q[DEPTH_LOG2-1:0]);

    assign prod_ready_o   = !full;
    assign cons_valid_o   = !empty;
    assign backpressure_o = full;
    assign occupancy_o    = wr_ptr_q - rd_ptr_q;

    assign do_push = prod_valid_i && prod_ready_o;
    assign do_pop  = cons_valid_o && eff_cons_ready;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr_q <= '0;
            rd_ptr_q <= '0;
        end else begin
            if (do_push) begin
                mem[wr_ptr_q[DEPTH_LOG2-1:0]] <= prod_data_i;
                wr_ptr_q                      <= wr_ptr_q + 1'b1;
            end
            if (do_pop) begin
                rd_ptr_q <= rd_ptr_q + 1'b1;
            end
        end
    end

    assign cons_data_o = mem[rd_ptr_q[DEPTH_LOG2-1:0]];
endmodule
