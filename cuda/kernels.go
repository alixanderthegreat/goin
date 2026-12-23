package cuda

import (
	"embed"
	"fmt"
)

// kernels are goinfer's, unchanged: the .ptx files are what the driver compiles, the .cu files their source.
// See LICENSE-goinfer.
//
//go:embed kernels/*.ptx
var kernels embed.FS

// Kernels loads the kernels a Qwen4 model needs.
func (d *Device) Kernels() (map[string]Func, error) {
	all := map[string]Func{}
	for file, names := range map[string][]string{
		"qwen4": {"q4_rep", "q4_group_norm", "q4_hc_down_act", "q4_hc_mix", "q4_hc_inject", "q4_gnorm_sig", "q4_ple_gate", "q4_ple_conv"},
		"qsa": {"qsa_idx_query", "qsa_idx_compress", "qsa_idx_tail", "qsa_idx_scores", "qsa_idx_scores_row", "qsa_topk", "qsa_union",
			"attn_qsa_rows", "attn_qsa_combine"},
		"deltanet": {"delta_conv", "delta_gates", "delta_norm", "delta_rule_smem", "delta_rule_smem4", "delta_gnorm",
			"delta_qsplit", "delta_attn_gate"},
		"gemv_fwd":   {"rope_kv"},
		"fused_qkv":  {"qk_norm"},
		"glue":       {"quant_vec", "glu_quant"},
		"moe":        {"moe_route", "shared_gate_combine"},
		"moe_rows":   {"gemv_w4a8_moe_slots", "glu_quant_rows", "gemv_w4a8_moe_wacc_slots"},
		"router_f32": {"gemv_f32_f32"},
		"gemv_w4f32": {"gemv_w4f32", "gemv_w4f32_moe", "gemv_w4f32_moe_wacc", "glu_f32"},
		"gemv_quant": {"gemv_w4a8_fwd"},
	} {
		ptx, err := kernels.ReadFile("kernels/" + file + ".ptx")
		if err != nil {
			return nil, err
		}
		some, err := d.Load(ptx, names...)
		if err != nil {
			return nil, fmt.Errorf("%s.ptx: %w", file, err)
		}
		for name, f := range some {
			all[name] = f
		}
	}
	return all, nil
}
