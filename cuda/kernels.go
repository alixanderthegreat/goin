package cuda

import (
	"embed"
	"fmt"
	"maps"
)

// kernels come from our fork of goinfer, but for vision.cu, speech.cu, check.cu, mix.cu, long.cu, muse.cu, dflash.cu, tower.cu and seek.cu,
// which are goin's own, trellis.cu, which follows Basalt's, and encoder.cu, which is in part. The .ptx files are what the driver
// compiles, the .cu files their source. NOTICE says who wrote which. See LICENSE-goinfer.
//
//go:embed kernels/*.ptx
var kernels embed.FS

// Kernels loads the kernels a Qwen4 model needs. With half set, those that use the cache of keys and values keep it in
// f16, not f32: the same source, compiled with -DKV_F16.
func (d *Device) Kernels(half bool) (map[string]Func, error) {
	files := map[string][]string{
		"qwen4": {"q4_rep", "q4_group_norm", "q4_hc_down_act", "q4_hc_mix", "q4_hc_inject", "q4_gnorm_sig", "q4_ple_gate", "q4_ple_conv"},
		"qsa": {"qsa_idx_query", "qsa_idx_compress", "qsa_idx_tail", "qsa_idx_scores", "qsa_idx_scores_wide", "qsa_idx_scores_row", "qsa_topk", "qsa_union",
			"attn_qsa_rows", "attn_qsa_rows_mma", "attn_qsa_combine"},
		"deltanet": {"delta_conv", "delta_gates", "delta_norm", "delta_rule_smem", "delta_rule_smem4", "delta_gnorm",
			"delta_qsplit", "delta_attn_gate", "delta_conv_rows", "delta_gates_rows", "delta_norm_rows", "delta_rule_rows",
			"delta_rule_rows_128", "delta_gnorm_rows"},
		"rope_mrope_prefill": {"rope_kv_mrope_batched"},
		"fused_qkv":          {"qk_norm"},
		"glue":               {"quant_vec", "glu_quant"},
		"moe":                {"moe_route", "shared_gate_combine"},
		"moe_rows":           {"gemv_w4a8_moe_slots", "glu_quant_rows", "gemv_w4a8_moe_wacc_slots", "gemv_w4a8_moe_pairs", "gemv_f32_f32_rows"},
		"router_f32":         {"gemv_f32_f32"},
		"gemv_w4f32":         {"gemv_w4f32", "gemv_w4f32_moe", "gemv_w4f32_moe_wacc", "glu_f32", "gemv_w4f32_rows"},
		"gemv_quant":         {"gemv_w4a8_fwd"},
		"qwen4_rows": {"q4_hc_pre_rows", "q4_group_norm_rows", "q4_hc_mix_rows", "q4_gnorm_sig_rows", "q4_ple_gate_rows",
			"q4_ple_conv_rows", "q4_gemm_f32_rows", "q4_gather_rows", "q4_route_rows", "q4_moe_fold_rows"},
		"prefill_batched": {"quant_vec_batched", "qk_norm_batched"},
		"check":           {"check_inject"},
		"gemv_w4a8_rn":    {"gemv_w4a8_rn"},
		"gemv_w4a8_tile":  {"gemv_w4a8_tile"},
	}
	if half {
		for _, file := range []string{"qsa", "rope_mrope_prefill"} {
			files[file+"_kv16"] = files[file]
			delete(files, file)
		}
	}
	return d.some(files)
}

// TensorCores loads the kernels that need the tensor cores of an Ampere card or a newer one. An older card's
// driver refuses them.
func (d *Device) TensorCores() (map[string]Func, error) {
	return d.some(map[string][]string{
		"gemm_w4a8_tc80": {"gemm_w4a8_tc80_bm16", "gemm_w4a8_tc80_bm32", "gemm_w4a8_tc80_bm48", "gemm_w4a8_tc80_bm64",
			"gemm_w4a8_tc80_grouped_bm32", "gemm_w4a8_tc80_grouped_bm64"},
		"mix":  {"mix_pre", "mix_down", "mix_act", "mix_up", "mul_plain"},
		"long": {"index_scores", "recall", "conv_rows", "out_norm"},
	})
}

// Muse loads Muse Glimmer's kernels.
func (d *Device) Muse() (map[string]Func, error) {
	return d.some(map[string][]string{
		"muse": {"muse_norm", "muse_quant", "muse_mul_few", "muse_mul_rows", "muse_mul_exact", "muse_glu",
			"muse_heads", "muse_attend", "muse_attend_forks", "muse_keep", "muse_join", "muse_scores", "muse_softmax", "muse_gather", "muse_cap"},
	})
}

// Trellis loads those that multiply with trellis weights.
func (d *Device) Trellis() (map[string]Func, error) {
	names := []string{"trellis_in", "trellis_bytes", "trellis_out", "trellis_glu"}
	for _, rate := range []string{"low", "44", "46", "48", "50", "52", "54", "56", "58", "60", "62", "64"} {
		for _, rows := range []string{"8", "16", "128"} {
			names = append(names, "trellis_mul"+rows+"_"+rate)
		}
	}
	return d.some(map[string][]string{"trellis": names})
}

// Seek loads what makes a matrix into a trellis.
func (d *Device) Seek() (map[string]Func, error) {
	return d.some(map[string][]string{"seek": {"trellis_seek", "trellis_sums", "trellis_turn"}, "gemm_f16_tc80": {"gemm_f16f32_tc80"}})
}

// MuseTrellis loads both.
func (d *Device) MuseTrellis() (map[string]Func, error) {
	all, err := d.Muse()
	if err != nil {
		return nil, err
	}
	more, err := d.Trellis()
	maps.Copy(all, more)
	return all, err
}

// Draft loads what a drafter needs besides.
func (d *Device) Draft() (map[string]Func, error) {
	return d.some(map[string][]string{"dflash": {"dflash_add", "dflash_mix", "dflash_best", "dflash_few"}, "gemm_f16_tc80": {"gemm_f16f32_tc80"}})
}

// Vision loads the kernels of the picture tower, which need the tensor cores too.
func (d *Device) Vision() (map[string]Func, error) {
	return d.some(map[string][]string{
		"vision":         {"vision_norm", "vision_gelu", "vision_rope"},
		"gemm_f16_tc80":  {"gemm_f16f32_tc80"},
		"attn_fused_vit": {"attn_vit_hd72_bm128"},
	})
}

// MuseVision loads those of Muse Glimmer's.
func (d *Device) MuseVision() (map[string]Func, error) {
	return d.some(map[string][]string{
		"vision":        {"vision_norm", "vision_gelu", "vision_unpack", "vision_fold"},
		"gemm_f16_tc80": {"gemm_f16f32_tc80"},
		"tower":         {"tower_mul", "tower_norm", "tower_heads", "tower_attend"},
	})
}

// Speech loads Whisper's kernels, which need them as well.
func (d *Device) Speech() (map[string]Func, error) {
	return d.some(map[string][]string{
		"speech":          {"speech_add"},
		"vision":          {"vision_norm", "vision_gelu"},
		"gemm_f16_tc80":   {"gemm_f16f32_tc80", "linear_f16_rows", "attn_f16_hd64_tc80"},
		"audio_encoder":   {"audio_im2col_k3"},
		"whisper_decoder": {"whisper_attn"},
	})
}

// Encoder loads the kernels of the small text models, which need them as well.
func (d *Device) Encoder() (map[string]Func, error) {
	return d.some(map[string][]string{
		"encoder":       {"encoder_attn_hd128", "encoder_attn_hd256", "encoder_attn_hd512", "encoder_norm", "encoder_gate"},
		"vision":        {"vision_rope"},
		"gemm_f16_tc80": {"gemm_f16f32_tc80"},
	})
}

// Talker loads those of a voice that writes sound tokens.
func (d *Device) Talker() (map[string]Func, error) {
	return d.some(map[string][]string{
		"speech":          {"speech_add"},
		"encoder":         {"encoder_norm", "encoder_gate"},
		"vision":          {"vision_rope"},
		"gemm_f16_tc80":   {"gemm_f16f32_tc80", "linear_f16_rows"},
		"whisper_decoder": {"whisper_attn"},
	})
}

func (d *Device) some(files map[string][]string) (map[string]Func, error) {
	all := map[string]Func{}
	for file, names := range files {
		ptx, err := kernels.ReadFile("kernels/" + file + ".ptx")
		if err != nil {
			return nil, err
		}
		some, err := d.Load(ptx, names...)
		if err != nil {
			return nil, fmt.Errorf("%s.ptx: %w", file, err)
		}
		maps.Copy(all, some)
	}
	return all, nil
}

// Sound loads those that make sound of sound tokens.
func (d *Device) Sound() (map[string]Func, error) {
	return d.some(map[string][]string{
		"sound":         {"sound_rows", "sound_last", "sound_put", "sound_mix", "sound_gate", "sound_act", "sound_snake", "sound_attend"},
		"vision":        {"vision_norm", "vision_gelu"},
		"gemm_f16_tc80": {"gemm_f16f32_tc80", "linear_f16_rows"},
	})
}
