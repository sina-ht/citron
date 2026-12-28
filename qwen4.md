# Qwen4 Strix Halo notes

Target model: `Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf`
(second shard `-00002-of-00002.gguf` holds the shared PLE table).
DFlash2 drafter: `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`.
Hardware: Strix Halo (`AMD Radeon 8060S Graphics`, RADV `STRIX_HALO`).

Architecture `qwen4exp`: 41 blocks including one `nextn_predict_layers` block (40 trunk layers),
embedding 2048, four hyperconnection streams (`input_width = 8192`), 256 experts with 8 used,
expert feed-forward 512, sparse attention indexer, and PLE layer 1. Stock file is Q8_0
(`general.file_type == 7`, ~34 GiB trunk weights).

## Qwen4 Strix Halo prefill-batch heuristic and ordinary head-lane fix

This pass adds a Strix Halo-specific Qwen4 prefill-batch heuristic for the stock Q8_0 file
and fixes the Qwen4 ordinary fused-head lane stride, which previously made ordinary Qwen4
generation emit only EOG. The heuristic aligns CLI speculative prefill with the server and
Vulkan llama.cpp outputs while substantially improving prompt-eval throughput; ordinary
prefill also improves. Workspace-threshold and verify-width8 kernel tuning candidates were
tested and rejected because they regressed throughput.

- **Qwen4 ordinary head-lane bug and fix.** `Graph#run` (`last_prompt_lane`) and
  `Graph#record_last_prompt_head` advanced the linked head input by `lane * @emb`. Qwen4
  trunk rows are `input_width = streams * @emb = 8192` (four hyperconnection streams), while
  Qwen35 rows are `input_width = @emb`. For Qwen4 ordinary generation the head therefore
  linked the wrong lane (the first row's offset instead of lane `width-1`), producing token
  `248044` (`<|endoftext|>`) and 0 emitted tokens. Both links now use `lane * input_width`;
  Qwen35 is unchanged because its `input_width == @emb`. After the fix, ordinary Qwen4 medium
  batch32 emits 64 tokens whose IDs match speculative batch32 exactly. Added no new unit test;
  existing `test_last_prompt_head_links_final_lane_and_uploads_extra_inputs` still passes.
- **Strix Halo Qwen4 batch heuristic.** `Qwen4.prefill_batch` now returns batch 512 for
  verifier prefill (DFlash2/MTP) and batch 256 for ordinary prefill when the stock Qwen4 file
  has `general.file_type == 7` and `tokens >= 64`; tokens below 64 and requantized files keep
  batch 32. Tokens >= 4096 retain the existing verifier 512 / ordinary 768 behavior and the
  IQ2_XXS/IQ4_XS special cases. This mirrors the Qwen35 stock-file heuristic but uses 512/256
  for Qwen4 because batch 512 matches server/Vulkan DFlash2 parity and batch 256 is faster on
  long ordinary prompts while producing the same greedy outputs as batch 512. It is Strix
  Halo-specific because the stock 34 GiB Qwen4 file fits the 74 GiB device-local heap; RX 7900
  XTX cannot hold the stock file anyway.
- **Batch-width parity comparison.** Speculative greedy token IDs differed across widths:
  medium batch32 differed from batch128/256/512/768 at token 5; long batch32 differed from
  batch128/256 at token 47 and from batch512/768 at token 9. Batch128/256 were identical to
  each other for medium/long; batch512/768 were identical to each other for medium/long.
  Against llama.cpp references: Vulkan medium/long outputs are `Matrix multiplication combines
  ...` and `**Matrix multiplication** combines ...`; HIP medium is the same medium output but
  HIP long is `**Matrix multiplication** is an operation ...`. Citron speculative batch512/768
  matched Vulkan llama.cpp on both prompts; batch128/256 matched HIP llama.cpp on both prompts;
  batch32 matched HIP long but differed from both references on medium. The server already
  uses batch512 for Qwen4 prompt-cache graphs (capacity 4096, verifier true) and matches Vulkan
  outputs. Batch512 was therefore adopted for verifier prefill to preserve server/Vulkan parity.
  Ordinary greedy outputs: long was identical across batch32/128/256/512/768; medium batch32
  differed from batch128/256/512/768 at token 5, while batch128/256/512/768 were identical and
  matched both llama.cpp references. Ordinary batch256 matches batch512 outputs for both
  tested prompts and was adopted because it is faster on long prompts. Short prompts
  (24/31 tokens) produced identical outputs at batch32 vs 512 speculative and batch32 vs
  256/512 ordinary, so tokens < 64 stay batch32 to avoid larger graph startup overhead.
- **CLI speculative benchmark (default heuristic, run-citron.sh model files).** Medium:
  prefill 180 tokens at batch512 in 0.301 s / 598.1 t/s, prompt eval 181 tokens in 0.321 s /
  564.6 t/s, 64 emitted at 76.87 emitted t/s, 20 rounds 50/106 accepted 3.150 emitted/round;
  actual `bin/citron` run: prompt eval 0.323 s / 561.2 t/s, generation 75.88 t/s. Baseline
  batch32: prompt eval 0.473 s / 382.7 t/s, generation 87.96 t/s, 17 rounds 47/90 accepted
  3.706 emitted/round. Medium generation regressed ~11 t/s due lower acceptance, but prompt
  eval saved ~0.15 s and total time improved slightly (~1.15 vs ~1.19 s). Long: prefill 630
  tokens at batch512 in 0.792 s / 795.8 t/s, prompt eval 631 tokens in 0.811 s / 777.9 t/s,
  64 emitted at 86.38 emitted t/s, 17 rounds 47/96 accepted 3.706 emitted/round; actual
  `bin/citron` run: prompt eval 0.822 s / 767.2 t/s, generation 87.90 t/s. Baseline batch32:
  prompt eval 1.539 s / 410.0 t/s, generation 86.01 t/s, 17 rounds 47/99 accepted. Long total
  improved substantially (~1.54 vs ~2.27 s). Actual CLI medium/long outputs match batch512 and
  Vulkan llama.cpp outputs.
- **CLI ordinary benchmark (default heuristic).** Medium batch256: prompt eval 181 tokens in
  0.306 s / 591.5 t/s, decode 49.68 emitted t/s; baseline batch32: prompt eval 0.451 s / 401.1
  t/s, decode 49.10 t/s. Long batch256: prompt eval 631 tokens in 0.715 s / 882.5 t/s, decode
  48.97 t/s; baseline batch32: prompt eval 1.507 s / 418.6 t/s, decode 49.67 t/s. Ready time
  for single CLI runs rises with batch256 (~12.2/11.5 s vs batch32 10.7/10.4 s, ~1.1–1.5 s
  startup overhead); server prompt-cache graphs are built once and amortized. Prompt-eval
  throughput improves ~47–111%, decode is roughly neutral.
- **Server benchmark after heuristic.** Server prompt-cache graphs already use batch512 and
  are unchanged. Medium prompt_ms 346.8 ms / 521.9 t/s, predicted 64 tokens / 85.08 t/s; long
  prompt_ms 848.7 ms / 743.5 t/s, predicted 64 tokens / 96.85 t/s. Outputs are identical to the
  prior server/Vulkan comparison; `--progress-report` prefill and decode lines remain correct.
- **Workspace-threshold experiments rejected.** Lowering `Qwen4PromptGraph` shared-scratch
  threshold from 1024 to 512 (making batch512 verifier and batch768 completion graphs use the
  workspace path) preserved outputs byte-identically but regressed throughput. Speculative
  batch512 medium prompt eval fell 565.5 to 541.8 t/s (prefill 598.5 to 573.7 t/s), long 775.1
  to 771.2 t/s (prefill 793.4 to 789.9 t/s). Ordinary batch768 medium prompt eval fell 589.9
  to 574.2 t/s, long 800.5 to 797.2 t/s, and decode fell 49.1/49.3 to 48.1/48.4 t/s. Memory
  savings at capacity4096/262144 were ~0.68 GiB at batch512 and ~0.92 GiB at batch768
  (batch512 completion resident 34.608 -> 33.846 + 0.075 GiB workspace; batch768 completion
  34.870 -> 33.846 + 0.101 GiB; capacity262144 batch512 completion 37.378 -> 36.616 + 0.075
  GiB). Non-workspace graphs fit Strix Halo's 74 GiB heap, so the threshold remains 1024.
- **Verify-width8 kernel experiments rejected.** Width8 verify profile wall 37.6 ms:
  `tile_prompt` 16.3 ms, `qwen4_ffn_reuse_gate` 13.5 ms, `qwen4_ffn_verify_down` 6.7 ms,
  `qwen4_mix_q8` 1.36 ms, `qwen4_ffn_verify_input` 0.635 ms, `qwen4_verify_delta` 0.477 ms,
  `qwen4_norm_scalar` 0.316 ms, `qwen4_sparse_tiles` 0.280 ms, `qwen4_delta_input` 0.213 ms,
  `prompt op 32` 0.206 ms, `qwen4_ffn_plan` 0.139 ms. Weight-labeled profile: reuse_gate
  14.30 ms, verify_down 7.13 ms, tile_prompt ssm_beta_alpha 3.88 ms, attn_qkv_gate 3.87 ms,
  output 2.40 ms, mix_q8 1.44 ms, ssm_out 1.44 ms, attn_v/k/q ~0.95 ms each, hc down
  ~0.75 ms each, verify_input 0.67 ms, verify_delta 0.49 ms, attn_output 0.47 ms, norm_scalar
  0.33 ms, indexer q/k ~0.31 ms each, sparse_tiles 0.28 ms, delta_input 0.23 ms. Local_size256
  variants for reuse_gate and verify_down preserved arithmetic but were slightly slower:
  reuse_gate 14.52 vs 14.30 ms (+0.22 ms), verify_down 7.15 vs 7.13 ms (+0.02 ms), with
  accepted 4/7 next 332 unchanged. Scheduling `qwen4_expert_tile4` at batch32 was also
  neutral/slightly slower: expert 281.3 ms vs baseline expert_prompt 284 ms, tile_prompt 88.6
  ms vs 87 ms, prefill GPU total 434.1 ms vs 436 ms, wall 474.9 ms vs 464.4 ms. Both changes
  were reverted.
- **Tests.** Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  11 / 94, Qwen35 49 / 586, sampling 5 / 48, server 19 / 159, speculative 5 / 32, workspace
  3 / 7. Added a PromptCache test for stock Qwen4 short-prompt batch tuning (tokens<64 keep
  32, tokens>=64 verifier512/ordinary256, requantized keep32).
- **Remaining blockers.** HIP backend integration remains infeasible without a full
  backend/kernel rewrite; MTP proposal divergence/presence-penalty discrepancy remains
  unresolved; server fusion transition `limit.zero` to `limit>0` remains untested. Workspace
  threshold and verify-width8 local-size/expert-tile tuning were rejected as throughput
  regressions. Qwen4 speculative batch512 medium generation is lower than batch32 (~76 vs
  ~88 t/s) due acceptance/round differences, though prompt eval and total time improve; long
  prompt eval/generation improve. No further feasible kernel optimization identified beyond
  the batch heuristic and ordinary head-lane correctness fix.

## Qwen4 DFlash2 adaptive-window default tuning (Strix Halo)

This pass changes the default DFlash2 adaptive-window behavior for Qwen4 prompts in the
64–256-token range. Adaptive verification shortened proposals on medium prompts at batch512,
increasing rounds and lowering generation throughput; fixed-width DFlash2 preserves outputs
and improves medium generation. Short prompts (<64 tokens), long prompts (>256 tokens), and
Qwen35 MTP keep adaptive verification.

- **Observed problem.** At batch512 medium, adaptive DFlash2 shortened proposals in 6 rounds
  (`adaptive window: 6 shorter, 0 longer`), producing 20 rounds, 50/106 accepted, 3.150
  emitted tokens/round, and generation 76.87/75.88 t/s. Fixed width8 produced 17 rounds,
  48/108 accepted, 3.706 emitted tokens/round, and generation 83.06/85.80 t/s with identical
  token IDs. At batch256 medium, fixed width8 produced 17 rounds 48/108 accepted and 83.83
  t/s vs adaptive 20 rounds 50/106 accepted and 78.43 t/s, also with identical outputs.
  Long prompts preferred adaptive: paired batch512 test gave adaptive 88.05 t/s (17 rounds
  47/99 accepted) vs fixed 87.60 t/s (16 rounds 52/105 accepted); outputs were identical.
  Short prompts also produced identical outputs under fixed vs adaptive; batch512 short fixed
  was faster (86.74 vs 84.46 t/s) while batch32 short fixed was slightly slower (83.12 vs
  84.09 t/s), so tokens <64 keep adaptive.
- **Default selection.** `ModelSupport.dflash2_adaptive_default?(model, tokens)` returns true
  for Qwen35 models (MTP unchanged) or when `tokens < 64 || tokens > 256`; it returns false
  for Qwen4 draft prompts with `64 <= tokens <= 256`. `Generation.generate` uses this helper
  for its default adaptive choice, and `PromptCache.generate` uses it for both fused and
  non-fused speculative paths. Explicit `--[no-]dflash2-adaptive` still overrides the default.
- **CLI benchmark after change (run-citron.sh model files).** Medium default batch512:
  prompt eval 181 tokens in 0.322 s / 561.4 t/s, generation 85.80 t/s, 17 rounds 48/108
  accepted 3.706 emitted/round; before adaptive default: generation 75.88 t/s, 20 rounds
  50/106 accepted 3.150 emitted/round. Output remains `$$C_` and matches batch512/Vulkan.
  Long default batch512: prompt eval 631 tokens in 0.819 s / 770.8 t/s, generation 87.59 t/s,
  adaptive window 4 shorter/1 longer, 17 rounds 47/97 accepted 3.706 emitted/round; outputs
  remain identical to batch512/Vulkan.
- **Server benchmark after change.** Medium prompt_ms 340.9 ms / 530.98 t/s, predicted 64
  tokens / 85.13 t/s; long prompt_ms 852.7 ms / 740.02 t/s, predicted 64 tokens / 97.86 t/s.
  Outputs are identical to the prior server/Vulkan comparison; `--progress-report` lines
  remain correct.
- **Rejected tuning candidates.** Confidence 0.5 (adaptive or fixed) changed medium output at
  the token after `93868` (`836` vs baseline `279`), failing parity despite faster generation
  (adaptive 81.58, fixed 92.55 t/s). Confidence 0.2 preserved output but was slower (75.11
  vs 76.93 t/s). DFlash2 width4 preserved outputs but was slower: fixed medium 79.38 vs width8
  fixed 83.49 t/s, fixed long 82.39 vs 88.26 t/s; adaptive width4 medium 80.35 and long 87.76
  t/s also lost to width8 fixed. Verifier batch256 for medium gave actual CLI prompt eval
  557.2 t/s / generation 84.42 t/s vs batch512 561.4 / 85.80, so batch512 remains selected.
  Qwen4 ordinary decode profile is bandwidth-bound projections (`ssm_beta_alpha` 3.59 ms,
  `attn_qkv_gate` 3.58 ms, `output` 2.30 ms, `ffn_gate` 3.87 ms, `ffn_down` 2.09 ms,
  `ssm_out` 1.33 ms, attn_v/k/q ~0.92 ms each), with no feasible kernel improvement beyond
  earlier rejected options.
- **Tests.** Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  11 / 94, Qwen35 50 / 591, sampling 5 / 48, server 19 / 159, speculative 5 / 32, workspace
  3 / 7. Added a Qwen35 test for `ModelSupport.dflash2_adaptive_default?` covering Qwen4
  short/medium/long thresholds and Qwen35.

## Remaining Qwen4 candidates rejected (Strix Halo)

After the adaptive-default improvement, further Qwen4 prefill/decode candidates were tested
and rejected. No additional feasible performance improvement was identified beyond the batch
heuristic, ordinary head-lane fix, and fixed-width medium DFlash2 default. Very-long-prompt
parity divergence remains unresolved without quantization or backend changes.

- **Fixed-width medium batch128/256 vs batch512.** Actual CLI medium fixed width8:
  batch128 prompt eval 557.6 t/s / generation 84.60 t/s; batch256 557.2 / 84.42 t/s;
  batch512 561.4 / 85.80 t/s. Batch512 remains best and preserves Vulkan parity.
- **Confidence cutoff tuning in fixed mode.** Confidence 0.3 fixed preserved medium/long
  outputs but was slower on medium (85.26 vs 86.68 t/s at confidence 0.35; long 87.65 vs
  87.39 t/s, variance). Confidence 0.2 fixed preserved outputs but was slower on both
  (medium 81.53, long 86.02 t/s). Confidence 0.5 fixed changed medium output (`836` vs
  baseline `279`) and failed parity despite faster generation. Confidence 0.35 fixed kept.
- **DFlash2 width4 rejected.** Width4 fixed/adaptive preserved outputs but was slower than
  width8 fixed: medium fixed 79.38 vs 83.49 t/s, long fixed 82.39 vs 88.26 t/s; adaptive
  width4 medium 80.35 and long 87.76 t/s also lost to width8 fixed.
- **tile_prompt local_size256 rejected.** Added a temporary `tile_prompt256` variant
  (local_size256, same per-row arithmetic, half the workgroups for even-row projections).
  Verify width8 kernel-sum tile_prompt fell from ~16.3 ms to ~10.4 ms (+1.5 ms odd-row
  tile_prompt128), but actual verify wall rose 44.67 vs 37.61 ms and generation regressed:
  CLI medium 84.39 vs 85.80 t/s, long 86.97 vs 87.59 t/s. Reverted shader, build target,
  workspace variant, and selection.
- **Long-prompt parity and batch tradeoffs.** Synthetic ~3931-token prompt: speculative
  batch512 matched Vulkan llama.cpp output exactly; batch768 was faster prefill (1189.6 vs
  1116.3 t/s) and generation (87.64 vs 76.82 t/s) but its output differed from Vulkan/HIP
  references; batch256 matched HIP but not Vulkan. Fixed width8 at batch512 was slower than
  adaptive (72.63 vs 76.82 t/s) with identical output, so adaptive remains for >256 tokens.
  Synthetic ~4231-token prompt: speculative batch512 output starts like Vulkan/HIP 4231 but
  diverges later (`product AB` vs `product C = AB`); batch256/768 start with a different
  heading (`# Matrix Multiplication\n\n## What It Is`) and differ from references. No batch
  matched exact references at 4231 tokens; batch512 remains closest and fastest generation
  (84.57 vs batch768 74.72 and batch256 79.01 t/s), with batch768 fastest prefill (1184.3
  vs batch256 1142.4 and batch512 1111.1 t/s). Ordinary batch256 matched Vulkan/HIP 4231
  references exactly, while ordinary batch512/768 differed; batch256 prefill 1162.3 t/s vs
  batch768 1198.7 t/s (~3% slower), decode 48.17 vs 47.53 t/s (~1.3% faster), ready 11.6 vs
  13.8 s. Changing ordinary tokens>=4096 to batch256 would improve long-prompt parity and
  CLI total time but regress server ordinary prompt eval, so current ordinary batch768 was
  retained.
- **Qwen4 ordinary decode profile.** Weight-labeled 32-step decode profile: projection
  `ssm_beta_alpha` 3.59 ms, `attn_qkv_gate` 3.58 ms, `output` 2.30 ms, `ffn_gate` 3.87 ms,
  `ffn_down` 2.09 ms, `ssm_out` 1.33 ms, `attn_v/k/q` ~0.92 ms each, `hc_*_down_inject`
  ~0.5 ms each, `mix_q8` 0.99 ms, `ffn_input` 0.45 ms, `delta_scalar` 0.44 ms, `norm_scalar`
  0.24 ms. These are bandwidth-bound projections; no feasible kernel improvement beyond
  earlier rejected options.
- **Conclusion.** Qwen4 performance is out of feasible non-HIP options after the implemented
  batch heuristic, ordinary head-lane fix, and fixed-width medium DFlash2 default. Very-long
  prompt parity divergence across batch widths and Vulkan/HIP references is unresolved and
  would require quantization or backend changes rather than an incremental kernel tweak.
