# Plan: Citron support for Qwen3.8-27B (arch `qwen35`)

Target file: `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf`
(29.29 GiB / 31.5 GB, single shard, arch `qwen35`).

Reference implementation: `deps/llama.cpp/src/models/qwen35.cpp` (the local fork's dense
Qwen35 implementation, which is the exact reference for this file).

## Verdict

Not far-fetched. The model is *simpler* than Qwen4: dense trunk, no MoE, no
hyperconnections, no PLE, no sparse indexer. Citron's base full-attention path,
GDN/SSM path, and dense-FFN path already match its math (sections 2 and 3).

Hardware:

- **Strix Halo** (primary target): ample unified RAM/VRAM — the stock 29.29 GiB file
  runs **all-resident as-is**. Quantization is deferred (phase 5). Decode speed is
  bandwidth-bound; benchmark later.
- **RX 7900 XTX** (24 GB, ~22.4 GiB usable): the stock file does not fit. Practical
  contexts need a ~15–17 GiB requant (phase 5), or weaker quants for 256K.

## 1. What the model actually is (verified against the file + `qwen35.cpp`)

| Item | Value |
|---|---|
| Blocks | 65 = 64 trunk + 1 MTP (block 64). Trunk: 48 GDN linear-attention (i%4 ∈ {0,1,2}) + 16 full-attention (i%4 == 3, `full_attention_interval = 4`) |
| Dimensions | embd 5120, FFN 17408 (dense SwiGLU), vocab 248320, ctx 262144 |
| GDN geometry | state 128, key heads 16, value heads 48, conv kernel 4, inner 6144 → qkv = 10240, z = 6144, v/k head repeat 3 |
| Full attention | 24 heads / 4 KV (repeat 6), head 256; fused `attn_q` [5120, 12288] BF16 (query+gate); per-head 256-dim RMS norm on Q and K; RoPE count 64, base 1e7, sections [11,11,10,0] (text: t == h == w); **sigmoid** output gate; `attn_output` Q8_0 |
| GDN output gate | `RMSNorm(core) · silu(z)` — ⚠️ **the one numerical difference from Qwen4's GDN, which uses sigmoid** |
| GDN recurrence | depthwise conv1d(4, 10240) + SiLU; L2-norm q (× 1/√128) and k; `decay = exp(a · softplus(α + dt_bias))`; `beta = sigmoid(β)`; 128×128 state per value head — identical to Qwen4's GDN |
| Weights | Q8_0 24.75 B params = 24.49 GiB; BF16 2.57 B = 4.79 GiB (`blk.*.attn_q/k/v`, `output.weight`, `blk.64.nextn.eh_proj`); F32 ~0.01 GiB (norms, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`). **Total 29.29 GiB** |
| Tensor layout | Legacy (non-fused): `attn_qkv` [5120, 10240] + `attn_gate` [5120, 6144]; `ssm_beta` [5120, 48] + `ssm_alpha` [5120, 48] — Qwen4's file instead has fused `attn_qkv_gate` / `ssm_beta_alpha` |
| Metadata | `qwen35.*` namespace uses the **same canonical key names** Citron already reads (`ssm.state_size/group_count/time_step_rank`, `attention.*`, `rope.*`, `embedding_length`, `context_length`, `block_count`, `nextn_predict_layers`) — only the prefix differs. `attention.recurrent_layers` is absent; layer type comes from `full_attention_interval` |
| MTP (block 64) | `eh_proj` [10240, 5120] BF16 + `enorm`/`hnorm`/`shared_head_norm` + a full-attention + dense-FFN block; `nextn.embed_tokens` / `nextn.shared_head_head` absent → reuses shared `token_embd` and `output.weight` |
| Vision | separate `mmproj-Qwen3.8-27B-…-BF16.gguf` exists; Phase 4 validated via existing `Images`/`Vision` mmproj path |
| Chat template | stored in GGUF; differs substantially from Qwen4's template (see §3.2) |
| cvec/control | no cvec/control tensors in target; llama.cpp `build_cvec` is adapter-only/no-op without a cvec adapter, so plain residual needs no cvec |

## 2. What Citron already provides (verified, reusable as-is)

1. **Full attention — exact match.** Base `Graph#attention` is precisely qwen35's full
   attention: fused q+gate projection, op 5 `rope_norm` (per-head 256-dim RMS + RoPE;
   `dim ≤ 256 && dim % 32 == 0` holds), GQA with any `repeat_heads` (plain integer
   division in `attention_tile.comp`, repeat 6 is fine), and op 7/13 merge applies
   `acc/sum · sigmoid(gate)` — matching qwen35's `gate_sigmoid`. dim = 256 also triggers
   the `matrix_prompt` fast path. Qwen4's `attention` override only adds sparse-indexer
   post-processing, which no-ops when `@sparse` is false; `attention_shader` falls back to
   `attention_tile`; `decode_qwen4` / `decode_qwen4_prompt` support generic op 3 silu.
2. **GDN/SSM path — math identical, geometry fits.** Decode ops 1 (depthwise conv1d +
   SiLU) and 2 (delta rule) match the reference exactly. `width`/`kh`/`vh` are runtime push
   constants; scalar kernel's hardcoded width-128 / key-heads assumptions match qwen35
   (width 128, kh 16); `vh = 48` flows through grid sizes and params. Qwen35 verification
   uses dedicated `qwen35_delta_input`, `qwen35_verify_delta`, and `qwen35_delta_commit`
   kernels with the scalar delta kernel's 32-lane grouping/arithmetic; Qwen4 keeps its
   `qwen4_delta_input`/`qwen4_verify_delta`/`qwen4_delta_commit` kernels. `schedule_delta`
   op 33/34 maps separate alpha/beta pointers and can be inherited unchanged; only Qwen4's
   recurrent fusion (`@recurrent_pack`, `@recurrent_gated`, `qwen4_ssm_gate_q8`,
   `qwen4_recurrent_pack`) must be disabled/replaced.
3. **Dense SwiGLU FFN.** `fused_projection(x, gate_w, second: up_w)` (equal dims
   ✓ [5120, 17408]) + `matrix('ffn_down')` — the same pattern Qwen4 uses for shared experts.
4. **Residuals/norms/gates.** op 0 (RMS), op 4 (add), op 3 (`silu(a)·b` — exactly
   qwen35's GDN gate), op 24 (`sigmoid(a)·b` — Qwen4's gate). Full-attention output gate
   is applied by the base attention merge, not op 24.
5. **Weight formats.** Q8_0 tiling; BF16 as F16 planes (2 B/param; `half_planes` fast path
   eligible — all four BF16 matrices satisfy cols%1024 == 0 && rows%16 == 0); F32 as-is.
6. **RoPE plumbing.** Decode shader is always built `-DQWEN4`, so RoPE reads a 3-word
   (t, h, w) position per token. Plain text has t == h == w, and `RotaryPositions#append`
   already emits `[pos, pos, pos, next, base]` for text. Qwen4's `rope_position` /
   `write_rope` machinery works unchanged for qwen35 (its sections `[11, 11, 10]` +
   count-64 check passes for `[11, 11, 10, 0]`). No new RoPE shader needed.
7. **KV cache.** 16 full-attention blocks × 32 cache-blocks/token × 9 words × 2 (K and V)
   ≈ 36.9 KB/token total → 9.0 GiB at 256K, 4.5 GiB at 128K. SSM state ≈ 147 MiB F32
   (48 recurrent blocks × 48 heads × 128×128 × 4 B) + negligible conv states.
8. **No cvec.** Target has no cvec/control tensors; plain residual path needs no cvec
   adapter.

## 3. The gaps — what must be built

### 3.1 `Qwen35` model class (~150–250 lines, new `lib/citron/qwen35.rb`)

`class Qwen35 < Qwen4` (inheriting SSM / prompt-scheduling machinery), overriding:

| Override | Behavior |
|---|---|
| `meta(key)` | read `qwen35.#{key}` |
| `build_layer(x, layer)` | `mixed = norm(x, 'attn_norm', @emb)`; `branch = full? attention(mixed, residual: x) : recurrent(mixed, residual: x)`; `x = branch`; `normalized = norm(x, 'post_attention_norm', @emb)`; `hidden = fused_projection(normalized, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))`; `output = matrix('ffn_down', hidden, residual: x)`; return output. Residuals are fused into the attention/recurrent and FFN-down projections instead of separate op-4 dispatches. No PLE/hyperconnection/cvec. Mirrors `qwen35.cpp` block graph exactly. |
| layer type | full attention when `(layer + 1) % meta('full_attention_interval') == 0`; qwen35 has no `attention.recurrent_layers` key |
| `attention_selection(x)` | return base behavior `[0, @position, @capacity]` (Qwen4's version dereferences indexer metadata that does not exist in qwen35) |
| `write_attention_cache(vec, blocks, dim)` | implement base cache layout directly (`reserve(@capacity * blocks * 9)`, `@kv_layout << [cache, blocks*9, 1]`, op 6). Do **not** call `super`: `super` resolves to Qwen4's override, which unconditionally dereferences `attention.indexer.top_k`. |
| `recurrent(x, residual: 0)` | near-copy of Qwen4's, with four changes: **(a)** `qkvz` = two projections into one shared arena buffer — `attn_qkv` (10240) at offset 0 + `attn_gate` (6144) at offset 10240 — so conv op 1, conv state, and delta kernels see the fused `[qkv \| z]` layout; **(b)** `ssm_beta` / `ssm_alpha` as two separate 48-wide projections — op 2 and delta kernels take alpha/beta as independent pointers, so no merging needed; **(c)** gated output via **op 3 (silu)** instead of op 24 (sigmoid); **(d)** disable Qwen4's fused sigmoid gate paths (`qwen4_ssm_gate_q8`, `qwen4_recurrent_pack`, `@recurrent_pack`, `@recurrent_gated`). Instead, `qwen35_ssm_gate_q8` fuses RMS norm + silu gate + Q8 packing for decode row_unit, verification rows, and short prefill tails; prompt rows batch ≥ 64 use `prompt_op` fusion. `matrix('ssm_out', gated, residual: residual)` fuses the residual. Reuse `row_unit` optimized decode path (`qwen4_delta_scalar`) unchanged; verification rows use dedicated `qwen35_delta_input` / `qwen35_verify_delta` and commit uses `qwen35_delta_commit`, matching scalar delta arithmetic. |
| `prepare_prompt_workspace` | override Qwen4's expert-metadata version: no `expert_count`/`expert_used_count`/expert order; allocate `@delta_coefficients` with stride `4 * meta('ssm.time_step_rank')` (192 words/token). Critical because Qwen4's version fetches `qwen4exp.expert_*` and would fail on qwen35. |
| `input_width` | `@emb` (no `× streams`) |
| `streams` | no hyperconnection streams (override/avoid Qwen4 `meta('hyper_connection.count')`) |
| `extra_inputs` | no PLE input; rope input + optional penalty/reasoning inputs as supported |
| `head_input` / output | `norm(x, 'output_norm', @emb)` then `matrix('output', …)` (Qwen4's `output_hc` mix does not exist here) |
| `prefill_batch` | Stock Q8_K_P (`general.file_type == 7`) with tokens ≥ 64 returns 768 for ordinary prefill and 512 for verifier prefill; requantized files keep 32 for tokens < 4096, then 768/512. Rejects `--looped`. |
| prompt-cache last layer | last trunk layer 63 is full attention. Implement cache-only prompt handling analogous to Qwen4's `@cache_only_prompt`: keep K/V projections + K rope + op 6 KV cache writes, skip Q projection/q rope, attention tile/merge, `attn_output`, post-attention norm, and FFN. Ensure it applies across prompt widths/tails. Mirror reference cropping semantics; see `crop_last`/MTP note below. |

Small enabler: `fused_projection` needs an optional `dest:`/offset (or a thin
`projection_into` helper) so two projections can share one allocated buffer — ~2 lines.

Prompt-graph side: **inheritance trap.** `Qwen4PromptGraph < Qwen4`; its `initialize`
calls `super` to `Qwen4#initialize`. A naive `Qwen35PromptGraph < Qwen4PromptGraph` would
therefore route `super` to `Qwen4#initialize`, not `Qwen35#initialize`. Fix by either:
- defining `Qwen35PromptGraph < Qwen35` and porting/copying the prompt-group machinery, or
- extracting the prompt-graph machinery into a shared module included by both
  `Qwen4PromptGraph` and `Qwen35PromptGraph`.

Then `Qwen35CompletionGraph < Qwen35PromptGraph` and `Qwen35VerifierGraph <
Qwen35PromptGraph` work. `Qwen4PromptGraph.groups`/`build_slice` metadata assumptions
(looped 40-layer four-stream check, PLE layer check) are conditional/inert for Qwen35;
guard them in the shared machinery. `Qwen4CompletionGraph` pinned/pack temporaries are
inert when `@ple_input` is nil.

### 3.2 Embedding, generation, server, and chat plumbing

- **Plain embedding writer.** `Qwen4Embedding` (inside `lib/citron/qwen4.rb`) hard-requires
  the second shard + PLE table (`per_layer_token_embd`, `qwen4exp.ple.*`) and
  `qwen4exp.hyper_connection.count`. Qwen35 needs a simple `MappedRows` gather of
  `token_embd.weight` (copies = 1, no PLE rows, no second shard — the file is single-shard).
  Provide `write_inputs`, `write_rope`, `checkpoint`/`restore`, `close`, and image-row
  replacement. New `Qwen35Embedding` or a generic embedding class.
- **GGUF array retention.** `GGUF#value` currently retains arrays only for keys starting
  `qwen4exp.` or `dflash.`; `qwen35.rope.dimension_sections` currently parses as
  `{array_length:4}`. Extend retention to `qwen35.` (or numeric arrays generally) so the
  sections array is available.
- **Architecture dispatch.** `generation.rb` (`validate_model` hard-requires `qwen4exp`;
  `ordinary` reads `qwen4exp.block_count`/`nextn_predict_layers`; hardcodes
  `Qwen4Embedding`, `Qwen4CompletionGraph`, `Qwen4`, `Qwen4.prefill_batch`,
  `Qwen4Verifier.open`) and `server.rb` (`qwen4exp.embedding_length`) must select
  `qwen35.*` metadata and Qwen35 classes from `general.architecture`. Introduce an
  architecture-aware helper/model-class dispatch and use it in `Generation`, `PromptCache`,
  and `Qwen4Verifier.open`.
- **Prompt cache / verifier generalization.** `PromptCache#bind` hardcodes
  `Qwen4.prefill_batch`, `Qwen4CompletionGraph`, `Qwen4VerifierGraph`, `Qwen4`,
  `Qwen4Embedding`, and `qwen4exp.*`; `Qwen4Verifier.open` hardcodes context/block metadata
  and Qwen4 classes. Generalize these paths so Qwen35 server prompt-cache and verifier
  graphs use `Qwen35CompletionGraph`, `Qwen35VerifierGraph`, `Qwen35`, `Qwen35Embedding`,
  and `qwen35.*`. `Qwen4VerifierGraph`'s `active_weight_bytes` expert metadata handling
  must be adapted for dense FFN (no `_exps` tensors). `Qwen4VerifierGraph`'s
  `STATE_OPERANDS` op 1=>3 (conv history) and `qwen4_delta_commit` remain compatible;
  op 2 delta state is not snapshotted because verification leaves it unchanged and commit
  applies accepted rows.
- **Server image metadata.** `server.rb` uses `qwen4exp.embedding_length` for
  `Images.new`; use `qwen35.embedding_length`. `Images::TOKEN` is hardcoded to `248056`,
  verified matching target `<|image_pad|>`; for Qwen35 mmproj support verify the token ID
  from the vocab (`Vocab.tokens(vocab, '<|image_pad|>')`) and use architecture embedding
  metadata. Optional vision phase.
- **Chat template port.** `chat.rb` is hardcoded to Qwen4's template/tool format. The
  Qwen35 GGUF template differs substantially:
  - default reasoning effort `xhigh`, allowed `xhigh`/`medium`/`low`; `enable_thinking=false`
    produces no reasoning instructions and generation prompt `<think>\n\n</think>\n\n`;
  - tools header "You have access to the following functions" plus IMPORTANT block;
  - multi-step tool detection scans backwards for a user query not `<tool_response>`;
  - `preserve_thinking` controls whether assistant reasoning is included;
  - tool-response grouping into a user role (`<tool_response>\n…\n</tool_response>`);
  - assistant thinking tags `<think>\n...\n</think>\n\n`; default generation prompt `<think>\n`.
  Port this for `--listen` parity; raw-prompt stdin mode does not need it. This is the
  most human-hours item.
- **Sampling effort mismatch.** `Sampling::EFFORTS` is `off low high xhigh` with
  `DEFAULT_EFFORT = high`; Qwen35 template defaults to `xhigh` and allows
  `xhigh`/`medium`/`low`. Server `chat_template_caps` and default generation settings must
  be architecture-aware; `Sampling.format_prompt`'s header regex (`off|low|high|xhigh`) is
  Qwen4-specific. Qwen35 Chat should render the template directly and map
  `enable_thinking=false` / `off` appropriately. Add architecture-aware effort vocabulary
  and default.
- **No new decode shaders / weight formats / RoPE / KV-cache / GGUF re-authoring** needed
  for core support. Stock and requantized files work with the separate-tensor layout.

## 4. VRAM budget

Per-context fixed costs: KV ≈ 36.9 KB/token (16 full blocks); SSM state ≈ 0.15 GiB;
arena/activation overhead ≈ 0.3–0.5 GiB.

| Weights (GiB) | XTX 24 GB @32K | @128K | @256K | Strix Halo (ample) |
|---|---|---|---|---|
| stock Q8_0+BF16: **29.29** | ✗ | ✗ | ✗ | ✓ (all-resident as-is) |
| Q8_0→Q4_K, BF16→Q8_0: 16.95 | 18.7 ✓ | 22.1 ✓ (tight) | 26.6 ✗ | ✓ |
| Q8_0→IQ4_XS, BF16→Q8_0: 15.51 | 17.3 ✓ | 20.7 ✓ | 25.2 ✗ | ✓ |
| all→IQ4_XS: 14.31 | 16.1 ✓ | 19.5 ✓ | 24.0 ✗ | ✓ |

- **XTX fast path (deferred):** Q4_K/IQ4_XS big weights + Q8_0 for BF16 `attn_q/k/v` +
  `output.weight`, at ≤128K context → ~20–22 GiB total. Expected ~25–35 tok/s decode
  (16 GiB weight traffic/token at ~608 GB/s).
- **XTX full 256K:** weights ≲ 12.7 GiB (IQ3_XXS/Q3_K class) — just barely fits, real
  quality cost.
- **Strix Halo:** stock file all-resident, 256K context included (29.29 + 9.0 + ~0.7 ≈
  39 GiB; needs a 64 GB+ machine with a large GPU carveout). Decode is bandwidth-bound by
  the 256-bit bus — benchmark to confirm.
- All quant choices (Q4_K, IQ4_XS, Q3_K, …) are in Citron's supported `TILES` set, so
  requantization later needs no loader work.
- Only if XTX must run the stock file with no requant: a host-resident weight offload
  feature — none exists; ceiling ≈ 5–6 tok/s.

## 5. Phases

1. **Phase 1 — Core support + server plumbing.** `Qwen35` class (§3.1) + plain embedding
   writer + GGUF array retention + arch dispatch (§3.2) + attention/cache overrides + silu
   gate fusion disabled + `prepare_prompt_workspace` + prompt-graph/verifier generalization
   + cache-only last-layer handling + Qwen35 `prefill_batch` + tests. Runs the stock file
   as-is (fits on Strix Halo; on XTX use any existing smaller quant). Parity check: match
   llama-server logits/first tokens on fixed prompts (`diagnostics/` scripts reusable).
   `rake test` stays the gate; add minitest graph-construction checks (op sequences, dims)
   with fakes.
2. **Phase 2 — Chat/server parity.** Port Qwen35 chat template (§3.2), architecture-aware
   Sampling effort vocabulary/default, `chat_template_caps`/default generation settings,
   and image metadata/token-ID verification. Deferrable until `--listen` parity matters.
3. **Phase 3 — GPU validation + tuning.** SSM state/logit parity across batch sizes
   (decode, batch-16/64/128/4096 prefill — `vh = 48` wave kernels first spot-check),
   KV-transfer round-trip, long context (≥128K) arena grouping, decode/prefill benchmarks.
4. **Phase 4 — Optional features (completed).** MTP block 64 as a native 1-token drafter
   (full-attn + dense FFN + `eh_proj`), vision via existing mmproj GGUF, generalized
   speculative decoding, and upstream `crop_last`/MTP cropping semantics. Validated on
   Strix Halo (see §8).
5. **Phase 5 — Deferred quantization / XTX fit.** Requant recipe: big Q8_0 → Q4_K/IQ4_XS,
   BF16 `attn_q/k/v` + `output.weight` → Q8_0, norms F32 (`llama-quantize` on stock file).
   Tune Qwen35 prefill-batch heuristics for requantized files; stock-file heuristics are tuned (768/512).

## 6. Risks / open questions

- **GDN silu gate in batch prefill** — resolved in the optimization pass: `qwen35_ssm_gate_q8`
  fuses RMS norm + silu gate + Q8 packing while Qwen4's sigmoid fusion paths remain disabled
  (`qwen4_ssm_gate_q8`, `qwen4_recurrent_pack`, `@recurrent_pack`, `@recurrent_gated`).
- **Batch ≥ 128 SSM wave kernels** — parameterized by push constants, but `vh = 48` is new
  to them; spot-check with long prompts (phase 3, first item).
- **32-bit storage-buffer limit on RADV** — handled by existing arena group splitting; a
  29 GiB weight arena means several groups (more on Strix Halo), verify group count/staging
  costs.
- **BF16 in decode (batch-1) path** — `attn_q/k/v` are BF16 on every full-attention layer
  (16 layers); Qwen4 exercises this path but at lower frequency — check for a perf surprise.
- **Strix Halo specifics** — RDNA3.5 (890M) under RADV is close to XTX (RDNA3) target but
  not identical; 32-bit buffer-range comment in `Qwen4PromptGraph` is RADV-specific and
  may bite harder at 29 GiB arenas. Benchmark early.
- **Chat template port** — most human-hours item (thinking + multi-step tool logic);
  deferrable until `--listen` parity matters.
- **MTP/nextn exclusion** — trunk is blocks 0–63 (`block_count − nextn_predict_layers = 64`);
  block 64 tensors are simply never loaded until phase 4.
- **`crop_last` / MTP cropping nuance** — local `qwen35.cpp` crops last trunk layer via
  `crop_before_nextn` after attention; upstream adds `crop_last` cropping recurrent `cur`
  and attention pre-gate/gate before sigmoid plus `inpSA`. Prompt-cache last-layer handling
  must mirror this cropping semantics; verify with long prompts and MTP if enabled.
- **Prompt-graph inheritance trap** — do not subclass `Qwen4PromptGraph` directly for
  Qwen35; define `Qwen35PromptGraph < Qwen35` or extract shared prompt machinery.
- **GGUF array retention** — ensure `qwen35.rope.dimension_sections` is retained; otherwise
  `rope_position` raises.
- **Sampling effort mismatch** — Qwen35 defaults `xhigh`, allowed `xhigh`/`medium`/`low`;
  Qwen4 `Sampling` defaults `high` and allows `off`/`low`/`high`/`xhigh`. Server caps and
  prompt formatting must be architecture-aware.
- **Prompt cache/verifier hardcodes** — `PromptCache#bind` and `Qwen4Verifier.open` must be
  generalized; `write_attention_cache`/`attention_selection` overrides must not call
  Qwen4 `super` for Qwen35.
- **No cvec/control tensors** — plain residual path needs no cvec; do not add a cvec step.

## 7. Validation status (Strix Halo, stock Qwen35)

**Chat via OpenAI-compatible API.** Validated on Strix Halo (`AMD Radeon 8060S Graphics`,
RADV) with the stock Q8_0/BF16/F32 file. Default `xhigh`, `enable_thinking=false`,
`reasoning_effort=medium`, rejected `high` (400), and prompt-cache reuse all behaved as
expected. Greedy chat outputs matched upstream llama.cpp.

**GPU logit parity (prefill batches).** Compared against upstream llama.cpp ROCm0
reference logits on Strix Halo. Top-1 token was `9419` for every batch; top-20 overlap was
18–20 tokens. Batch 128 and batch 4096 logits were identical.

| Batch | Relative L2 vs reference | Top-1 | Top-20 overlap |
|---|---|---|---|
| 8 | 0.0369 | 9419 | 18–20 |
| 16 | 0.0533 | 9419 | 18–20 |
| 32 | 0.0585 | 9419 | 18–20 |
| 64 | 0.0517 | 9419 | 18–20 |
| 128 | 0.0274 | 9419 | 18–20 |
| 768 | 0.0279 | 9419 | 18–20 |
| 4096 | 0.0274 | 9419 | 18–20 |

**SSM state parity.** Measured across batches against batch 8 reference: max relative L2
0.119–0.133, mean 0.0236–0.0258. Batch 128 and batch 4096 states/logits were identical.

**KV-transfer round-trip.** `PromptCache` keys `A/B/A` restored the parked session,
reported `cached_tokens=311`, and reproduced greedy token `9419`.

**Verifier parity.** After aligning Qwen35 verification arithmetic to scalar decode, all 29
accepted-prefix cases at widths 1–8 matched sequential candidate rows and full next-token
logits. Qwen35 uses dedicated `qwen35_delta_input`, `qwen35_verify_delta`, and
`qwen35_delta_commit` kernels with the scalar delta kernel's 32-lane grouping/arithmetic;
coefficients use the scalar softplus/decay formula, saved history keeps the pre-batch slot
at 0 and row histories at `r+1`, and commit dispatches 384 workgroups. `rake test` passes
(including 21 Qwen35 runs, 220 assertions).

**Long-context arena grouping (CPU-only).** Capacity 131072: batch 32 → 16 groups,
arena 33.856 GiB; batch 768 → 16 groups, arena 44.040 GiB. Capacity 262144: batch 32 → 16
groups, arena 41.759 GiB; batch 768 → 16 groups, arena 60.663 GiB. Maximum single-group
arena stayed below 4 GiB.

**Long-context GPU allocation.** Capacity 131072: target device arenas 46.410 GiB
including 27.499 GiB weights, host transfers 15.33 MiB, ready after 19.947 s; prefill 312
tokens at batch 768 in 1.896 s (164.6 tok/s), first token 2.040 s from ready. Capacity
262144: target device arenas 63.032 GiB including 27.499 GiB weights, host transfers
15.33 MiB, ready after 23.398 s; prefill 312 tokens at batch 768 in 2.057 s (151.6 tok/s),
first token 2.205 s from ready. (GPU allocation includes the output head graph; the CPU-only
grouping figures above cover the target layer groups.)

**Dedicated decode/prefill benchmark (stock Qwen35, Strix Halo).** 312-token prompt,
prefill 311 tokens:

| Batch | Groups | Arena | Weights | Prefill | Decode median | Decode mean |
|---|---|---|---|---|---|---|
| 32 | 8 | 28.677 GiB | 27.499 GiB | 311 tok in 2.372 s (131.12 tok/s) | 138.755 ms (7.21 tok/s) | 138.854 ms (7.20 tok/s) |
| 768 | 8 | 29.719 GiB | 27.499 GiB | 311 tok in 2.100 s (148.06 tok/s) | 138.822 ms (7.20 tok/s) | 138.919 ms (7.20 tok/s) |

Chat logs also showed 53-token prefill at ~75 tok/s and decode at ~7.15 tok/s; a 352-token
prompt prefill ran at 136.38 tok/s. Decode is bandwidth-bound by the 256-bit bus.

## 8. Phase 4 validation (Strix Halo)

**MTP native drafter.** Implemented `MtpGraph`, `MtpPrefillGraph`, `MtpDecodeGraph`, and
`MtpDrafter` using block 64 weights, concat op 46, full attention KV cache, dense FFN,
`eh_proj`, `enorm`/`hnorm`, `shared_head_norm`, and shared `output.weight`. Draft KV rows
are transferred from the draft prefill graph to the draft decode graph by position; draft
proposals chain the MTP hidden state (`h_nextn`) for each next token.

**MTP greedy parity.** Compared Citron MTP against ordinary Citron and llama.cpp MTP
(`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0
--spec-draft-sampling greedy --temp 0 --top-k 1 --seed 1`, reasoning off). Outputs matched
for prompts of 13, 20, 170, and 620 tokens (620-token prompt exercised verifier batch 512
and draft prefill tails):

| Prompt tokens | Output | MTP acceptance (width 4) |
|---|---|---|
| 13 | `Hello! How can I help you today` | 9/9 accepted, 3 rounds |
| 20 | `**Matrix multiplication** is a fundamental operation in linear algebra used` | 6/15 accepted, 5 rounds |
| 170 | `**Matrix multiplication** is a binary operation` | 5/9 accepted, 3 rounds |
| 620 | `**Matrix multiplication** is a binary operation` | 5/9 accepted, 3 rounds |

Widths 2, 4, and 8 matched ordinary Citron on the 30-token prompt; acceptance was 4/6
(width 2), 5/12 (width 4), and 5/28 (width 8). Capacity-edge fallback (`pos+width >
capacity`) switched to scalar decode and matched the ordinary prefix. Prompt-cache reuse
with MTP restored the draft checkpoint and reproduced the same greedy output
(`cached_tokens=29` on reuse).

**Vision via mmproj.** Loaded
`mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf` (887.99 MiB, Qwen3VL
projector) and encoded a test PNG (2079 image tokens). Citron greedy generation over the
2099-token multimodal prompt produced `This image illustrates **two different ways to
compute a matrix product`; MTP+vision matched the ordinary token IDs exactly. Server
`modalities.vision` reports true when `--mmproj` is configured; `server_test` passes.

**Crop_last / MTP cropping semantics.** Ordinary Qwen35 prompt graphs keep the last trunk
layer's cache-only prompt path (KV writes only) and normalize the head input with
`output_norm`. MTP target graphs normalize the last trunk layer output to `h_nextn` rows
for all prompt/verification rows and skip the head normalization; verifier graphs expose
`hidden_rows(width)` for widths > 1. Draft graphs normalize `h_nextn` with
`shared_head_norm` and use shared `output.weight`. Tests cover ordinary cache-only cropping,
MTP last-layer normalization, MTP verifier hidden rows, MTP block `h_nextn` output, and
generic speculative decoding.

**Tests.** `rake test` passes: 28 Qwen35 runs / 290 assertions, 8 PromptCache runs / 77
assertions, 5 speculative runs / 32 assertions, 15 server runs / 139 assertions, plus the
existing sampling/native/workspace suites.

## 9. Deferred Phase 5 work

- **Phase 5 (deferred quantization / XTX fit):** RX 7900 XTX cannot hold the stock file;
  requantize Q8_0 big weights to Q4_K/IQ4_XS, BF16 `attn_q/k/v` + `output.weight` to Q8_0,
  keep norms F32, and tune Qwen35 prefill-batch heuristics for requantized files. Stock file remains all-resident
  on Strix Halo even at 256K context, so quantization is deferred for the primary target.
  MTP adds block 64 weights plus shared head loading on the draft decode graph; on XTX this
  would also need requantization/weight sharing before MTP fits.

## 10. MTP performance comparison vs llama.cpp (Strix Halo)

Benchmark setup: same stock Qwen35 Q8_K_P file, Strix Halo (`AMD Radeon 8060S Graphics`,
RADV), context 4096, greedy sampling (`temperature=0`, `top_k=1`, `seed=1`, reasoning off),
max 12 or 64 tokens. Draft width is matched: Citron `mtp_width: 4` (3 proposals + anchor =
block 4) corresponds to llama.cpp `--spec-draft-n-max 3` (3 drafts + anchor). Citron used
its Ruby API (3-run medians for 12-token runs, 2-run medians for 64-token runs); llama.cpp
used `llama-cli` with a fresh process per prompt (3-run medians for 12-token, 2-run medians
for 64-token); fresh `llama-server` runs were used for acceptance stats. Prompt tokens were
13, 20, 170, and 620.

**12-token runs (median).**

| Prompt tokens | Citron prompt eval | llama.cpp prompt eval | Citron gen | llama.cpp gen | Citron total | llama.cpp total | llama.cpp speedup |
|---|---|---|---|---|---|---|---|
| 13 | 29.5 t/s | 30.7 t/s | 13.82 t/s | 15.7 t/s | 1.02 s | 1.00 s | ~2% |
| 20 | 34.4 t/s | 48.0 t/s | 11.50 t/s | 11.7 t/s | 1.54 s | 1.36 s | ~13% |
| 170 | 145.0 t/s | 210.9 t/s | 8.65 t/s | 12.2 t/s | 2.44 s | 1.71 s | ~43% |
| 620 | 179.9 t/s | 344.6 t/s | 8.59 t/s | 11.6 t/s | 4.73 s | 2.75 s | ~72% |

**64-token sustained runs (median).**

| Prompt tokens | Citron prompt eval | llama.cpp prompt eval | Citron gen | llama.cpp gen | Citron total | llama.cpp total | llama.cpp speedup |
|---|---|---|---|---|---|---|---|
| 170 | 145.0 t/s | 212.7 t/s | 13.82 t/s | 16.9 t/s | 5.73 s | 4.53 s | ~27% |
| 620 | 180.7 t/s | 343.6 t/s | 13.75 t/s | 15.4 t/s | 8.02 s | 5.90 s | ~36% |

**Acceptance stats.** Citron 12-token: 13-token prompt 3 rounds, 9/9 accepted (100%),
2.667 emitted tokens/round, 45.2 ms draft / 144.1 ms verify / 3.6 ms commit per round;
20-token prompt 5 rounds, 6/15 accepted (40%), 2.200 emitted/round, 45.0/142.8/3.5 ms;
170-token prompt 5 rounds, 7/15 accepted (46.7%), 2.200 emitted/round, 45.2/205.8/4.0 ms;
620-token prompt 5 rounds, 7/15 accepted (46.7%), 2.200 emitted/round, 45.1/206.7/3.7 ms.
Citron 64-token: both 170 and 620 prompts ran 22 rounds, 43/66 accepted (65.2%), 2.864
emitted tokens/round; draft/verify/commit were 45.4/158.5/3.0 ms (170) and 45.6/159.2/3.6 ms
(620). Fresh llama-server 12-token: 13-token prompt draft_n 8 accepted 6 (75%), mean len
3.00; 20-token prompt 13 accepted 6 (46.2%), mean len 2.20; 170-token prompt 10 accepted 6
(60%), mean len 2.50; 620-token prompt 12 accepted 6 (50%), mean len 2.20. Fresh
llama-server 64-token: 170-token prompt draft_n 59 accepted 43 (72.9%), mean len 3.15;
620-token prompt draft_n 63 accepted 41 (65.1%), mean len 2.86.

**Caveats.** Acceptance metrics use different definitions, and llama.cpp clamps drafts to the
remaining token budget, so the 12-token stats are not directly comparable (the 64-token stats
are closer). Prompt eval includes first-token sampling/decode for both implementations;
generation t/s excludes the first token. For the 13-token prompt llama.cpp's `predicted_n`
includes the EOS token, so its generation t/s includes one extra EOS step while Citron stops
at EOS. Greedy outputs diverge on the 170-token prompt (`**Matrix Multiplication** ... takes
two` in llama.cpp vs `**Matrix multiplication** ... two matrices` in Citron) and later in
64-token runs; llama.cpp's ordinary server also diverges on that prompt, so this is target
arithmetic divergence rather than an MTP-specific difference. Throughput comparison remains
valid. llama.cpp's prompt processing path is faster on Strix Halo (default `n_batch=2048`,
`n_ubatch=512`), while Citron's MTP verifier prefill uses batch 512. Citron MTP also has
higher per-round verify/draft cost and lower acceptance on the 170/620 prompts. Relative to
ordinary decode (~7.2 t/s Citron, ~7.3–7.4 t/s llama.cpp), Citron MTP reaches ~13.8 t/s on
64-token runs (~1.9x ordinary), while llama.cpp MTP reaches 15.4–16.9 t/s (~2.1–2.3x
ordinary); on 12-token medium/long runs Citron MTP is ~8.6–8.65 t/s (~1.2x ordinary) versus
llama.cpp MTP ~11.6–12.2 t/s (~1.6–1.7x ordinary).

**Conclusion.** llama.cpp's MTP implementation is faster on Strix Halo for medium/long
prompts: prompt eval is ~1.45–1.9x faster, generation is ~1.12–1.41x faster, and total time
is ~1.27–1.72x faster for 12-token runs and ~1.27–1.36x faster for 64-token runs. On the
13-token prompt prompt eval is similar and generation is ~1.14x faster in llama.cpp; on the
20-token prompt llama.cpp prompt eval is ~1.4x faster and generation is similar. Citron MTP
is correct and improves decode throughput, but it does not yet match llama.cpp MTP's
throughput on this hardware.

## 11. Optimization pass (Strix Halo)

Implemented and validated the remaining optimization candidates:

- **Tail-mode coverage.** `Qwen4PromptGraph.tail_modes` batch 768 fixed tails now include
  widths 512 and 4 (`[[512,28],[128,20],[64,25],[32,14],[16,27],[8,21],[4,29],[2,26]]`);
  generic tails include a 64-token mode (`[64,30]`); `EXTRA_COMMANDS` raised to 30 to cover
  modes 2..31. This avoids repeated narrow tail batches for long prompts. Prefill timing on
  the 620-token prompt improved from 3.2278 s to 3.0275 s (6.2%); the 170-token prompt was
  essentially unchanged (1.002 s -> 0.9987 s). Medium/long prompt batch timings remain
  dominated by the wide 512-token batch.
- **Dense WMMA 256-token variant.** `shaders/qwen4_dense_wmma.comp` now parameterizes
  `ROW_TILE`/`TOKEN_TILE`/`TOKEN_PANELS`; `build/qwen4_dense_wmma256.spv` and its workspace
  variant are compiled (`TOKEN_TILE=256`, `TOKEN_PANELS=8`). `Qwen4#schedule_projection`
  selects it for batch ≥ 256 and batch % 256 == 0, with `Graph.run` loading it as a matrix
  kernel. Byte-for-byte correctness matched `dense_wmma` for batches 256/512/768. Kernel
  medians: batch 256 0.921 -> 0.711 ms, batch 512 2.547 -> 1.258 ms, batch 768 2.666 ->
  2.220 ms.
- **Residual fusion.** Qwen35 attention/recurrent projections and FFN-down accept a
  `residual:` operand; `Graph.matrix`/`attention` and Qwen4 overrides propagate it, and
  Qwen35 `build_layer` uses it instead of separate op-4 residual dispatches. Parity with
  fusion enabled passed across all tested batch sizes.
- **Qwen35 SSM gate fusion.** Added `shaders/qwen35_ssm_gate_q8.comp`, compiled plain and
  workspace variants, and integrated it into Qwen35 `recurrent` row units and `prompt_op`
  fusion. It computes RMS norm of the core, silu(z) gate, and Q8 packing in one kernel,
  matching generic op 0/op 3/op 2 arithmetic. Final parity: batches 8/16/32/64/128/768/4096
  all top-1 9419; relative L2 0.0559/0.0624/0.0536/0.0408/0.0375/0.0408; state parity max
  relative L2 0.1139–0.1327, mean 0.0236–0.0258; verify-prefix parity row bytes equal and
  logit relative L2 0 for all tested prefixes. Full prompt graph fusion vs generic output
  bytes equal.
- **MTP greedy candidates=1.** Greedy sampling now binds `candidates: 1` to the verifier and
  `MtpDrafter`; non-greedy sampling keeps `top_k`. Clean benchmark vs pre-optimization
  baseline: 12-token prompt eval/gen 13 tokens 30.1/14.1 t/s vs 29.5/13.9; 20 tokens
  34.9/11.8 vs 34.5/11.5; 170 tokens 145.5/11.8 vs 144.4/11.3; 620 tokens 191.2/11.5 vs
  190.0/8.65. 64-token sustained: 170 tokens 145/15.1 t/s vs 144/13.8; 620 tokens
  192/15.0 vs 180.6/13.75. Per-round draft/verify/commit costs fell (verify ~142–145 ms vs
  ~145–205 ms; commit ~1.5–3.5 ms vs ~3–4 ms). Greedy outputs remained identical.
- **MTP width/adaptive tuning.** Widths 2/3/4/5/6/8 tested on 64-token medium and long
  prompts. Medium medians: width 2 11.55, width 3 14.36, width 4 14.89, width 5 15.03,
  width 6 13.55, width 8 12.27 t/s. Long medians: width 4 14.62, width 5 14.30, width 6
  15.49 t/s. Adaptive window already adjusts greedy widths; default width 4 was kept for
  stability and parity with the llama.cpp comparison because width 5/6 gains are marginal
  and prompt-dependent.
- **Profiling instrumentation.** The temporary `Graph.run` `profile_decode` patch was
  reverted. With `CITRON_PROFILE_PROMPT=full`, prompt mode-1 kernel timestamps are nonzero
  on Strix Halo; tail modes are not profiled because `recording_mode != profile_mode`, so
  tail attribution uses CPU batch timings and isolated kernel benchmarks.

**Tests.** `rake test` passes: 28 Qwen35 runs / 296 assertions, 9 PromptCache runs / 79
assertions, 5 speculative runs / 32 assertions, 15 server runs / 139 assertions, 5 sampling
runs / 48 assertions, plus native/looped/phase/workspace suites. Added a PromptCache test
that greedy MTP binds `candidates: 1` to both verifier and drafter; updated Qwen35
expectations for tail modes, dense WMMA 256, and SSM gate fusion. Final GPU validation logs
cover parity, state parity, verify-prefix parity, dense WMMA 256 byte equality, and clean
MTP benchmarks.

### 11.1 Prompt-eval follow-up (Strix Halo)

Follow-up optimization pass focused on the remaining prompt-eval gap:

- **Fused dense WMMA 128-token variant.** `shaders/qwen4_dense_wmma.comp` gained
  `FUSED_SECOND`: a second weight tile (`b2_tile`), doubled accumulator panels, and fused
  `silu(gate)*up` output. `build/qwen4_dense_wmma_fused128.spv` is compiled with
  `TOKEN_TILE=128`, `TOKEN_PANELS=4`, `ROW_TILE=128`, `FUSED_SECOND`; `Qwen4#schedule_projection`
  selects it for FFN gate+up when batch ≥ 256, batch % 128 == 0, both formats are Q8_0, and
  the second weight is nonzero. Isolated gate+up medians: batch 256 6.541 vs tile_prompt
  fused 9.475 ms; batch 512 8.557 vs 16.269 ms; batch 768 11.783 vs 26.665 ms. Isolated
  output relative L2 vs tile_prompt fused was ~0.0005.
- **Half-planes prompt 32-token, two-channel variant.** `shaders/qwen4_half_planes_prompt.comp`
  parameterizes `CHANNELS`; `build/qwen4_half_planes_prompt32.spv` is compiled with
  `TOKENS=32`, `DIRECT_SUMS`, `CHANNELS=2`, and scheduled with grid `rows/8` for aligned
  batches. Output is byte-for-byte equal to the four-channel variant. Isolated attn_q
  medians including transpose: batch 64 2.95 vs 3.45 ms; batch 128 4.06 vs 5.60 ms; batch
  512 14.75 vs 18.42 ms; batch 768 20.5 vs 25.75 ms.
- **Half-planes WMMA for BF16 projections.** Added `shaders/qwen4_half_planes_wmma.comp`:
  it reads the original row-major FP32 input, converts pairs to FP16, loads the F16-plane
  weights directly into the WMMA tile, and eliminates the `qwen4_transpose_input` dispatches.
  `build/qwen4_half_planes_wmma128.spv` (`TOKEN_TILE=128`, `TOKEN_PANELS=4`, `ROW_TILE=128`)
  and `build/qwen4_half_planes_wmma256.spv` (`TOKEN_TILE=256`, `TOKEN_PANELS=8`, `ROW_TILE=128`)
  plus workspace variants are compiled and loaded as matrix kernels. Selection: batch ≥ 2048
  with batch % 256 == 0 uses WMMA 256; batch ≥ 512 with batch % 128 == 0 uses WMMA 128;
  batch 256 with batch % 256 == 0 uses WMMA 256; batch 64/128 keep half-planes prompt 32;
  batch 32 keeps tile_prompt F16 planes. Isolated attn_q medians: batch 512 WMMA 128 6.31 ms
  vs half-planes 32 (with transpose) 14.75 ms; batch 768 7.79 vs 20.5 ms; batch 256 WMMA
  256 4.15 ms vs half-planes 32 7.59 ms; batch 4096 WMMA 256 64.34 ms.
- **Correctness and parity.** WMMA BF16 introduces FP16 input rounding: isolated relative
  L2 vs half-planes prompt 32 was ~0.000445. Full-model parity remained top-1 stable at 9419
  for batches 8/16/32/64/128/768/4096; short-prompt relative L2 was 0.0559/0.0624/0.0408/
  0.0339/0.0288/0.0474. Long-prompt parity (912 tokens) batch 512/768 relative L2 was
  0.0517/0.0545 vs non-WMMA baseline 0.0483/0.0479, with top-20 overlap 18/20 vs 20/20;
  batch 4096 long-prompt (1272 tokens) relative L2 0.0544, top-20 overlap 19/20. State
  parity batch 4096 max relative L2 0.1249, mean 0.0249; verify-prefix parity row bytes
  equal and logit relative L2 0. Greedy outputs remained identical.
- **Prompt-eval profile and benchmark.** Batch-512 verifier profile total kernel time fell
  from 2280.356 ms (pre-pass) to 1459.998 ms (first pass), 1378.468 ms (half-planes 32), and
  1225.854 ms (WMMA BF16). Final batch-512 breakdown: fused WMMA 128 514.230 ms, dense WMMA
  256 476.791 ms, half-planes WMMA 128 101.924 ms, delta wave 46.907 ms, prepare prompt
  22.824 ms, remaining ops ~65 ms. Ordinary batch-768 prefill timing for the 620-token prompt
  fell from 3.0275 s (pre-pass) to 2.3106 s (first pass), 2.2643 s (half-planes 32), and
  2.1226 s (WMMA BF16); medium 170-token prefill was 1.0069 s. Ordinary Citron prompt eval
  improved from 136.5/173.2 t/s (170/620 tokens) to 148.3/273.3 t/s; MTP prompt eval improved
  from 145.5/191.2 t/s to 157.4/293.5 t/s. Decode remained ~7.16 t/s ordinary and MTP
  sustained generation ~14.4–15.4 t/s, with greedy outputs unchanged.
- **Remaining blocker.** Citron still trails llama.cpp prompt eval (ordinary 148.3 vs 190.9
  t/s at 170 tokens and 273.3 vs 337.9 t/s at 620 tokens; MTP 157.4 vs 220.2 and 293.5 vs
  356.4 t/s). Wide batch-512 Citron kernels are already competitive (512 tokens ~1.22 s vs
  llama.cpp ~1.28 s for its wide batch), so the residual gap is the tail processing: llama.cpp
  HIP MMQ/MFMA handles a single arbitrary-width tail batch (e.g. 108 tokens) with amortized
  weight reads, while Citron's fixed supported batch widths split the remainder into narrow
  tile_prompt tails (64+32+8+2) that reread weights every 8 tokens. Partial WMMA tail
  experiments (fused/dense WMMA 32/64, dense WMMA 32/64, tile_prompt 16 partial, fused WMMA
  256) were slower than tile_prompt, and RADV cooperative-matrix FP32 input crashed at
  pipeline creation, so a full-precision arbitrary-width BF16 tail kernel is not available.
  Matching llama.cpp would require a new arbitrary-width tail kernel (or HIP backend), not
  further tuning of the aligned wide kernels.
- **Tests.** Full `rake test` passes: 30 Qwen35 runs / 320 assertions, 9 PromptCache runs /
  79 assertions, 5 speculative runs / 32 assertions, 15 server runs / 139 assertions, 5
  sampling runs / 48 assertions, plus native/looped/phase/workspace suites. Added Qwen35
  expectations for fused WMMA 128 and half-planes WMMA 128/256; updated half-planes prompt
  32 grid expectations.

### 11.2 Tail optimization and Vulkan llama.cpp comparison (Strix Halo)

This pass targets the remaining prompt-eval tail gap and compares against the
Vulkan llama.cpp build, which is the primary backend comparison for Citron. The
earlier HIP-only blocker in 11.1 is retained as historical context.

- **Fused 16-token gate+up projection.** Added `shaders/qwen4_projection_fused.comp`
  (`build/qwen4_projection_fused16.spv`, `TOKEN_TILE=16`, plus workspace variant). It reuses
  both gate and up weight blocks across 16 prompt positions and combines them into one
  fused output. `Qwen4#schedule_projection` selects it for fused gate+up when batch is 64
  or 128, batch % 16 == 0, both formats are Q8_0, the second weight is nonzero, rows >= 512,
  cols >= 1024, and cols is not 2048/4096. Focused 60-run medians: batch 64 fused16 1.677 ms
  vs tile_prompt fused 1.771 ms; batch 128 3.239 vs 3.469 ms. Isolated parity vs tile_prompt
  fused was exact (relative L2 0, max 0).
- **16-token scalar projection for aligned tails.** `build/qwen4_projection_prompt.spv`
  (`TOKEN_TILE=16`) is now scheduled for non-fused compact projections when batch is 16–128,
  batch % 16 == 0, rows >= 512, cols >= 1024, and cols is not 2048/4096. This preempts
  dense WMMA 128 at batch 64/128 and tile_prompt at batch 16/32. Current isolated medians
  vs tile_prompt: batch 16 ffn_down 0.497 vs 0.505 ms, attn_qkv 0.302 vs 0.318, attn_output
  0.109 vs 0.144; batch 32 ffn_down 0.544 vs 0.721, attn_qkv 0.346 vs 0.411, attn_output
  0.171 vs 0.247; batch 64 ffn_down 0.796 vs 1.472, attn_qkv 0.499 vs 0.776, attn_output
  0.288 vs 0.455; batch 128 ffn_down 2.105 vs 4.287, attn_qkv 0.939 vs 2.095, attn_output
  0.540 vs 0.941. Parity vs tile_prompt was exact (relative L2 0, max 0).
- **Partial-window tail kernels.** Compiled `build/qwen4_verify_partial16.spv`
  (`TOKEN_TILE=16 -DPARTIAL_WINDOW`) and `build/qwen4_verify_partial32.spv`
  (`TOKEN_TILE=32 -DPARTIAL_WINDOW`) from `shaders/tile_matvec.comp`, plus workspace variants.
  Selection covers compact projections with rows >= 512 and cols >= 1024 for widths 3–31
  not divisible by 8: widths 3–7 use existing partial8, 9–16 use partial16, 17–31 use
  partial32. Width 24 deliberately keeps tile_prompt TOKEN_TILE=8 because tile_prompt8 beats
  partial32 there (ffn_down 0.604 vs 0.774 ms, attn_qkv 0.350 vs 0.496, attn_output 0.197 vs
  0.223, fused gate+up 0.918 vs 1.340). Partial kernels beat tile_matvec TOKEN_TILE=1 fallback
  for widths 3–7, 9–16, and 17–31, e.g. width 31 partial32 ffn_down 0.908 vs 1.355 ms,
  attn_output 0.269 vs 0.391, fused gate+up 2.032 vs 2.948; width 20 partial32 ffn_down
  0.702 vs 0.851, attn_output 0.194 vs 0.251, fused 1.219 vs 1.408; width 11 partial16
  ffn_down 0.519 vs 0.566, attn_output 0.118 vs 0.165, fused 0.996 vs 1.061. Partial8 is
  slightly slower on attn_qkv at widths 3/5/6 (e.g. width 5 0.283 vs 0.274 ms) but faster on
  ffn_down, attn_output, and fused gate+up. Parity validation: partial8 widths 3–8, partial16
  widths 9–16, and partial32 widths 17–31 all matched tile_matvec1 exactly (relative L2 0,
  max 0) across ffn_down, attn_qkv, attn_output, and fused gate+up. Partial8 is wrong above
  width 8 and partial16 wrong above width 16, so selection keeps them within their ranges.
- **Build rule correction.** The partial16/partial32 pattern rule initially also matched
  `qwen4_verify_partial.spv` with an empty stem, producing an invalid `-DTOKEN_TILE=` command
  on forced rebuild. `ext/citron/shaders.mk` now has an explicit TOKEN_TILE=8 rule for
  partial8 and a pattern rule only for partial16/partial32.
- **Prefill tail timings.** Ordinary medium 170-token prefill total fell from 1.0069 s to
  0.9404 s: width128 0.4883 s (vs 0.531 s), width32 0.1838 s (vs 0.2078 s), width8 0.1396 s,
  decode 0.1287 s. Ordinary long 620-token prefill total fell from 2.1226 s to 2.0755 s:
  width512 1.2274 s, width64 0.263 s (vs 0.3011 s), width32 0.1852 s (vs 0.2075 s), width8
  0.1413 s, width2 0.13 s, decode 0.1287 s. MTP verifier prefill fell from 0.938 s to 0.8456 s
  at 170 tokens (width128 0.5034, width32 0.1885, width9 0.1537) and from 1.967 s to 1.8737 s
  at 620 tokens (width512 1.2498, width64 0.2685, width32 0.1887, width11 0.1667). Batch-512
  verifier profile remained in the same range: 1235.142 ms total, with fused WMMA128 517.484,
  dense WMMA256 480.810, half-planes WMMA128 102.992, delta wave 47.396, prepare prompt
  23.042, and remaining ops ~63.4 ms.
- **Current Citron prompt-eval medians.** Ordinary 12-token runs: 13 tokens prompt eval
  0.428 s / 30.4 t/s (prefill 0.289 s / 41.5 t/s); 20 tokens 0.567 s / 35.3 t/s (prefill
  0.428 s / 44.4 t/s); 170 tokens 1.094 s / 155.4 t/s (prefill 0.948 s / 178.3 t/s); 620
  tokens 2.206 s / 281.0 t/s (prefill 2.067 s / 299.5 t/s). Ordinary 64-token runs: 170 tokens
  prompt eval 1.088 s / 156.3 t/s (prefill 0.9485 s / 178.2 t/s); 620 tokens 2.217 s / 279.6
  t/s (prefill 2.0775 s / 297.9 t/s). Decode remained ~7.15 t/s. Compared with the prior pass
  (148.3/273.3 t/s at 170/620 tokens), ordinary prompt eval improved to 155.4/281.0 t/s.
  MTP 12-token runs: 13 tokens prompt eval 0.442 s / 29.4 t/s (prefill 0.302 s / 39.7 t/s);
  20 tokens 0.586 s / 34.1 t/s (prefill 0.446 s / 42.6 t/s); 170 tokens 1.014 s / 167.7 t/s
  (prefill 0.874 s / 193.4 t/s); 620 tokens 2.043 s / 303.5 t/s (prefill 1.902 s / 325.4
  t/s). MTP 64-token runs: 170 tokens prompt eval 1.004 s / 169.3 t/s (prefill 0.8635 s /
  195.7 t/s), generation 14.67 t/s; 620 tokens prompt eval 2.0365 s / 304.4 t/s (prefill
  1.895 s / 326.6 t/s), generation 15.45 t/s. Compared with the prior pass (157.4/293.5 t/s
  at 170/620 tokens), MTP prompt eval improved to 167.7/303.5 t/s. MTP 12-token generation:
  13 tokens 13.88 t/s, 20 tokens 11.40, 170 tokens 11.42, 620 tokens 11.45. Acceptance stayed
  unchanged: 13 tokens 3 rounds 9/9 accepted; 20 tokens 5 rounds 6/15; 170/620 tokens 5 rounds
  7/15; 64-token 170 tokens 22 rounds 43/66 (2.864 emitted/round), 620 tokens 21 rounds 44/63
  (3.000 emitted/round). Per-round costs were draft ~44.7–45.8 ms, verify ~142.8–147.3 ms,
  commit ~3.1–4.3 ms. Greedy outputs remained identical.
- **Fresh Vulkan llama.cpp comparison.** Ordinary warm server prompt eval: hello first
  647.923 ms / 20.06 t/s, hello2 warm 359.73 ms / 36.14 t/s, short 372.342 ms / 53.71 t/s,
  medium 732.848 ms / 231.97 t/s, long 1746.967 ms / 354.90 t/s; decode ~7.33–7.35 t/s. MTP
  warm server prompt eval: hello first 768.007 ms / 16.93 t/s, hello2 warm 371.004 ms /
  35.04 t/s, short 385.406 ms / 51.89 t/s, medium 771.706 ms / 220.29 t/s, long 1798.732 ms /
  344.69 t/s; predicted generation hello first 10.19/warm 15.55, short 10.22, medium 11.47,
  long 11.44 t/s. Fresh Vulkan llama-cli MTP 64-token: medium prompt median 163.9 t/s,
  generation 15.6 t/s; long prompt median 282.55 t/s, generation 14.65 t/s.
- **Comparison and remaining blocker.** Citron ordinary prompt eval still trails Vulkan on
  short/medium/long prompts: 35.3 vs 53.7 t/s at 20 tokens, 155.4 vs 232.0 at 170, 281.0 vs
  354.9 at 620. Citron prefill vs Vulkan prompt_ms is 44.4 vs 53.7, 178.3 vs 232.0, 299.5 vs
  354.9 t/s (hello is faster: Citron prefill 41.5 vs Vulkan 20.06/36.14 t/s). MTP Citron
  prompt eval trails Vulkan warm on short/medium/long: 34.1 vs 51.89, 167.7 vs 220.29, 303.5
  vs 344.69 t/s; MTP prefill is 42.6 vs 51.89, 193.4 vs 220.29, 325.4 vs 344.69 t/s (hello
  Citron 39.7 vs Vulkan 16.93/35.04). Citron MTP 64-token prompt eval beats llama-cli
  (169.3 vs 163.9 at medium, 304.4 vs 282.55 at long) but trails Vulkan server warm
  (220.29/344.69); generation is slower at medium (14.67 vs 15.6) and faster at long (15.45
  vs 14.65). Decode is close (~7.15 vs 7.33–7.35 t/s). The residual prompt-eval gap is still
  concrete tail architecture plus decode overhead: Vulkan llama.cpp uses coopmat1 int8 MMQ
  for batch > 8 Q8_0 weights with Q8_1 activations and handles arbitrary-width tails with
  amortized weight reads, while Citron splits remainders into fixed widths (e.g. ordinary
  long620 widths 64+32+8+2, MTP long620 widths 64+32+11) and scalar partial/16-token tiles
  reread weights per tile. Generalized int8 coopmat MMQ on RADV Strix Halo measured slower
  than scalar `dotPacked4x8EXT`/F16 WMMA (int8 coopmat throughput ~3.86B products/ms vs scalar
  ~6.95B products/ms) plus staging/barrier overhead; RADV FP32 coopmat crashed at pipeline
  creation, so an arbitrary-width BF16 tail kernel is unavailable. Citron prompt eval also
  includes decode steps while llama.cpp server `prompt_ms` excludes decode: widths-only Citron
  prompt processing trails Vulkan by ~79 ms at ordinary medium170 and ~200 ms at ordinary
  long620, and MTP verifier prefill trails by ~74 ms at medium170 and ~75 ms at long620, with
  decode overhead adding ~128 ms per decode step to Citron prompt eval/prefill. Matching
  llama.cpp prompt eval on Strix Halo remains blocked by tail architecture and decode overhead;
  wide batch-512 kernels are competitive and decode is close. Generalized MMQ is not scheduled
  unless further optimized with llama.cpp-style double-buffer prefetch and RADV wave32 magic-bias
  settings.
- **Correctness and parity.** Full-model parity: top-1 9419 across batches 8/16/32/64/128/768/
  4096; relative L2 0.0559422/0.062403/0.0407624/0.0393158/0.0377135/0.0473877; top20 overlap
  20/19/19/19/19/19. Long-prompt parity (912 tokens) batch512 relative L2 0.0517224 overlap
  18/20; batch768 0.0467143 overlap 19/20. Batch4096 long-prompt (1272 tokens) relative L2
  0.054417 overlap 19/20, exercising workspace variants for partial32/projection16/fused16.
  State parity max relative L2 0.115483–0.129275, mean 0.023815–0.025092; logit relative L2
  matched the above values; top-1 9419 all batches. Verify-prefix parity row bytes equal and
  row/logit relative L2 0 for prefixes 9–32.
- **Tests.** Full `rake test` passes: 33 Qwen35 runs / 364 assertions, 9 PromptCache runs /
  79 assertions, 5 speculative runs / 32 assertions, 15 server runs / 139 assertions, 5
  sampling runs / 48 assertions, plus native/looped/phase/workspace suites. Added Qwen35 tests
  for aligned tail projection16/fused16, small aligned tails projection16, partial-window
  widths 5/11/20, and the width24 tile_prompt8 exception.

### 11.3 Fused last prompt token and further tail candidates (Strix Halo)

This pass implements the feasible decode-overhead reduction and evaluates the remaining
tail candidates against the Vulkan llama.cpp build.

- **Fused last prompt token in ordinary prefill.** `Generation.generate` now builds the
  ordinary completion graphs with `prompt_tokens: ids.size` and advances prefill chunks
  while `pos+width <= ids.size`. The final chunk includes the last prompt token. For the
  last trunk group, which normally uses `cache_only_prompt` to write only the last layer's
  K/V rows, `Qwen35CompletionGraph` builds full last-layer schedules for the full batch
  and every tail width (extra modes 2–10; `full_mode_for(width)` maps width to mode).
  Earlier chunks keep the cache-only schedule; the final chunk runs the preceding trunk
  groups with the normal width mode and the last trunk group with its full mode, so the
  final batch computes the last layer's attention output and FFN and leaves the last token's
  hidden row at lane `width-1`. `Graph#record_last_prompt_head` then links that lane to the
  head graph input, uploads penalty/LangFix extra inputs, records scalar logits in a fresh
  prompt command buffer (`Compute.rebegin_prompt` preserves the decode command buffer), and
  runs only the head graph. `Qwen4CompletionGraph` has the same full-tail support for Qwen4
  models. `MtpPrefillGraph` skips full schedules because the drafter only stages K/V rows.
- **Fused last prompt token in MTP.** `Generation.generate` MTP now prefills all prompt
  tokens with `prompt_tokens: ids.size`; the drafter's final prefill batch includes the last
  token and sets its pending hidden row from the target's final batch. The target verifier
  graph already computes full last-layer prompt schedules because `@mtp` disables
  `cache_only_prompt`. `Qwen4Verifier#last_prompt_logits(width, id, penalty_history:)`
  writes the last token's penalty history and LangFix phase and runs the head graph scalar
  decode from lane `width-1`; `process_last_prompt` and `set_pending` are no longer called
  after prefill. Head scalar decode costs ~12 ms; trunk scalar decode costs ~129 ms and
  trunk+head scalar decode ~140 ms, so fusion removes the trunk decode of the last prompt
  token while retaining only the head projection.
- **Prompt cache remains unchanged.** `PromptCache` still prefills through `ids.size-1`,
  checkpoints at that boundary, and decodes the last token. Fusing the last token into a
  final batch that crosses the boundary would prevent taking the checkpoint at
  `ids.size-1`; prefix reuse and `cached_tokens` semantics depend on that checkpoint, so
  server prompt eval is unchanged (medium170 1102.7 ms / 154.2 t/s, long620 2225.7 ms /
  278.6 t/s in a real cache check).
- **Further tail candidates rejected.** A llama.cpp-style MMQ prototype with compact Q8_0
  tile loads, Q8_1 activations, BK_STEP4/QPITCH36 register prefetch, wave32, remap grouping,
  narrow tiles, and fused-second variants was compiled and benchmarked. It was slower than
  current scheduled kernels across the tested shapes/batches: ffn_down batch128 mmq128x128
  1.836 ms vs projection32 1.663; fused gate+up batch512 mmq64x128 12.671 vs fused_wmma128
  8.640; batch768 18.964 vs 11.560; attn_qkv batch768 mmq64x128 5.002 vs dense_wmma256
  3.385; attn_output batch768 mmq128x128 3.174 vs dense_wmma256 1.741. Panel kernels for
  cols 5120/6144/17408 were also tested; they were not better than scheduled kernels
  (ffn_down panel17408_r1_t32_b17 2.037 ms vs projection16 0.812; attn_output panel6144
  0.297 vs projection16 0.288; batch512 dense_wmma256 beats panel). Neither MMQ nor panel
  kernels are scheduled.
- **Fused prompt-eval results (medians).** Ordinary 12-token runs: hello13 0.420 s / 31.0
  t/s (prefill 12 tokens 0.281 s / 42.7 t/s; unchanged from 0.428/30.4); short20 0.312 s /
  64.1 t/s (prefill 20 tokens 0.300 s / 66.6 t/s; from 0.567/35.3); medium170 0.952 s /
  178.5 t/s (prefill 170 tokens 0.940 s / 180.9 t/s; from 1.094/155.4); long620 1.955 s /
  317.1 t/s (prefill 620 tokens 1.943 s / 319.1 t/s; from 2.206/281.0). Ordinary 64-token
  runs: medium170 0.956 s / 177.9 t/s (prefill 0.944 s / 180.1), long620 1.962 s / 316.0
  t/s (prefill 1.950 s / 318.0). Decode remained ~7.16 t/s. MTP 12-token runs: hello13
  0.442 s / 29.4 t/s (prefill 13 tokens 0.430 s / 30.2; unchanged); short20 0.331 s / 60.5
  t/s (prefill 20 tokens 0.319 s / 62.8; from 0.586/34.1); medium170 0.871 s / 195.1 t/s
  (prefill 170 tokens 0.859 s / 197.8; from 1.014/167.7); long620 1.920 s / 323.0 t/s
  (prefill 620 tokens 1.908 s / 325.0; from 2.043/303.5). MTP 64-token runs: medium170
  0.876 s / 194.1 t/s (prefill 0.864 s / 196.8), generation 14.01–14.92 t/s; long620
  1.910 s / 324.6 t/s (prefill 1.898 s / 326.6), generation 15.56–15.68 t/s. Acceptance
  stayed unchanged: 9/9, 6/15, 7/15, 43/66, 44/63. Greedy outputs remained identical.
- **Comparison with Vulkan llama.cpp.** Citron now beats Vulkan server warm prompt eval on
  short20 ordinary (64.1 vs 53.7 t/s) and MTP (60.5 vs 51.89 t/s), and beats llama-cli MTP
  64-token prompt eval (194.1 vs 163.9 at medium, 324.6 vs 282.55 at long). It still trails
  Vulkan server warm on hello13 (31.0 vs 36.14 ordinary, 29.4 vs 35.04 MTP), ordinary
  medium170 (178.5 vs 232.0), ordinary long620 (317.1 vs 354.9), MTP medium170 (195.1 vs
  220.29), and MTP long620 (323.0 vs 344.69). Fusion removed decode overhead (~129 ms trunk
  scalar decode per last token; ~12 ms head scalar decode remains), but the residual gap is
  still the tail architecture: Citron splits remainders into fixed-width batches (e.g.
  ordinary long620 512+64+32+8+4, MTP long620 512+64+32+12) and rereads weights per tail,
  while Vulkan llama.cpp processes arbitrary-width tails with amortized reads. RADV FP32
  cooperative matrix still crashes at pipeline creation, and generalized int8 coopmat MMQ
  remains slower than scalar packed-dot/F16 WMMA plus staging barriers. Matching llama.cpp
  prompt eval on Strix Halo remains blocked by tail architecture; fused last-token prefill
  is implemented and validated, but prompt-cache server fusion is blocked by the checkpoint
  boundary at `ids.size-1`.
- **Correctness and parity.** Fused ordinary path vs old ordinary path on the 312-token
  parity prompt at batch768: relative L2 0.0135552, max 0.165033, top1 9419 both, top20
  overlap 19/20. Full-model greedy outputs remained identical across hello13/short20/
  medium170/long620 at limits 12 and 64 for ordinary and MTP. MTP acceptance counts stayed
  unchanged. Real prompt-cache check emitted identical greedy text and retained cached
  prefix reuse (169/619 cached tokens on repeat requests).
- **Tests.** Full `rake test` passes: 35 Qwen35 runs / 388 assertions, 9 PromptCache runs /
  79 assertions, 5 speculative runs / 32 assertions, 15 server runs / 139 assertions, 5
  sampling runs / 48 assertions, plus native/looped/phase/workspace suites. Added Qwen35
  tests for completion full tail schedules and `full_mode_for` mappings, full tail attention/
  FFN labels, MtpPrefillGraph skipping full schedules, and `Graph#record_last_prompt_head`
  lane link and extra-input upload. Native extension rebuilt with `Compute.rebegin_prompt`.

### 11.4 Dynamic tail widths for CLI generation (Strix Halo)

This pass targets the fixed-width remainder problem directly: CLI generation now selects
dynamic tail widths for the actual prompt remainder instead of using the cached graph's
progressive power-of-two tiles.

- **Dynamic tails for CLI ordinary, MTP, and DFlash2.** `PromptGraph.tail_modes` accepts
  `dynamic: true`; `PromptGraph#initialize`, `Qwen4Verifier.open`, `MtpPrefillGraph`, and
  `MtpDrafter` carry the option. `Generation.generate` passes `dynamic_tails: true` for
  ordinary and DFlash2 CLI paths and for MTP target/drafter graphs. `PromptCache.bind` does
  not pass it, so cached server graphs keep the fixed progressive tiles needed for later
  remainders. Dynamic tails use the same remainder decomposition (`bulk`, `64`, `32`,
  `short`) but for batch 32 and 768 too. Remainders 9–16 use `partial16`, 17–31 use
  `partial32`, and 3–8 use `partial8`; these kernels read each weight block once per row
  tile across the partial window instead of rereading weights for separate power-of-two
  chunks.
- **Widths exercised.** Ordinary hello13 (batch 32) now uses one width-13 `partial16` tail
  instead of 8+4+scalar decode of the last token; short20 uses width-20 `partial32` instead
  of 16+4. Ordinary medium170 (batch 768) uses 128+32+10 instead of 128+32+8+2; long620
  uses 512+64+32+12 instead of 512+64+32+8+4. Parity312 uses 256+32+24 instead of
  128+128+32+16+8. MTP hello13/short20 use the same width-13/20 tails; MTP medium170/long620
  already used dynamic batch-512 tails (128+32+10 and 512+64+32+12).
- **Ordinary CLI results (medians).** 12-token runs: hello13 0.199 s / 65.4 t/s (prefill
  13 tokens 0.188 s / 69.7 t/s; from 0.420/31.0); short20 0.257 s / 77.7 t/s (prefill 20
  tokens 0.244 s / 82.0; from 0.312/64.1); medium170 0.842 s / 202.0 t/s (prefill 170 tokens
  0.829 s / 205.2; from 0.952/178.5); long620 1.849 s / 335.4 t/s (prefill 620 tokens
  1.837 s / 337.6; from 1.955/317.1). 64-token runs: medium170 0.843 s / 201.7 t/s (prefill
  0.830 s / 204.9); long620 1.856 s / 334.1 t/s (prefill 1.843 s / 336.4). Decode remained
  ~7.16 t/s.
- **MTP CLI results (medians).** 12-token runs: hello13 0.206 s / 63.1 t/s (prefill 13
  tokens 0.193 s / 67.2; from 0.442/29.4); short20 0.265 s / 75.4 t/s (prefill 20 tokens
  0.252 s / 79.5; from 0.331/60.5); medium170 0.880 s / 193.2 t/s (prefill 170 tokens 0.868
  s / 195.9; from 0.871/195.1); long620 1.924 s / 322.3 t/s (prefill 620 tokens 1.912 s /
  324.3; from 1.920/323.0). 64-token runs: medium170 0.871 s / 195.1 t/s, generation
  14.44–14.96 t/s; long620 1.913 s / 324.0 t/s, generation 15.41–15.57 t/s. Acceptance stayed
  unchanged: 9/9, 6/15, 7/15, 43/66, 44/63. Greedy outputs remained identical.
- **Partial32 wave32 variant.** `Qwen4#variant_loader` now loads `qwen4_verify_partial32`
  with the wave32 variant. Selective wave32 was chosen because applying wave32 to partial16
  and projection16 slowed medium/long tails (ordinary medium170 0.829 -> 0.949 s, long620
  1.837 -> 1.884 s). Partial32 wave32 improved short20 ordinary from 0.257 s / 77.7 t/s to
  0.246 s / 81.4 t/s (prefill20 0.244 -> 0.232 s / 86.2 t/s) and MTP short20 from 0.265 s /
  75.4 t/s to 0.250 s / 80.0 t/s. Hello13 and medium/long stayed unchanged; parity remained
  unchanged.
- **Comparison with Vulkan llama.cpp.** Citron now beats Vulkan server warm prompt eval on
  hello13 ordinary (65.4 vs 36.14 t/s) and MTP (63.1 vs 35.04 t/s), and on short20 ordinary
  (81.4 vs 53.7) and MTP (80.0 vs 51.89). It still trails Vulkan server warm on ordinary
  medium170 (202.0 vs 232.0 t/s; ~109 ms gap) and long620 (334.8 vs 354.9; ~105 ms), and on
  MTP medium170 (195.1 vs 220.29; ~99 ms) and long620 (322.4 vs 344.69; ~124 ms). Citron MTP
  64-token prompt eval beats llama-cli (195.1 vs 163.9 at medium, 324.0 vs 282.55 at long).
  Decode remains close (~7.16 vs 7.33–7.35 t/s).
- **Remaining blocker.** Dynamic tails remove the fixed-width rereads for CLI remainders, but
  partial kernels still use scalar packed-dot/F16 WMMA tiles and reread weights across tail
  chunks; Vulkan llama.cpp still amortizes arbitrary-width tails with coopmat1 int8 MMQ for
  Q8_0 weights and Q8_1 activations. RADV FP32 cooperative matrix still crashes at pipeline
  creation, generalized int8 coopmat MMQ remains slower than scalar packed-dot/F16 WMMA plus
  staging barriers, and the prompt-cache server path still uses fixed cached tails and scalar
  decode of the last token because checkpointing at `ids.size-1` is required for prefix reuse.
- **Correctness and parity.** Dynamic fused vs fixed fused logits: hello13 relative L2
  0.0139671 max 0.135926 top1 9419 both top20 overlap 20/20; short20 0.0124839 max 0.116985
  top1 332 both overlap 19/20; medium170 and long620 exact (relative L2 0 max 0, top1 332
  both, overlap 20/20); parity312 0.04373 max 0.702959 top1 9419 both overlap 19/20. Greedy
  outputs remained identical across hello/short/medium/long at limits 12 and 64 for ordinary
  and MTP. MTP acceptance counts stayed unchanged. Prompt-cache server path unchanged.
- **Tests.** Full `rake test` passes: 37 Qwen35 runs / 406 assertions, 9 PromptCache runs /
  79 assertions, 5 speculative runs / 32 assertions, 15 server runs / 139 assertions, 5
  sampling runs / 48 assertions, plus native/looped/phase/workspace suites. Added tests for
  dynamic tail modes at batch 32/768 and dynamic completion/MTP full-tail schedules.

### 11.5 Cached tails and plain weight reuse (Strix Halo)

This pass combines the server prompt-cache tail fix with register reuse in the plain-weight
tile kernels.

- **Cached combined tails.** `PromptGraph.tail_modes(batch,tokens,dynamic:,cached:)` now
  combines fixed progressive tails for arbitrary later remainders with dynamic first-prompt
  remainder widths while preserving checkpoint at `ids.size-1`. `CACHED_PROGRESSIVE` covers
  batches 32/128/512/768, and `RESERVED_MODES` keeps verifier/host modes separate.
  `PromptGraph#initialize`, `Qwen4Verifier.open`, `MtpPrefillGraph.tail_modes`, and
  `MtpDrafter` carry `cached_tails`; `PromptCache.bind` passes `dynamic_tails` for qwen35 and
  `cached_tails: true`. Batch 4096 falls back to existing tail modes.
- **Widths exercised.** Batch768 tokens169 keeps fixed [512,128,64,32,16,8,4,2] and adds
  dynamic width9 mode30; tokens619 adds width11 mode30; tokens312 adds widths256 mode30 and
  24 mode31. Batch512 tokens169 keeps fixed [256,128,64,32,16,8,4,2] and adds width9 mode28;
  tokens619 adds width11 mode28. Batch32 tokens13 adds width13 mode14. MtpPrefillGraph batch512
  tokens169 adds extra widths1..8 modes9,3,5,6,7 and dynamic width9 mode28; tokens619 adds
  width11 mode28.
- **Server prompt eval after cached tails.** Ordinary hello 344.3 ms / 37.76 t/s, short 384.7
  ms / 51.99, medium 974.1–991.9 ms / ~171–175, long 1974.4–1990.9 ms / ~311–314. MTP hello
  351.97 ms / 36.94, short 394.72 ms / 50.67, medium 1038.05 ms / 163.77, long 2055.87 ms /
  301.58. Cached repeat requests decode one token at ~142 ms scalar decode.
- **Plain weight reuse.** `shaders/tile_matvec.comp` for `TOKEN_TILE>1` loads F16/F16_PLANES/
  BF16_RAW weight blocks once per lane into `plain_a`/`plain_b` and computes all tokens from
  registers. Corrected standalone benchmark old-vs-new relL2 ~8e-8. Tile8 prompt tails:
  attn_q F16 2.379→1.670 ms, F16_PLANES 2.588→2.480; output F16 51.901→35.145, F16_PLANES
  53.840→38.375, BF16_RAW 34.963→33.253; tile8 b64 output F16 114.746→82.070, F16_PLANES
  107.542→83.121, BF16_RAW 92.183→86.345. Tile4 verify4 output F16 11.894→11.619; tile2
  output F16 12.132→11.479, F16_PLANES 12.123→11.417, BF16_RAW 11.702→11.216; verify4
  attn_q/k/v HALF_PLANES slight wins.
- **Plain reuse server benchmark mixed.** Ordinary hello 346.45 vs cached tails 344.29
  (slower 2.16 ms), short 391.56 vs 384.66 (slower 6.9 ms), medium 986.91 vs 974.11 (slower
  12.8 ms), long 1972.09 vs 1990.94 (faster 18.8 ms). MTP hello 350.52 vs 351.97 (faster
  1.45 ms), short 390.05 vs 394.72 (faster 4.67 ms), medium 1016.27 vs 1038.05 (faster
  21.8 ms), long 2045.46 vs 2055.87 (faster 10.4 ms).
- **Plain reuse CLI results.** Ordinary hello 0.199 s / 65.5 t/s, short 0.242 s / 82.5,
  medium 0.832 s / 204.2, long 1.849 s / 335.2 vs dynamic log hello 0.202/64.4, short
  0.257/77.7, medium 0.842/202.0, long 1.849/335.4. MTP hello 0.203 s / 64.0 t/s, short
  0.251 s / 79.6, medium 0.865 s / 196.6, long 1.915 s / 323.7 vs dynamic log hello
  0.206/63.1, short 0.265/75.4, medium 0.880/193.2, long 1.924/322.3.
- **Comparison with Vulkan llama.cpp.** Citron cached server prompt eval beats Vulkan warm on
  ordinary hello (37.76 vs 36.14 t/s) and MTP hello (36.94 vs 35.04), but trails ordinary
  short (51.99 vs 53.71), medium (171–175 vs 231.97), long (311–314 vs 354.90), and MTP short
  (50.67 vs 51.89), medium (163.77 vs 220.29), long (301.58 vs 344.69). CLI ordinary/MTP beats
  Vulkan warm on hello/short and trails medium/long. Decode remains ~7.16 vs 7.33–7.35 t/s.
- **Remaining blocker.** Server prompt-cache fusion is blocked by the checkpoint boundary at
  `ids.size-1`; scalar decode of the last token remains ~142 ms, and verify-width fusion costs
  ~142 ms vs scalar decode ~139 ms so it is not clearly beneficial. Tail architecture remains
  the prompt-eval blocker: partial kernels still use scalar packed-dot/F16 WMMA tiles and
  reread weights across tail chunks, while Vulkan llama.cpp amortizes arbitrary-width tails
  with coopmat1 int8 MMQ for Q8_0 weights and Q8_1 activations.
- **Tests.** Full `rake test` passes: looped 1 run / 50 assertions, native 2 / 8, phase 3 / 23,
  PromptCache 10 / 87, Qwen35 40 / 443, sampling 5 / 48, server 15 / 139, speculative 5 / 32,
  workspace 3 / 7. Added tests for cached combined tail modes, MTP cached tails, cached dynamic
  completion full tails, and PromptCache bind cached/dynamic tail options.

### 11.6 Rejected experiments and MTP proposal divergence (Strix Halo)

This pass checked the remaining feasible candidates and documented why they were rejected.

- **Selective wave32 verify4 rejected.** Wave32 hurt verify4 kernels: ffn gate+up 0.942→0.958
  ms, ffn_down 0.448→0.468, attn_qkv 0.282→0.282, ssm_out 0.067→0.084, attn_q HALF_PLANES
  0.586→0.603, output F16 11.177→12.200. Verify4 remains wave64.
- **Verify4 partial tile8/16 rejected.** Standalone results were noisy; a focused alternating
  benchmark gave output F16 tile4 11.636 ms vs tile8 11.220 vs tile16 11.552, while attn_qkv
  tile4 0.281 vs tile8 0.284 vs tile16 0.282. Actual verify4 output partial tile8 was 11.602
  ms vs 11.552 before, and verify4 wall 141.690 vs 141.254 ms. The selective schedule was
  reverted. Verify4 wall remains memory-bandwidth bound (~220 GB/s reading model weights once);
  compact tiles already coalesce lanes across planes.
- **BF16_RAW rejected.** Focused 200-iteration standalone benchmark: output b1 F16 11.135 vs
  BF16_RAW 11.172 (slower 0.037 ms), output b4 11.619 vs 10.952 (faster 0.667), output b8
  11.723 vs 12.470 (slower 0.747), output b32 35.007 vs 34.331 (faster 0.676), nextn.eh_proj
  b1 0.568 vs 0.556 (faster 0.012), attn_q b1 0.566 vs 0.569 (slower 0.003), attn_q b32
  tile8 1.672 vs 1.803 (slower 0.131). Actual graph BF16_RAW made MTP draft width4 ~44.8–46.0
  ms vs plain reuse 43.9 ms, verify4 wall ~141.4–141.6 vs 141.25, and CLI ordinary/MTP prompt
  eval mixed/slower (ordinary hello 65.2 vs 65.5, short 81.7 vs 82.5, medium 202.9 vs 204.2;
  MTP hello 62.5 vs 64.0, medium 194.2 vs 196.6). Reverted; no BF16_RAW scheduled.
- **Selective draft BF16_RAW rejected.** Applying BF16_RAW only to the draft decode graph
  kept proposals and acceptance unchanged (medium 43/66, long 44/63) and slowed draft/prompt
  timings: medium draft 44.4–45.3 ms vs baseline 43.9–44.9, prompt eval 192.8–194.8 vs
  194.5–196.2 t/s; long draft 44.4–45.3 vs baseline 44.1–44.9, prompt eval 322.2–322.8 vs
  323.7–324.5 t/s. Reverted.
- **Batch1 partial tile8/16 rejected.** Standalone output F16 b1 tile1 average 11.676 ms vs
  tile8 11.268 vs tile16 11.383; output BF16_RAW b1 tile1 11.256 vs tile8 11.315 vs tile16
  11.241; attn_q F16 b1 tile1 0.564 vs tile8/16 0.562; Q8_0 batch1 ffn gate+up tile1 0.909 vs
  tile8 0.918 vs tile16 0.908, ffn_down 0.450 vs 0.448 vs 0.450, attn_qkv 0.283 vs 0.278 vs
  0.285, ssm_out 0.073 vs 0.087 vs 0.079, attn_output 0.072 vs 0.078 vs 0.085. Actual
  scalar-partial profile propose width4 45.343–46.631 ms vs baseline 44.761–45.296 ms,
  prefill+head 0.861–0.874 vs baseline 0.866–0.867. The selective schedule was reverted.
- **Scalar output tile4 partial rejected.** Focused batch-1 output F16 averages: tile1
  11.353 ms, tile2 partial 11.371, tile4 partial 11.246, tile8 partial 11.724; attn_q F16
  tile1 0.565 vs tile4 partial 0.564. Actual MTP profile with tile4 partial output:
  propose width4 46.492–46.634 ms vs baseline 44.761–45.296, prefill+head 0.874–0.879 vs
  0.866–0.867. Reverted; scalar output remains tile1.
- **Half-planes output head rejected.** Verify4 tile4 output averages: row-major F16
  11.763 ms vs F16 planes 11.771 (first run), 11.278 vs 11.654 (second run). Batch-1 output
  F16 row 11.197 vs F16 planes 11.815; batch-1 attn_q F16 row 0.565 vs planes 0.598.
  Half-planes coalescing did not beat row-major F16 for these scalar/verify heads. Reverted.
- **Activation quantization parity experiment rejected.** Matching Vulkan llama.cpp's Q8_1
  activation scale (FP16-rounded scale stored as FP32) and `round` instead of `roundEven`
  changed MTP acceptance unpredictably. Default penalty 1.5 medium stayed 22 rounds / 43/66
  accepted, but long worsened from 21 rounds / 44/63 to 22 rounds / 43/66. Penalty 0 medium
  improved from 22 rounds / 42/66 to 20 rounds / 43/60 and long stayed 21 rounds / 43/63, but
  penalty 0 greedy text changed. FP16 scale alone reproduced the same acceptance changes;
  changing only the rounding mode did not add further change. Reverted; no quantization
  parity change scheduled.
- **MTP acceptance/proposal comparison.** Citron medium64 22 rounds, 43/66 accepted, 2.864
  emitted/round; HIP llama.cpp medium64 43/59 accepted, mean len 3.15; Vulkan debug medium64
  draft63 accepted42, mean len3.00, predicted 4124.24 ms/64 = 15.28 t/s. Vulkan warm MTP64
  medium 15.94 t/s (42/63 accepted, mean len3.00, prompt eval 755.43 ms / 225.04 t/s), long
  15.85 t/s (42/62 accepted, mean len3.00, prompt eval 1897.04 ms / 326.82 t/s). Current Citron
  MTP64 medium 14.99–15.01 t/s (22 rounds, 43/66 accepted, prompt eval 194.5–196.2 t/s), long
  15.42–15.75 t/s (21 rounds, 44/63 accepted, prompt eval 323.7–324.5 t/s). Per-round cost is
  similar (~190 ms Citron vs ~188 ms Vulkan); medium generation gap is mainly one extra round
  from lower acceptance/proposal quality, while long is close.
- **Presence penalty and draft proposals.** Citron defaults presence_penalty 1.5 for reasoning
  off; llama.cpp server request default is 0. Citron with presence_penalty 0 gave medium64 22
  rounds / 42/66 accepted and long64 21 rounds / 43/63 accepted, slightly lower acceptance than
  default (43/66, 44/63). Penalty0 target greedy matched Vulkan at some rounds; Citron penalty0
  proposals matched Vulkan rounds 1–4 then diverged at round5 (Citron proposals
  [1330,34030,393], targets [1330,34030,321,32] accepted2; Vulkan proposals [1330,17839,314],
  sampled34030 accepted1), cascading into different anchors. Llama.cpp MTP draft uses backend
  top-k sampler k=10; Citron greedy candidates=1 top1; structure matches, so divergence is
  likely draft decode numerical differences (Q8_0 compact dot/BF16 F16 vs Vulkan MMQ/BF16).
  Presence penalty discrepancy and draft proposal parity remain unresolved; default penalty was
  kept because tests assert it and it slightly improves Citron acceptance.
- **Server fusion blocker.** Prompt-cache/server fusion remains blocked by checkpoint at
  `ids.size-1`; scalar decode last token ~142 ms; verify-width fusion costs ~142 ms vs scalar
  decode ~139 ms.

### 11.7 Selective partial dense WMMA tails and rejected arbitrary-width rewrite (Strix Halo)

This pass tested architecture-level partial WMMA tails: `qwen4_dense_wmma.comp` gained a
`batch` push-constant field and `PARTIAL_WINDOW` guards for activation loads/output writes,
and partial variants were prototyped for dense256, fused128, projection_prompt, half-planes
prompt, and cooperative-matrix prompt attention.

- **Partial WMMA standalone benchmark mixed.** Width170 dense256 won ffn_down 2.679→2.586 ms
  and attn_output 0.840→0.812, but fused gate+up lost 5.173→6.822; width312 lost dense/fused
  (ffn_down 3.361→4.239, attn_output 1.103→2.505); width620 dense256 won ffn_down 5.644→5.232
  and attn_qkv 3.400→3.125, lost attn_output 1.831→1.978, fused won 12.565→9.897; width640
  dense256 won ffn_down 5.889→5.216, attn_qkv 3.512→3.108, attn_output 2.187→1.803; width700
  dense256 won ffn_down 6.997→5.284, attn_qkv 4.074→3.066, attn_output 2.503→2.003, fused
  slight win 12.762→12.568; width384 dense lost (ffn_down 3.729→4.185), fused slight win;
  width108 dense lost, fused slight win; widths64/32/20 lost all. Padded compute and FP16 WMMA
  rounding explain losses at small widths.
- **Arbitrary-width single tail rejected.** Returning `[[remainder,20]]` for remainders ≥512
  and adding partial projection/half-plane/attention variants made full-graph tails slower:
  ordinary prompt620 baseline 1.84 s / 335.2 t/s vs partial 2.29 s / 270.4 t/s (after partial
  matrix attention); prompt639 baseline 2.02 s / 315.7 vs partial 2.33 s / 273.5; prompt699
  baseline 2.08 s / 335.5 vs partial 2.55 s / 274. The projection wins did not offset the
  arbitrary-width tail graph losing aligned chunk decomposition and scalar-tail kernels; even
  partial matrix attention did not recover baseline throughput. Parity long620 relL2 0.0477
  max 0.652, top1 unchanged, top20 overlap 19. Reverted arbitrary tail modes, partial fused128,
  partial projection/half-plane prompt, and partial prompt attention.
- **Selective partial dense256 selected.** Widths divisible by 128 but not 256 keep the matrix
  attention path and aligned 16/32 projection paths; only dense Q8_0 projections use a partial
  256-token tile (`@batch>=512 && @batch%128==0 && @batch%256!=0`). Prompt640 baseline without
  partial dense256 1.643 s / 390.2 t/s vs selective 1.581 s / 404.8 t/s (~62 ms faster);
  prompt700 baseline chunks640+32+28 without partial dense256 2.095 s / 334.2 vs selective
  2.049 s / 341.6 (~46 ms faster). Parity prompt640 relL2 0.0364 max 0.494 top1 unchanged
  top20 overlap 19; prompt700 relL2 0.0437 max 0.557 top1 unchanged top20 overlap 20.
  Ordinary CLI long620 remains 1.847–1.851 s / 335.0–335.6 t/s; hello 65.4, short 82.0,
  medium 203.2. Added `build/qwen4_dense_wmma256_partial.spv` and workspace variant, matrix
  kernel registration, and a Qwen35 test for the 128-aligned tail schedule.
- **Tests.** Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  10 / 87, Qwen35 41 / 453, sampling 5 / 48, server 15 / 139, speculative 5 / 32, workspace
  3 / 7.

### 11.8 Coalesced aligned tails and partial WMMA kernels (Strix Halo)

This pass implements the coalesced aligned-tail architecture for Qwen35 dynamic tails while
preserving Qwen4 and cached progressive tails. It also adds partial WMMA variants for dense,
fused gate+up, and BF16 half-plane projections.

- **Coalesced dynamic tails.** `Qwen35PromptGraph.tail_modes` overrides the shared
  `PromptGraph::ClassMethods.tail_modes` with `coalesce: true`. `coalesced_widths` merges the
  aligned remainder chunks into one matrix-width batch (`aligned = remainder - remainder%32`)
  and leaves only the short remainder (`remainder%32`) as a partial-window tail. Widths are
  coalesced only when `aligned` is divisible by 128 or in `COALESCE_WIDTHS`
  `[32,64,96,160,192,224,352,416,448,480,608,704,736,4064]`; widths 288, 320, 544, 576, and
  672 stay on the old progressive decomposition because full-graph benchmarks showed the
  coalesced width slower. Excluded widths fall back to the old `bulk+64+32+short` modes.
  Cached graphs keep fixed progressive tails for arbitrary later remainders and add coalesced
  dynamic widths for the first prompt; `Qwen4PromptGraph` keeps `coalesce: false`, preserving
  Qwen4 behavior.
- **Scalar and partial projection kernels.** `qwen4_projection_prompt` and
  `qwen4_projection_fused16` now cover batches 16..224 divisible by 16. Arbitrary aligned
  widths >=256 not divisible by 128 select partial fused128, dense256, and half-plane
  WMMA128/256 kernels; widths >=256 divisible by 128 keep the normal WMMA kernels, and
  widths divisible by 16 keep the matrix attention path. Added
  `build/qwen4_dense_wmma_fused128_partial.spv`,
  `build/qwen4_half_planes_wmma128_partial.spv`, and
  `build/qwen4_half_planes_wmma256_partial.spv` plus workspace variants, matrix-kernel
  registration, and `PARTIAL_WINDOW` guards in `qwen4_dense_wmma.comp` and
  `qwen4_half_planes_wmma.comp`. Normal half-plane WMMA128 was added for width >=256
  divisible by 128. Numeric `CITRON_PROFILE_PROMPT` mode parsing is retained for tail-mode
  profiling.
- **Full-graph coalesced tail benchmark.** Synthetic token ids at batch 768, prefill wall
  time, comparing old dynamic decomposition against the coalesced candidate:

| Remainder width | Baseline chunks | Coalesced chunks | Baseline prefill | Coalesced prefill | Delta |
|---|---|---|---|---|---|
| 96 | 64+32 | 96 | 458.939 ms | 386.994 ms | -71.944 ms |
| 160 | 128+32 | 160 | 677.274 ms | 608.473 ms | -68.801 ms |
| 192 | 128+64 | 192 | 770.856 ms | 747.909 ms | -22.947 ms |
| 224 | 128+64+32 | 224 | 944.284 ms | 890.057 ms | -54.226 ms |
| 288 | 256+32 | 288 | 949.104 ms | 1147.437 ms | +198.333 ms (rejected) |
| 312 | 256+32+24 | 288+24 | 1141.379 ms | 1322.520 ms | +181.141 ms (rejected) |
| 320 | 256+64 | 320 | 1040.453 ms | 1174.834 ms | +134.380 ms (rejected) |
| 352 | 256+64+32 | 352 | 1219.995 ms | 1185.592 ms | -34.403 ms |
| 416 | 384+32 | 416 | 1285.035 ms | 1268.711 ms | -16.324 ms |
| 448 | 384+64 | 448 | 1373.165 ms | 1269.062 ms | -104.103 ms |
| 480 | 384+64+32 | 480 | 1551.210 ms | 1258.979 ms | -292.231 ms |
| 544 | 512+32 | 544 | 1412.309 ms | 1532.831 ms | +120.522 ms (rejected) |
| 576 | 512+64 | 576 | 1504.818 ms | 1549.402 ms | +44.584 ms (rejected) |
| 608 | 512+64+32 | 608 | 1678.795 ms | 1566.137 ms | -112.658 ms |
| 672 | 640+32 | 672 | 1739.422 ms | 1754.023 ms | +14.601 ms (rejected) |
| 704 | 640+64 | 704 | 1827.493 ms | 1774.526 ms | -52.967 ms |
| 736 | 640+64+32 | 736 | 2008.756 ms | 1770.927 ms | -237.830 ms |
| 170 | 128+32+10 | 160+10 | 834.675 ms | 758.645 ms | -76.030 ms |
| 620 | 512+64+32+12 | 608+12 | 1855.548 ms | 1710.100 ms | -145.449 ms |
| 640 | 640 | 640 | 1582.812 ms | 1578.644 ms | -4.169 ms (same width) |
| 700 | 640+32+28 | 672+28 | 2039.984 ms | 2043.196 ms | +3.212 ms (rejected aligned672; final fallback baseline640+32+28) |

- **Partial kernel standalone benchmark mixed.** Widths 288/320/544/576/672 were rejected
  after full-graph benchmarks despite individual kernel wins: dense partial256 won at
  416/448/480/608/704/736/4064 but lost at 288/320/352/544; fused partial128 won at
  320/352/416/448/480/576/608/736/4064 but lost at 288/544/672/704; half-plane partial128
  won at 288/320/352/416/448/480/544/576/608/736 but lost at 672/704. Coalesced widths 352
  and 704 still win full-graph tails (34.4 ms and 53.0 ms faster) even though dense partial256
  loses at 352 and fused/half-plane partial128 lose at 704. Width 4064 (batch4096 synthetic)
  partial256 wins dense/fused/half-plane standalone vs 3968+64+32 by 2.309/4.524/9.257 ms;
  Qwen35 stock CLI uses batch768/512, so 4064 is covered by kernel-selection tests.
- **Scalar tile threshold tuning rejected.** Focused alternating standalone benchmarks showed
  tile_prompt fused faster than fused16 at batch16 (-0.042 ms) and224 (-0.143 ms), while
  fused16 won at32 (+0.003),64 (+0.097),96 (+0.006),128 (+0.214),160 (+0.242), and192
  (+0.289 ms); projection16 beat projection32_prompt/tile_prompt at32 (+0.182),64 (+0.217),
  96 (+0.238),128 (+0.258),160 (+0.258), and192 (+0.114 ms), while projection32_prompt won at
  224 (-0.334 ms) and tile_prompt won at16 (-0.007 ms). A full-graph coalesced224 test with
  projection32_prompt and tile_prompt fused was much slower: baseline chunks128+64+32
  946.748 ms vs coalesced224 1279.847 ms (+333.098 ms); profile showed tile_prompt fused
  456.015 ms and projection32_prompt 444.162 ms vs original fused16 273.190 ms and
  projection_prompt 362.695 ms. Reverted tuning; fused16/projection16 remain selected for
  batches 16..224 divisible by 16, and coalesced224 stays at 890.057 ms vs baseline944.284 ms
  (-54.226 ms).
- **Parity validation.** Synthetic token ids, baseline dynamic decomposition vs coalesced
  dynamic tails at batch768:

| Tokens | Relative L2 | Max | Top-1 | Top-20 overlap |
|---|---|---|---|---|
| 96 | 0.00666026 | 0.121778 | 100 both | 19/20 |
| 192 | 0.0432826 | 0.803796 | 100 both | 18/20 |
| 224 | 0.0100127 | 0.332788 | 100 both | 20/20 |
| 352 | 0.0285971 | 0.516795 | 100 both | 19/20 |
| 416 | 0.00747199 | 0.1373 | 100 both | 20/20 |
| 448 | 0.00623318 | 0.123157 | 100 both | 19/20 |
| 480 | 0.00841836 | 0.147087 | 100 both | 20/20 |
| 608 | 0.00538937 | 0.107691 | 100 both | 20/20 |
| 704 | 0.00775119 | 0.159963 | 100 both | 19/20 |
| 736 | 0.00573265 | 0.138961 | 100 both | 20/20 |

  Actual prompt parity (coalesced dynamic vs fixed progressive): hello13 relative L2
  0.0270575 max 0.275673 top1 9419 both overlap 20; short20 0.0134227 max 0.183978 top1
  332 both overlap 19; medium170 0.0322732 max 0.529008 top1 332 both overlap 20; long620
  0.0415325 max 0.715937 top1 332 both overlap 19; parity312 coalesced288+24 relative L2
  0.0364436 max 0.424358 top1 9419 both overlap 19; final parity312 fallback baseline256+32+24
  relative L2 0.039909 max 0.400624 top1 9419 both overlap 19.
- **Ordinary CLI results (medians).** 12-token runs: hello13 prefill 0.185–0.186 s / 69.7–70.4
  t/s, prompt eval 0.197–0.199 s / 65.4–65.9 t/s; short20 prefill 0.231–0.233 s / 85.9–86.4
  t/s, prompt eval 0.243–0.247 s / 80.9–82.1 t/s; medium170 prefill 0.758–0.762 s / 223.1–224.4
  t/s, prompt eval 0.770–0.774 s / 218.9–220.8 t/s; long620 prefill 1.713–1.717 s / 361.0–362.0
  t/s, prompt eval 1.725–1.729 s / 358.5–359.4 t/s. 64-token runs: medium170 prefill
  0.762–0.764 s / 222.6–223.1 t/s, prompt eval 0.775–0.777 s / 218.9–219.3 t/s; long620 prefill
  1.724–1.729 s / 358.6–359.6 t/s, prompt eval 1.737–1.741 s / 356.1–356.9 t/s. Decode
  remained ~7.15–7.19 t/s. Greedy outputs remained identical across all prompts at limits
  12 and 64. Prompt312 final fallback baseline256+32+24: prefill 1.137–1.138 s / 274.1–274.3
  t/s, prompt eval 1.149–1.151 s / 271.1–271.5 t/s; coalesced288+24 was 181 ms slower
  (1.3225 s vs 1.1414 s baseline). Prompt640 coalesced640: prefill 1.569–1.574 s / 406.6–408.0
  t/s, prompt eval 1.581–1.587 s / 403.4–404.9 t/s, decode ~7.14–7.17 t/s. Prompt700 final
  fallback baseline640+32+28: prefill 2.031–2.035 s / 344.0–344.7 t/s, prompt eval 2.045–2.049
  s / 341.7–342.3 t/s (prior coalesced672+28 prompt eval 2.049–2.061 s / 339.6–341.6 t/s);
  greedy outputs remained identical.
- **MTP CLI results (medians).** 12-token runs: hello13 prefill 0.195 s / 66.8 t/s, prompt
  eval 0.206 s / 63.0 t/s; short20 prefill 0.239 s / 83.8 t/s, prompt eval 0.251 s / 79.7
  t/s; medium170 prefill 0.788 s / 215.7 t/s, prompt eval 0.801 s / 212.3 t/s; long620 prefill
  1.852 s / 334.7 t/s, prompt eval 1.865 s / 332.5 t/s. Acceptance stayed unchanged: 9/9,
  6/15, 7/15, 43/66, 44/63; greedy outputs identical. MTP 64-token runs: medium170 prefill
  0.789 s / 215.4 t/s, prompt eval 0.801 s / 212.2 t/s, generation 14.79 and 13.80 t/s
  (second verify run noisy 159.7 ms); long620 prefill 1.849–1.850 s / 335.2–335.3 t/s, prompt
  eval 1.861–1.862 s / 332.9–333.1 t/s, generation 15.52 and 15.46 t/s. Per-round costs:
  draft ~44.5–45.3 ms, verify ~143–160 ms, commit ~3.1–3.5 ms; medium22 rounds 43/66
  accepted 2.864 emitted/round, long21 rounds 44/63 accepted 3.000 emitted/round.
- **Comparison with Vulkan llama.cpp.** Vulkan ordinary warm server prompt eval: hello2
  359.73 ms / 36.14 t/s, short 372.34 ms / 53.71 t/s, medium 732.85 ms / 231.97 t/s, long
  1746.97 ms / 354.90 t/s; decode ~7.33–7.35 t/s. Citron ordinary CLI prompt eval beats
  Vulkan warm on hello13 (65.4 vs 36.14), short20 (80.9–82.1 vs 53.71), and long620
  (358.5–359.4 vs 354.90); it trails medium170 (218.9–220.8 vs 231.97; prompt eval 770–774 ms
  vs 733 ms, ~37–41 ms gap; prefill 758–762 ms vs 733 ms, ~25–29 ms gap). Vulkan MTP warm
  server prompt eval: hello2 371.00 ms / 35.04 t/s, short 385.41 ms / 51.89 t/s, medium
  771.71 ms / 220.29 t/s, long 1798.73 ms / 344.69 t/s; MTP64 warm generation 15.94 t/s
  medium and 15.85 t/s long; llama-cli MTP64 prompt eval 163.9 t/s medium and 282.55 t/s
  long, generation 15.6 and 14.65 t/s. Citron MTP CLI prompt eval beats Vulkan warm on
  hello13 (63.0 vs 35.04) and short20 (79.7 vs 51.89); it trails medium170 (212.3 vs 220.29;
  801 ms vs 772 ms, ~29 ms gap) and long620 (332.5 vs 344.69; 1865 ms vs 1799 ms, ~66 ms gap).
  Citron MTP CLI prompt eval beats llama-cli MTP64 on medium (212.3 vs 163.9) and long
  (332.5 vs 282.55); MTP64 generation is slower at medium (14.79/13.80 vs Vulkan warm 15.94
  and llama-cli 15.6) and close/slower at long (15.52/15.46 vs Vulkan warm 15.85, faster than
  llama-cli 14.65). Per-round cost remains similar (~190 ms Citron vs ~188 ms Vulkan); medium
  generation gap is mainly one extra round from lower acceptance/proposal quality. Server
  prompt eval still trails Vulkan warm on short/medium/long after coalesced cached tails:
  ordinary Citron hello 349.11 ms / 37.24 t/s beats Vulkan 359.73 ms / 36.14 t/s, but short
  397.11 ms / 50.36 t/s trails 372.34 ms / 53.71 t/s, medium 916.21 ms / 185.55 t/s trails
  732.85 ms / 231.97 t/s, and long 1868.34 ms / 331.84 t/s trails 1746.97 ms / 354.90 t/s;
  MTP Citron hello 364.89 ms / 35.63 t/s beats Vulkan 371.00 ms / 35.04 t/s, but short
  402.50 ms / 49.69 t/s trails 385.41 ms / 51.89 t/s, medium 965.60 ms / 176.06 t/s trails
  771.71 ms / 220.29 t/s, and long 2003.17 ms / 309.51 t/s trails 1798.73 ms / 344.69 t/s.
  Presence penalty and MTP proposal divergence remain unresolved.
- **Server prompt-cache benchmark.** Coalesced cached tails (first prompt dynamic widths plus
  fixed progressive tails for later remainders) improved server prompt eval on medium/long
  prompts: ordinary hello 349.11 ms / 37.24 t/s, short 397.11 ms / 50.36 t/s, medium 916.21 ms
  / 185.55 t/s, long 1868.34 ms / 331.84 t/s; MTP hello 364.89 ms / 35.63 t/s, short 402.50 ms
  / 49.69 t/s, medium 965.60 ms / 176.06 t/s, long 2003.17 ms / 309.51 t/s. Prior cached tails
  were ordinary medium 974.1 ms / 174.5 t/s and long 1974.4 ms / 314.0 t/s; MTP medium 1038.05
  ms / 163.77 t/s and long 2055.87 ms / 301.58 t/s. Coalescing improved ordinary medium/long
  by ~58/123 ms and MTP medium/long by ~72/53 ms; hello/short were unchanged/noisy (349 vs
  344 ms, 397 vs 385 ms ordinary; 365 vs 352 ms, 403 vs 395 ms MTP). Repeat cached requests
  still report prompt_n=1 at ~141–142 ms scalar decode. Server prompt eval includes scalar
  decode of the last token (~142 ms), while Vulkan `prompt_ms` excludes decode: subtracting
  the decode step, Citron ordinary server prefill is ~774 ms medium vs Vulkan 733 ms (~41 ms
  gap) and ~1727 ms long vs Vulkan 1747 ms (~20 ms faster); MTP server prefill is ~823 ms
  medium vs Vulkan 772 ms (~51 ms gap) and ~1861 ms long vs Vulkan 1799 ms (~62 ms gap).
- **Remaining blocker.** Prompt-cache/server fusion remains blocked by the checkpoint boundary
  at `ids.size-1`; scalar decode of the last token remains ~142 ms, and repeat cached requests
  still decode one token. Coalescing closes most of the tail gap for CLI ordinary/MTP, but
  Vulkan still leads medium/long server prompt eval; ordinary medium170 trails Vulkan warm by
  ~37–41 ms prompt eval (~25–29 ms prefill), MTP medium/long trails by ~29 ms and ~66 ms prompt
  eval. Decode remains close (~7.15–7.19 vs ~7.33–7.35 t/s). Wide batch512 kernels remain
  competitive; generalized int8 MMQ, RADV FP32 cooperative matrix, and quantization parity
  changes remain rejected/unscheduled. Presence penalty and MTP proposal divergence remain
  unresolved.
- **Tests.** Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  10 / 87, Qwen35 43 / 530, sampling 5 / 48, server 15 / 139, speculative 5 / 32, workspace
  3 / 7. Added Qwen35 tests for coalesced tail modes (including rejected widths and cached
  combined tails), MTP cached tails, coalesced scalar16 tiles at widths96/160/192/224, partial
  WMMA kernels at widths608/736/4064, and fused16 extension at batch16/32. Native extension
  and shaders rebuilt.

### 11.9 Prompt-cache fusion, staged snapshots, exact quant tails, BF16 partial planes, scalar/half-plane tuning, and final Vulkan comparison (Strix Halo)

This pass closes the server prompt-eval gap on Qwen35/Strix Halo and adds exact quant tails,
BF16 partial-plane tails, staged snapshots, batched state readbacks, projection independence
marking, scalar dense width16 lane clusters, coalesced672, and MTP batch768. Final server
prompt eval beats Vulkan warm/warm2 on all prompts; CLI ordinary/MTP prompt eval beats Vulkan
warm; decode and MTP generation remain slower.

- **Prompt-cache/server last-token fusion.** `PromptCache.generate` now fuses the prompt
  boundary at `ids.size` for `limit > 0` ordinary no-draft and MTP paths (`fused = limit.positive?
  && (!@drafter || @mtp)`), prefills with `final_full` at the boundary, runs
  `last_prompt_logits`, and stores candidate logits in the checkpoint's third element.
  `limit.zero` and DFlash2 paths retain the old `ids.size-1` boundary. Repeat cached requests
  reuse the checkpoint logits and report `prompt_n=0`, `prompt_ms=0`, `cached_tokens=ids.size`;
  emitted outputs remained identical. The `limit.zero` to `limit>0` transition may reuse graphs
  built with shorter `prompt_tokens` and a scalar width1 tail; that transition is not benchmarked
  and the old path is retained for `limit.zero`/DFlash2.
- **Staged snapshot and batched state transfers.** `snapshot(staged: true)` runs `SAVE_STATE`
  into host staging and returns `[:staged, history]`; `rewind` with `states == :staged` runs
  `LOAD_STATE` directly without copying into Ruby strings. `park` materializes staged
  checkpoints before `target.snapshot` overwrites staging. `Compute.outputs` copies up to 16
  disjoint state ranges under one dependency, and `record_state_transfers` slices ranges in
  batches of 16. Staged snapshot measured 2.235 ms vs host snapshot 26.141 ms (156,893,184 bytes);
  outputs batching reduced staged snapshot from 2.47 ms to 2.235 ms. Server fusion checkpoint at
  boundary170 (non-multiple8192) uses the staged snapshot; repeat cached rewind uses `LOAD_STATE`.
- **Exact quant verify kernels.** `EXACT_VERIFY_WIDTHS` covers widths 9..15, 17..23, 25..31
  excluding divisible8 widths; exact wave32 kernels beat partial16 plain at widths9..15 and
  partial32 wave32 at widths17..31. Standalone deltas: widths9..15 ffn_down -0.004 to -0.059 ms,
  fused gate+up -0.042 to -0.130 ms, attn_qkv -0.015 to -0.031 ms; widths17..31 ffn_down -0.125
  to -0.163 ms, fused -0.085 to -0.374 ms, attn_qkv -0.083 to -0.107 ms. Parity bytes_equal true.
  HALF_PLANES widths9..16 keep partial16, widths17..31 keep partial32, widths2..7 keep partial8,
  and divisible8 widths16/24/32 keep tile_prompt. Added `VERIFY_EXACT` targets and workspace
  variants in `ext/citron/shaders.mk`, wave32 variant loader for exact shaders, and exact names
  in `PROJECTION_SHADERS`.
- **BF16 partial-plane tails.** HALF_PLANES widths2..31 non-divisible8 use partial8/16/32 plane
  windows; divisible8 widths16/24/32 keep tile8 planes; batch32 graphs keep F16 format1.
  Parity exact zero. Prompt700 improved to prefill 1.968–1.982 s / 353.2–355.8 t/s and prompt
  eval 1.980–1.996 s / 350.6–353.5 t/s from prior 2.031–2.035 s / 344.0–344.7 t/s; prompt640
  remained prefill 1.567–1.573 s / 407.0–408.4 t/s, prompt eval 1.579–1.585 s / 403.9–405.2
  t/s; prompt312 remained prefill 1.134–1.138 s / 274.3–275.2 t/s, prompt eval 1.146–1.150 s
  / 271.3–272.3 t/s. Greedy outputs remained identical.
- **Scalar dense tile selection and width16 lane clusters.** Scalar dense tiles select
  `qwen4_projection_prompt20` at160, `qwen4_projection_prompt24` at192, `qwen4_projection32_prompt`
  at224, and `qwen4_projection_prompt` otherwise; fused16 keeps width16 at96/128/160/192/224
  and width32 at32/64/16. A 16-lane cluster (format flag 512) wins at160 all shapes (width32 vs
  width16 deltas: ffn_down -0.008, attn_qkv -0.103, attn_gate -0.039, attn_output -0.055,
  ssm_out -0.056 ms), at192 all shapes (tile24 deltas: ffn_down -0.159, attn_qkv -0.146,
  attn_gate -0.053, attn_output -0.074, ssm_out -0.075 ms), and at224 except attn_qkv rows10240
  (tile32 deltas: ffn_down -0.134, attn_qkv +0.038, attn_gate -0.085, attn_output -0.089,
  ssm_out -0.076 ms). Attn_qkv rows10240 keeps width32 at224; MTP graphs keep width32 to preserve
  acceptance/proposal parity. Width8 was slower except attn_qkv (-0.023 ms); tile40/tile80 were
  slower (+0.102 to +0.552 ms prompt20; fused32 +0.164 ms, fused40 +0.980 ms); rejected.
  Scalar width16 vs width32 outputs differ by summation order, bytes_equal false with max
  5.72205e-06 (ffn_down/attn_output/ssm_out), 1.90735e-06 (attn_qkv), 9.53674e-07 (attn_gate);
  coalesced parity relL2 remained top1 identical (192 0.0433647 max0.802274 overlap18; 224
  0.0103364 max0.18605 overlap19; prompt700 0.0360464 max0.646147 overlap20).
- **Half-plane partial256 selection and rejected row64.** Rows12288 attn_q uses partial256 at
  416/448/480/672/704/736 and partial128 at288/320/352/544/576/608; rows5120 eh_proj uses
  partial256 at320/352/416/448/480/544/576/608/672/704/736 and partial128 at288; rows1024
  attn_k/v keep partial128; widths96/128 rows>=4096 use partial128; widths160/192/224 rows>=4096
  use partial256; attn_k/v use prompt32. Partial256 beats partial128 at160/192/224 by
  -1.510/-1.272/-1.017 ms. Row64 partial256 was rejected after correcting the shader to load all
  256 tokens: parity bytes_equal true but slower +0.021/+0.082/+0.012 ms at160/192/224 (the
  earlier wrong row64 shader loaded only 64 tokens and gave a false speed win). Row64 partial128
  was also slower (+0.272/+0.477/+0.567/+1.281/+1.762/+1.669 ms at288/320/352/544/576/608).
- **Coalesced672 re-enabled.** `COALESCE_WIDTHS` includes672 after half-plane partial256
  findings. Prompt700 coalesced672+28 improved to prefill 1.968–1.982 s / 353.2–355.8 t/s and
  prompt eval 1.980–1.996 s / 350.6–353.5 t/s from prior 2.031–2.035 s / 344.0–344.7 t/s;
  parity relL2 0.0360464 max0.646147 top1 332 both overlap20. Prompt640 unchanged 1.572/407.0
  prefill, prompt312 unchanged 1.134–1.138/274.2–275.2; greedy outputs identical.
- **Projection independence marking and profile.** `PROJECTION_SHADERS` expanded to scalar,
  half-plane, dense, panel, matrix, and expert projection kernels; `mark_independent_projections`
  is applied to prompt tail schedules and full last-layer schedules in Qwen4PromptGraph, Qwen35,
  Qwen35CompletionGraph, and Qwen35VerifierGraph. Consecutive projections of the same input run
  without barriers. Server ordinary medium improved from exact2 740.93 ms to exact5 731.08 ms
  before width16, and final exact10 721.66 ms. Profile with `CITRON_JOIN_ALL=1` gives accurate
  component sums: width160 total 551.95 ms (prompt20 224.19, fused16 205.02, half-planes partial256
  68.11, delta_wave 14.36, half-planes prompt32 9.66, prepare 8.15, op0 7.27, op19 3.70, op13
  3.30, op33 1.15, projection_prompt 1.14, op5 1.08, transpose 0.77, op6 0.49, cache staging
  0.42, convolution 0.18); prefill wall 707.81 ms, head logits 13.05 ms, host snapshot 25.49 ms,
  prompt total 746.87 ms (profile timestamp overhead; server prompt_ms 721.66 ms with staged
  snapshot 2.235 ms). Tail10 total 131.69 ms: verify10 105.43, partial16 10.53, op34 7.04, op0
  4.92, attention 1.47, prepare 0.72, op1 0.52, op13 0.28, ssm_alpha/beta 0.159/0.144. Head
  logits GPU projection output ~10.97 ms; head wall ~13.0 ms.
- **Server prompt-cache benchmark final.** Exact10 server prompt eval, with repeat cached
  requests reporting `prompt_n=0`, `prompt_ms=0`, `cached_tokens=ids.size`, outputs identical:

| Mode | Prompt | Citron prompt_ms / t/s | Vulkan warm / warm2 prompt_ms / t/s |
|---|---|---|---|
| ordinary | hello13 | 187.76 ms / 69.24 | 359.73/36.14; 355.99/36.52 |
| ordinary | short20 | 218.54 ms / 91.51 | 372.34/53.71; 370.40/54.00 |
| ordinary | medium170 | 721.66 ms / 235.57 | 732.85/231.97; 728.67/233.30 |
| ordinary | long620 | 1705.58 ms / 363.51 | 1746.97/354.90; 1740.76/356.17 |
| MTP | hello13 | 193.95 ms / 67.03 | 371.00/35.04; 370.43/35.09 |
| MTP | short20 | 226.77 ms / 88.19 | 385.41/51.89; 385.12/51.93 |
| MTP | medium170 | 761.87 ms / 223.14 | 771.71/220.29; 789.01/215.46 |
| MTP | long620 | 1756.14 ms / 353.05 | 1798.73/344.69; 1797.77/344.87 |

  Exact9 with width16 enabled for both ordinary and MTP had ordinary medium 714.61 ms / 237.89
  and MTP medium 736.74 ms / 230.75, but MTP acceptance regressed to 5 rounds 7/15 accepted
  2.200; disabling width16 for MTP graphs restored 4 rounds 8/12 accepted 2.750 and final MTP
  prompt eval 761.87 ms / 223.14 still beats Vulkan warm/warm2.
- **Ordinary CLI final (medians).** Width16 scalar dense tiles: hello13 prefill 0.171–0.173 s /
  75.2–75.9 t/s, prompt eval 0.184–0.186 s / 69.9–70.5 t/s; short20 prefill 0.202–0.203 s /
  98.4–99.0 t/s, prompt eval 0.215–0.216 s / 92.4–93.2 t/s; medium170 prefill 0.700–0.703 s /
  241.8–242.8 t/s, prompt eval 0.712–0.716 s / 237.6–238.8 t/s; long620 prefill 1.688–1.696 s /
  365.6–367.4 t/s, prompt eval 1.700–1.708 s / 363.0–364.7 t/s. 64-token runs: medium170 prefill
  0.700–0.703 s / 241.8–242.8 t/s, prompt eval 0.713–0.715 s / 237.6–238.5 t/s; long620 prefill
  1.695–1.696 s / 365.8–365.6 t/s, prompt eval 1.708 s / 363.1–363.0 t/s. Decode remained
  ~7.14–7.19 t/s. Greedy outputs identical. Citron CLI prompt eval beats Vulkan warm/warm2 on
  all prompts (hello 70.5 vs 36.14/36.52; short 93.2 vs 53.71/54.00; medium 237.6–238.8 vs
  231.97/233.30; long 363.0–364.7 vs 354.90/356.17).
- **MTP CLI final (medians).** With width16 disabled for MTP graphs: medium170 prefill 0.744 s /
  228.6 t/s, prompt eval 0.756 s / 224.9 t/s, generation 14.31 t/s; long620 prefill 1.737 s /
  356.8 t/s, prompt eval 1.749 s / 354.4 t/s, generation 11.43 t/s. Acceptance medium 4 rounds
  8/12 accepted 2.750 emitted/round; long 5 rounds 7/15 accepted 2.200 emitted/round. Per-round
  costs: draft 45.13/44.98 ms, verify 142.92/143.88 ms, commit 4.067/3.482 ms. Citron MTP prompt
  eval beats Vulkan warm server (medium 224.9 vs 220.29; long 354.4 vs 344.69) and llama-cli
  MTP64 (163.9/282.55). Vulkan warm MTP64 generation remains faster (medium 15.94 vs 14.31;
  long 15.85 vs 11.43); medium gap is mainly one extra round from lower acceptance/proposal
  quality. Width16 enabled for MTP gave medium prompt eval 736.74 ms / 230.75 but acceptance
  regressed to 5 rounds 7/15 accepted 2.200 and generation 11.47 t/s, so MTP graphs keep the
  32-lane cluster. Presence penalty default 1.5 kept; MTP proposal divergence remains unresolved.
- **Remaining blockers / out-of-options.** Prompt eval now beats Vulkan warm/warm2 on all server
  and CLI prompts tested. Decode remains slower (~7.14–7.19 vs Vulkan ~7.33–7.35 t/s, ~2.5–3%
  gap); MTP generation remains slower (14.31 vs 15.94 medium; 11.43 vs 15.85 long) due to
  acceptance/proposal divergence and presence-penalty discrepancy, not kernel throughput.
  Server fusion transition `limit.zero` to `limit>0` is untested. Generalized int8 MMQ is slower
  than scalar packed-dot/F16 WMMA; RADV FP32 cooperative matrix crashes at pipeline creation;
  quantization parity changes, activation quantization, BF16_RAW (output b1 F16 11.135 vs
  BF16_RAW 11.172 slower), scalar output tile4/half-plane head, tile40/tile80, fused32/fused40,
  width8, and row64 partial kernels remain rejected. Head logits output projection is ~11 ms
  bandwidth-bound; tail10 verify10 is ~105 ms; width160 bulk ~552 ms is dominated by prompt20
  (224 ms), fused16 (205 ms), and half-plane partial256 (68 ms). No further feasible kernel
  optimization identified for decode/MTP generation gaps; Vulkan's cooperative-matrix int8 MMQ
  path is not portable to RADV here.
- **Tests.** Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  10 / 87, Qwen35 44 / 549, sampling 5 / 48, server 15 / 139, speculative 5 / 32, workspace
  3 / 7. Added Qwen35 tests for exact verify widths, BF16 partial tails, scalar width16 grids
  at160/192/224, coalesced672/700, half-plane partial256, verifier768; PromptCache tests for
  staged snapshots and fused MTP expectations. Native extension and shaders rebuilt.

### 11.10 Scalar Qwen35 decode RMS norm and fused Q8 packing (Strix Halo)

This pass adds a scalar decode RMS norm for 5120-channel Qwen35 rows and fuses it with the
following Q8 packing when a projection consumes the normalized output. Ordinary decode now
matches/beats Vulkan warm on medium/long and is within ~1% on hello/short; prompt eval beats
Vulkan warm/warm2 on all prompts. MTP generation remains slower due acceptance/proposal
divergence and presence-penalty discrepancy, not kernel throughput. The rows>1 scalar norm
verification path was rejected after a long verify4 parity failure.

- **Scalar norm kernel and fused packing.** `shaders/qwen35_norm_scalar.comp` uses 1024
  invocations, five cooperative load/store iterations, and a 64-lane reduction order matching
  the generic decode norm. `shaders/qwen35_norm_pack_scalar.comp` fuses the norm and Q8 packing
  into one dispatch, reproducing the prepare kernel's 32-channel wave grouping and arithmetic.
  Added build targets and workspace variants in `ext/citron/shaders.mk`; integrated scalar norm
  in `lib/citron/qwen35.rb` (`attn_norm`, `post_attention_norm`, `output_norm`, MTP hidden output
  norm) and `lib/citron/mtp.rb` (`hnorm`, `enorm`, `attn_norm`, `post_attention_norm`,
  `head_input`). For rows == 1 the scalar norm is emitted, and when the next projection packs
  the normalized output the fused norm+pack replaces norm+prepare. For rows > 1 `scalar_norm`
  emits generic norm and prepare ops; prompt tails never use scalar norm.
- **Kernel parity and tuning.** Direct kernel generic decode op0 vs scalar1024
  `bytes_equal true maxdiff 0.0`; synthetic rows4 scalar vs generic scalar per row and prompt
  rows4 vs scalar rows4 both `bytes_equal true`. Synthetic 129-dispatch norm benchmark: generic
  op0 3.845 ms (0.0298 ms/disp), scalar128 1.026 ms, scalar256 0.651 ms, scalar512 0.459 ms,
  scalar1024 0.353 ms (0.0027 ms/disp), all `bytes_equal true`. 2048 compile fails
  `local_size too large`. Fused norm+pack synthetic benchmark: dest `bytes_equal true maxdiff
  0.0`, qx `bytes_equal true maxdiff 0`; generic norm+prepare median 3.799 ms (0.0295 ms/disp)
  vs fused norm+pack 0.467 ms (0.0036 ms/disp).
- **Decode and verification parity.** Full scalar decode baseline generic norm vs scalar fused
  `bytes_equal true`, top1 332 both; medium verify4 `bytes_equal true`, top1 198 both; long
  verify4 `relL2 0 max 0`, top1 198 both, `bytes_equal true`.
- **Rows>1 verification rejection.** All-rows scalar norm long prompt620 batch768 verify4 vs
  baseline failed parity: `relL2 0.034284325 max 0.59515762 bytes_equal false`; rows1-only
  variant matches baseline `relL2 0 max 0 bytes_equal true`. Direct synthetic prompt rows4
  parity passes, so the root cause is likely graph layout/lifetime/direct-dispatch addressing
  interaction under cached long tails; unresolved. Reverted rows>1 scalar norm to generic norm
  and prepare; fused long verify4 now matches baseline `relL2 0 max 0 bytes_equal true`.
- **Sequential ordinary profile and CLI.** Profile current fused ordinary medium: scalar step
  wall 137.114 ms, total 206.280 ms, `qwen35_norm_pack_scalar` 0.549 ms, prepare 0.153 ms;
  baseline fused: wall 140.132 ms, total 208.125 ms, generic op0 5.125 ms, prepare 0.290 ms.
  Norm+prepare total current 0.702 ms vs baseline 5.415 ms (~4.7 ms saved). Decode profile
  fused: norm_pack 0.548 ms count129 avg0.0042, prepare 0.125 ms count80 avg0.0016; scalar
  norm-only rows1 profile norm 0.446 ms count129 avg0.0035, prepare 0.292 ms count209 avg0.0014;
  baseline generic norm 5.139 ms count129 avg0.0398 plus prepare 0.292 ms. Fused norm+pack
  reduces prepare count 209→80 and norm+prepare total 0.738→0.673 ms in decode profile.
  Current fused ordinary CLI medians: hello13 prefill 0.171 s / 76.2 t/s, prompt eval
  0.183–0.184 s / 70.8–70.9 t/s, decode 7.301–7.331 t/s; short20 prefill 0.202–0.203 s / 98.3–99.1 t/s, prompt
  eval 0.215–0.217 s / 92.3–93.2 t/s, decode 7.323–7.347 t/s; medium170 prefill 0.700–0.705 s /
  241.1–243.0 t/s, prompt eval 0.712–0.718 s / 236.8–238.9 t/s, decode 7.329–7.382 t/s;
  long620 prefill 1.694–1.701 s / 364.4–366.1 t/s, prompt eval 1.706–1.714 s / 361.8–363.5 t/s,
  decode 7.400–7.423 t/s. Baseline fused ordinary decode: hello 7.047–7.057, short 7.086–7.115,
  medium 7.084–7.167, long 7.141–7.186 t/s; prompt eval hello 70.3–70.8, short 92.1–93.3,
  medium 235.8–237.7, long 361.3–362.0 t/s. Current decode improves ~0.25–0.35 t/s (~3–4%) over
  baseline; prompt eval improves slightly. Vulkan warm/warm2 ordinary: hello 7.347, short 7.352,
  medium 7.342, long 7.331 t/s. Current median decode is 7.317/7.335/7.337/7.419 t/s, so it is
  slightly below Vulkan on hello/short (~0.2–0.4%), matches medium, and beats long (~1.2%).
  Current prompt eval beats Vulkan warm/warm2 on all prompts.
- **Sequential MTP profile and CLI.** Profile current fused vs baseline fused: propose width2
  14.852–14.880 ms vs 15.035–14.962 ms (saving 0.082–0.183 ms); width4 44.258–44.415 ms vs
  44.616–44.380 ms (mixed, variance); draft norm_pack scalar 0.013 ms + scalar 0.007–0.008 ms +
  prepare 0.005 ms vs baseline generic op0 0.197–0.212 ms + prepare 0.009 ms, saving ~0.19–0.20
  ms per draft norm step; verify width4 141.349–141.433 ms vs 141.127–141.268 ms (variance);
  commit 3.852–3.941 ms vs 3.974–4.124 ms. Current fused MTP CLI medians: medium170 prefill
  0.749–0.750 s / 226.7–227.1 t/s, prompt eval 0.761–0.762 s / 223.1–223.3 t/s, generation
  15.72/15.72 t/s, acceptance 21 rounds 44/63 accepted 3.000 emitted/round, draft 44.18–44.21 ms,
  verify 143.09–143.15 ms, commit 3.45–3.54 ms; long620 prefill 1.750–1.755 s / 353.4–354.3 t/s,
  prompt eval 1.763–1.767 s / 351.0–351.6 t/s, generation 14.91–15.07 t/s, acceptance 22 rounds
  43/66 accepted 2.864 emitted/round, draft 43.54–44.24 ms, verify 144.03–144.15 ms, commit
  2.48–3.56 ms. Baseline fused MTP: medium generation 15.77/15.73 t/s, draft 44.33–44.61 ms,
  verify 142.94–143.06 ms, commit 2.93–3.02 ms; long generation 14.99/14.88 t/s, draft 44.29–44.81
  ms, verify 144.02–144.21 ms, commit 2.72–3.41 ms. Current draft saves ~0.15–1.27 ms/round;
  generation is roughly similar due commit/verify variance. Vulkan MTP64 warm: medium prompt eval
  755.43 ms / 225.04 t/s, generation 3951.20 ms / 15.94 t/s, acceptance 42/63 mean len 3.00;
  long prompt eval 1897.04 ms / 326.82 t/s, generation 3974.91 ms / 15.85 t/s, acceptance 42/62
  mean len 3.00. Citron current medium prompt eval 223.1–223.3 t/s is slightly below Vulkan MTP64
  warm (225.04) but beats Vulkan warm/opt7 (220.29/215.46); long 351.0–351.6 beats Vulkan MTP64
  warm (326.82) and warm/opt7 (344.69). MTP generation remains slower: medium 15.72 vs 15.94
  (~1.4% gap); long 14.91–15.07 vs 15.85 (~5–6% gap). Medium acceptance current 44/63 vs Vulkan
  42/63, but per-round cost is slightly higher; long current 22 rounds 43/66 vs Vulkan 21 rounds
  42/62, so the extra round and lower emitted/round dominate.
- **Presence penalty and proposal divergence.** Presence penalty default 1.5 kept; Vulkan server
  uses presence_penalty 0.0. Proposals penalty1.5 medium/long: 21 rounds 44/63 accepted 3.000,
  text `"another matrix"`; penalty0 medium/long: 22 rounds 42/66 accepted 2.864, text `"third
  matrix"`. Round2 pos2 Citron draft predicts 7620 vs Vulkan 15346; penalty0 output matches
  Vulkan `"third matrix"` but proposals differ; penalty1.5 output differs. KV quantization ruled
  out; BF16_RAW unchanged; activation quantization rejected. Unresolved.
- **Tests.** Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  10 / 87, Qwen35 45 / 566, sampling 5 / 48, server 15 / 139, speculative 5 / 32, workspace
  3 / 7. Added Qwen35 tests for scalar norm fused pack labels, rows>1 generic fallback in
  verification widths, and MTP scalar norm labels; updated head/projection tests for fused
  norm+pack reducing dispatch count. Native extension and shaders rebuilt.
- **Remaining blockers / out-of-options.** Ordinary decode now matches/beats Vulkan warm on
  medium/long and is within ~1% on hello/short; prompt eval beats Vulkan warm/warm2 on all
  prompts. MTP generation remains slower due acceptance/proposal divergence and presence-penalty
  discrepancy, not kernel throughput. Rows>1 scalar norm verification path rejected after long
  verify4 parity failure; root cause unresolved. Server fusion transition `limit.zero` to
  `limit>0` is untested. Earlier rejected options remain rejected: generalized int8 MMQ slower
  than scalar packed-dot/F16 WMMA; RADV FP32 cooperative matrix crashes at pipeline creation;
  quantization parity changes, activation quantization, BF16_RAW, scalar output tile4/half-plane
  head, tile40/tile80/fused32/fused40, width8, row64 partial kernels, width64 scalar tile_matvec,
  and wave32/wave64 mixed remain rejected. Head logits output projection is ~11 ms bandwidth-bound;
  tail10 verify10 is ~105 ms; width160 bulk ~552 ms is dominated by prompt20 (224 ms), fused16
  (205 ms), and half-plane partial256 (68 ms). No further feasible kernel optimization identified
  for the remaining MTP gap; Vulkan's cooperative-matrix int8 MMQ path is not portable to RADV
  here.

### 11.11 Default MTP width 5 closes the generation gap (Strix Halo)

This pass changes the default MTP draft block width from 4 to 5 after a current-code width sweep
and matched-width Vulkan comparison. Width 5 reduces rounds and beats Vulkan on medium/long
generation while producing identical output to width 4 on tested prompts.

- **Current-code width sweep.** Medium170 64-token medians: width2 11.63/11.62 t/s, width3
  14.33/14.44, width4 15.64/15.68, width5 17.63/17.79 (adaptive window shortened 1 round),
  width6 17.56/17.58, width8 15.35/15.51. Long620: width4 14.89/14.91, width5 15.86/15.89
  (adaptive shortened 1), width6 14.78/14.74 (adaptive shortened 2). Smaller widths 2/3 are
  slower; width5 is the best tradeoff. Fixed width5 (adaptive disabled) measured medium
  17.89/17.86 and long 15.85/15.84, so adaptive shortening is roughly neutral.
- **Default width 5 benchmark.** `mtp: true` without explicit width now uses 5:
  medium170 prefill 0.742–0.755 s / 225.1–229.2 t/s, prompt eval 0.754–0.767 s / 221.5–225.6
  t/s, generation 17.81–17.90 t/s, acceptance 17 rounds 48/67 accepted 3.706 emitted/round,
  draft 58.77–59.13 ms, verify 145.08–145.14 ms, commit 3.14–3.80 ms; long620 prefill
  1.750–1.752 s / 353.8–354.4 t/s, prompt eval 1.762–1.764 s / 351.4–351.9 t/s, generation
  15.80–16.01 t/s, acceptance 19 rounds 47/75 accepted 3.316 emitted/round, draft 58.28–59.66 ms,
  verify 146.12–146.66 ms, commit 2.70–3.49 ms. Width4 baseline was medium 15.72/15.71 and long
  14.91/14.97 t/s, with 21/22 rounds.
- **Matched-width Vulkan comparison.** Vulkan MTP64 warm with `--spec-draft-n-max 4` (width5):
  medium prompt eval 749.08 ms / 226.94 t/s, generation 3895.28 ms / 16.17 t/s, draft_n76
  accepted44 mean len3.32; long prompt eval 1807.87 ms / 342.95 t/s, generation 4028.82 ms /
  15.64 t/s, draft_n73 accepted44 mean len3.32. Citron default width5 beats Vulkan width5 on
  medium generation (17.81–17.90 vs 16.17, ~10–11%) and long generation (15.80–16.01 vs 15.64,
  ~1–2.4%). Citron prompt eval is slightly below Vulkan width5 on medium (221.5–225.6 vs 226.94)
  and beats it on long (351.4–351.9 vs 342.95). Against Vulkan width4 warm (medium 15.94, long
  15.85), Citron width5 beats medium and matches/beats long.
- **Output parity.** Width4 and width5 outputs were identical for hello13, short20, medium170,
  and long620 at both presence penalties 1.5 and 0.0 (`width4==width5 true` for all eight cases).
  Default presence penalty1.5 medium/long MTP matches ordinary greedy. Penalty0 medium MTP still
  differs from ordinary/Vulkan full text (known proposal divergence); penalty0 long matches
  ordinary. Width5 does not resolve proposal divergence.
- **Default width changes.** `lib/citron/generation.rb`, `lib/citron/prompt_cache.rb`, and
  `lib/citron/server.rb` now default MTP width to 5; `bin/citron --mtp-width` help says default 5.
  PromptCache tests that explicitly pass `mtp_width: 4` remain unchanged; added a Qwen35 test
  asserting the default PromptCache MTP width is 5.
- **Tests.** Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  10 / 87, Qwen35 45 / 567, sampling 5 / 48, server 15 / 139, speculative 5 / 32, workspace
  3 / 7.
- **Remaining blockers.** MTP generation throughput gap is closed with default width5 against
  matched-width Vulkan. Proposal divergence and presence-penalty discrepancy remain unresolved;
  rows>1 scalar norm verification path remains rejected after long verify4 parity failure;
  server fusion transition `limit.zero` to `limit>0` remains untested. Earlier rejected kernel
  options remain rejected; no further feasible kernel optimization identified for MTP.

### 11.12 Strix Halo batch768 shared-scratch workspace threshold (Strix Halo)

This pass adds a Strix Halo-specific workspace threshold for ordinary Qwen35 completion graphs:
batch768 uses the shared-scratch two-buffer workspace path, while verifier and MTP graphs keep
the existing batch1024 threshold. It reduces arena memory sharply at large context and improves
ordinary decode throughput, with medium prompt eval improving and long prompt eval regressing
slightly while still beating Vulkan warm/warm2.

- **Shared-scratch threshold.** `PromptGraph#shared_scratch_threshold` defaults to 1024;
  `Qwen35CompletionGraph` overrides it to 768, and `MtpGraph` overrides it back to 1024 so
  verifier/MTP graphs and draft prefill graphs retain their existing non-workspace path and
  parent-workspace compatibility. Qwen4 graphs remain at 1024. This is Strix Halo-specific
  because the stock Qwen35 file fits Strix Halo's 74 GiB device-local heap; RX 7900 XTX cannot
  hold the stock file anyway.
- **Memory reduction.** At capacity 4096, batch768 arena drops from resident 27.514 GiB /
  workspace 0 GiB to resident 26.425 GiB / workspace 0.132 GiB (~1.1 GiB saved). At capacity
  262144, batch768 drops from resident 60.645 GiB / workspace 0 GiB to resident 35.288 GiB /
  workspace 1.580 GiB (~23.8 GiB saved), leaving substantially more headroom in the Strix Halo
  heap. Batch1024/2048 already used the workspace path and measured resident 35.288/35.291 GiB
  plus workspace 1.980/3.583 GiB at 262144.
- **Ordinary CLI benchmark (workspace threshold).** Medians: hello13 prefill 0.171 s / 76.0 t/s,
  prompt eval 0.183–0.185 s / 70.1–71.0 t/s, decode 7.427–7.450 t/s (median 7.448); short20
  prefill 0.202–0.204 s / 98.0–98.9 t/s, prompt eval 0.214–0.216 s / 92.4–93.3 t/s, decode
  7.447–7.448 t/s; medium170 prefill 0.690–0.695 s / 244.7–246.4 t/s, prompt eval 0.702–0.708
  s / 240.2–242.1 t/s, decode 7.460–7.511 t/s (median 7.473); long620 prefill 1.715–1.725 s /
  359.4–361.5 t/s, prompt eval 1.727–1.737 s / 356.9–359.0 t/s, decode 7.450–7.486 t/s (median
  7.466). Baseline non-workspace current code: hello decode 7.408–7.449 (median 7.410), short
  7.411–7.428 (median 7.412), medium prompt eval 236.7–238.3 t/s (median 237.2) and decode
  7.398–7.437 (median 7.402), long prompt eval 361.2–362.4 t/s (median 362.0) and decode
  7.417–7.425 (median 7.418). Workspace threshold improves medium prompt eval ~+3.5–3.8 t/s
  (~1.6%), regresses long prompt eval ~-3.4 t/s (~0.9%), and improves decode ~0.5–1.3% (hello/
  short code unchanged, so part of their decode delta is run/clock variance). Against Vulkan
  warm/warm2 ordinary (hello 7.347, short 7.352, medium 7.342, long 7.331 t/s; prompt eval hello
  36.14/36.52, short 53.71/54.00, medium 231.97/233.30, long 354.90/356.17 t/s), current
  workspace-threshold decode beats Vulkan warm/warm2 on all four prompts and prompt eval beats
  Vulkan warm/warm2 on all four (long 356.9–359.0 vs 356.17 warm2, still slightly ahead).
- **Server prompt-cache ordinary benchmark.** Workspace threshold ordinary prompt eval: hello
  188.55 ms / 68.95 t/s, short 219.62 ms / 91.07 t/s, medium 707.02 ms / 240.45 t/s, long
  1736.22 ms / 357.10 t/s. Prior non-workspace exact10: hello 187.76 / 69.24, short 218.54 /
  91.51, medium 721.66 / 235.57, long 1705.58 / 363.51. Medium improves ~14.6 ms / +4.9 t/s;
  long regresses ~30.6 ms / -6.4 t/s but still beats Vulkan warm2 1740.76 ms / 356.17 t/s by
  ~4.5 ms. Repeat cached requests report `prompt_n=0`, `prompt_ms=0`, `cached_tokens=ids.size`;
  emitted outputs identical. MTP server prompt eval remains on the non-workspace verifier path
  and measured hello 203.28 ms / 63.95 t/s, short 224.26 ms / 89.18 t/s, medium 763.33 ms /
  222.71 t/s, long 1763.05 ms / 351.66 t/s; outputs identical.
- **Parity.** Workspace vs non-workspace ordinary prompt logits for medium170 and long620 were
  byte-identical (`bytes_equal true`, identical token/logit pairs). Ordinary CLI greedy outputs
  were identical across hello13, short20, medium170, and long620 at limits 12/64. MTP outputs
  and acceptance remained unchanged because MTP graphs keep the non-workspace threshold.
- **Investigated/rejected candidates.** Batch1024/2048 workspace path improved medium prompt
  eval and decode but regressed long and prompt312/640/700 prompt eval; MTP batch1024 failed
  parent workspace-size mismatch and with a separate prefill context measured slower verify/
  generation and worse long prompt eval. MTP batch768 workspace path also slowed verify/
  generation and long prompt eval. Tuning `AdaptiveWindow::RELATIVE_COST` for Strix Halo MTP
  worsened short penalty1.5 throughput (12.53–12.56 vs 13.27 t/s). Scalar output width16 won
  standalone output timing by 0.246 ms but actual ordinary decode/MTP draft was neutral/slower.
  Scalar dense width16 standalone won at batches96/128/224 (especially attn_qkv), but full-graph
  benefit is limited to uncommon coalesced tails and was not adopted.
- **Tests.** Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  10 / 87, Qwen35 46 / 570, sampling 5 / 48, server 15 / 139, speculative 5 / 32, workspace
  3 / 7. Added a Qwen35 test asserting batch768 completion graphs have nonzero workspace bytes
  while verifier and MTP prefill graphs keep nil workspace bytes.
- **Remaining blockers.** MTP proposal divergence/presence-penalty discrepancy remain unresolved;
  rows>1 scalar norm verification path remains rejected after long verify4 parity failure;
  server fusion transition `limit.zero` to `limit>0` remains untested. Earlier rejected kernel
  options remain rejected; no further feasible kernel optimization identified beyond the
  workspace threshold.

### 11.13 Rows>1 fused scalar norm parity fix and verify/MTP benchmark (Strix Halo)

This pass resolves the long verify4 parity failure that blocked rows>1 fused scalar norm and
packing, enabling fused norm+Q8 packing for verification rows. The fix changes the initial RMS
accumulation loop to match the generic decode norm's dynamic storage-buffer loop; the ping-pong
XOR32 reduction itself was already correct. Long verify4 and verify5 parity now pass byte-for-byte,
and MTP verify rounds save ~4–5 ms/round.

- **Root cause.** The generic decode norm's initial accumulation uses a dynamic loop
  `for(uint t=lane;t<p.d;t+=64)` reading the storage buffer directly. The scalar/fused shaders
  used an unrolled constant loop reading shared-memory `values[64*j+tid]`. On RADV the two loop
  forms produce slightly different floating-point grouping/FMA behavior, yielding a one-ulp RMS
  total difference; the ping-pong XOR32 reduction stages themselves match the generic norm's
  64-lane XOR butterfly totals. The earlier lane-specific-inverse hypothesis was an artifact of
  extracting inverse ratios from rounded output channels, not actual per-lane totals.
- **Shader fix.** `shaders/qwen35_norm_scalar.comp` and `shaders/qwen35_norm_pack_scalar.comp`
  now compute the initial partial sums with the generic norm's dynamic loop reading storage
  buffer words directly (`readf(p.x+t)` / `readf(px+t)`), keeping the ping-pong XOR32 reduction
  and cooperative load/store/packing loops. Plain and workspace SPVs rebuilt via `rake shaders`.
- **Direct kernel parity.** Generic norm+prepare vs fused norm+pack rows4 on layer26 dynamic-true
  and dynamic-false activations: dest `bytes_equal true maxdiff 0.0`, qx `bytes_equal true
  maxdiff 0`; scalar rows1 vs generic rows1 `bytes_equal true maxdiff 0.0`. Synthetic rows4
  direct, big, extreme, and rows5 direct tests all match bytes_equal true / maxdiff 0; verify4
  batch768 medium matches bytes_equal true.
- **Full graph parity.** Long verify4 dynamic-true cached-true `relL2 0 max 0 top1 198/198
  bytes_equal true`; long verify4 dynamic-true cached-false `relL2 0 max 0 bytes_equal true`;
  long verify4 dynamic-false nocached `relL2 0 max 0 bytes_equal true`; verify5 medium/long
  cached false/true all `relL2 0.0 max 0.0 bytes_equal true`; medium rows1 decode/verify4
  `bytes_equal true`; long rows1-only verify4 `bytes_equal true`. Baseline generic rows vs
  current fused rows MTP outputs identical for medium/long at presence penalties 1.5 and 0.0
  (rounds accepted 49/68 medium, 47/76 long, emitted 64, same text).
- **Verification/MTP timing.** Profile current fused width4 verify wall 136.948 ms vs baseline
  generic rows 141.251 ms (~4.3 ms saved, ~3.0%); width5 generation verify ms/round current
  medium 143.549/143.372 vs baseline 145.373/144.896, long current 144.571/152.279 vs baseline
  146.412/146.251 (run variance on long). Width5 generation emitted tokens/s current medium
  18.01/18.13 vs baseline 17.74/17.91; long current 16.00/15.46 vs baseline 15.83/15.95 (outputs
  identical). Current width5 medium prompt eval 0.757/0.754 s / 224.5/225.4 t/s vs Vulkan width5
  warm 749.08 ms / 226.94 t/s; long prompt eval 1.766/1.752 s / 351.1/353.8 t/s vs Vulkan width5
  warm 1807.87 ms / 342.95 t/s. Current medium generation 18.01–18.13 t/s beats Vulkan width5
  warm 16.17 t/s; long 16.00/15.46 vs Vulkan 15.64 t/s (one run beats, one regresses). Medium
  prompt eval remains slightly below Vulkan width5; long prompt eval beats it.
- **Ordinary prefill/decode benchmark.** Current ordinary CLI medium170 prefill 0.690 s /
  246.5 t/s, prompt eval 0.702–0.703 s / 241.7–242.2 t/s, decode 7.417–7.456 t/s; long620
  prefill 1.708–1.712 s / 362.2–363.0 t/s, prompt eval 1.720–1.725 s / 359.5–360.5 t/s, decode
  7.421–7.424 t/s. Vulkan ordinary warm/warm2: medium prompt eval 733.77 ms / 231.68 t/s (warm2
  728.67 / 233.30), long 1747.665 ms / 354.76 t/s (warm2 1740.76 / 356.17); Vulkan ordinary
  decode medium/long 7.328/7.324 t/s. Current ordinary prompt eval beats Vulkan on medium and
  long; decode beats Vulkan ordinary on both. Ordinary profile trunk scalar 122.808 ms medium /
  123.366 ms long, trunk+head scalar 133.969/134.948 ms, head scalar 11.991/12.128 ms.
- **Tests.** Updated Qwen35 verification-width test from generic rows fallback to fused
  `qwen35_norm_pack_scalar`. Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23,
  PromptCache 10 / 87, Qwen35 46 / 570, sampling 5 / 48, server 15 / 139, speculative 5 / 32,
  workspace 3 / 7.
- **Rejected experiments.** Partial WMMA panel/wave skip parity exact across widths
  288/416/480/544/608/672/704/736 for dense256/fused128/halfplanes128/256, but standalone timing
  slower/mixed; reverted shaders and rebuilt partial variants/workspace. Earlier rejected options
  remain rejected (generalized int8 MMQ, RADV FP32 cooperative matrix crash, quantization parity
  changes, activation quantization, BF16_RAW, scalar output tile4/half-plane head, tile40/tile80/
  fused32/fused40, width8, row64 partial kernels, width64 scalar tile_matvec, wave32/wave64
  mixed, batch1024/2048 workspace path mixed, MTP batch768 workspace path slower, adaptive seed
  tuning worse short penalty1.5, scalar output width16 actual graph neutral/slower, scalar dense
  width16 uncommon tails not adopted). Long prompt prefill optimization beyond workspace
  threshold exhausted/rejected; workspace threshold long prompt eval slightly regresses but beats
  Vulkan warm2.
- **Remaining blockers.** MTP proposal divergence/presence-penalty discrepancy remains unresolved
  (penalty0 medium differs from ordinary/Vulkan full text; penalty1.5 medium/long text differs
  from Vulkan); server fusion transition `limit.zero` to `limit>0` remains untested. If further
  optimization is pursued, weakening parity conditions (e.g. accepting relL2 ~0.034/top1 same for
  rows>1 scalar norm) is no longer needed for verification rows because exact bytes_equal parity
  now passes; remaining tradeoffs are MTP proposal/presence divergence and server fusion
  transition validation.

### 11.14 Qwen3.8 YaRN and linear RoPE scaling support (Strix Halo)

This pass adds YaRN/linear RoPE scaling to Citron's Qwen3.8/Qwen4 multimodal RoPE paths, using
GGUF metadata defaults and llama.cpp-compatible CLI/server overrides. The stock Qwen3.8 file has
no `rope.scaling.*` metadata, so its default remains plain RoPE; YaRN can be enabled with
`--rope-scaling yarn --rope-scale N` and the YaRN options.

- **Shaders.** Added `shaders/rope_yarn.glsl` with `rope_yarn_ramp` and `rope_yarn_angle`
  matching llama.cpp's YaRN interpolation/extrapolation and magnitude scaling. `decode.comp`
  `rope_norm` and `qwen4_pool.glsl` `write_pool` now unpack frequency scale, extrapolation factor,
  attention magnitude, and packed correction dims from the existing 16-word push-constant layout.
  `qwen4_pool_prompt.comp` and `qwen4_ops.glsl` carry the same params for prompt/decode pool
  rotation. `ext/citron/shaders.mk` adds `rope_yarn.glsl` dependencies for decode and pool prompt
  targets; plain and workspace SPVs rebuilt.
- **Metadata and options.** `Graph#rope_scaling_params` reads optional `rope.scaling.type`,
  `rope.scaling.factor`/`rope.scale_linear`, `rope.scaling.original_context_length`,
  `rope.scaling.attn_factor`, `rope.scaling.yarn_attn_factor`, `rope.scaling.yarn_ext_factor`,
  `rope.scaling.yarn_beta_fast`, `rope.scaling.yarn_beta_slow`, and
  `rope.scaling.yarn_log_multiplier`, matching llama.cpp defaults (`linear`, freq_scale 1,
  orig_ctx context_length, ext_factor 1 for yarn else 0, beta_fast 32, beta_slow 1). It computes
  llama.cpp's final attention magnitude and packed correction dims (`low | high << 8`) in Ruby.
  `rope_options` is threaded through `Graph`, `Qwen4`, `Qwen35`, prompt/verifier/MTP graphs,
  `Generation`, `PromptCache`, `Qwen4Verifier.open`, `MtpDrafter`, and `Server`.
- **CLI/server options.** `bin/citron` adds llama.cpp-compatible options applicable to both
  stdin and `--listen`: `--rope-scaling {none,linear,yarn}`, `--rope-scale N`,
  `--rope-freq-base N`, `--rope-freq-scale N`, `--yarn-orig-ctx N`, `--yarn-ext-factor N`,
  `--yarn-attn-factor N`, `--yarn-beta-slow N`, `--yarn-beta-fast N`. `ModelSupport` validates
  option types/positivity; invalid values abort CLI startup or return server errors.
- **Validation.** Synthetic decode rope_norm parity against a Ruby float32 simulation of the
  llama.cpp YaRN formula: plain maxdiff 7.79e-6 / relL2 4.28e-6, linear maxdiff 1.95e-6 /
  relL2 1.09e-6, yarn text maxdiff 8.87e-6 / relL2 4.71e-6, yarn mrope maxdiff 2.10e-6 /
  relL2 1.09e-6 (differences are GPU trig/rounding approximations). Default no-scaling parity on
  the stock Qwen3.8 file: `parity_norm_scalar.rb` kernel bytes_equal true, decode/verify4
  bytes_equal true. Actual Qwen3.8 medium170 limit12 with `--rope-scaling yarn --rope-scale 4
  --yarn-orig-ctx 262144 --yarn-ext-factor 1 --yarn-attn-factor 1 --yarn-beta-slow 1
  --yarn-beta-fast 32` produced `"**Matrix multiplication** is a binary operation that takes two
  matrices"`, identical to Vulkan llama-cli with the same options (presence_penalty 0).
- **Tests.** Added Qwen35 tests asserting YaRN params in an op5 dispatch, plain defaults, and
  GGUF metadata scaling keys. Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23,
  PromptCache 10 / 87, Qwen35 49 / 586, sampling 5 / 48, server 17 / 149, speculative 5 / 32,
  workspace 3 / 7.
- **Limitations.** The stock Qwen3.8 GGUF has no rope scaling metadata, so YaRN requires CLI/server
  overrides unless the file is re-authored with `rope.scaling.*` keys. DFlash2's separate draft
  graph still uses its fixed dflash2 RoPE parameters; Qwen3.8 MTP draft graphs inherit the
  target's rope options. Existing MTP proposal/presence divergence and server fusion transition
  blockers remain unchanged.

### 11.15 Server `--progress-report` prefill and decoding progress (Strix Halo)

This pass extends `--progress-report` server stderr reporting from prefill to decoding. It emits
llama-server-style periodic `n_gen`/`tg`/`tg_3s` lines during generation and a final decoding
progress line at completion, gated by the option and independent of SSE `return_progress`.

- **Timings callback.** `Timings` now has `on_decode_progress` and `decode_progress_fields`.
  `record_token` reports decoding progress every 3 seconds (no `n_gen >= 100` threshold, so
  shorter requests still report), using `predicted_n`, decode steps, total decode rate, and the
  window rate since the previous report. `start_prompt` resets decode progress state;
  `finish_prompt` sets `decode_start`.
- **Server wiring.** `Server` sets `timings.on_decode_progress = report_decode_progress` when
  `@progress_report` is enabled, and emits a final decoding progress line after
  `run_completion` when tokens were generated. Format matches llama-server:
  `n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s`. Prefill progress remains
  `prompt processing, n_tokens = ..., progress = ..., t = ... s / ... tokens per second`.
  Works for streaming and non-streaming requests; streaming `return_progress` SSE events remain
  unchanged.
- **Tests.** Added server tests for opt-in prefill+decode progress and periodic decode callback
  timing. Full `rake test` passes: looped 1 / 50, native 2 / 8, phase 3 / 23, PromptCache
  10 / 87, Qwen35 49 / 586, sampling 5 / 48, server 19 / 159, speculative 5 / 32, workspace
  3 / 7.

### 11.16 HIP llama.cpp comparison and ROCm/HIP feasibility (Strix Halo)

This pass compares Citron against the HIP llama.cpp build on Strix Halo and
investigates whether adopting a HIP backend inside Citron is feasible. HIP
llama.cpp is beneficial for long prompt prefill and long MTP generation, while
Citron remains faster on ordinary decode and medium prompts. HIP runtime works
on Strix Halo, but integrating HIP into Citron is not feasible without a full
backend/kernel rewrite, so no HIP backend was implemented.

- **HIP runtime availability.** `rocminfo` reports `gfx1151` Radeon 8060S Graphics with 40
  compute units; HIPCC 7.16 compiles `diagnostics/bench_cu_split.hip` via `rake hip`; the
  HIP llama.cpp `build/bin` binaries link `libggml-hip.so` and run on ROCm0. HIP is therefore
  available as an external engine on this card.
- **Fresh HIP llama.cpp server benchmark (build/bin, same prompts/options).** Ordinary HIP:
  medium170 prompt eval 740.52 ms / 229.57 t/s, decode 8520.89 ms / 64 tokens / 7.39 t/s;
  long620 prompt eval 1642.71 ms / 377.42 t/s, decode 8537.72 ms / 64 tokens / 7.38 t/s.
  HIP MTP width5 (`--spec-draft-n-max 4`): medium170 prompt eval 768.64 ms / 221.17 t/s,
  generation 3613.57 ms / 64 tokens / 17.43 t/s, 45/71 accepted mean len 3.50; long620 prompt
  eval 1632.44 ms / 379.80 t/s, generation 3603.28 ms / 64 tokens / 17.48 t/s, 45/69 accepted
  mean len 3.50. Existing HIP width4 logs: medium prompt eval 220.12 t/s / generation 16.96 t/s,
  long prompt eval 345.89 t/s / generation 15.41 t/s.
- **Citron comparison.** Current Citron ordinary: medium prompt eval 241.7–242.2 t/s / decode
  7.417–7.456 t/s; long prompt eval 359.5–360.5 t/s / decode 7.421–7.424 t/s. Current Citron
  MTP width5: medium prompt eval 224.5–225.4 t/s / generation 18.01–18.13 t/s; long prompt eval
  351.1–353.8 t/s / generation 16.00/15.46 t/s. HIP beats Citron on long prompt prefill
  (ordinary 377.42 vs 359.5–360.5; MTP 379.80 vs 351.1–353.8, ~4.7–8%) and long MTP generation
  (17.48 vs 16.00/15.46, ~9–15%). Citron beats HIP on ordinary decode (7.42 vs 7.38), ordinary
  medium prompt eval (241.7–242.2 vs 229.57), medium MTP prompt eval (224.5–225.4 vs 221.17),
  and medium MTP generation (18.01–18.13 vs 17.43). HIP MTP width5 beats HIP width4 on both
  prompts (17.43/17.48 vs 16.96/15.41).
- **Feasibility assessment.** HIP runtime and HIPCC work, but Citron's compute engine is
  Vulkan-specific: `src/compute.c` and `ext/citron/compute.c` manage Vulkan pipelines, descriptor
  sets, push constants, command buffers, shared buffers, workspace, host mapping, KV transfers,
  timestamps, and chain scheduling; all 55 `.comp` kernels are GLSL/SPIR-V compiled with glslc
  and rely on RADV fragment layout, subgroup/wave semantics, and cooperative-matrix paths.
  Adopting HIP would require a new native HIP runtime and porting the full kernel set to HIP
  C++ kernels, plus reworking graph scheduling/prompt cache/verifier/MTP/DFlash2/workspace
  paths. Mixing HIP for selected matrix kernels with Vulkan buffers would require host staging
  or external-memory synchronization and is not an incremental performance path. HIP llama.cpp
  itself is feasible as an external engine; integrating HIP into Citron is not feasible without
  a full backend rewrite. Since HIP only wins on long prompt/MTP long generation and Citron
  already wins ordinary decode/medium prompts, a wholesale HIP switch would regress other paths
  and lose Citron's custom Vulkan optimizations. No HIP backend implementation was made.
- **Practical recommendation.** For long prompts/MTP long generation, use HIP llama.cpp
  (`build/bin`) directly as the external engine if its long-prompt advantage matters; for
  ordinary decode and medium prompts, Citron remains faster. A future full HIP backend port is
  a separate major project, not an incremental optimization.

### 11.17 Qwen4 Strix Halo prefill-batch heuristic and ordinary head-lane fix (Strix Halo)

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
