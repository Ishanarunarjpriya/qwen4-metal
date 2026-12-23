## Fused gate/up in the `MM2_CORE` layout, engram in three passes (2026-12-23): prompt GPU time -3-5%

`MM_GU2_CORE`: a threadgroup does 32 rows of gate and the same 32 rows of up, one half per simdgroup pair, so each
simdgroup keeps 8 accumulators like a plain product (16 is what spilled in the first port), and 8 KB of threadgroup
memory. One threadgroup per 32 rows (`g_gu_rows` in metal.m). `Q4M_OLD_GU=1` keeps `MM_GU_CORE`.
- Alone (`Q4M_MMTEST_T=256 mmtest`, new `gu` lines: checked against the CPU): mostly 2.6-3.0 -> 3.0-3.5 TFLOP/s.
- 2048 tokens, 3 alternating pairs: part E 0.64 -> 0.58-0.59 ms a token, GPU 5.26-5.28 -> 5.12-5.14 s.
- 4096 tokens, 2 pairs (with the engram change): GPU 10.84/11.08 -> 10.56/10.54 s, wall 12.47/12.60 -> 11.71/11.92 s
  (325-329 -> 344-350 tok/s). Expert loading varies between runs, so trust the GPU numbers more than the wall ones.

`ple_scale_b`, `ple_conv_b`, `ple_hist_b` replace `ple_apply_b` (4 threadgroups, token by token): rms scales, then
the conv for every token and channel, then the history and the rollback snapshots. `Q4M_OLD_PLE=1` for the old one.
- Part p now holds only this step (the products before it are booked to o): 0.01 -> under 0.005 ms a prompt token;
  passes of 1-6 rows 0.04-0.09 -> 0.02 ms (of 30-60). No visible effect on speed.
- Engram history dumped after each prompt chunk and rollback of a 34-check `dftest`: equal to the old kernel's within
  7e-7 (two runs of the old one: 4e-7; one record in each comparison had no counterpart, a check kept other rows).
- `dftest` on df_code: drafted text identical, but plain decoding now takes another word at token 20, a tie
  (18211 against 6326, gap 0.002 of 17.2). So "same tokens as plain" fails there at 20 instead of 58.

## One-token GDN step on `gdn_step_r` (2026-12-22): 1.17 -> 0.78 ms a token

`enc_gdn` ran `gdn_step`, which reads and writes the state twice a token (2 MB a layer, 30 layers). It now runs the
many-token kernel `gdn_step_r` with T = 1 (S == 128; `Q4M_OLD_GDN=1` for the old one, as in the many-token path).
`Q4M_PROF=1 Q4M_NOSTOP_TIMING=1 gpugen`, 4 alternating pairs: part S 1.15-1.18 -> 0.77-0.80 ms. That is under 1% of a
token (~46-50 ms), below the run-to-run noise of whole-reply speed. Same text over 60 tokens; `gpucheck` and
`batchcheck` pass. Checks of 2 or more rows already used `gdn_step_r`, so with drafting on the gain is smaller still.

## Server memory: sized to what is free, then locked (2026-12-22)

The server used the same budget (11.3 GB) however full the Mac was, and between requests macOS compressed or swapped
~8 GB of it (14.6 GB of swap with other apps open). `serve` only; other commands and an explicit `Q4M_BUDGET_GB` /
`Q4M_CACHE_GB` keep their sizing (an explicit budget is still locked).
- **Sizing** (`cmd_serve`): total = min(11.3 GB, available - `GPU_MEM_RESERVE_GB` (1)), at least `SERVE_MIN_GB` (7.5).
  Available (`gpu_mem_available_gb`) = free + file-backed + purgeable pages. Read by sysctl: `host_statistics64` gave
  old numbers when asked often. The installed job sets `Q4M_BUDGET_GB=9.96` (11.4 GB in all, the owner's choice), so
  there the sizing is off and only the lock looks at free memory. `Q4M_HOLD_GB=n` leaves n GB more to other apps; `./q4m budget` prints it.
- **Locking** (`gpu_lock_start`, `Q4M_LOCK=0` off): `mlock` of the dense weights and the expert cache on a background
  queue, 256 MB at a time, only while 1 GB stays available. Unlocked at critical memory pressure, or at a warning while
  no request runs; a later request locks again when pressure is normal and there is room. `Q4M_LOCK_TEST=1` makes
  SIGUSR1 / SIGUSR2 stand in for a warning / critical pressure.
- macOS refuses new locks past `vm.global_user_wire_limit` (14.7 GB here), counting what the GPU wires while it works.
Tested on port 8099, 10.3 GB available: 2686 slots, 6.35 GB locked, swap unchanged through load and replies; the fake
warning and critical pressure unlocked it (the reply in progress finished), the next request locked it again. With
3.7 GB available (`Q4M_HOLD_GB=5`): 1668 slots, 2.14 of 4.55 GB locked, 18.5 tok/s against 23.5. Replies identical to
the build before. Not tested: real memory pressure from macOS.

## Short prompts load only the experts they probably need (2026-12-22): 128-512 tokens 17-31% less time

A chunk of T >= 64 loaded all 256 experts of every layer, so a short prompt (a tool result) cost about as much as
a 1024-token one. `Q4M_PPTIME=1` now prints the experts used a layer: 131 at 128 tokens, 153 at 256, 176 at 512,
193 at 1024. For 64 <= T <= `Q4M_GUESS_T` (default 512, 0 = off) `guess_experts` (gpu.c) applies the next layer's
router to this layer's FFN input, takes the top `Q4M_GUESS_K` (8) a row and loads only those while the GPU works;
`b_route` loads the ones it missed (~1,000-1,130 of 5,200-7,000 used cold). Layer 0 is loaded after routing.
8.5 GB budget, means of 3 alternating cold runs (one process each):

    tokens   all 256   guessed
    128      2.99 s    2.13 s
    256      3.13 s    2.17 s
    512      3.28 s    2.73 s
    1024     3.58 s    3.71 s   (so the limit is 512)

- After 4096 tokens of context (2 runs each): 150 tokens 1.86 -> 1.25 s; 400 tokens 2.23/3.47 -> 2.36/1.72 s (noisy);
  850 tokens 2.76 -> 2.92 s.
- Top 12 a row: fewer late loads (~650) but slower than 8 at 256 and 512 tokens.
- 80 tokens generated after 150- and 400-token prompts: same text, 5-8% fewer cache misses. `batchcheck` as before.
- `ensure_plan` in MRU mode first marks the wanted experts that are resident, so a miss cannot evict one of them.
  4096 tokens: no difference beyond noise.
- `MM2_CORE` against `Q4M_OLD_MM=1` at 1024 tokens, 5 runs each: GPU 2.58 against 2.78 s, wall 3.67 against 3.58 s
  (runs overlap): no gain there, the wall time is set by expert loading.

## Prompt kernel in llama.cpp's layout (2026-12-20): prompt GPU time -7%, same output

Clean measurement first (server and Open WebUI stopped; with them running the numbers were 5x off): a 4096-token
prompt of real text (`tokenize` of HANDOFF.md, `Q4M_PP_FILE`) took 12.7 s, of it 11.7 s GPU work and 7.6 s
expert loading that runs alongside it. So prompt reading is GPU-bound past the first chunk, and reading each
expert once per prompt (layer by layer instead of chunk by chunk) would save ~1 s at most: not done.
The matmul tiles ran at 2.4-3.1 TFLOP/s; llama.cpp's `kernel_mul_mm` reaches 3.2-3.9 on this M3 Pro
(`test-backend-ops perf -o MUL_MAT -b MTL0`, built out of tree). `MM2_CORE` (kernels.metal) takes its layout:
each 8x8 block of the weight and input tiles stored whole in threadgroup memory, and the 16 weights of a thread
decoded into registers before the barrier (the `deq16_*` helpers now write registers; the old threadgroup versions
wrap them). Used by `mm_*`, `mmid_*`, `mmidt_*` for quantized weights; `Q4M_OLD_MM=1` keeps `MM_CORE`.
- Inputs as half, as llama.cpp does: 3.2-3.6 TFLOP/s, but `batchcheck` went from 4e-3 to 0.09-0.17 (dense products;
  expert products alone were fine, 6e-3). Inputs stay f32 (`MM2_XD`/`MM2_XI`, compile options).
- With f32 inputs per stage (ms per prompt token): GDN projections 0.52 -> 0.44, expert down 0.33 -> 0.28, hc mixers
  0.39 -> 0.33, GDN 0.21 -> 0.17. The fused expert gate/up was slower in this layout (0.86 with half inputs, 3.60
  with f32: register spill), so it stays on `MM_GU_CORE` (0.63); gate and up apart on `MM2_CORE` gave 0.58, ~1%
  overall, not taken.
- Result, alternating runs: GPU 11.30 -> 10.52 s for 4096 tokens (322-326 -> 335-354 tok/s), 2.68 -> 2.48 s for
  1024 (wall there is set by the first chunk's expert loading). `batchcheck` 3.7-4.3e-3 as before, `mmtest` all ok,
  decoding the same tokens.
(The fused gate/up kernel was redone on 2026-12-23, above.) f32 inputs keep the tiles at ~2.6-3.4 TFLOP/s.

## DFlash2 block drafts and matrix-unit few-token kernels (2026-12-19/20): drafting now beats plain

**DFlash2** (`src/dflash.c`, `Q4M_DFLASH=1` or a draft path; off by default, on in the installed launchd job):
Splash's block draft, `~/Models/qwen4-dflash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (229 MB, 5 layers, blocks of 8 =
7 drafts). It reads taps of the trunk's layers 20/24/28/32/36 (`hc_mixed`) into a 2047-cell sliding context and
scores its drafts with the target's own output matrix (`gpu_lm_rows`); a small selector on the CPU picks each
draft from the top candidates. In the server it replaces the MTP layer; copy drafting still runs first when its
first token agrees. The kept rows' taps are copied before `gpu_verify_keep`, since a keep past `rs_rows`
(`Q4M_DF_KEEP_ROWS`, default 5, ~83 MB a row) reads rows again and overwrites them. The draft's context follows the
prompt cache: what a new prompt shares with the last sequence stays (`dflash_truncate`).

**Cost budget** (`src/spec_budget.c`, `build/test_budget`): learns check cost = a + b x rows and the chance a draft
is kept (from the selector's confidence), and checks a draft only while it pays. `Q4M_DF_ROWS=n` fixes the rows.
Exploration alternates full and single-row checks; the fitted base cost is floored at 10 ms (a negative base made it
stop drafting).

**Why drafting lost on this Mac, and the fixes.** Each extra check row costs 12-25 ms. Profiled with
`Q4M_PROF=1 Q4M_NOSTOP_TIMING=1 ./q4m tbench` (every token its own 8 experts): per row ~4.7 ms is routed experts
(~570 MB of new expert weights a row, already at ~110 GB/s, so a better expert kernel cannot win), ~1.8 ms attention,
~0.6 ms hc mixers. And the few-token kernels (`mvn_*`) were compute-bound: the 417 MB vocabulary matrix took 4.0 ms
for 1 row and 12.5 ms for 8 (`./q4m mvbench MODEL TENSOR` times one matrix at 1-8 rows). Fixes, all on the 8x8
matrix units:
- `mvm_*` (dense products of 3-8 tokens, >= 1024 output rows; `Q4M_MVM=0` off, `Q4M_MVM=n` smallest token count):
  each weight decoded once into threadgroup memory, then multiplied for all tokens. 8 rows: vocabulary 12.5 -> 5.8 ms,
  draft FFN down 0.47 -> 0.15 ms. Below 1024 output rows (hc mixers: 8192 inputs, few outputs) it was slower, one
  threadgroup per 32 rows. Tried and slower: 16 rows a simdgroup, k steps of 64 or 256, 4 or 8 rows a lane in `mvn`.
- `attn_bm` now splits cells over threadgroups too (partials for `attn_merge`), so checks use it instead of
  `attn_b`: attention for 8 rows 14.8 -> 3.6 ms, 4 rows 6.1 -> 1.8 ms. `Q4M_OLD_SPLIT_ATTN=1` keeps `attn_b`.
- the draft's attention (`df_attn_m` + `df_attn_merge`): the block's 8 rows are the matrix rows, 16 splits of the
  cells per head. Draft layers 10.4 -> 5.1 ms. `Q4M_DF_OLD_ATTN=1` keeps `df_attn`. `Q4M_DF_CHECK=1` (GPU draft vs
  the CPU draft): 0.008-0.017 on values of 60-74, the same as before.
- the draft scores only tokens [0, 65536) while the request's text keeps to them (no more than 3% of its text tokens
  above; `dflash_lang_note`), else the whole vocabulary. English prose and code kept exactly as many drafts at 65536
  as with the whole vocabulary; at 32768 fewer. Most Chinese/Japanese and ~25% of Spanish tokens are above 65536, and
  those requests switch to the whole vocabulary with no loss. Vocabulary scores 6.2 -> 1.9 ms. `Q4M_DF_VOCAB=N` sets
  the cut, 0 the whole vocabulary always.

A draft round went 29 -> 13 -> 8-9 ms. Measured with `./q4m dftest "$M" "$D" tests/df_code.toks 1314 128`
(and `tests/df_prose.toks 58`), cost budget, `Q4M_BUDGET_GB=8.5`, alternating runs, same tokens as before every time
(all runs, MTP too, differ from plain decoding first at token 108: batched vs one-token rounding):

| | plain | DFlash2 |
|---|---|---|
| before the matrix-unit kernels | 19.6-20.7 | 20.0-21.0 |
| with `mvm`, split `attn_bm`, `df_attn_m` | 19.5-21.8 | 24.4-24.8 |
| plus the short vocabulary (code / prose) | 17.8-24.2 | 23.2-25.7 / 25.4-28.1 |

The last row was taken under swap (5-6 GB used), so plain itself moved 17.8-24.2; per run DFlash2 was 1.15-1.58x
plain. MTP drafting (`specbench ... 128 2`) also gained from the check kernels: 24.1 -> 26.0 tok/s.
`Q4M_DF_PROF=1` prints the draft's time by stage every 16 proposals.

Also measured and left off: SLRU expert cache (`Q4M_CACHE_POLICY=slru`) and a reader-thread pool (`Q4M_READERS=n`):
run-to-run noise was larger than either effect. Memory: with Open WebUI, the VM and other apps open (~8.5 GB) the
default 11.3 GB budget swaps; benchmarks here used `Q4M_BUDGET_GB=8.5`.

Selector top-k on the GPU (`topk_pass`, `gpu_lm_topk`; `Q4M_GPU_TOPK=1`, off): the same candidates as the CPU's
(`Q4M_TOPK_CHECK=1`: 0 of 4816 differ) but no faster, so the CPU stays the default. The scan of 65536 logits was
already ~0.1 ms; the selector's remaining 0.6-2 ms is scoring the 7 x 64 candidates against its tables, read from
the mapped model file (more on Spanish, whose candidates are high, rarely touched rows).

Left to do: the selector's candidate scoring (above); `mvm` reads at 50-75 GB/s against ~110 for the one-token
kernels; the hc mixers' small products still use `mvn`.

## Copy drafting (2026-12-16): code edits 22% faster, same output

When the last 4 tokens (`Q4M_LOOKUP_NGRAM`) appeared earlier in the sequence, what followed them there is drafted
(up to `Q4M_LOOKUP_MAX`, default 16; doubling after a draft kept whole, back to what was kept after a miss), but
only when the MTP layer's first guess is the draft's first token; otherwise the MTP drafts as before. Rows went from
8 to 24 (`GPU_VERIFY_ROWS`); `gpu_verify_keep` past the 3 kept row states goes back to row 2 and reads the kept rows
after it again. `Q4M_LOOKUP=0` turns it off. Served build (GSQ-RCO, `Q4M_KVQ8=1`), greedy, second (warm) run of two:

| reply | off | on |
|---|---|---|
| rewrite 130 lines of C with comments added (1561 tokens) | 54.4 s | 42.5 s |
| explain that code, quoting it (700) | 31.7 s | 29.2 s |
| 300-word story (450) | 16.8 s | 16.2 s |

All three replies byte-identical to off. Without the MTP-agreement check the explanation was 14% slower (long wrong
drafts). A 2-token match was faster still on code (38.3 s) but changed one story word (verify row counts change the
rounding at near-ties). Runs of the same request vary by up to 30% (the first run in a fresh server is slower).

## Q8_0 indexer keys (2026-12-15): +48 expert slots, same output

`idx_raw` (the sparse-attention indexer's raw keys, f16 [n_ctx][128] per attention layer) now uses the same
q8_0 blocks of 32 when `Q4M_KVQ8=1` (`idx_raw_row_bytes` in gpu.c, `raw_q8` in `idx_params`): 136 B a token
instead of 256 B. At 65536 context that is 184 MB -> 98 MB across the 11 attention layers, and `ctx_gb` frees
~86 MB (~48 expert slots). Only two kernels changed: `idx_prep_b` quantizes on write (simdgroup = one
32-block, as in `attn_prep_b`), `idx_pool_b` dequantizes when it means a completed block; the pooled keys the
scorer reads stay f32. Saved points copy rows by `raw_row`, so old f16 points are refused by the header and
rewrite themselves. Checks (`Q4M_KVQ8=1`): `longcheck ref_long` rel.err 0.229 against 0.231 with it off (the
indexer only bites past 2048 tokens, so short-context checks do not exercise it), next token and top-10 the
same both ways.

## Post-prompt LRU order reset (2026-12-15): 11-14% fewer decode cache misses

After a big prompt chunk (T >= 64) the expert cache is in MRU order and holds the last layers' experts; `last_use`
then says nothing about what the tokens after the prompt need. `cache_reorder` (at the end of `gpu_forward_batch`,
when a chunk had T >= 64; `Q4M_NO_LRU_RESET=1` turns it off) keeps the same slots and renumbers `last_use`: experts
that more tokens of the last big chunk routed stay longest, the rest keep their old order. `use_score` per slot is
set in `b_route` (cleared to 1 when a slot is reused). `longgen` now prints generation misses and ms/token, and
`Q4M_LG_TOK=1` prints misses and ms for each token. `Q4M_LAYER_LOG=1` on `gpugen` prints, per layer per token,
the CPU's event-wait time, routing time (including synchronous miss loads) and miss count, accumulated in
`gpu_stats.lay_*` during one-token passes.

16000 tokens of `ref_64k`, then 60 tokens, `Q4M_KVQ8=1`, two runs each (misses are identical run to run):
- default budget 11.3 GB (4837 slots): 1802 -> 1549 misses (-14%); 51.8/50.8 -> 52.7/49.2 ms/token (inside noise).
- `Q4M_BUDGET_GB=10.3` (4285 slots, closer to serve): 1933 -> 1711 misses (-11%); 62.1/54.5 -> 49.8/54.5 ms/token.
  Token 0 still misses 106-107 times: the layers it needs are not resident and no order can change that. Tokens
  1-11 have 5-10 fewer misses each; tokens 12-59 about 3 fewer.
Generated tokens are byte-identical. Checks passed: `gpucheck`, `batchcheck` 9.6e-02, `longcheck` 0.231.

## Q8_0 attention cache (2026-12-15): +391 expert slots, same output

`Q4M_KVQ8=1` stores K and V as q8_0 blocks of 32 values (half scale + 32 int8, 34 bytes: 1.0625 bytes a
value, was 2). In serve at 65536 context: attention cache 1.48 GB -> 0.78 GB; expert cache 3613 -> 4004 slots
(6.39 -> 7.08 GB, 34% -> 38% of all experts) at the same 10.3 GB budget. RSS 6.39 GB right after the first
request. The indexer's keys were f16 then; they are q8_0 now too (see the section above). Enabled in `local.q4m.server.plist`.

Checks with `Q4M_KVQ8=1` (without it, everything is as before):
- `gpucheck`: matches the CPU reference, worst rel.err 3.8e-04. `forward.c` rounds the cache the same way when
  the variable is set (`kv_q8_round`, also the half the GPU's tiles store), or the CPU would differ by 2e-3.
- `gpugen` 50 tokens: byte-identical to the f16 cache. `longcheck` 3000 tokens: the same numbers as f16
  (rel.err 0.231, next ` S`, top-10 7/10).
- `batchcheck`: every next token is the same, but the 1+63 split reads 1.2e-01 against the 0.1 bound (f16:
  9.6e-02; the other two splits 8.4e-02 and 8.8e-02). That gap is the known one-token vs many-token rounding
  difference; the extra q8 noise on the cache pushes it over the line. Same with `Q4M_OLD_ATTN=1`.

Speed: inside noise at short context (`gpugen` 60 tokens 41.7 ms/token against 38.5-42.9 for f16; `ppbench`
2048 6.25 s against 6.29 s). The gain is the cache size. Saved prompt snapshots copy rows with `kv_row_bytes`,
so they are q8 too: a point's KV copy and its disk file are half the size (a 16k point ~190 MB instead of
~380 MB), so more points fit in the 768 MB prompt cache. Old f16 saved prompt snapshots are refused by their
header (`kv_row` changed) and are rewritten on use. Files: `kernels.metal` (`attn_prep_b`, `attn_b`, `attn_bm`),
`gpu.c` (`g_kvq8`, `kv_row_bytes`), `forward.c` (`kv_q8_round`).

## Ideas from `m4-prefill-engine` (2026-12-15): measured, none taken

Two ideas from that repo looked transferable. Both are inside noise on this model, so no code changed.

1. **Two command buffers in flight** (their dual ring buffer), to hide the per-buffer start stall.
   Warm cache, `Q4M_PROF=1 Q4M_PPTIME=1 ppbench 2048`: chunk 2 has `in mtl_end 2.76 s of which gpu 2.76 s` - no
   gap at all. The only gap is chunk 1 (`3.29 s` of which `2.64 s`), and it is waiting for expert loads (the run
   spent 4.14 s loading; the 8 GB cache cannot hold the 12.1 GB of experts). Committing the next buffer earlier
   cannot help: the next layer's experts can only be chosen after the CPU routes the current one.
2. **Barrier-free attention** (`simd_shuffle_down` instead of `threadgroup_barrier`). `Q4M_PROF` books attention
   at 0.06 ms per token in prefill, the same at pos 0 and after 8000 tokens of context (the QSA indexer caps the
   cells), against 2.9 ms per token of GPU time: about 2%. A/B on decode with `Q4M_SKIP=a` was 1.5 ms *slower*
   per token, i.e. inside noise.

Why the rest does not carry over: `simdgroup_matrix`, the fused gate+up SwiGLU (`kernels.metal:1278`) and
`F_NOCACHE` reading (`gpu.c:279`) are already here; a Q8_0 KV cache would save only about 0.5 GB (2 KV heads,
most layers are GDN linear attention); a 2D-swizzled expert layout needs a new 12.1 GB file and our first chunk
is disk-bound, not MMA-bound. Their numbers are 1B-8B dense models on synthetic weights, no MoE and no expert
loading.

## GSQ-RCO IQ3_XXS build now runs (2026-12-15): coherent, 7-9% faster prompt

`~/Models/qwen4-gsqrco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (expert cache 4982 slots x 1.77 MB
= 8.82 GB at the default budget) gives the same output as the unsloth build, with a faster prompt and faster
reading. Back-to-back, `Q4M_CACHE_GB=8 Q4M_PPTIME=1 ppbench 2048 2 100 200 300`, two rounds each:

| model | prompt 2048 tokens | tok/s | `gpugen` 60 tokens |
|---|---|---|---|
| unsloth UD-IQ3_XXS | 6.60 s, 6.81 s | 300-310 | 21.3, 22.5 tok/s |
| GSQ-RCO IQ3_XXS | 6.38 s, 6.20 s | 321-330 | 24.5, 24.9 tok/s |

Its output is still a little further from the CPU reference than the old build: `batchcheck` reports rel.err 9.6e-02
(old: 5.6e-02), but the next token is the same in every split. `gpucheck` matches the CPU on all 5 tokens (worst
rel.err 4.3e-04).

**The bug it had, for reference:** the GPU output was garbage from layer 1. `gpucheck` now captures the CPU's
stages (`hc_mixed_attn`, `attn_output`/`linear_attn_out`, `hc_mixed`, `ffn_out`, `l_last`) per layer, and that
named the PLE as the first wrong stage. `ple_apply` reads the engram conv weight as `device const half *`, but
this build stores `blk.1.ple_conv1d.weight` as bf16 (the old build: f16). Dense tensors need `up_f16`, not
`up_w`, when a kernel names their type. The stage captures stay: they run only when a capture is on.

**Now served (2026-12-15):** `~/Library/LaunchAgents/local.q4m.server.plist` points at this build, and
`~/.local/share/q4m/q4m` is the new binary (old binary saved as `/tmp/q4m.old-*`). launchd caches the plist,
so a change needs `launchctl bootout gui/$(id -u)/local.q4m.server` then `launchctl bootstrap gui/$(id -u)
~/Library/LaunchAgents/local.q4m.server.plist`; `kickstart -k` alone keeps the old arguments. The second shard
is the n-gram file, symlinked as `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf -> ngram/...Q8_0.gguf`.
Checked end to end: `/v1/chat/completions` answers "Paris.", RSS 5.85 GB right after the first request.

## Expert loading (2026-12-13): already at the disk limit, nothing gained

Prompt time is now split by `Q4M_PPTIME=1`, which prints, per chunk, the CPU encode time and the time inside
`mtl_end` versus the GPU's own busy time. For `ppbench` 2048 with `Q4M_CACHE_GB=8` (warm machine):

    chunk 1024: wall 3.80 s, inputs 0.01 s, encode 0.00 s, waiting for loads 0.27 s, routing+loads 0.08 s,
                in mtl_end 3.38 s of which gpu 2.69 s
    chunk 1024: wall 3.03 s, ... in mtl_end 2.82 s of which gpu 2.81 s
    prompt: 2048 tokens in 6.82 s = 300 tok/s | GPU 5.51 s, loading experts 4.47 s

What this says:
- The first chunk is disk-bound: it reads nearly every expert of every layer (~18.6 GB) at about 4.2 GB/s, which
  is the SSD's speed. Chunk two hits the cache and is GPU-bound. Wall time is already about max(disk, GPU).
- The guess-ahead load is already one layer ahead of the GPU; the CPU waits for it for only 0.06-0.27 s.
- Tried and reverted: a fixed pool of 4 and of 8 reader threads instead of one task per expert part, to keep the
  Metal driver thread free. Reading got slower (5.60 s and 4.58 s against 4.47 s) and the prompt got slower
  (7.97 s and 7.64 s against 6.82 s). More readers reach the disk's speed sooner.
- Left: each command buffer starts about 17 ms late while experts load (0.7 s per 2048 tokens, visible as
  `in mtl_end` minus `gpu`). Removing it needs two command buffers in flight, so the CPU encodes layer il+1
  while the GPU runs layer il. That is a real change, not a tuning knob.
- **Where that 17 ms really goes (2026-12-13, measured per layer).** It is not driver or commit latency: an
  empty command buffer round trip is 0.11 ms, and in the second chunk each layer's `mtl_end` wall time is its GPU
  time to within ~1 ms. Nearly all of it is in the *first* chunk, and it is the GPU waiting for expert loads from
  the SSD while the loader catches up - e.g. layer 1 of chunk 1: `mtl_end` wall 913 ms against 122 ms of GPU
  time, while layers 2-5 are wall ~= GPU. So the pauses are the disk limit again, and GPU-side routing (the
  "two command buffers" idea) would only save the CPU routing itself, ~2.5 ms a layer (~0.1 s a chunk).

# Handoff: qwen4-metal

Paste everything below the line into another coding agent (for example freebuff), started in the `qwen4-metal` folder.

---

You are continuing work on **qwen4-metal**, a custom inference engine written in C, Objective-C and Metal. It runs exactly one model, **Qwen4-35B-A3B** (GGUF, quant `UD-IQ3_XXS`), on one Mac: an M3 Pro with 18 GB of memory. The goal is to run it locally faster than llama.cpp and connect it to opencode.

## Where the work stopped (2026-12-12)
Everything works and every check passes. Draft-and-check decoding (MTP) is fixed and correct: with greedy sampling it
gives exactly the same tokens as plain decoding (`specbench` and the server, including stop strings and length cuts
inside a burst of drafts). It is about 25% faster on code (18.4 → ~23 tok/s) but not faster on prose, so it stays
opt-in: `Q4M_SPEC=1 ./q4m serve ...` (worth it for opencode). See item 7 for what was wrong and what is next.

## Tile tuning tried (2026-12-13): no gain, reverted
Two changes to the dense/expert matmul tile were built, measured and reverted. The tree is back to the 64-row x
32-token tile.
- **128 rows x 32 tokens** per threadgroup (256 threads) for `mm_*`, `mmid_*`, `mmidt_*`: halves the token-input
  reads per weight row. `Q4M_PROF` parts: `E` 0.52-0.53, `D` 0.27-0.28 ms/token against 0.52-0.55 / 0.28-0.29
  before. Inside the noise, so reverted. `mmtest` and `batchcheck` passed with it.
- **64 rows x 64 tokens** (128 threads, `mmw_*` kernel) for dense products when `n_tok >= 64`: `Q` (the GDN qkv
  projections) went from 0.56 to 0.51 ms/token, but total GPU time went from about 5.3 s to about 6.0 s for a 2048
  token prompt. The larger threadgroup (14.3 KB) costs occupancy. Reverted.
- Note for whoever measures next: `GPU executing` drifted from 5.24 s to 6.2 s over one session of repeated
  `ppbench` runs on the same binary, so compare per-part `Q4M_PROF` numbers from back-to-back runs, and repeat the
  first measurement at the end to see the drift.

## Ground rules
- Never ask for, or use, the user's admin password. Never use sudo or change system settings (for example `iogpu.wired_limit_mb`).
- Keep total memory under **11.4 GB** (the user's limit; it was 9.6 GB until 2026-12-12, then 11 GB, then 11.3 GB on 2026-12-13). The default budget is now `ram - 8.05` GB (11.3 GB on this Mac), and `serve` takes the prompt cache (0.75 GB) and the draft states (0.25 GB) out of it, so the expert cache gets about 6.45 GB at 65536 context. Override with `Q4M_BUDGET_GB` or `Q4M_CACHE_GB`. For each GB the context shrinks (65536 → 32768 frees 0.88 GB), the expert cache grows by the same amount.
- Every change must keep the checks below passing. If a number gets worse, say so plainly.
- `../llama.cpp` is a **read-only reference** (already built, CPU+Metal). Read it to match the model's math exactly; do not modify it.
- In zsh, `$VAR` does not split into words. Pass token lists with `$(cat file)` or `${=VAR}`, never a plain `$VAR`. A benchmark was once wrong because of this.

## Model location
```bash
M=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ3_XXS/*00001-of-00002.gguf)
```
There are two shards: 17.2 GB of main weights and 11.5 GB of engram table. The second shard is found automatically.

## Build
```bash
make q4m
```
Shaders are compiled at runtime from source embedded in the binary, because the Xcode Metal toolchain is not installed: `build/kernels_src.h` is generated from `src/kernels.metal` and `src/quant_tables.h`. A shader compile error appears when the program starts, not during `make`.

## Architecture (see ARCHITECTURE.md)
- `src/gguf.c` GGUF reader (mmap). `src/quant.c` CPU dequantizers, bit-exact with ggml (`make test`).
- `src/model.c` loads hyperparameters and weight pointers, including the sparse-attention indexer.
- `src/forward.c` CPU reference forward pass (slow, ~1.4 tok/s; used only to check the GPU).
- `src/metal.m` Metal wrapper:
  - matvec and matmul for 10 quant types, plus batched-by-expert variants
  - concurrent dispatch with barriers (`mtl_group_begin/end`)
  - shared-event pauses inside one command buffer
- `src/kernels.metal` all GPU kernels. One-token kernels are first; the many-token `*_b` kernels, the matmul (`mm_*`, `mmid_*`) and the QSA indexer kernels are later in the file.
- `src/gpu.c` the engine:
  - dense weights live in one GPU buffer (2.23 GB)
  - routed experts go in an LRU slot cache (1.70 MB per slot), filled with `pread` on `F_NOCACHE` file descriptors
  - `gpu_forward` = one token (one command buffer; the GPU pauses after each layer's router while the CPU picks the top-8 experts and loads misses)
  - `gpu_forward_batch` = many tokens in chunks of 1024 (`Q4M_TMAX` changes it; 512 needs 0.26 GB of activations, 1024 needs 0.51 GB, and a bigger chunk gives each expert more tokens to serve, so less weight loading per token). Experts are grouped by expert, and the whole next layer's experts are loaded in the background while the GPU works; MRU eviction is used while reading a prompt.
- Model details: 40 layers, plus 1 MTP layer (not yet used). Every 4th layer (3, 7, …) is full attention with QSA sparse attention; the rest are GDN linear attention. MoE has 256 experts, top 8, plus a shared expert. Hyper-connections hc=4. Engram (PLE) at layer 1.
- QSA (matches llama.cpp `src/models/qwen4exp.cpp` build_qsa_sel):
  - blocks of 4 cells; each block's pooled key = mean of the raw indexer keys → RMSNorm → RoPE at the block's first position
  - score = Σ over 4 heads of relu(q·k) / sqrt(128)
  - each token attends to its top 512 complete visible blocks plus its incomplete tail block; below 2,048 tokens that is every cell
- The attention cache (KV) is f16, or q8_0 blocks with `Q4M_KVQ8=1` (serve sets it). Single-token attention is split across 32 threadgroups and merged (`attn_merge`).
- `src/json.c` a small JSON reader/writer with a string buffer. Objects keep their key order, and numbers come
  out the way llama.cpp and Python write them (`1.5`, `1000.0`, `1.5e-07`, wrapping int64), which the template
  check compares byte for byte.
- `src/chat.c` the chat template: `chat_render(messages, tools, effort, gen_prompt, &len)` and
  `chat_parse_tool_calls` for the reply side. `chat_effort(req)` reads `reasoning_effort` (top level or in
  `chat_template_kwargs`) and `enable_thinking`.
- `src/server.c` the OpenAI-compatible HTTP server: `/v1/chat/completions` with SSE streaming, reasoning deltas
  and tool calls, `/v1/models`, `/health`, `/apply-template` (the rendered prompt). `Q4M_DEBUG_GEN=1` prints
  every sampled token and the raw reply.
- `src/tokenizer.c` text → token ids, done and token-exact with llama.cpp: `tok_create`, `tok_encode(t, text, len, parse_special, out, cap)`, `tok_find`. It ports llama.cpp's qwen4 rules: control tokens are cut out first (longest first), then llama.cpp's `unicode_regex_split_custom_qwen35` word split, GPT-2 byte encoding, whole-word lookup (`ignore_merges`), else BPE by merge rank. The Unicode category table `src/unicode_flags.h` is copied from llama.cpp's `unicode-data.cpp`. Decoding is `model_token_text`. `./q4m tokenize "$M" file [out]` prints the ids.

## Checks (run after every change)
```bash
./q4m mvtest "$M"                          # matvec kernels vs CPU: "all kernels match"
./q4m mmtest "$M"                          # matmul kernels vs CPU: "all matrix-matrix kernels match"
Q4M_MMTEST_T=4 ./q4m mmtest "$M"           # the same for the few-token kernels (mvn_*, 8 tokens or fewer)
./q4m gpucheck "$M" ref                    # GPU vs CPU reference, 5 tokens: "GPU matches the CPU reference"
./q4m batchcheck "$M" $(cat ref/tokens.txt) # many-token path vs one-at-a-time: "batch path matches"
./q4m longcheck "$M" ref_long              # 3,000-token prompt vs llama.cpp: rel.err ~0.08, next token ' S', top-10 10/10
./tests/tokcheck.sh                        # tokenizer vs llama.cpp on 9 files (code, unicode soup, invalid UTF-8, random bytes, specials)
./tests/tplcheck.sh "$M"                    # chat template vs llama.cpp on 14 requests (tools, unicode, numbers, thinking)
```
`ref/` holds llama.cpp tensor dumps for "The capital of France is" (next token " Paris"). `ref_long/` holds llama.cpp's logits for a 3,000-token prompt. With dense attention forced (`Q4M_DENSE_ATTN=1`; it was `Q4M_DENSE`, which clashed with the smaller-weights switch and left `serve` on dense attention until 2026-12-12), the error rises to 0.156 and the top-10 overlap drops to 8/10; that is how we know sparse attention is right. `build/long_ref` regenerates references, for example `./build/long_ref "$M" text.txt 3000 outdir`. Add a 5th argument to only tokenize.

## Benchmarks
```bash
./q4m gpugen "$M" 300 $(cat ref/tokens.txt)          # short-context generation: ~20 tok/s
./q4m longgen "$M" ref_64k/tokens.txt 16000 40       # prompt reading + generation at 16k context
./q4m longgen "$M" ref_64k/tokens.txt 64000 60       # same at 64k
./q4m tbench "$M" toks.txt 1000 12                   # trunk time for 1..8 tokens per pass (GPU, expert loading)
./q4m specbench "$M" toks.txt 1000 160 3             # plain vs draft-and-check (3 drafts): speed, same tokens?
./q4m mtptest "$M" toks.txt 1000 80                  # how often drafts 1, 2, 3 match the trunk
```
`toks.txt` is a token file: render a request with `./q4m template "$M" req.json > p.txt`, then
`./q4m tokenize "$M" p.txt toks.txt`. Timings swing by up to ±50% from run to run when memory is tight (each token
reads engram rows from the 11.5 GB memory-mapped table; when those pages are not cached they come from the SSD), so
compare several alternating runs. Quit apps that run in the background first.
Baseline: llama.cpp on this Mac runs out of GPU memory fully on the GPU. Its best setting (`--n-cpu-moe 24`) gives 5.7 tok/s generation and 8–21 tok/s prompt reading.

Current numbers:
- generation ~20 tok/s at short context
- prompt reading ~200 tok/s on real text (`./q4m ppbench "$M" 2048 4 100 200 300 400` → 205 tok/s; it was 174 with the old 512-token tile)
- the GPU is now the limit of prompt reading: 4.4 ms per token, ~1.5 TFLOP/s. Two tries at the matmul tile went slower and were reverted: 64 values of k per pass (142 tok/s, layout change cost more than the extra dequant lanes gained) and a padded shared-memory stride of 40 (191 tok/s). The next step there is a bigger change: half-precision MMA with float accumulate, or a 64x64 output tile
- at 64k context: prompt 64,000 tokens in 502 s (128 tok/s), generation 13.4 tok/s, peak memory 9.55 GB (expert cache auto-sized to 5.25 GB). Generation is slower than at short context mostly because the expert cache is smaller. The MRU order that prompt reading leaves behind was fixed on 2026-12-15 (see "Post-prompt LRU order reset" above): it gave 11-14% fewer generation misses at 16k, with a small speed gain.

## Serving
```bash
./q4m serve "$M" 8080 16384     # 127.0.0.1:8080, context 16384 tokens (the expert cache sizes itself to the 11 GB budget)
./q4m template "$M" tests/chat/04_tools.json   # the prompt a request renders to, then the token count on stderr
```
Open `http://127.0.0.1:8080/` in a browser for a small chat page (streaming, thinking toggle, stop button).
It is `web/index.html`, embedded in the binary at build time (`xxd -i` → `build/web_src.h`).

Prompt cache (`src/server.c` `pc_*`, `gpu_state_save_cells` / `gpu_state_restore_cells` in `src/gpu.c`): up to 32
saved points, each a snapshot of the recurrent state (GDN state, conv history, engram window; ~45 MB) plus the
attention cache and indexer keys of its cells. Points are saved at the end of the first system message (the tools
list, which every chat from one client shares), at the end of each prompt and at the end of each reply. A point
that extends another stores only the cells after its parent, so a new chat on a 7,500-token tools list costs ~50 MB,
not ~275 MB. A request continues from the longest saved point its prompt starts with. Eviction is least recently
used, only of points nothing else extends, once the total passes `Q4M_PROMPT_CACHE_MB` (default 768); `q4m serve`
takes that amount out of the 11 GB budget (the expert cache shrinks by it). The log line shows it all:
`q4m: 7489 prompt (7470 cached) + 36 tokens in 3.0 s ... [gpu 2.3 s, loading 0.9 s] [first token 0.8 s] [prompt cache 6 entries, 705 MB]`.
`Q4M_LOG_REQ=dir` saves every request body as `dir/req-NNN.json` (to see what a client sends).

Saved points on disk: the tools-list point (a point at the end of the first system message, ≥256 tokens, that
extends nothing) is also written to `~/.cache/q4m/prompts/<model fingerprint>-<token hash>.q4mp` (~290 MB for 7,470
tokens; `Q4M_PROMPT_DIR` moves it, `Q4M_PROMPT_DIR=off` turns it off). At startup the server loads this model's
files, most recent first, into at most half of the prompt cache. The six most recent files are kept; older ones
are deleted. Reading a file checks every buffer size against the running engine (`gpu_state_read`), so a file from
another model or build is skipped. Measured: after a restart a new Open WebUI chat's first token came in 2.0 s
(was ~65 s), with the same text as a cold run.

Why it matters for Open WebUI: it adds ~30 built-in tools (~7,500 tokens) to every chat and sends its own small
requests (title, follow-up suggestions) between turns. With one saved sequence those requests wiped it, and the
first token of every message took 60-80 s. Measured now (replaying Open WebUI's own requests, greedy, same text as a
cold run): same chat again 0.1 s, a new chat 0.8 s, a second turn 1.1 s, a new chat right after a restart 2.0 s.
Only the very first chat with a new tools list reads it whole (~65 s).
Open WebUI (a fuller chat UI, installed once with `uv`):
```bash
uv venv --python 3.12 ~/.openwebui
uv pip install --python ~/.openwebui/bin/python open-webui
OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=q4m-local \
  WEBUI_AUTH=False DATA_DIR=$HOME/.openwebui-data \
  ~/.openwebui/bin/open-webui serve --host 127.0.0.1 --port 3000
```
Then open `http://127.0.0.1:3000`; it lists `Qwen4-35B-A3B` from `/v1/models` and sends the chats to the engine.
It does not send `enable_thinking`, so the model thinks by default there.

opencode as a custom OpenAI-compatible provider (`~/.config/opencode/opencode.json`):
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "q4m": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "q4m",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": { "Qwen4-35B-A3B": { "name": "Qwen4-35B-A3B" } }
    }
  },
  "model": "q4m/Qwen4-35B-A3B"
}
```
Tool calls come back in OpenAI form (`finish_reason: "tool_calls"`, arguments as a JSON string). Thinking is on by
default; send `"chat_template_kwargs": {"enable_thinking": false}` or `"reasoning_effort": "off"` to turn it off.

## Where a token's time goes (2026-12-12, 11 GB budget, short context)
One token is ~43 ms (23.6 tok/s): ~29 ms GPU work, ~8 ms the 40 per-layer pauses, ~6 ms reading missing experts.

**The GPU work is limited by memory bandwidth, not by dispatches.** Measured, not guessed:
- `./q4m dispbench` reads memory at ~123 GB/s at best on this M3 Pro; a bare ordered dispatch costs ~2 µs
  (1,200 a token ≈ 2.5 ms), so fusing kernels can save little.
- The non-expert weights are stored at high precision (q6_K qkv, q8_0 attention, hc mixers and ssm_out, f32
  router, q6_K output head): ~2.7 GB is read per token, so ~22 ms is the floor at 123 GB/s.
- `Q4M_PROF=1 Q4M_NOSTOP_TIMING=1 ./q4m gpugen ...` books GPU time to each part (ms per token):
  GDN qkv 6.1, GDN rest 4.2, hc mixers 4.5, output head 4.0, routed+shared experts gate/up 3.7, down 2.3,
  attention layers 3.3, router 0.8. Nearly all of these run at 95–110 GB/s.
- `Q4M_SKIP=letters` (with Q4M_NOSTOP_TIMING) leaves parts out; timing only, wrong output.
- The q6_K, iq3_xxs and iq3_s one-token kernels now do 4 rows per simdgroup with the inputs in registers
  (MVR_KERNEL): alone, iq3_xxs went 65 → 98 GB/s, iq3_s 82 → 96, q6_K 89 → 109. In the model that saves only
  ~0.6 ms a token, within the noise. `Q4M_NO_MVR=1` switches back.

**Smaller dense weights (done 2026-12-12, on by default in `serve`).** `Q4M_DENSE=letters` re-quantizes dense
weights to iq4_nl as they are uploaded: 8 every q8_0, H/O/A/S/X q8_0 by group (hc mixers, ssm_out, attention,
shared expert, rest), 6 q6_K (GDN qkv, output head), b bf16/f16, r router f32 -> f16. `serve` uses `OAS6br`:
0.74 GB less per token. The CPU copy and the experts are untouched; the other commands use the file's weights
unless Q4M_DENSE is set. The converted buffer is saved to ~/.cache/q4m/dense-<hash>.bin (1.5 GB; 21 s to make,
0.2 s to read; Q4M_DENSE_CACHE=off skips it). Bump DENSE_FORMAT in gpu.c if the conversion changes.

Quality, `./q4m qcmp $M tokfile 400 out.lg [base.lg]` (perplexity, top-token agreement, KL vs a base run);
400 tokens of HANDOFF.md (prose) and of src/forward.c (code); a repeat of the base gives 99.7% / KL 0:
| Q4M_DENSE | saved | prose ppl (base 8.396) | code ppl (base 3.099) | top token same | KL |
| r, b      | 0.09 GB | 8.38–8.40 | 3.10–3.11 | 92–100% | ≤0.012 |
| 6         | 0.33 GB | 8.455 | 3.152 | 86–94% | 0.02–0.04 |
| O, A, S each | 0.06–0.14 GB | 8.31–8.51 | – | 90–91% | 0.02–0.03 |
| H (hc mixers) | 0.17 GB | **19.8 (broken)** | – | 67% | 0.85 |
| OAS6br    | 0.74 GB | 8.447 | 3.087 | 86–93% | 0.04–0.07 |
The hc mixers (4-stream residual mixing) must stay q8_0. Speed, gpugen 300 tokens, alternating runs:
21.0 tok/s with the file's weights, 25.1 with OAS6br (+20%; part of it is the larger expert cache).

**The per-layer pauses (looked at 2026-12-12).** `./q4m pingbench` times a GPU -> CPU -> GPU round trip
through the shared event: 50 µs to 2 ms, typically 100–200 µs, so the 40 pauses cost ~6–8 ms a token. Findings:
- Signalling through a flag in shared memory does not work: inside a running command buffer the GPU never sees
  the CPU's write (pingbench shows it). So the pause can only be an event wait.
- A pause cannot be skipped from the GPU: waits are fixed when the work is queued, and a GPU-side "abort and
  redo on a miss" would waste more dispatch time than the pauses cost (misses hit most tokens).
- Done: the shared expert now runs inside the pause (mtl_signal / mtl_wait halves; Q4M_NO_OVERLAP=1 for the
  old order). Exact; measured 26.4 vs 26.0 tok/s, within noise.
- Q4M_EVWAIT=block (Metal blocks the thread instead of polling) was no better.
**Drafting is on by default in `serve` (2026-12-12).** Q4M_SPEC=0 turns it off; Q4M_DRAFT (default 2) drafts at
most, Q4M_DRAFT_P (default 0.8) is how sure the MTP layer must be to add a draft. specbench, same conditions,
200 tokens: prose 29.1 -> 31.7 tok/s, code 25.3 -> 28.7 (3 drafts or a lower bar cost more than they gained).
  Re-swept 2026-12-15 (`specbench`, code text, 1000 prompt + 160 tokens): at the default budget draft 2 @ p=0.8
  gives 30.9 tok/s against 26.6 for draft 1 and ~24 plain, drafts kept 83/84; thresholds 0.6 and 0.8 never bind
  on code (identical rounds and misses — the MTP layer is essentially always above 0.8 there). At a deliberately
  small 4 GB cache the order inverts (draft 1: 24.4, draft 2: 21.6) because check batches multiply misses
  (55 -> 122 -> 159 a round for drafts 1/2/3), so tune at the cache size serve actually runs.
What made checking drafts cheap enough:
- Few-token passes (T <= 8, GPU_EVBATCH_MAX) are queued in one command buffer with event pauses
  (forward_chunk_ev), sized for T*8 experts; unused entries have cnt 0 and return at once. Q4M_NO_EVBATCH=1 for
  the old one-command-buffer-per-layer path.
- Experts that serve one token use the one-token kernel body inside mvnid (MVR_BODY_R).
- The few-token kernels (MVN_BODY) do MVNR_ROWS=2 rows per slot with decoded weights kept as f16: inputs read once
  for both rows. f32 there was much slower (registers). This costs ~2e-4 relative error (mmtest tolerance is 1e-3
  for T <= 8), so with drafting a reply can differ from plain decoding in wording after a few dozen tokens.
- Profile a few-token pass: `Q4M_PROF=1 Q4M_NOSTOP_TIMING=1 ./q4m tbench $M tokfile 30 10` (made-up routing).
  A 4-token pass is ~57 ms (no pauses) vs ~29 for one token; half of the difference is the extra experts.
**Prompt reading (2026-12-12): 137 -> ~200 tok/s** (2,000 tokens of src/forward.c, `ppbench`; Q4M_PPTIME=1 prints
each chunk's CPU side, Q4M_PROF=1 the GPU time by part):
- Engram rows are read in parallel (ple_rows_x): across tokens when staging a chunk, across the 16 rows for one
  token. Staging a 1,024-token chunk went 1.9 s -> 0.27 s; it also made generation ~8% faster.
- GDN step for many tokens keeps the state in registers (gdn_step_r, S == 128; Q4M_OLD_GDN=1 for gdn_step_b):
  0.81 -> 0.22 ms a token.
- Attention for many tokens on the 8x8 matrix units (attn_bm, head size 256, 8 query heads per KV head; Q4M_OLD_ATTN=1
  for attn_b): 0.85 -> 0.67 ms a token. Splitting the score sum into 4 chains did not help.
- Many-token product kernel (MM_CORE, 2026-12-12): 64 weight rows x 32 tokens per threadgroup, weights of the
  block-quantized types decoded into f16 tiles (f32, f16, bf16 weights stay f32 tiles), inputs and sums f32.
  ~8% faster prompt reading (3,072 tokens, alternating runs: 200 -> 219 tok/s; experts 1.46 -> 1.29 ms a token).
  Each product is off by ~2e-4; the batch path now differs from one-token decoding by ~5e-2 in batchcheck (was
  1e-4; its limit is now 0.1). Quality, `Q4M_QCMP_PREFILL=2048 qcmp` (read 2,048 tokens as a prompt, score the
  next 400 one at a time), vs f32 tiles: prose perplexity 5.381 -> 5.434, code 2.350 -> 2.334, top token same
  97-99%, KL 0.003-0.005. longcheck: 0.081 -> 0.084, top-10 10/10.
  Tried and dropped: f16 inputs as well (another ~6% GPU time), longcheck 0.084 -> 0.155, top-10 8/10.
  Note: longcheck with Q4M_DENSE=OAS6br (the serve default) is ~0.27, top-10 6-7/10, with any kernel: the smaller
  dense weights, not the kernels (their perplexity cost is in the table above).
- Clean numbers with other apps closed and on AC power (2026-12-12): prompt reading 213-230 tok/s, generation
  ~27-28 tok/s, with drafting ~32-33. On battery macOS slows the GPU ~35%; a browser tab or IDE drawing on the GPU
  costs a similar amount.
- Neural Engine test (Core ML, coremltools in a scratch venv): the qkv product for 256 tokens ran at 5.2 TFLOP/s
  with int8 weights (4.7 f16; int4 falls back to the CPU), Core ML's GPU path 2.1–2.7, this engine ~1.2. Not
  pursued: it needs its own ~2.3 GB int8 copy of the dense weights and a Core ML conversion of each layer.
- Neural Engine in the engine (2026-12-12, opt-in, off by default): src/ane.m runs each recurrent layer's qkv+gate
  product through Core ML for full 1,024-token chunks; the GPU stops at that point of the layer, the Neural Engine
  reads `mixed` and writes `qkvz` in the shared activation buffer. To try it:
  `./q4m aneexport "$M" DIR`, then `python tools/ane_build.py DIR 1024` (needs coremltools 9 + numpy), then
  `Q4M_ANE=DIR` (Q4M_ANE_WAIT=1 to load before starting, Q4M_ANE_DEBUG=1 for each call's time).
  Result: +3-5% (145 -> 149-153 tok/s, 3,072 tokens, 9 GB cache), not worth it:
  - a call takes 6.5 ms back to back (11 TFLOP/s; switching between the 30 models costs nothing), ~10 ms after an
    idle gap (the Neural Engine idles while the GPU works), and ~20 ms inside the engine: 0.6 ms a token, about
    what the GPU takes for the same product;
  - the int8 models add ~0.7 GB; with the default 11 GB cache the Mac swapped (100 ms calls, 3x slower overall),
    so it also needs a smaller expert cache, which slows generation.
  - Core ML ignored enumerated input lengths for a MIL program, so each model takes exactly T tokens.
  - Not checked: output quality on real weights (int8 per row: ~0.8% error on random weights).
Remaining per token (GPU, 1,024-token chunks): expert products ~1.5 ms (decoding 3-bit weights used for only ~32
tokens each), attention 0.67, qkv 0.6, hc mixers 0.4. longcheck: rel.err 0.081, top-10 9/10 (10/10 only with both
old kernels: rank 10 swaps on rounding).

**Memory budget from the Mac's memory (2026-12-12).** The default budget (dense weights + context + expert cache)
was a fixed 11 GB; it is now the Mac's memory less 8.3 GB, at most 60% of it, and within the GPU working-set limit
less 1 GB (gpu_ram_budget_gb; Q4M_BUDGET_GB still overrides, Q4M_RAM_GB pretends a memory size for testing). The 9 GB
cap on the expert cache is gone (it stops at all experts, ~18.6 GB). `./q4m budget` prints the table:
16 GB Mac 8.9 GB, 18 GB 11.0 GB (unchanged here), 24 GB 15.5, 32 GB 20.6, 36 GB 23.2, 64 GB 41.2. Below ~15 GB of
memory the engine warns that it will swap. Only checked on this 18 GB Mac (and a pretend 16 GB: 6.8 GB of experts).

**Expert loading from the SSD (2026-12-12).** SSD (1 TB AP1024Z), cache bypassed: sequential read 3.8 GB/s (1
thread), random 0.6 MB reads 1.5 GB/s from 1 thread (0.42 ms each) and 6.1 GB/s from 8, random 4 KB reads 12.5k/s
(1 thread) and 59k/s (16). In a chat-like run (`specbench` on 4,000 tokens of HANDOFF.md / src/gpu.c, serve's
settings: Q4M_CACHE_GB=6.2, OAS6br) a token is ~50 ms at 89-90% expert hits: 33-36 misses a token, 15-16 ms
loading (each miss waits ~0.42 ms: SSD latency, not bandwidth; ~1.2 GB/s used).
- Guess-ahead, now on by default (Q4M_PREFETCH=0 off; Q4M_PF_K guesses per row, default 6): after routing layer
  N the CPU applies layer N+1's router to layer N's FFN input (cblas_sgemm), and the guessed experts that miss
  are read on a background thread while the GPU works; any cache planning waits for it first (pend_wait), so a
  slot is never reused while being written. ~60-70% of guessed loads get used. Drafting mode (serve), 2 runs
  each: prose 22.1 -> 23.0 tok/s, code 23.8 -> 25.7 (K=4 +1%, K=8 worse: wrong guesses evict useful experts).
  The old synchronous prefetch (guesses read on the routing thread) was slower than none: 53 -> 62 ms a token.
  Tried and dropped (2026-12-15): unioning the previous token's routed experts for layer N+1 into the guess
  (`gpugen`, 3 GB cache, 20 tokens: prefetch loads 1096 with it, 1091 without; used 762 both ways; misses
  1293 with, 1292 without). The previous token's experts are almost by construction still resident, so the
  temporal guess adds nothing; and the decode pause is mostly synchronous miss loads in
  `route()`/`ensure()`, not the routing itself. (Timings that day are unreliable: the machine was swapping.)
- Tried and dropped: splitting each expert read into 64-128 KB pieces in parallel: 20-70% slower loads.

**Sparse attention was off in `serve` (fixed 2026-12-12).** The debugging switch for dense attention was named
Q4M_DENSE, the same name the smaller-weights option took, which serve sets by default; so serve attended to every
cell. Renamed to Q4M_DENSE_ATTN; saved prompt states from before are not reused (state_format in
model_fingerprint). Prompt reading deep in the context (`Q4M_PP_FILE=tokfile Q4M_PP_SKIP=P ppbench`, 2,048 tokens
of src/gpu.c, OAS6br): after 8k 105 -> 221 tok/s, after 16k 60 -> ~215, after 32k 32 -> 215; attention core
6.3 / 11.9 / 22.7 -> ~1.3 ms a token, flat. Writing at 4k: drafting prose 23.0 -> 23.7, code 25.7 -> 26.4 tok/s.
(The guess-ahead numbers above were measured with this bug: dense attention at 4k.)

**Prompt reading (2026-12-13): 188 -> 259 tok/s at 3k–4k context** (`Q4M_PP_FILE`, `Q4M_PP_SKIP=3072`, `Q4M_DENSE=OAS6br`, 1,024 tokens of `src/forward.c`; `longcheck` 152 -> 223 tok/s, GPU 12.14 -> 9.32 s):
- `attn_bm`: 4 simdgroups (128 threads) splitting `D=256`, one padded `half` buffer `KVs` reused for `K` and `V`, and direct `float4` rescaling of `Os` instead of `simdgroup_multiply(O[k], C, O[k])`: attention (`K`) 1.28 -> 0.31–0.32 ms/token.
- `MM_CORE`: `Ws`/`Xs`/`Cs` aliased in a `threadgroup union` (< 16 KB for `half` weights), direct `simdgroup_store` to `YROW` for in-bounds tiles, and 128-thread parallel `deq16_*` decoders with `half4`/`float4` writes (`Q4M_MMTEST_T=1024`: `iq4_nl` 2.73 -> 3.18 TFLOP/s, `q8_0` 2.35 -> 2.86, `q6_K` 2.07 -> 2.56, `bf16` 2.24 -> 3.22, `iq3_xxs` 2.53 -> 2.80).
- `b_experts` / `mmidt`: `b_route` partitions routed experts into `cnt <= 8` (dispatched via `mvnid`) and `cnt > 8` (dispatched as a flat `mm_tile` list via `mmidt`), eliminating empty `t0 >= e.cnt` threadgroups (`E` 0.82 -> 0.69 ms/token, `D` 0.44 -> 0.35 ms/token).
- Layer-0 prefetch: `forward_chunk` kicks off layer 0's `all[256]` load asynchronously before `ple_rows_x` / `tok_embd` staging (`misses 242 -> 0` in `longcheck` and `ppbench`).
- Input staging overlaps the GPU (2026-12-13, later): the embedding rows and engram rows of the *next* chunk (0.27 ms a token, all of it GPU-idle before) are staged on their own thread while the current chunk runs, into a second `R`/`ple_emb` slot (`b.R2`/`b.ple_emb2`, 42 MB at 1,024 tokens) that the next chunk swaps in (`stage_chunk`; `Q4M_NO_STAGE=1` for the old order). `Q4M_PPTIME` inputs go 0.14–0.17 s -> 0.00 s a chunk after the first (3-6% of prompt wall at 4k); `longcheck ref_long` and 20 generated tokens of `longgen` are identical with and without it.

**hc mixers (2026-12-13): profiled, left alone.** Per token the two mixes of every layer cost 0.40 ms (13.6% of GPU time, the second largest dense part after the GDN qkv): norm 0.07, down product (8192 -> 260) 0.16, act 0.00, up product (260 -> 8192) 0.11, collapse 0.06. The products run at ~1.3 TFLOP/s against ~2.5 for the wide GDN qkv product; the gap is shape padding (260 rows = 5 tiles of 64, 23% waste; K = 260 = 9 steps of 32, 11%), the dequant cost per weight tile being the same as for every other product. The norm and collapse are at ~100 GB/s, i.e. bandwidth-bound already. Fusing them away would save at most the intermediate traffic (~3% of prompt time), and fusing collapse into the up product's epilogue needs the up weight rows permuted (streams interleaved) plus a cross-simdgroup reduction; the two mixes of a layer cannot be fused with each other, since attention/GDN sits between them. Not done: the effort is large for the 3%.

**mm kernel (2026-12-13, later): at a plateau.** `Q4M_MMTEST_T=1024`, every weight type lands at 2.3-3.0 TFLOP/s,
and the `MM_LDW` weight-row padding does not move it: 40 (current), 44, 48, 56 and 64 swept, repeated A/B/A, all
within the +-10% run-to-run noise on the block-quant types (44 looked best once, then not; only f32 weights were
consistently a little better at 44, 1.1-1.3 against 0.95-0.97, and f32 is not in the hot path). The interesting
datapoint is `bf16` at ~2.9 TFLOP/s: bf16 tiles need no dequant arithmetic, yet run as fast as iq3_xxs - so the
dequant is not the limit and no dequant-side change can win much. What is left is the loop structure itself
(2 barriers per 32 k values, 6 shared loads per 8 mma), i.e. a larger tile or double buffering - and the larger
tiles were already tried and reverted (see above). Padding left at 40.

**Smaller weights after a long prompt.** longcheck with OAS6br stays 0.27 (top-10 7/10) after the fix: by group,
A (attention q8_0) alone 0.26, b (bf16: the indexer projections) 0.13, OS6r 0.19. `Q4M_QCMP_PREFILL=3000 qcmp`
(score 400 tokens after 3,000), vs the file's weights: prose ppl 6.095 -> 6.327 (OAS6br, +3.8%) / 6.248 (OS6r,
+2.5%); code 1.479 -> 1.517 (+2.6%) / 1.510 (+2.1%). On 400-token text it was within 1%. Kept OAS6br.

**Identity system prompt (2026-12-12).** Without one the model often said it was Claude. `serve` now adds a short
paragraph to the first system block (after the reasoning-effort line): name, Qwen family, runs locally through q4m,
not Claude/ChatGPT/Gemini, no internet unless a tool, today's date (DEFAULT_IDENTITY in server.c; chat_set_identity
in chat.c, "{date}" filled in per request). Q4M_SYSTEM=text replaces it, Q4M_SYSTEM=off leaves it out. Other
commands (and tests/tplcheck.sh) render without it, so the template still matches llama.cpp byte for byte.

**Tried and dropped: a warm expert cache from saved usage (2026-12-12, idea from BigMoeOnEdge).** Counted each
expert's routings while writing, saved them, and at startup filled the empty cache with the most used (0.8 s).
gpugen, 200 tokens on two new prompts, 6.2 GB cache: hit rate 94.4 -> 94.5% and 94.0 -> 94.1%, speed the same: the
cache fills within ~a dozen tokens anyway. A frequency-ranked cache would do worse than LRU: the 3,503 most used
experts (what fits) carry only 82% of routings even on the text they were counted from, while LRU gets ~94%,
because expert use comes in bursts within a conversation.

**Looked at and skipped: context memory that grows with the chat (2026-12-12).** The 64k attention memory (~1.6 GB)
could go to the expert cache while chats are short. Measured on this Mac: a new shared MTLBuffer uses no memory
until written, but once the GPU touches any of it the whole buffer is resident (1/4 filled by a blit -> all 1.14 GB
counted), and neither madvise(MADV_FREE_REUSABLE) on a range nor setPurgeableState:Empty gave any back. So it would
need the attention memory split into separately allocated pieces, with every attention kernel, the indexer, the
MTP head and the prompt cache reworked: days of work and risk in long chats for an estimated 5-10% on short chats.
The user decided to skip it.

**Runs on demand under launchd (2026-12-12).** `~/Library/LaunchAgents/local.q4m.server.plist` holds 127.0.0.1:8080
and starts `~/.local/share/q4m/q4m serve <model> 8080 65536` on the first connection (server.c takes the socket with
launch_activate_socket("Listeners")); Q4M_IDLE_EXIT=900 makes it exit after 15 min without requests. Cold start plus
a short reply: 8 s. Log: ~/Library/Logs/q4m.log. `local.q4m.openwebui.plist` runs Open WebUI on :3000 at login
(KeepAlive). After rebuilding: `launchctl bootout gui/$(id -u)/local.q4m.server`, copy q4m to ~/.local/share/q4m/,
then `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.q4m.server.plist`.

**Prompt cache: live entries (2026-12-12).** Long agent chats (Unsloth Studio, 27k+ tokens) missed the cache on every
tool step: an entry copied the chat's attention cells (~25 KB/token) and a 27k chat did not fit the 768 MB cap. Now an
entry made from what the engine holds keeps only the recurrent state (84 MB) and marks itself live; its cells stay in
the engine's buffers and are copied out (pc_materialize) only before the engine writes over them (another chat, or a
prompt that diverges), or dropped if they do not fit then. Live entries in the middle of a chain can be evicted (their
live children re-parent). Test (8 turns of an 11.5k chat, then another chat, then back; cap 300 MB): new code 0.5-0.8 s
to first token on turns 2-8 vs 57 s each with the old code at the same cap; replies byte-identical to the old code with
a 2 GB cap. Switching to another long chat that does not fit still costs a full read. Q4M_LIVE_CACHE=0 turns it off,
Q4M_PC_DEBUG=1 prints the entries per request. The log now has a line per request with the thinking level the client
sent; Studio's extra names map minimal->low, max->xhigh, none->off.

**Context size reported for clients (2026-12-12).** /v1/models now carries max_model_len, context_length and
meta.n_ctx (owned_by "llamacpp"), /props answers like llama-server, and a prompt over the context gets llama-server's
exceed_context_size_error. Unsloth Studio's auto-compaction on self-hosted servers needs the served window; without it
a long Studio chat ran into the 64k wall instead of compacting.

## Next steps, in order
1. Done: **chat template in C** (`src/chat.c`), checked against llama.cpp's output on 14 requests
   (`tests/chat/*.ref.txt`, `tests/tplcheck.sh`).
2. Done: **OpenAI-compatible HTTP server** (`q4m serve`, `src/server.c`).
3. Done: **prompt caching** with many saved points (see Serving).
4. Done: **prompt cache on disk** for the tools-list point (see Serving).
5. **Faster prompt reading**: GPU time is 4.2–4.5 ms per prompt token and is not the MMA precision — half tiles
   (`threadgroup half` + `simdgroup_half8x8`, float accumulate) gave only 4% (213 vs 205 tok/s) and `mmtest`
   rel.err went from 8e-7 to 2.8e-4 (limit 1e-4), so it was reverted. The same for a 64-k pass (142 tok/s) and a
   padded shared stride of 40 (191 tok/s). The dequant was the suspect: it ran on 1 of the 4 simdgroups then. Done since:
   all 128 threads dequantize (`deq16_*`, 16 values each; `MM2_CORE` and `MM_GU2_CORE` build on it).
6. **Cold start of a new question** (measured: 1–2.5 s when the model's pages are in RAM, 4.5–7 s when they are
   not; RAM is 19.3 GB, the model 14 GB, so the file cannot stay resident). Load the next layer's experts faster or
   keep the most common ones resident; the log line's `[gpu …, loading …]` shows which side the time goes.
7. Done, opt-in: **draft-and-check with the built-in MTP layer** (`blk.40`). What was wrong and what changed:
   - **The bug:** `gpu_mtp_logits` returned `mtl_contents(g->bact) + g->b.logits`. `mtl_contents` returns `void *`,
     and clang counts arithmetic on `void *` in bytes, so the pointer was 4x too early and read zeros (draft = token 0,
     `'!'`). `gpu_forward_verify` had the same bug for its logits rows. The "sentinel survives" readings came from
     debug prints with the same mistake. The Makefile now has `-Wpointer-arith`, which flags this.
   - **Catch-up** (as llama.cpp does): every token the trunk reads also goes through the MTP layer, paired with the
     trunk residual of the position before, to fill the MTP layer's own attention cache. Without it, draft 3 matched
     38% of the time instead of 100% (code). `mtp_run` in `gpu.c` is the MTP layer for any number of tokens;
     `gpu_set_mtp(g, true)` turns catch-up on (off by default, so plain decoding costs nothing). The catch-up of a
     check is put off and runs in the same pass as the next draft step.
   - **Few-token kernels** (`mvn_*`, `mvnid_*` in `kernels.metal`): products of 8 tokens or fewer, laid out like
     matvec, each 32-weight block dequantized once (the `deq_*` helpers are templates now) and multiplied by every
     token. The many-token path went from 154 to 53 ms for 1 token and from 185 to 82 ms for 4 (`tbench`).
     `Q4M_NO_MVN=1` turns them off. Accuracy vs the CPU is unchanged (`Q4M_GPUCHECK_BATCH=1 ./q4m gpucheck` runs the
     many-token path one token at a time against the CPU: 3e-5 to 5e-5 either way).
   - **Rollback without reading again:** during a check, the GDN state, GDN conv history and engram history are also
     saved after each row (`rs_*` buffers, 3 rows, 252 MB). `gpu_verify_keep(g, k)` keeps the first k rows in ~2 ms
     (it was 42 ms with restore + re-read). The server budget takes 0.25 GB for this when `Q4M_SPEC` is set.
   - Measured (greedy, same tokens as plain every time): code 18.4 → 22.8–23.3 tok/s with 3.4 tokens per check;
     prose ~20 plain vs 9.5–21 with drafting (2.5 tokens per check, very noisy). Drafts kept on prose are ~50%.
   - `Q4M_SPEC=1` turns it on in the server, `Q4M_DRAFT=1..3` sets the drafts per check (default 3), and the log
     prints `drafts kept X of Y`. Saved prompts on disk are kept apart for drafting on and off.
   **Next:** draft only while the MTP layer is confident (for example stop when its top probability is below ~0.5);
   rejected drafts cost a full check row, so this should help prose most. A check costs 100 ms for 4 tokens against
   ~50 ms for one plain token, so each check needs more than 2 kept tokens to pay off.
8. Done: **DFlash2 block drafts** with a cost budget and matrix-unit few-token kernels; faster than plain decoding
   now (see the section at the top). The installed server runs it (`Q4M_DFLASH=1` in its launchd job).
