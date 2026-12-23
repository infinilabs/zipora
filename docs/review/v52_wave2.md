# Zipora `v5.2.0` Stage B (Wave 2) Review Ledger

> **Scope:** Stage B / Wave 2 (`v5.2.0`). Recorded on `bindiego` (`x86_64`, `AMD EPYC 7B13`, `64` logical cores, `pinned_core = 23`, `PR_SET_THP_DISABLE = 1`, `BENCH_RUSTFLAGS = "-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32"`, `rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5`).
> **Active Baseline Provenance (`benches/baselines/bindiego/v52_bench.json`, recorded in Commit 6 `f9e000e`; 3 `secondary_delta_pct` values corrected in Commit 8):** `git_commit = 1d41cf8` (Commit 5b `1d41cf8a18bf57608f8661651db56d22bb5c8345`, non-dirty), `cargo_lock_sha256 = 7f08fa814c8e605b8f2fabf0ce0caee6665fb19072af2dba167f29471ba29c1a`, `binary_sha256 = 0854e57c950589f773bcab36eef9ebb90f4271bbfc8bd9bfa9bdb5c8ea1bb124`, baseline file SHA-256 = `e7a11ef3448a6c51e63a1a0597adf39f0097c10159dc1b188de5dfa8857b7449`.
> **Historical 197-comparison baselines (`core_bench.json`, `competitor_bench.json`, `e2e_search.json`)** remain untouched at Stage A (`d0f10f8` / `829022f`, see [`docs/review/v52_wave0_wave1.md`](v52_wave0_wave1.md)). `Cargo.lock`, `scripts/audit_baseline.toml`, and `scripts/gate_baseline.txt` remain untouched.

---

## 1. Commit Stack (`a20cc6b..HEAD`) & Preserved Reference Binaries

| Task / Step | Commit | Scope | Summary |
|---|---|---|---|
| Task 2.1 (Commit 1) | `771d0a9fcf3be250d73993dde902fd3401fed1a4` (`771d0a9`) | `docs/review/e1.md`, `src/entropy/huffman_4x.rs` | `docs: note Stage A waiver in e1.md and document Huffman4x 8 KiB dtable2` |
| Task 2.1 (Commit 2) | `3e6cc830007f1c3830d46363ae5264a0068f7177` (`3e6cc83`) | `src/search/*`, `src/scoring/bm25.rs`, `src/lib.rs`, `benches/v52/*`, `benches/v52_bench.rs`, `benches/common/comparisons.rs` | `feat(search): add public BmwIndex with 8-width CompactTfList and v52_bench search suite` |
| Task 2.1 (Commit 2b) | `bead4fde91a6cfc18716f5c249eeee4f0c85d830` (`bead4fd`) | `benches/v52/int_codecs.rs` | `bench(v52): 64-byte align decode_into output buffers on both sides` |
| Task 2.1 (Commit 3) | `5312c2ef169f17e3c3f6b27a5f663efb1a824ae5` (`5312c2e`) | `benches/baselines/bindiego/v52_bench.json` | `bench(v52): record Task 2.1 v52_bench baseline (43 rows, 21 comparisons)` *(superseded by Commit 6)* |
| Task 2.1 (Commit 4) | `b8009a08da9a053bc23d98d9c7b527115449799f` (`b8009a0`) | `docs/review/v52_wave2.md` | `docs(review): initialize docs/review/v52_wave2.md with Task 2.1 results` |
| Task 2.1 (Commit 5) | `5de26883c3f34123c3313652c683cdb8b9b9c353` (`5de2688`) | `src/search/bmw.rs`, `benches/v52/search.rs` | `fix(search,bench): harden BmwIndex pruning, wide scoring, cursor reuse, and strict verifier` *(missed speed hard gate `1.4214x < 1.50x`; not recorded as baseline)* |
| Task 2.1 (Commit 5b) | `1d41cf8a18bf57608f8661651db56d22bb5c8345` (`1d41cf8`) | `src/search/bmw.rs` | `perf(search): cache TopKCollector floors, hoist fast/wide dispatch, and defer tail suffix writes` |
| Task 2.1 (Commit 6) | `f9e000e467a035dfc1fd3ecd9395e80851266f0d` (`f9e000e`) | `benches/baselines/bindiego/v52_bench.json` | `bench(v52): record Task 2.1 corrected v52_bench baseline on Commit 5b (1d41cf8)` |
| Task 2.1 (Commit 7) | `37035cef4fd0b8486ff7fff006d2379c43288443` (`37035ce`) | `docs/review/v52_wave2.md` | `docs(review): update docs/review/v52_wave2.md with Task 2.1 Commit 5b/6 results and Finding 5 corrections` |
| Task 2.1 (Commit 8) | *(this commit)* | `benches/baselines/bindiego/v52_bench.json`, `docs/review/v52_wave2.md` | `docs(review,bench): retain raw secondary_delta_pct in v52_bench.json and apply Task 2.1 ledger corrections` |

### Preserved Bench Binary Archives (Outside `target/`) & Active `1d41cf8` Executables

| Revision | Location | `v52_bench` SHA-256 | `core_bench` SHA-256 | `competitor_bench` SHA-256 | `e2e_search_bench` SHA-256 |
|---|---|---|---|---|---|
| Stage A (`d0f10f8`) | `/usr/local/google/home/binwu/ace/zipora_saved_bins/d0f10f8/` | `ca84cc3462702564f23ca06f2afe3b841758baef61b99a25372c447c9b861975` | `bbd2f309fe6b158ecb38316e94f799946c3418a42322f4c08e454e1ca81de47e` | `08a4c30abe7e80d7906000204a8e1e4a19c0da18fc5b5305ef5983da4c0edd55` | `66a37aa1ba2c208b6c2b2b22c9d0a18c881844ed9bae6ab950ccfd45325925e0` |
| Pre-fix (`b8009a0` / `bead4fd`) | `/usr/local/google/home/binwu/ace/zipora_saved_bins/b8009a0_bead4fd/` | `72f5db0766892bae9b962ccb467c5782c44198a2969fc22535cc4d2046573fb0` | `37625c737401281f2bf5b44588f551097fa982b946663804ccdb25fe729b619a` | `3429224ddec9779169526b8061b9644f32401e3e14c4b85ac9f12fb5826c37dc` | `79df25bc4f7484942d54318a7040321ebb22a989ee3dc27851ecae9c1d5d2298` |
| Commit 5 (`5de2688`) | `/usr/local/google/home/binwu/ace/zipora_saved_bins/5de2688/` | `cabdcd1269d0567152d74c037d454ef879a21275f78e2f921bfb4e49091d5915` | `d2f6b6783e14f0da36eaaa6f2d15407221e122694d86c81e6cc17e408cf6e480` | `5ff23fa5071c47fcbf9dccb473b433879c2d676bf849dcf8d0b2d99101aa0ef9` | `146f70b9db49e692fffb8ca4fbb2d01dd8d7d4318eead5b4887aa610f92a0f7f` |
| Active Commit 5b (`1d41cf8`) | `target/release/build/zipora/*/out/` (`target/bench/task21_fix5b_passes/all_bench_bins.json`) | `0854e57c950589f773bcab36eef9ebb90f4271bbfc8bd9bfa9bdb5c8ea1bb124` | `0e40edd77c3587aac89ba19be704d0217651e28c1d1b18b2d098c04ee1351b42` | `188f35821a173334a8fc410437411dcdc6ccc37bbf91dceb7a56ab89185e3028` | `001c5e905b173240bb0c16e95b6a45414653e10bd95818a9d4e6c03e43904bbc` |

---

## 2. Task 2.1 (`zipora::search`) — Hard Gates, Soft Bars & Verification (`1d41cf8` / `f9e000e`)

All active metrics below are verbatim from `benches/baselines/bindiego/v52_bench.json` (3-pass minimum on Commit 5b `1d41cf8`, `43` benchmark rows, `21` same-run comparisons) and `target/gate_logs/task21_fix5b/preservation_and_hard_gates.log`.

| Check | Class | Measured (`v52_bench.json`, `f9e000e`) | Threshold | Margin / Note | Status |
|---|---|---:|---:|---|---|
| Exact BM25 ordered top-10 parity | **HARD** | `1,000` queries/pass, `9,995 / 9,995` exact ordered ID matches, `verify_max_score_err = 0.0` (all 3 passes & merged max) | `queries == 1000`, `hits > 0`, `exact_ids == hits`, `err in [0, 1e-4)` | Persisted in `space_metrics` (`search/verify_{queries_checked,total_hits,exact_id_matches,max_score_err}`) by `benches/v52/search.rs:236-325, 440-445, 631-634`; negative verifier self-checks (`wrong doc_id at equal score`, `total_hits == 0`) also run outside timed region on every smoke and spec pass | **PASS** |
| `search/bmw/all_10k_queries` vs `tantivy_bm25` | **HARD** | `52,813.2471 ns/q` (`18,934.6 QPS`) vs `83,129.7058 ns/q` (`12,029.4 QPS`) | `>= 1.50x` | **`1.5740x`** (`primary_delta_pct = -36.47%`; per-pass ratios `1.5573x`, `1.5505x`, `1.5793x`) | **PASS** |
| `search/bmw/all_10k_queries` vs `tantivy_bm25` | SOFT | `1.5740x` | `>= 1.60x` | **`-0.0260x` below `1.60x` soft bar** (hard gate passes; no waiver requested) | **SOFT MISS** |
| `search/bmw_postings_plus_bmw_bytes_per_posting` | **HARD** | `1.6903 B/p` (`1.690262`) | `<= 1.75 B/p` | `-0.0597 B/p` below hard cap (`search/bmw_postings_bytes_per_posting = 1.220805 B/p` vs Tantivy `1.226924 B/p`) | **PASS** |
| `search/bmw_total_bytes_per_posting` *(logical payload)* | SOFT | `2.0121 B/p` (`2.012129`) | `<= 2.05 B/p` | `-0.0379 B/p` below soft bar. **Scope:** logical payload sum (`dict + fieldnorm + postings + tf + bmw_metadata`), distinct from total allocated heap `BmwIndex::mem_size()` | **PASS** |
| E3 secondary space comparison (`postings+tf+bmw` vs Tantivy postings) | Expected `GAP` | `1.6903 B/p` vs `1.2269 B/p` (`+37.76%`) | `<= +10.0%` for `LEADING` | Retained as `GAP`. Tantivy's `searcher.space_usage()` postings total (`tantivy` `serializer.rs:471-476`, `skip.rs:76-80`) **already includes** Tantivy's inline skip/block-WAND metadata alongside compressed doc IDs and term frequencies; the `+37.76%` delta reflects Zipora's separate 8-width `CompactTfList` and per-block BMW metadata layout versus Tantivy's interleaved posting/skip format | **EXPECTED GAP** |

### Workload Input Caveat (No Cross-Engine Ranking-Parity Claim)

- In `benches/v52/search.rs`, Zipora `BmwIndex` is built using the synthetic `corpus.doc_lens` array (`benches/v52/search.rs:43-56`, `:343`, `:611`), whereas Tantivy computes document lengths from the repeated tokens added via `doc.add_text` (`benches/v52/search.rs:501-510`). Because document-length inputs differ between engines, **no cross-engine ranking-parity claim is made** between Zipora and Tantivy; exact ordered-ID and score-error verification (`9,995 / 9,995`, `max_score_err = 0.0`) strictly validates Zipora `BmwIndex` against Zipora's canonical exhaustive BM25 oracle over identical `doc_lens`.

### Per-Term-Count Search Latencies (`v52_bench.json`, `f9e000e`; `N = 100,000` docs, `4,096` terms, `10,000` queries)

| Benchmark Row | `min` (`ns/query`) | `median` (`ns/query`) | `p95` (`ns/query`) | `spread` |
|---|---:|---:|---:|---:|
| `search/bmw/all_10k_queries` | `52,813.2471` | `53,367.7732` | `59,370.8449` | `12.42%` |
| `search/bmw/1_term_queries` | `5,878.1444` | `6,290.5964` | `6,809.2004` | `15.84%` |
| `search/bmw/2_term_queries` | `36,201.0084` | `36,528.6560` | `37,782.5200` | `4.37%` |
| `search/bmw/3_term_queries` | `57,498.4684` | `59,092.7804` | `108,072.2200` | `87.96%` |
| `search/bmw/4_term_queries` | `106,969.4188` | `109,272.5012` | `120,771.7256` | `12.90%` |
| `search/tantivy_bm25/all_10k_queries` | `83,129.7058` | `86,387.7680` | `91,415.1432` | `9.97%` |

### Commit 5 (`5de2688`) Hard-Gate Miss, Commit 5b (`1d41cf8`) Recovery & Diagnostic A/B

1. **Commit 5 (`5de2688`) failed speed hard gate (stopped cleanly, never committed to baseline):**
   - Commit 5 resolved Findings 1–4 (finite-score `f64` wide scoring + `f32::MAX` saturation, canonical `(max_term_score DESC, tid ASC)` `f64` accumulation + conservative IEEE-754 pruning across all 5 scalar sites + self-verified SIMD filter + non-pruning fallback, hoisted `m > 8` cursor buffer, strict ordered-ID verifier + `space_usage()` fail-fast).
   - Over 3 clean quiet passes (`target/bench/task21_fix_passes/pass{1,2,3}.json`, `2` void attempts discarded at `peak_load1 = 12.14` / `30` compilers and `4.01`; merged archive `target/bench/task21_fix_passes/merged_failed_hard_gate.json`, SHA-256 `59d40ed03906b2c74947b9ed1e3813681220e91ee928daafd5722971de28ec60`, `target/gate_logs/task21_fix/preservation_and_hard_gates.log`), Commit 5 passed strict recall (`1,000` queries/pass, `9,995 / 9,995` exact IDs, `max_score_err = 0.0`) and space (`1.6903 B/p <= 1.75`) but measured `58,151.827 ns/q` vs Tantivy `82,656.948 ns/q` = **`1.4214x < 1.50x` (HARD GATE FAIL)**.
2. **Approved Commit 5b (`1d41cf8`, `src/search/bmw.rs` only):**
   - Cached `TopKCollector::prune_floor_f64()` and single-term SIMD filter threshold on collector state transitions (`reset()`, fill-to-`k` including `0.0`, root score updates) and cached exact `multi_term_simd_filter_threshold` across blocks while `floor_f64` is unchanged.
   - Hoisted `WIDE` (`norm_table_f64.is_some()`) monomorphization (`eval_lead_block_pass_impl<const WIDE: bool>`) and exact pruning factors (`EXACT_PRUNE_FACTORS`, `can_prune_with_factor` fast-path rejecting non-prunable `sum > floor` before `.next_up()` while preserving exact `r == 0` / non-finite / `> MAX_PRUNING_TERMS` semantics).
   - Special-cased `n_tail == 0 / 1 / 2` without writing `tail_bounds.suffix_max` (for `n_tail == 2`, preserving exact Site 4 on `(bmax0 as f64) + (bmax1 as f64)` and exact post-first-term Site 5 on `bmax1` with `EXACT_PRUNE_FACTORS[1]`, deferring `fieldnorms` load to `bmax0 != 0.0 || bmax1 != 0.0`), and for `n_tail >= 3` accumulated forward `tail_bmax_sum` for Site 4 and deferred reverse `suffix_max[1..=n_tail]` fill until after Site 4 + `prev_cursors` dedup + `tail_bmax_sum > 0.0`, skipping the redundant final Site 5 check on `j == n_tail - 1`.
   - Static disassembly check (`target/gate_logs/task21_fix5b/disasm_5de2688_vs_5b.log`) confirms `eval_lead_block_pass` eliminated all inline `vdivsd` instructions (`2 -> 0`, hoisting fast/wide paths into specialized code paths, `2,242 -> 4,438` static instructions due to `WIDE = {false, true}` monomorphization + `n_tail = 0/1/2/_` specialization).
3. **Same-Session 6-Round Diagnostic Interleaved A/B (`5de2688` vs `1d41cf8`):**
   - Separate from both the binding same-suite speed ratio and Stage A preservation. Ran **before** the Stage A preservation A/B runs (`diag_5de2688_vs_5b_telemetry.json` finished `2026-12-22 21:17:41 +08:00`; prescribed 8-row Stage A A/B finished `21:51:24 +08:00`); **both finished before Commit 6 (`f9e000e`, `21:52:17 +08:00`)**. Artifacts: `target/bench/task21_fix5b_passes/diag_5de2688_vs_5b_rounds/`, `diag_5de2688_vs_5b_telemetry.json` (`14` total rounds: `6` kept, `8` void retries discarded on external load bursts; kept `start_load1` in `[2.48, 2.97]`, `peak_load1` in `[2.64, 3.60] < 4.0`, `max_compilers = 0`, `max_ext_builds = 0`), and `target/gate_logs/task21_fix5b/diag_5de2688_vs_5b.log`:

| Search Row | `5de2688` `old_med` | `1d41cf8` `new_med` | `med_delta` | `5de2688` `old_min` | `1d41cf8` `new_min` | `min_delta` | `old_med / new_med` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `search/bmw/all_10k_queries` | `58,471.1485` | `53,316.4765` | **`-8.82%`** | `58,104.1211` | `53,013.4205` | **`-8.76%`** | `1.0967x` |
| `search/bmw/1_term_queries` | `6,000.4596` | `6,096.1556` | `+1.59%` | `5,854.8428` | `5,825.6764` | `-0.50%` | `0.9843x` |
| `search/bmw/2_term_queries` | `41,220.8660` | `36,242.6304` | **`-12.08%`** | `40,343.0756` | `35,917.7044` | **`-10.97%`** | `1.1374x` |
| `search/bmw/3_term_queries` | `64,551.2148` | `57,941.1392` | **`-10.24%`** | `64,160.4324` | `57,413.7132` | **`-10.52%`** | `1.1141x` |
| `search/bmw/4_term_queries` | `118,794.7362` | `108,930.5002` | **`-8.30%`** | `117,654.9040` | `107,229.7960` | **`-8.86%`** | `1.0906x` |

4. **Allocation Contract & `> 8`-Term Late-Peak Verification (Out-of-Tree Scratch Probes):**
   - **`CountingAlloc` `#[global_allocator]` probe** (`1,000` docs, `110` terms, `320` postings/term so `num_blocks > 4`, `top_k = 10`, warmed `SearchScratch::with_top_k_capacity(10)` + `Vec::with_capacity(10)` including 12-input pre-dedup warmup; logs `target/gate_logs/task21_fix/alloc_probe_{before,after}.log` and `target/gate_logs/task21_fix5b/alloc_probe_5b.log`):
     - Pre-fix `b8009a0` production code: `m = 8` (3 API/dup variants) `0` allocs (`0 B`); `m = 9` `26` allocs (`16,128 B`); `m = 101` `278` allocs (`2,016,000 B`).
     - Post-fix `5de2688` and `1d41cf8` / `f9e000e` (identical counts): `m = 8` (3 variants) **`0` allocs (`0 B`)**; `m = 9` (both scratch APIs) **`1` alloc (`1,152 B`)**; `m = 101` (both scratch APIs) **`1` alloc (`14,400 B`)**.
   - **`m = 12` (`> 8` terms) parity probe & late-peak traversal status** (`target/gate_logs/task21_fix5b/late_peak_m12_demo.log`): Probe-reported results only: for its `m = 12`, `top_k = 10` query, the probe logged final ordered top-10 `[600, 700, 5, 12, 20, 35, 99, 520, 521, 522]` with `0` bit differences across `search`, `search_with_scratch`, `search_term_ids_with_scratch`, and independent exhaustive BM25. **Retracted prior claims:** the earlier Commit 7 text describing `6` blocks/term, all terms having `peak_blocks = [4, 5]`, five block-0 docs, and a late-peak heap replacement sequence is retracted — production block size is `64` (`src/search/bmw.rs:18-19`, `src/search/compact_tf.rs:5-6`, builder `:845-878`), so `df = 756 / 767` spans `ceil(756/64) = ceil(767/64) = 12` blocks (doc `99`, if present, lies in block `1`; docs `600` and `700` lie in blocks `9` and `10`), only two term summaries were printed, and a final ranking does not trace a heap replacement sequence. **Actual `> 8`-term late-peak traversal is explicitly marked unverified** (optional demonstration; no wrong production ranking was demonstrated).

---

## 3. Full `v52_bench` Comparison Standing (`18 / 21 LEADING`, Commit 6 `f9e000e` / Commit 8 Raw-Delta Sync)

Verbatim from `benches/baselines/bindiego/v52_bench.json` (`1d41cf8`): Wave 1 standing is **`18 / 20 LEADING`** (adding `SimdBitPack256::decode_into` vs `bitpacking::BitPacker8x` at `1.0688x`, `-6.44%` after Commit 2b's 64-byte output-buffer alignment on both sides), and adding the expected-`GAP` search comparison gives **`18 / 21 LEADING`**.

| # | Category | Operation | Zipora Variant | Competitor | Unit | Zipora Min | Comp Min | Speedup | Primary Delta | Secondary (Z vs C) | Sec Delta | E3 Verdict |
|---:|---|---|---|---|---|---:|---:|---:|---:|---|---:|---|
| 1 | `rank_select` | `rank1 (1 Gbit)` | `RankSelect2048` | `vers_vecs::RsVec` | `ns/op` | `46.5189` | `56.1070` | `1.2061x` | `-17.09%` | `103.9064%` vs `104.6875%` | `-0.75%` | **LEADING** |
| 2 | `rank_select` | `select1 (1 Gbit)` | `RankSelect2048` | `vers_vecs::RsVec` | `ns/op` | `139.3839` | `151.6550` | `1.0880x` | `-8.09%` | `103.9064%` vs `104.6875%` | `-0.75%` | **LEADING** |
| 3 | `rank_select` | `select0 (1 Gbit)` | `RankSelect2048` | `vers_vecs::RsVec` | `ns/op` | `143.1392` | `150.9040` | `1.0542x` | `-5.15%` | `103.9064%` vs `104.6875%` | `-0.75%` | **LEADING** |
| 4 | `rank_select` | `rank1 (1 Gbit)` | `RankSelect2048` | `bitm::RankSelect101111` | `ns/op` | `46.5189` | `50.2220` | `1.0796x` | `-7.37%` | `103.9064%` vs `103.9063%` | `+0.00%` | **LEADING** |
| 5 | `rank_select` | `select1 (1 Gbit)` | `RankSelect2048` | `bitm::RankSelect101111` | `ns/op` | `139.3839` | `136.0865` | `0.9763x` | `+2.42%` | `103.9064%` vs `103.9063%` | `+0.00%` | **LEADING** |
| 6 | `rank_select` | `select0 (1 Gbit)` | `RankSelect2048` | `bitm::RankSelect101111` | `ns/op` | `143.1392` | `139.2576` | `0.9729x` | `+2.79%` | `103.9064%` vs `103.9063%` | `+0.00%` | **LEADING** |
| 7 | `int_codecs` | `encode_deltas (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker4x` | `ns/int` | `0.2069` | `0.2786` | `1.3465x` | `-25.74%` | `8.0390` vs `8.0702 bpi` | `-0.39%` | **LEADING** |
| 8 | `int_codecs` | `encode_deltas (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker8x` | `ns/int` | `0.2069` | `0.3361` | `1.6245x` | `-38.44%` | `8.0390` vs `8.0390 bpi` | `+0.00%` | **LEADING** |
| 9 | `int_codecs` | `decode_into (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker4x` | `ns/int` | `0.0581` | `0.0840` | `1.4458x` | `-30.83%` | `8.0390` vs `8.0702 bpi` | `-0.39%` | **LEADING** |
| 10 | `int_codecs` | `decode_into (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker8x` | `ns/int` | `0.0581` | `0.0621` | `1.0688x` | `-6.44%` | `8.0390` vs `8.0390 bpi` | `+0.00%` | **LEADING** |
| 11 | `int_codecs` | `decode_deltas (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker4x` | `ns/int` | `0.2172` | `0.2600` | `1.1971x` | `-16.46%` | `8.0390` vs `8.0702 bpi` | `-0.39%` | **LEADING** |
| 12 | `int_codecs` | `decode_deltas (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker8x` | `ns/int` | `0.2172` | `0.7317` | `3.3688x` | `-70.32%` | `8.0390` vs `8.0390 bpi` | `+0.00%` | **LEADING** |
| 13 | `entropy` | `encode_64kib (Huffman4x)` | `Huffman4x` | `zstd_huf0 (raw libzstd)` | `ns/byte` | `1.2529` | `0.8534` | `0.6811x` | `+46.81%` | `4.0188` vs `4.0126 bpb` | `+0.16%` | `GAP` |
| 14 | `entropy` | `encode_64kib (Huffman4x)` | `Huffman4x` | `huffman-compress` | `ns/byte` | `1.2529` | `19.3608` | `15.4528x` | `-93.53%` | `4.0188` vs `4.0083 bpb` | `+0.26%` | **LEADING** |
| 15 | `entropy` | `encode_64kib (Tans)` | `Tans` | `zstd_fse (raw libzstd)` | `ns/byte` | `2.0628` | `2.0279` | `0.9831x` | `+1.72%` | `3.9780` vs `3.9744 bpb` | `+0.09%` | **LEADING** |
| 16 | `entropy` | `encode_64kib (Tans)` | `Tans` | `constriction (ANS)` | `ns/byte` | `2.0628` | `5.8206` | `2.8217x` | `-64.56%` | `3.9780` vs `4.0498 bpb` | `-1.77%` | **LEADING** |
| 17 | `entropy` | `decode_64kib (Huffman4x)` | `Huffman4x` | `zstd_huf0 (raw libzstd)` | `ns/byte` | `0.8324` | `0.5605` | `0.6734x` | `+48.51%` | `4.0188` vs `4.0126 bpb` | `+0.16%` | `GAP` |
| 18 | `entropy` | `decode_64kib (Huffman4x)` | `Huffman4x` | `huffman-compress` | `ns/byte` | `0.8324` | `10.0571` | `12.0821x` | `-91.72%` | `4.0188` vs `4.0083 bpb` | `+0.26%` | **LEADING** |
| 19 | `entropy` | `decode_64kib (Tans)` | `Tans` | `zstd_fse (raw libzstd)` | `ns/byte` | `1.4319` | `1.8210` | `1.2717x` | `-21.37%` | `3.9780` vs `3.9744 bpb` | `+0.09%` | **LEADING** |
| 20 | `entropy` | `decode_64kib (Tans)` | `Tans` | `constriction (ANS)` | `ns/byte` | `1.4319` | `6.1285` | `4.2800x` | `-76.64%` | `3.9780` vs `4.0498 bpb` | `-1.77%` | **LEADING** |
| 21 | `search` | `all_10k_queries (BmwIndex vs Tantivy BM25)` | `BmwIndex` | `tantivy (BM25)` | `ns/query` | `52,813.2471` | `83,129.7058` | `1.5740x` | `-36.47%` | `1.6903` vs `1.2269 B/p` | `+37.76%` | `GAP` *(expected)* |

---

## 4. Wave 1 Preservation, Output Alignment History & Disclosure 8 (`decode_w*`) Telemetry

### 4.1 Historical Alignment Fix (`3e6cc83` → `bead4fd`) & Methodological Disclosures

- **Run 1 (`3e6cc83`) A/B stop:** The initial Task 2.1 recording on `3e6cc83` (archived at `target/bench/task21_passes_b8009a0_archive/run1_3e6cc83/`, `binary_sha256 = bf4fe6ce8ad953233239098b582c37c40894281d8251e4961f82637a5e53ba3b`, `12` quiet A/B rounds logged in `ab_telemetry.json` with `peak_load1 <= 3.30`, `peak_builds = 0`) stopped before Commit 3 after 6 of 7 `decode_w*` rows measured `+11.13%` to `+21.34%` slower than `d0f10f8` with zero edits to `src/compression/simd_bitpack.rs`.
- **Measured timing sensitivity vs. inferred prior buffer addresses (`benches/common/datasets.rs:542`):** Measured behavior: Run 1 (`3e6cc83`) exhibited bimodal ~11–21% `decode_w*` slowdowns across `--filter` / registration-order changes, which disappeared once Commit 2b enforced 64-byte alignment on output buffers. Inferred mechanism (**not directly measured**): because `datasets.rs:542` disables glibc `mmap` via `mallopt(M_MMAP_MAX, 0)`, plain `Vec<u32>` output buffers (`400 KiB` for `100,000` elements) are inferred to land on the `brk` heap at `0 mod 32` vs `16 mod 32` depending on preceding allocations, and the microarchitectural cache-line-split explanation for slower 256-bit AVX2 stores on `16 mod 32` addresses is likewise **inferred, not measured**.
- **Enforced alignment fix (Commit 2b, `bead4fd`):** `benches/v52/int_codecs.rs` allocates 15 extra `u32` elements and slices at `align_offset(64)` — **enforced at runtime via `assert!(as_ptr().addr().is_multiple_of(64))`** — outside the timed closures for all three `decode_into` output buffers on both sides (Zipora `bp_out`, Zipora `w_out`, competitor `bp_out`).
- **Run 1 vs Run 2 comparison caveat & superseded raw tables:** Differences between Run 1 (`3e6cc83`, unaligned `decode_into = 0.0680 ns/int`) and Run 2 (`bead4fd`, aligned `decode_into = 0.0607 ns/int`) reflect harness/alignment/binary-layout changes rather than a library-code speedup (`src/compression/simd_bitpack.rs` was untouched). Real-world callers passing unaligned heap `Vec<u32>` buffers may not observe the aligned benchmark minimum. See Commit 4 (`b8009a0`) `docs/review/v52_wave2.md` §§4.2, 4.4–4.5 for the superseded Run 2 (`bead4fd`) raw alignment-check, A/B, and pass-telemetry tables.
- **Post-result diagnostic threshold adjustment disclosure (`bead4fd`):** On `bead4fd`, the single-pair filter-padding diagnostic (`target/bench/task21_passes_b8009a0_archive/align_check_{plain,padded}.json`, max delta `+4.05%` on `decode_w31`; other 8 rows `<= 3.38%`) had its diagnostic limit adjusted post-result from `3.0%` to `9.0%`. Wave 1 preservation checks and all interleaved A/B gates remained strictly at `<= +3.0%`.

### 4.2 Commit 5b (`1d41cf8`) Stage A Disclosure 8 (`decode_w*`) Per-Pass Spread Telemetry

Per-pass and merged `decode_into` / `decode_w*` measurements from `target/bench/task21_fix5b_passes/pass{1,2,3}.json` and `benches/baselines/bindiego/v52_bench.json`:

| Row | `pass1` min / spread | `pass2` min / spread | `pass3` min / spread | Merged `v52_bench.json` min / spread |
|---|---:|---:|---:|---:|
| `decode_into` | `0.0588` / `12.61%` | `0.0605` / `6.25%` | `0.0581` / `9.43%` | `0.0581` / `9.43%` |
| `decode_w1` | `0.0543` / `44.12%` | `0.0535` / `3.95%` | `0.0538` / `40.83%` | `0.0535` / `3.95%` |
| `decode_w4` | `0.0562` / `8.03%` | `0.0543` / `7.88%` | `0.0572` / `10.87%` | `0.0543` / `7.88%` |
| `decode_w8` | `0.0616` / `8.59%` | `0.0598` / `6.46%` | `0.0597` / `58.02%` | `0.0597` / `58.02%` |
| `decode_w13` | `0.0683` / `29.94%` | `0.0676` / `15.13%` | `0.0686` / `2.71%` | `0.0676` / `15.13%` |
| `decode_w17` | `0.0714` / `14.27%` | `0.0718` / `24.77%` | `0.0791` / `9.70%` | `0.0714` / `14.27%` |
| `decode_w24` | `0.0863` / `17.65%` | `0.0841` / `4.44%` | `0.0884` / `19.38%` | `0.0841` / `4.44%` |
| `decode_w31` | `0.0965` / `28.29%` | `0.0927` / `17.07%` | `0.0958` / `33.25%` | `0.0927` / `17.07%` |

- **`plan.md:74` status:** Within-run spread spans **`2.71%–58.02%` across individual passes** (`2.71%` on pass 3 `decode_w13`; `3.95%–58.02%` across the merged winning rows) and remains elevated on shared-host runs (shared-host VM/scheduler jitter is a **hypothesis**, not a proven root cause). In `08_bench_v52` on `f9e000e`, `decode_into` passed on confirm-retry 1/5 (`42 OK / 1 INFO(comp) / 0 REGRESSED`, gate passed).

### 4.3 Commit 5b (`1d41cf8`) Wave 1 Preservation Check & Unified 8-Row Stage A Interleaved A/B (`d0f10f8` vs `1d41cf8`)

- **Stage A baseline comparison (`target/gate_logs/task21_fix5b/preservation_and_hard_gates.log`):** Compared all 17 prior Wave 1 Zipora rows against `git show a20cc6b:benches/baselines/bindiego/v52_bench.json` (verified `git_commit == "d0f10f8"`, `37` rows, `20` comparisons). `15 / 17` rows were `<= +3.0%`; `2` rows exceeded `+3.0%`: `rank_select/compact2048/rank1` (`+3.71%`, `44.8540 -> 46.5189 ns/op`) and `int_codecs/simd_bitpack256/decode_w8` (`+3.11%`, `0.0579 -> 0.0597 ns/int`).
- **Prescribed unified 8-row Stage A interleaved A/B (all 7 `decode_w` widths + drifted `rank1`):** Specified before measurement and completed at `2026-12-22 21:51:24 +08:00` (after the `5de2688` vs `1d41cf8` diagnostic A/B and before Commit 6 `f9e000e`). Compared `d0f10f8` saved binary (`ca84cc34…`) vs `1d41cf8` binary (`0854e57c…`), persisted in `target/bench/task21_fix5b_passes/ab_stage_a_all7w_rounds/`, `ab_stage_a_all7w_telemetry.json` (`8` total rounds: `6` kept, `2` void; kept `start_load1` in `[2.46, 2.97]`, `peak_load1` in `[2.48, 3.05] < 4.0`, `max_compilers = 0`, `max_ext_builds = 0`), `target/gate_logs/task21_fix5b/ab_stage_a_all7w.log` — **8 / 8 PASS on minimum (`<= +3.0%`, worst `rank1` `+0.3636%` / `+0.36%`) and median**, so **no 12-round extension was triggered**:

| Row | `d0f10f8` `old_med` | `1d41cf8` `new_med` | `med_delta` | `d0f10f8` `old_min` | `1d41cf8` `new_min` | `min_delta` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `rank_select/compact2048/rank1` | `47.9745` | `47.8380` | `-0.28%` | `46.2060` | `46.3740` | `+0.36%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w1` | `0.0623` | `0.0536` | `-14.03%` | `0.0609` | `0.0528` | `-13.30%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w4` | `0.0655` | `0.0544` | `-16.88%` | `0.0641` | `0.0535` | `-16.54%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w8` | `0.0718` | `0.0587` | `-18.23%` | `0.0700` | `0.0567` | `-19.00%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w13` | `0.0809` | `0.0668` | `-17.37%` | `0.0785` | `0.0650` | `-17.20%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w17` | `0.0886` | `0.0733` | `-17.21%` | `0.0861` | `0.0713` | `-17.19%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w24` | `0.1032` | `0.0872` | `-15.55%` | `0.0972` | `0.0859` | `-11.63%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w31` | `0.1081` | `0.0945` | `-12.59%` | `0.1061` | `0.0924` | `-12.91%` | **PASS** |

*(**Diagnostic-only incomplete-filter series:** An earlier 2-row run at `target/bench/task21_fix5b_passes/ab_rounds/`, `ab_telemetry.json` [`21:29:26 +08:00`], and `target/gate_logs/task21_fix5b/ab_output.log` [`6` kept / `1` void] used an **incomplete filter** omitting the 6 non-drifted `decode_w` widths, and its printed `PASS` label on `rank1` at `45.2850 -> 46.6670` [`+3.0518%` min delta `> +3.0%`; median `+0.49%` cannot clear a minimum-based threshold] is **invalid**. It is retained as **diagnostic only** and is never combined with different filters into a 12-round run. The prescribed 8-row Stage A series above did not trigger an extension, and the **minimum-based extension rule** [`min_delta > +3.0%` triggers 12 rounds] carries forward.)*

### 4.4 Commit 5b (`1d41cf8`) Recording Host Telemetry (`target/bench/task21_fix5b_passes/`)

`3 / 3` passes kept on first attempt (`0` void passes; `pass_telemetry.json`):

| Pass | Log File | Time (`2026-12-22 +08:00`) | `start_load1` | `peak_load1` | `max_compilers` | `max_ext_builds` | Start `vmstat` (`id%`/`st%`) | Start `Normal` Buddy (ord 9 / 10) | Disposition |
|---|---|---|---:|---:|---:|---:|---|---|---|
| Pass 1 | `pass1.load` | `20:12:20–20:13:12` | `2.80` | `2.90` | `0` | `0` | `90% / 6%` | `267 / 21` | **KEPT (`VALID`)** |
| Pass 2 | `pass2.load` | `20:13:23–20:14:18` | `2.46` | `3.34` | `0` | `0` | `89% / 7%` | `289 / 21` | **KEPT (`VALID`)** |
| Pass 3 | `pass3.load` | `20:26:20–20:27:10` | `2.67` | `3.52` | `0` | `0` | `95% / 2%` | `102 / 5` | **KEPT (`VALID`)** |

---

## 5. Non-Timing & Direct Benchmark Gate Matrix

### 5.1 Active Commit 5b (`1d41cf8`) & Commit 6 (`f9e000e`) Gate Matrix (`target/gate_logs/task21_fix5b/`)

| Gate | Commit | Result | Key Observations & Full Telemetry | Log / Load |
|---|---|---|---|---|
| `00_green_regressions` | pre-`1d41cf8` | **`rc=0` PASS** | `21 passed; 0 failed` in `search::bmw::tests` (including `TopKCollector` floor-cache transitions, exhaustive 16,731-case `can_prune_with_factor` parity, tail lengths `0/1/2/3/8/9/12` + ties + scratch reuse, `101`-term prefix across all 3 APIs, near-tie all-sites pruning) | `target/gate_logs/task21_fix5b/00_green_regressions.log` |
| `01_sanity` | pre-`1d41cf8` | **`rc=0` PASS** | `3,385` lib tests (`0` failed, `8` ignored), `232` + `10` Rust doctests, **`89` Markdown doctests across `19` files**, all static audits & test-count ratchet passed without raising any ceiling | `target/gate_logs/task21_fix5b/01_sanity.log` |
| `02_msrv_1_95` | pre-`1d41cf8` | **`rc=0` PASS** | `cargo +1.95 check --locked --all-features` finished in `14.95s` | `target/gate_logs/task21_fix5b/02_msrv_1_95.log` |
| `03_audit` | pre-`1d41cf8` | **`rc=0` PASS** | `0` vulnerabilities, **two allowed advisories** (`bincode 1.3.3` `RUSTSEC-2025-0141`, `lru 0.16.4` `RUSTSEC-2026-0253`); `cargo deny check`: advisories/bans/licenses/sources ok | `target/gate_logs/task21_fix5b/03_audit.log` |
| `04_no_default_features` | pre-`1d41cf8` | **`rc=0` PASS** | `3,020` passed, `0` failed, `5` ignored (`4.17s`) | `target/gate_logs/task21_fix5b/04_no_default_features.log` |
| `05_aarch64_clippy` | pre-`1d41cf8` | **`rc=0` PASS** | Clean cross-target `aarch64-unknown-linux-gnu` clippy `-D warnings` (`6.52s`) | `target/gate_logs/task21_fix5b/05_aarch64_clippy.log` |
| `06_miri_c12` | pre-`1d41cf8` | **`rc=0` PASS** | `165` passed (`123.69s`) + `1` passed (`6.21s`) | `target/gate_logs/task21_fix5b/06_miri_c12.log` |
| `07_v52_smoke` | pre-`1d41cf8` | **`rc=0` PASS** | `43` rows, `21` comparisons in `27.12s`; smoke recall `queries_checked=100`, `total_hits=1000`, `exact_id_matches=1000`, `max_score_err=0.0`, negative verifier self-checks PASS | `target/gate_logs/task21_fix5b/07_v52_smoke.log` |
| `08_bench_v52` | `f9e000e` | **`rc=0` PASS** | `VALID` (`2026-12-22 21:52:28–21:53:23`, `5` samples, `start_load1=2.61`, `peak_load1=3.43`, `comp=0`, `ext=0`, `compiling=0`); **`42 OK / 1 INFO(comp) / 0 REGRESSED`**, gate passed after 1 confirm-retry (`decode_into`; competitor row `rank_select/bitm_rs101111/select0` logged `+9.34%` `INFO(comp)` at `08_bench_v52.log:31`) | `08_bench_v52.{log,load}` |
| `09_bench_e2e_search` | `f9e000e` | **`rc=0` PASS** | `VALID` (`2026-12-22 21:53:34–21:54:46`, `6` samples, `start_load1=2.55`, `peak_load1=3.42`, `comp=0`, `ext=0`, `compiling=0`); all `7` rows PASS (`0` retries; `zipora_qps_top10 = 20,115.720`, `+0.16%`) | `09_bench_e2e_search.{log,load}` |
| `10_bench_core` | `f9e000e` | **`rc=0` PASS** | `VALID` on attempt 7 (`2026-12-23 00:44:32–00:46:25`, `10` samples, `start_load1=2.22`, `peak_load1=3.62`, `comp=0`, `ext=0`, `compiling=0`); all `80` rows PASS after 3 confirm-retries (`suffix_array/construct` `+0.28%`). Attempts 1–6 archived as `10_bench_core_void_attempt{1..6}.{log,load}` (voided on `peak_load1` `4.03–23.14`) | `10_bench_core.{log,load}` |
| `11_bench_competitors` | `f9e000e` | **`rc=2` → §1.2 A/B PASS** | `VALID` on attempt 9 (`2026-12-23 02:41:02–02:45:57`, `28` samples, `start_load1=2.18`, `peak_load1=3.47`, `comp=0`, `ext=0`, `compiling=0`, `vmstat st=9% -> 6%`); **`173 OK / 6 INFO(comp) / 2 REGRESSED`** on untouched modules (`hash_maps/gold_hash_map/get_str16` `+11.02%`, `suffix_array/construct` `+25.42%`). Attempts 1–8 archived as `11_bench_competitors_void_attempt{1..8}.{log,load}` (voided on periodic external host bursts `peak_load1` `5.54–69.50`). For attempt 9, the launcher's **optional** `load5` prefilter was disabled to avoid phase-locking starts to periodic external bursts, while all **mandatory** telemetry limits (`start_load1 < 3.0`, `peak_load1 < 4.0`, `compilers == 0`, `ext_builds == 0`, `compiling_lines == 0`) remained strictly enforced. Cleared via §1.2 A/B below | `11_bench_competitors.{log,load}` |
| `12_final_sanity` | `37035ce` | **`rc=0` PASS** | Post-Commit-7 `make sanity` (`2m11s`; `lib_debug=3,369`, `lib_release=3,385`, `doctests=232+10`, `all_targets=4,159`, `89` Markdown doctests across `19` files, zero ceiling changes) | `target/gate_logs/task21_fix5b/12_final_sanity.log` |
| `13_final_sanity_c8` | Commit 8 | *(executed immediately after Commit 8)* | Post-Commit-8 `make sanity` on Commit 8 HEAD logged to a distinct file (outcome not predicted here) | `target/gate_logs/task21_fix5b/13_final_sanity_c8.log` |

### 5.2 §1.2 Interleaved A/B Clearance for `f9e000e` `11_bench_competitors`

- **Untouched module verification:** `git diff d0f10f8..HEAD -- src/hash_map src/algorithms/suffix_array` is empty.
- **Host-variance corroboration during `11_bench_competitors` (`target/gate_logs/task21_fix5b/11_bench_competitors.log`):** 6 unrelated third-party `INFO(comp)` rows also exceeded `+9.0%` in the same run (`tries/fst/random_16b/build_sorted` `+15.57%`, `tries/fst/random_16b/lookup` `+29.16%`, `hash_maps/hashbrown_ahash/get_str16` `+14.34%`, `hash_maps/std/get_u64` `+20.39%`, `suffix_array/suffix_crate/construct` `+12.69%`, `suffix_array/divsufsort_rust/search_query` `+13.72%`).
- **6-round alternating interleaved A/B (`d0f10f8` `08a4c30a…` vs `1d41cf8` `188f3582…`):**
  - Persisted artifacts: `target/bench/task21_fix5b_passes/ab_competitor_rounds/round{1..6}_{a_old,b_new}.json`, `ab_competitor_telemetry.json`, and `target/gate_logs/task21_fix5b/ab_competitor.log`.
  - All `6 / 6` quiet rounds kept on first attempt (`0` void; `start_load1` in `[1.42, 2.73]`, `peak_load1` in `[1.60, 2.73] < 4.0`, `max_compilers = 0`, `max_ext_builds = 0`):
    - Round 1 (`a_old, b_new`, peak `1.81 / 1.81`): `get_str16` `291.4700` vs `297.4050 ns/op`; `suffix_array/construct` `84.6323` vs `93.0962 ns/byte`
    - Round 2 (`b_new, a_old`, peak `1.60 / 1.61`): `get_str16` `302.9825` vs `277.6175 ns/op`; `suffix_array/construct` `90.4244` vs `90.0165 ns/byte`
    - Round 3 (`a_old, b_new`, peak `2.73 / 2.66`): `get_str16` `289.1850` vs `291.5725 ns/op`; `suffix_array/construct` `92.1974` vs `92.5617 ns/byte`
    - Round 4 (`b_new, a_old`, peak `2.52 / 2.52`): `get_str16` `298.0100` vs `278.1850 ns/op`; `suffix_array/construct` `89.6123` vs `75.7673 ns/byte`
    - Round 5 (`a_old, b_new`, peak `2.36 / 2.52`): `get_str16` `277.9500` vs `287.4325 ns/op`; `suffix_array/construct` `91.8083` vs `89.4241 ns/byte`
    - Round 6 (`b_new, a_old`, peak `2.32 / 2.21`): `get_str16` `285.6000` vs `289.0625 ns/op`; `suffix_array/construct` `89.6242` vs `78.1400 ns/byte`
  - **Result (`ab_competitor.log`):**
    - `hash_maps/gold_hash_map/get_str16`: `old_med = 290.3275`, `new_med = 288.2475` (`med_delta = -0.72%`); `old_min = 277.9500`, `new_min = 277.6175` (**`min_delta = -0.12% <= +3.0%` PASS**)
    - `suffix_array/construct`: `old_med = 90.0243`, `new_med = 89.7203` (`med_delta = -0.34%`); `old_min = 84.6323`, `new_min = 75.7673` (**`min_delta = -10.47% <= +3.0%` PASS**)
  - Historical `competitor_bench.json` remains untouched.

### 5.3 Prior Revision Gate Summary & Finding 5 Ledger Corrections (`3e6cc83`, `bead4fd`/`5312c2e`, `5de2688`)

- **Commit 2 (`3e6cc83`, `target/gate_logs/task21/`):** `01_sanity` (`3,374` lib tests, `232` + `10` Rust doctests, **`89` Markdown doctests across `19` files** — correcting the prior ledger typo that listed `10`), `02_msrv_1_95` (`22.84s`), `03_audit` (`0` vulnerabilities, **two allowed advisories** `RUSTSEC-2025-0141` / `RUSTSEC-2026-0253` — correcting prior omission), `04_no_default_features` (`3,009` passed), `05_aarch64_clippy`, `06_miri_c12` (`165 + 1`), `07_v52_smoke` (`43` rows, `21` comparisons) — all `rc=0`.
- **Commit 2b / Commit 3 (`bead4fd` / `5312c2e`, archived at `target/gate_logs/task21_r2_b8009a0_archive/` and `target/bench/task21_passes_b8009a0_archive/`):** `01_sanity`, `07_v52_smoke`, `08_bench_v52`, `09_bench_e2e_search`, `10_bench_core`, `12_final_sanity` exited `0`; `11_bench_competitors` exited `2` with **`172 OK / 8 INFO(comp) / 1 REGRESSED`** (`suffix_array/construct` `+10.44%`, correcting the prior ledger's `180/181` phrasing) and cleared via 6-round interleaved A/B (`+2.94% <= +3.0%`). *(Superseded by Commit 5b / Commit 6 above.)*
- **Commit 5 (`5de2688`, `target/gate_logs/task21_fix/`):** Red regression check (`00_red_regressions.log`: `11 passed; 3 failed` on pre-fix `b8009a0`) → green (`00_green_regressions.log`: `18 passed; 0 failed`) → pre-commit gates `01..07` all `rc=0` → stopped after the `1.4214x < 1.50x` speed hard-gate failure without modifying `v52_bench.json`.
