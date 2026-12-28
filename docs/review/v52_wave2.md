# Zipora `v5.2.0` Stage B (Wave 2) Review Ledger

> **Scope:** Stage B / Wave 2 (`v5.2.0`). Recorded on `bindiego` (`x86_64`, `AMD EPYC 7B13`, `64` logical cores, `pinned_core = 23`, `PR_SET_THP_DISABLE = 1`, `BENCH_RUSTFLAGS = "-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32"`, `rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5`).
> **Active Baseline Provenance (`benches/baselines/bindiego/v52_bench.json`, recorded in Task 2.2 Commit 3 `cfa0856`):** `git_commit = 69b7b4d` (Task 2.2 Commit 2 `69b7b4d9b647dd6217941dd10153f39ccb8fe4bb`, non-dirty), `cargo_lock_sha256 = 7f08fa814c8e605b8f2fabf0ce0caee6665fb19072af2dba167f29471ba29c1a`, `binary_sha256 = 7510b0a1e833474c7209c13bf8ce22f05a208783cae2674ba1b3c446df3dc310`, baseline file SHA-256 = `e682dcf7beff70fc5f205f0b251a39132ce06f15175057a3e688050e4c722ac1` (`73` benchmark rows, `33` same-run comparisons, `56` space metrics).
> **Historical 197-comparison baselines (`core_bench.json`, `competitor_bench.json`, `e2e_search.json`)** remain untouched at Stage A (`d0f10f8` / `829022f`, see [`docs/review/v52_wave0_wave1.md`](v52_wave0_wave1.md)). `Cargo.lock`, `scripts/gate_baseline.txt`, and `docs/review/fuzz_soak.md` remain untouched; `scripts/audit_baseline.toml` added `fsa_load = 0` in Task 2.2 Commit 1 (`4434e90`) with zero ceiling increases (`max_total = 0`, `max_in_bounds = 130` unchanged).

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
| Task 2.1 (Commit 6) | `f9e000e467a035dfc1fd3ecd9395e80851266f0d` (`f9e000e`) | `benches/baselines/bindiego/v52_bench.json` | `bench(v52): record Task 2.1 corrected v52_bench baseline on Commit 5b (1d41cf8)` *(superseded by Task 2.2 Commit 3)* |
| Task 2.1 (Commit 7) | `37035cef4fd0b8486ff7fff006d2379c43288443` (`37035ce`) | `docs/review/v52_wave2.md` | `docs(review): update docs/review/v52_wave2.md with Task 2.1 Commit 5b/6 results and Finding 5 corrections` |
| Task 2.1 (Commit 8) | `6fb127d51d7ff147546e4ece98216f523fdcc5c1` (`6fb127d`) | `benches/baselines/bindiego/v52_bench.json`, `docs/review/v52_wave2.md` | `docs(review,bench): retain raw secondary_delta_pct in v52_bench.json and apply Task 2.1 ledger corrections` |
| Task 2.2 (Commit 1) | `4434e90e89eee1e67c6cecf6b4bc84ffee53f5f4` (`4434e90`) | `src/fsa/{cspp_trie,minimal_dawg,mod}.rs`, `src/lib.rs`, `benches/v52/{mod,tries}.rs`, `benches/v52_bench.rs`, `docs/format_spec.md`, `fuzz/*`, `Makefile`, `scripts/{audit_baseline.toml,index_audit.py}`, `tests/format_spec_golden_tests.rs` | `feat(fsa): add CsppTrie::build_from_sorted* and MinimalDawg (ZMDW v1)` *(missed `random_16b` build hard gate `1.9827x < 2.00x`; archived, never recorded as baseline)* |
| Task 2.2 (Commit 2) | `69b7b4d9b647dd6217941dd10153f39ccb8fe4bb` (`69b7b4d`) | `src/fsa/minimal_dawg.rs`, `fuzz/fuzz_targets/fuzz_minimal_dawg.rs`, `src/fsa/cspp_trie.rs` *(tests only)* | `perf(fsa): add registry hash tags and harden MinimalDawg builder/tests` |
| Task 2.2 (Commit 3) | `cfa0856e97f0d059add06c7e203dd8a632d266c4` (`cfa0856`) | `benches/baselines/bindiego/v52_bench.json` | `bench(v52): record Task 2.2 tries baseline (73 rows, 33 comparisons)` |
| Task 2.2 (Commit 4) | `cb788d07f3a2bc19166c502fbff8c6b6ef00b5c5` (`cb788d0`) | `docs/review/v52_wave2.md` | `docs(review): record Task 2.2 tries results and gate ledger` |
| Task 2.2 (Commit 5) | *(this commit)* | `docs/review/v52_wave2.md` | `docs(review): apply Task 2.2 ledger corrections and add per-round A/B and mixed-pass tables` |

### Preserved Bench Binary Archives (Outside `target/`) & Active `69b7b4d` Executables

| Revision | Location | `v52_bench` SHA-256 | `core_bench` SHA-256 | `competitor_bench` SHA-256 | `e2e_search_bench` SHA-256 |
|---|---|---|---|---|---|
| Stage A (`d0f10f8`) | `/usr/local/google/home/binwu/ace/zipora_saved_bins/d0f10f8/` | `ca84cc3462702564f23ca06f2afe3b841758baef61b99a25372c447c9b861975` | `bbd2f309fe6b158ecb38316e94f799946c3418a42322f4c08e454e1ca81de47e` | `08a4c30abe7e80d7906000204a8e1e4a19c0da18fc5b5305ef5983da4c0edd55` | `66a37aa1ba2c208b6c2b2b22c9d0a18c881844ed9bae6ab950ccfd45325925e0` |
| Pre-fix (`b8009a0` / `bead4fd`) | `/usr/local/google/home/binwu/ace/zipora_saved_bins/b8009a0_bead4fd/` | `72f5db0766892bae9b962ccb467c5782c44198a2969fc22535cc4d2046573fb0` | `37625c737401281f2bf5b44588f551097fa982b946663804ccdb25fe729b619a` | `3429224ddec9779169526b8061b9644f32401e3e14c4b85ac9f12fb5826c37dc` | `79df25bc4f7484942d54318a7040321ebb22a989ee3dc27851ecae9c1d5d2298` |
| Commit 5 (`5de2688`) | `/usr/local/google/home/binwu/ace/zipora_saved_bins/5de2688/` | `cabdcd1269d0567152d74c037d454ef879a21275f78e2f921bfb4e49091d5915` | `d2f6b6783e14f0da36eaaa6f2d15407221e122694d86c81e6cc17e408cf6e480` | `5ff23fa5071c47fcbf9dccb473b433879c2d676bf849dcf8d0b2d99101aa0ef9` | `146f70b9db49e692fffb8ca4fbb2d01dd8d7d4318eead5b4887aa610f92a0f7f` |
| Task 2.1 Final / `pre_task_2.2` (`1d41cf8` / `6fb127d`) | `/usr/local/google/home/binwu/ace/zipora_saved_bins/pre_task_2.2/` | `0854e57c950589f773bcab36eef9ebb90f4271bbfc8bd9bfa9bdb5c8ea1bb124` | `0e40edd77c3587aac89ba19be704d0217651e28c1d1b18b2d098c04ee1351b42` | `188f35821a173334a8fc410437411dcdc6ccc37bbf91dceb7a56ab89185e3028` | `001c5e905b173240bb0c16e95b6a45414653e10bd95818a9d4e6c03e43904bbc` |
| Task 2.2 Commit 1 (`4434e90`) | `/usr/local/google/home/binwu/ace/zipora_saved_bins/task22_4434e90/` | `10f058d81ee92e6ea7e9b2837a7fba0db787c5e26309317610b113b14d9c5cfc` | `4da3c64934fc81409a126110f538eeb0beb43605b2a09f8820bbcbbcf06da07d` | `93b375a39247b16c0882c4bb54e4cbb1feb356b07a341e957d2036bf9425d0a0` | `6485ec00b3a4e9ecc92c04b5cfe2349434d257f6efb79c2f27d52ee526b726b9` |
| Active Task 2.2 Commit 2 (`69b7b4d`) | `target/release/build/zipora/*/out/` (`target/bench/task22_passes/all_bench_bins.json`) | `7510b0a1e833474c7209c13bf8ce22f05a208783cae2674ba1b3c446df3dc310` | `6ba279acb7ba2b5dd4ee775cc65aaa49ce2ad7c3d1fafe2345d70dbe827b23b9` | `bdb4abd95ee8f0a956c6ca571c72111a14f0836cb28aefee07083520a6cbd0ec` | `ac915904894ef424d7a1100da2afb1bbc51af66d232d28be4afb27b8941a2b43` |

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
| `12_final_sanity` | `37035ce` | **`rc=0` PASS** | Post-Commit-7 `make sanity` (logged interval `1m53s`, `2026-12-23T10:07:44`–`10:09:37 +08:00`, correcting prior `2m11s` typo; `lib_debug=3,369`, `lib_release=3,385`, `doctests=232` passed + `8` ignored, `all_targets=4,159`, `89` Markdown doctests across `19` files, zero ceiling changes) | `target/gate_logs/task21_fix5b/12_final_sanity.log` |
| `13_final_sanity_c8` | `6fb127d` | **`rc=0` PASS** | Post-Commit-8 `make sanity` (logged interval `3m21s`, `2026-12-23T23:00:21`–`23:03:42 +08:00`; `lib_debug=3,369`, `lib_release=3,385`, `doctests=232` passed + `8` ignored, `all_targets=4,159`, `89` Markdown doctests across `19` files) | `target/gate_logs/task21_fix5b/13_final_sanity_c8.log` |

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

---

## 6. Task 2.2 (`CsppTrie::build_from_sorted*` & `MinimalDawg` `ZMDW` v1) — Scorecard, Full Standing & Technical Verification

### 6.1 Hard-Gate & Soft-Bar Scorecard (`69b7b4d` / `cfa0856`)

All active metrics below are verbatim from `benches/baselines/bindiego/v52_bench.json` (3-pass minimum on Task 2.2 Commit 2 `69b7b4d`, `73` benchmark rows, `33` same-run comparisons, `56` space metrics; file SHA-256 `e682dcf7beff70fc5f205f0b251a39132ce06f15175057a3e688050e4c722ac1`) and `target/gate_logs/task22/08b_v52_merged_validate.log` (`1` positive + `9` negative self-test controls PASS).

| Check | Class | Measured (`v52_bench.json`, `cfa0856`) | Threshold | Margin / Note | Status |
|---|---|---:|---:|---|---|
| `CsppTrie::build_from_sorted` fragmentation (3 datasets) | **HARD** | `0.0 B` (`url_paths`, `random_16b`, `shared_prefix`) | `== 0.0 B` | Sorted-only zero fragmentation (`benches/v52/tries.rs:348-424` benchmarks `build_from_sorted` only); dynamic `cspp_insert` remains `2,212 / 5,548 / 4,056 B` | **PASS** |
| `CsppTrie::build_from_sorted` `bytes_per_key` vs `cspp_insert` | **HARD** | `15.697908`, `23.406252`, `9.601076 B/k` | `<= cspp_insert` | Exact parity (`0.000000 B/k` diff) across all 3 benchmarked 1M-key datasets | **PASS** |
| `CsppTrie::build_from_sorted` build speedup vs `cspp_insert` | **HARD** | `0.4131x` (`url_paths`), `0.5653x` (`random_16b`), `0.3165x` (`shared_prefix`) | `<= 0.70x` | `2.42x`, `1.77x`, `3.16x` faster than dynamic insert (`40.49/98.01`, `45.81/81.03`, `26.33/83.18 ns/k`) | **PASS** |
| `MinimalDawg` serialized `ZMDW` v1 space (`url_paths` / `random_16b` / `shared_prefix`) | **HARD** | `0.7104 B/k` (`710,446 B`) / `16.0112 B/k` (`16,011,182 B`) / `185 B` (`0.000185 B/k`) | `<= 0.90` / `<= 17.00` / `<= 256 B` | `-16.75%`, `-3.21%`, `-29.66%` smaller than `fst::Set` (`0.8534`, `16.5429`, `263 B`); builder RAM tracked separately (§6.3) | **PASS** |
| `MinimalDawg` vs `fst::Set` `random_16b` sorted build | **HARD** | `557.5405` vs `1,425.1103 ns/key` | `>= 2.00x` (`<= 0.50x` time) | **`2.5561x`** (`0.3912x` time, `-60.88%`; per-pass `2.4828x`, `2.5920x`, `2.5880x`) | **PASS** |
| New Task 2.2 `v52_bench` comparisons (`#22..#33`) | **HARD** | `12 / 12 LEADING` | `12 / 12 LEADING` | All 6 `MinimalDawg vs fst::Set` and all 6 `CsppTrie (sorted) vs qp_trie::Trie` rows `LEADING` | **PASS** |
| `MinimalDawg` vs `fst::Set` lookup ratios (3 datasets) | SOFT | `0.5211x`, `0.7985x`, `0.4463x` | `<= 0.85x` | `1.9191x`, `1.2523x`, `2.2404x` faster than `fst::Set` | **PASS** |
| `CsppTrie (sorted)` vs `cspp_insert` lookup ratios (3 datasets) | SOFT | `0.8419x`, `0.8927x`, `0.6921x` | `<= 1.00x` | Faster than dynamic insert on all 3 datasets (`261.02/310.02`, `285.39/319.70`, `125.65/181.55 ns/op`) | **PASS** |
| Preserved Task 2.1 search hard gates on `cfa0856` | **HARD** | `1.5792x` (`53,241.55` vs `84,080.30 ns/q`), `1.6903 B/p`, `9,995/9,995` exact IDs (`1,000` queries), `max_score_err = 0.0` | `>= 1.50x`, `<= 1.75 B/p`, exact parity | All 4 `search/verify_*` counters verified in every pass and merged report | **PASS** |
| Disclosure 4 (`select0` vs `vers_vecs::RsVec` & `bitm`) | Disclosure | `147.2912` vs `150.8688 ns/op` (`-2.37%`) and vs `151.8064 ns/op` (`-2.97%`) | `<= +3.0%` for `LEADING` | Both **`LEADING`** on `cfa0856` | **LEADING** |

### 6.2 Full `v52_bench` Standing (`29 / 33 LEADING` in Merged Baseline `cfa0856`)

- **Winning-pass summary across all `73` rows (`target/bench/task22_passes/merge_report.json`):** **`34` from Pass 1, `22` from Pass 2, `17` from Pass 3** (`34 / 22 / 17`). Across all `33` comparisons, `21` pair Zipora and competitor rows that won different passes (`8` in `#22..#33` below and `13` in `#1..#21` immediately following).
- **Standing distinction:** The merged baseline (`benches/baselines/bindiego/v52_bench.json`, `target/bench/task22_passes/merge_report.json` SHA-256 `a95afdac465a6cdcdac55c90719031470fe068a35f3f9e0b7b84bebc1486f6cf`) stands at **`29 / 33 LEADING`** (`4 GAP` rows), distinct from the **`30 / 33`** count in Gate 09's single-run direct comparison table:
  - `#5 rank_select/compact2048/select1` vs `bitm::RankSelect101111`: `141.4730` vs `135.8415 ns/op` (**`+4.15%` `GAP`**; Zipora is only **`+1.04%`** vs Stage A `a20cc6b` `140.0168 ns/op`). **Flagged for binding Task 2.3 review.**
  - `#13 entropy/huffman4x/encode_64kib` vs `zstd_huf0`: `1.2105` vs `0.8553 ns/byte` (`+41.53%`, `GAP`).
  - `#17 entropy/huffman4x/decode_64kib` vs `zstd_huf0`: `0.8319` vs `0.5609 ns/byte` (`+48.32%`, `GAP`).
  - `#21 search/bmw/all_10k_queries` vs `tantivy (BM25)`: `53,241.5498` vs `84,080.2973 ns/query` (`1.5792x`, `-36.68%` primary; `1.6903` vs `1.2269 B/p`, `+37.76%` secondary expected `GAP`).

#### Mixed-Pass Prior-Suite Comparisons (`#1–5, #7, #9, #14, #15, #17, #19–21`, Same-Pass Ratios from `merge_report.json`)

| # | Category & Operation | Zipora vs Competitor | Zipora Min (Pass) | Comp Min (Pass) | Merged Speedup (Delta) | Same-Pass Speedups (`p1` / `p2` / `p3`) | Verdict |
|---:|---|---|---:|---:|---:|---|---|
| 1 | `rank_select` `rank1 (1 Gbit)` | `RankSelect2048` vs `vers_vecs::RsVec` | `46.5070` (`p1`) | `56.5320` (`p2`) | `1.2156x` (`-17.73%`) | `1.2259x` (`-18.43%`) / `1.2137x` (`-17.61%`) / `1.2029x` (`-16.87%`) | **LEADING** |
| 2 | `rank_select` `select1 (1 Gbit)` | `RankSelect2048` vs `vers_vecs::RsVec` | `141.4730` (`p1`) | `158.4318` (`p2`) | `1.1199x` (`-10.70%`) | `1.1309x` (`-11.57%`) / `1.1090x` (`-9.83%`) / `1.0732x` (`-6.82%`) | **LEADING** |
| 3 | `rank_select` `select0 (1 Gbit)` | `RankSelect2048` vs `vers_vecs::RsVec` | `147.2912` (`p3`) | `150.8688` (`p2`) | `1.0243x` (`-2.37%`) | `1.0606x` (`-5.72%`) / `0.9724x` (`+2.84%`) / `1.0597x` (`-5.64%`) | **LEADING** |
| 4 | `rank_select` `rank1 (1 Gbit)` | `RankSelect2048` vs `bitm::RankSelect101111` | `46.5070` (`p1`) | `50.7690` (`p2`) | `1.0916x` (`-8.39%`) | `1.1149x` (`-10.31%`) / `1.0900x` (`-8.26%`) / `1.0918x` (`-8.41%`) | **LEADING** |
| 5 | `rank_select` `select1 (1 Gbit)` | `RankSelect2048` vs `bitm::RankSelect101111` | `141.4730` (`p1`) | `135.8415` (`p2`) | `0.9602x` (`+4.15%`) | `1.0426x` (`-4.08%`) / `0.9508x` (`+5.17%`) / `0.9174x` (`+9.01%`) | `GAP` |
| 7 | `int_codecs` `encode_deltas` | `SimdBitPack256` vs `bitpacking::BitPacker4x` | `0.2115` (`p2`) | `0.2743` (`p1`) | `1.2969x` (`-22.89%`) | `1.1742x` (`-14.84%`) / `1.3522x` (`-26.05%`) / `1.3003x` (`-23.10%`) | **LEADING** |
| 9 | `int_codecs` `decode_into` | `SimdBitPack256` vs `bitpacking::BitPacker4x` | `0.0586` (`p1`) | `0.0822` (`p2`) | `1.4027x` (`-28.71%`) | `1.4556x` (`-31.30%`) / `1.2250x` (`-18.37%`) / `1.4249x` (`-29.82%`) | **LEADING** |
| 14 | `entropy` `encode_64kib (Huffman4x)` | `Huffman4x` vs `huffman-compress` | `1.2105` (`p3`) | `18.7428` (`p2`) | `15.4835x` (`-93.54%`) | `15.4811x` (`-93.54%`) / `15.4287x` (`-93.52%`) / `15.5134x` (`-93.55%`) | **LEADING** |
| 15 | `entropy` `encode_64kib (Tans)` | `Tans` vs `zstd_fse (raw libzstd)` | `2.0639` (`p1`) | `2.0517` (`p2`) | `0.9941x` (`+0.59%`) | `1.1941x` (`-16.25%`) / `0.9915x` (`+0.85%`) / `0.9963x` (`+0.37%`) | **LEADING** |
| 17 | `entropy` `decode_64kib (Huffman4x)` | `Huffman4x` vs `zstd_huf0 (raw libzstd)` | `0.8319` (`p1`) | `0.5609` (`p3`) | `0.6742x` (`+48.32%`) | `0.6745x` (`+48.26%`) / `0.5722x` (`+74.77%`) / `0.5528x` (`+80.91%`) | `GAP` |
| 19 | `entropy` `decode_64kib (Tans)` | `Tans` vs `zstd_fse (raw libzstd)` | `1.4330` (`p1`) | `1.8263` (`p3`) | `1.2745x` (`-21.54%`) | `1.2852x` (`-22.19%`) / `1.2080x` (`-17.22%`) / `1.1796x` (`-15.22%`) | **LEADING** |
| 20 | `entropy` `decode_64kib (Tans)` | `Tans` vs `constriction (ANS)` | `1.4330` (`p1`) | `6.1212` (`p2`) | `4.2716x` (`-76.59%`) | `4.2852x` (`-76.66%`) / `3.9896x` (`-74.93%`) / `3.9645x` (`-74.78%`) | **LEADING** |
| 21 | `search` `all_10k_queries` | `BmwIndex` vs `tantivy (BM25)` | `53,241.5498` (`p1`) | `84,080.2973` (`p3`) | `1.5792x` (`-36.68%`) | `1.5838x` (`-36.86%`) / `1.6124x` (`-37.98%`) / `1.5687x` (`-36.25%`) | `GAP` *(expected)* |

#### New Task 2.2 Comparisons (`#22..#33`, Merged Minima + Per-Pass Paired Ratios)

| # | Dataset & Operation | Zipora vs Competitor | Unit | Zipora Min (Pass) | Comp Min (Pass) | Merged Speedup (Delta) | Per-Pass Paired Ratios (`p1` / `p2` / `p3`) | Secondary (`B/k`, Z vs C) | Sec Delta | Verdict |
|---:|---|---|---|---:|---:|---:|---|---|---:|---|
| 22 | `url_paths` `build_sorted` | `MinimalDawg` vs `fst::Set` | `ns/key` | `189.4355` (`p2`) | `352.1003` (`p1`) | `1.8587x` (`-46.20%`) | `1.8157x` / `1.9005x` / `1.8968x` | `0.7104` vs `0.8534` | `-16.75%` | **LEADING** |
| 23 | `url_paths` `lookup` | `MinimalDawg` vs `fst::Set` | `ns/op` | `219.2425` (`p1`) | `420.7550` (`p1`) | `1.9191x` (`-47.89%`) | `1.9191x` / `1.9053x` / `1.9134x` | `0.7104` vs `0.8534` | `-16.75%` | **LEADING** |
| 24 | `url_paths` `build_sorted` | `CsppTrie (sorted)` vs `qp_trie::Trie` | `ns/key` | `40.4879` (`p2`) | `133.0401` (`p1`) | `3.2859x` (`-69.57%`) | `3.2753x` / `3.2938x` / `3.2558x` | `15.6979` vs `119.0665` | `-86.82%` | **LEADING** |
| 25 | `url_paths` `lookup` | `CsppTrie (sorted)` vs `qp_trie::Trie` | `ns/op` | `261.0200` (`p1`) | `502.0598` (`p3`) | `1.9235x` (`-48.01%`) | `1.9547x` / `1.9353x` / `1.8431x` | `15.6979` vs `119.0665` | `-86.82%` | **LEADING** |
| 26 | `random_16b` `build_sorted` | `MinimalDawg` vs `fst::Set` | `ns/key` | `557.5405` (`p3`) | `1,425.1103` (`p1`) | `2.5561x` (`-60.88%`) | `2.4828x` / `2.5920x` / `2.5880x` | `16.0112` vs `16.5429` | `-3.21%` | **LEADING** |
| 27 | `random_16b` `lookup` | `MinimalDawg` vs `fst::Set` | `ns/op` | `431.6798` (`p1`) | `540.6075` (`p2`) | `1.2523x` (`-20.15%`) | `1.3271x` / `1.1784x` / `1.2365x` | `16.0112` vs `16.5429` | `-3.21%` | **LEADING** |
| 28 | `random_16b` `build_sorted` | `CsppTrie (sorted)` vs `qp_trie::Trie` | `ns/key` | `45.8089` (`p2`) | `136.0703` (`p1`) | `2.9704x` (`-66.33%`) | `2.9474x` / `3.0389x` / `2.9983x` | `23.4063` vs `93.6035` | `-74.99%` | **LEADING** |
| 29 | `random_16b` `lookup` | `CsppTrie (sorted)` vs `qp_trie::Trie` | `ns/op` | `285.3875` (`p2`) | `615.4150` (`p3`) | `2.1564x` (`-53.63%`) | `2.0823x` / `2.2270x` / `2.1011x` | `23.4063` vs `93.6035` | `-74.99%` | **LEADING** |
| 30 | `shared_prefix` `build_sorted` | `MinimalDawg` vs `fst::Set` | `ns/key` | `39.1327` (`p3`) | `92.3495` (`p3`) | `2.3599x` (`-57.63%`) | `2.4436x` / `2.3655x` / `2.3599x` | `0.0002` vs `0.0003` | `-29.66%` | **LEADING** |
| 31 | `shared_prefix` `lookup` | `MinimalDawg` vs `fst::Set` | `ns/op` | `115.5175` (`p2`) | `258.8075` (`p2`) | `2.2404x` (`-55.37%`) | `2.2424x` / `2.2404x` / `2.2318x` | `0.0002` vs `0.0003` | `-29.66%` | **LEADING** |
| 32 | `shared_prefix` `build_sorted` | `CsppTrie (sorted)` vs `qp_trie::Trie` | `ns/key` | `26.3261` (`p1`) | `131.0652` (`p1`) | `4.9785x` (`-79.91%`) | `4.9785x` / `3.2138x` / `4.8795x` | `9.6011` vs `114.1335` | `-91.59%` | **LEADING** |
| 33 | `shared_prefix` `lookup` | `CsppTrie (sorted)` vs `qp_trie::Trie` | `ns/op` | `125.6475` (`p3`) | `531.3500` (`p1`) | `4.2289x` (`-76.35%`) | `3.8789x` / `3.1412x` / `4.2768x` | `9.6011` vs `114.1335` | `-91.59%` | **LEADING** |

#### Internal `cspp_insert` Baseline Rows & `cspp_sorted / cspp_insert` Ratios (`1M` Keys per Dataset)

| Dataset | Op | `cspp_sorted` Min (Pass) | `cspp_insert` Min (Pass) | Merged Ratio | Per-Pass Ratios (`p1` / `p2` / `p3`) | `cspp_sorted` `med` / `p95` / `spread` | `cspp_insert` `med` / `p95` / `spread` |
|---|---|---:|---:|---:|---|---|---|
| `url_paths` | `build` (`ns/key`) | `40.4879` (`p2`) | `98.0121` (`p1`) | `0.4131x` | `0.4144x` / `0.3616x` / `0.4110x` | `41.2165` / `41.7339` / `3.08%` | `98.1182` / `99.5820` / `1.60%` |
| `url_paths` | `lookup` (`ns/op`) | `261.0200` (`p1`) | `310.0225` (`p1`) | `0.8419x` | `0.8419x` / `0.8604x` / `0.8646x` | `290.6428` / `375.7200` / `43.94%` | `351.7150` / `403.8775` / `30.27%` |
| `random_16b` | `build` (`ns/key`) | `45.8089` (`p2`) | `81.0316` (`p3`) | `0.5653x` | `0.5613x` / `0.5597x` / `0.5703x` | `45.9512` / `46.5676` / `1.66%` | `81.3424` / `100.0224` / `23.44%` |
| `random_16b` | `lookup` (`ns/op`) | `285.3875` (`p2`) | `319.6950` (`p3`) | `0.8927x` | `0.9017x` / `0.8283x` / `0.9162x` | `313.2025` / `340.4950` / `19.31%` | `375.2350` / `392.5225` / `22.78%` |
| `shared_prefix` | `build` (`ns/key`) | `26.3261` (`p1`) | `83.1787` (`p3`) | `0.3165x` | `0.3137x` / `0.4863x` / `0.3258x` | `46.2210` / `47.1427` / `79.07%` | `83.2176` / `87.1914` / `4.82%` |
| `shared_prefix` | `lookup` (`ns/op`) | `125.6475` (`p3`) | `181.5500` (`p1`) | `0.6921x` | `0.7545x` / `0.8739x` / `0.6535x` | `181.1528` / `266.1303` / `111.81%` | `227.2600` / `253.4075` / `39.58%` |

#### Raw `qp_trie::Trie` `mallinfo2()` Pass Telemetry (`benches/v52/tries.rs`)

| Dataset | `raw_key_bytes` | `mallinfo_before` (`p1` / `p2` / `p3`) | `mallinfo_after` (`p1` / `p2` / `p3`) | `heap_delta_bytes` (`p1` / `p2` / `p3`) | `bytes_per_key` (`p1` / `p2` / `p3` → merged) | Spread |
|---|---:|---|---|---|---|---:|
| `url_paths` | `42,000,000` | `42,960,544` / `42,959,232` / `42,960,352` | `120,027,136` / `120,025,888` / `120,026,896` | `77,066,592` / `77,066,656` / `77,066,544` | `119.066592` / `119.066656` / `119.066544` → `119.066544` (`p3`) | `0.0001%` |
| `random_16b` | `16,000,000` | `16,975,296` / `16,973,872` / `16,975,008` | `94,578,912` / `94,577,360` / `94,578,736` | `77,603,616` / `77,603,488` / `77,603,728` | `93.603616` / `93.603488` / `93.603728` → `93.603488` (`p2`) | `0.0003%` |
| `shared_prefix` | `32,000,000` | `32,975,664` / `32,974,208` / `32,975,264` | `115,109,296` / `115,107,696` / `115,108,784` | `82,133,632` / `82,133,488` / `82,133,520` | `114.133632` / `114.133488` / `114.133520` → `114.133488` (`p2`) | `0.0001%` |

### 6.3 Correctness, Wire Format, Audit & Fuzzing Evidence

- **`CsppTrie::build_from_sorted*` (`src/fsa/cspp_trie.rs`):**
  - Sorted-only zero-fragmentation benchmark vs. unit coverage: `benches/v52/tries.rs:348-424` benchmarks **`build_from_sorted`** only on the three 1M-key datasets (`url_paths`, `random_16b`, `shared_prefix`), emitting `0` fragmentation bytes across all three while dynamic `insert` remains untouched (`2,212 / 5,548 / 4,056 B` frag).
  - Unit coverage: `test_cspp_build_from_sorted_long_lcp_chaining` (`src/fsa/cspp_trie.rs:3816`) verifies membership and lookup behavior across chained `>255`-byte labels (not exact internal node offsets); `test_cspp_build_from_sorted_equivalence_and_zero_frag_vs_insert` (`:4076-4150`) compares membership, iteration, fragmentation (`0 B`), and live bytes (not value parity); `build_from_sorted_with_values` value checks are covered separately by the POD fixture `test_cspp_build_from_sorted_with_values_pod_types` (`:3905-3950`).
- **`MinimalDawg` (`ZMDW` v1, `src/fsa/minimal_dawg.rs`, `docs/format_spec.md`):**
  - **Minimality contract:** When the builder's fixed-size MRU registry holds every state (`evictions == 0`), output is **exact minimal** (verified against an independent bottom-up trie-state signature canonicalizer in `src/fsa/minimal_dawg.rs:1639-1695` / `test_minimal_dawg_exact_minimality_vs_independent_minimizer`, `:1853` — not Hopcroft partition refinement). When registry evictions occur, suffix sharing produces a valid, **near-minimal** acyclic DFA with **no guaranteed approximation bound** (evictions alone do not prove a non-minimal result).
  - **Builder RAM vs serialized `ZMDW` v1 size:** The 4-way set-associative hash-tagged MRU registry allocates **`512 KiB`** at default `reg_bits = 16` (**`128 MiB`** at maximum `reg_bits = 24`) during construction only (`src/fsa/minimal_dawg.rs:1091`), strictly separate from the immutable serialized `ZMDW` v1 byte image (`0.7104 / 16.0112 / 0.000185 B/k`).
  - **Commit 2 (`69b7b4d`) parity & hardening:** Verified exact bounded-eviction parity against `4434e90` on the deterministic `5,000`-key fixture via `fnv128 = 0x25ab94261ef93b56dc96bfd1f601fc09`, `len = 105,744`, `num_states = 79,934`, `evictions = 78,909`, `set_collisions = 322,020` (comparing fingerprint, counts, and byte length rather than side-by-side byte buffers), plus terminal freeze failure and pre-checked key-count overflow (`test_minimal_dawg_builder_freeze_failure_is_terminal_and_key_count_prechecked`, `:1978`, and `test_minimal_dawg_registry_tag_collision_hit_and_mru_eviction`, `:2037`).
  - **Safety & wire-format pinning:** Enforces `#![cfg_attr(not(test), deny(clippy::indexing_slicing))]` (`src/fsa/minimal_dawg.rs:1`), Rule D10.1 `fsa_load = 0` (`1` file, `0` direct index, `0` in-bounds exemptions, `48` `.get()` sites; repo-wide `max_in_bounds = 130` exact), pinned golden wire-format test (`test_golden_zmdw_v1_wire_format_and_determinism`, `tests/format_spec_golden_tests.rs:1654`), and structure-aware seed corpus verification (`test_b2_1_fuzz_seed_corpora_and_structure_aware_targets`, `:578`).
  - **Fuzz smoke (`07_fuzz_smoke_minimal_dawg`, `target/gate_logs/task22/07_fuzz_smoke_minimal_dawg.log`):** `35,706` runs in `61 s` (`585 exec/s`, `cov: 751`, `ft: 2277`, `corp: 295/11205b`, `575` new units, `slowest_unit_time_sec: 0`, `peak_rss_mb: 355`, `0` crashes/OOMs). `docs/review/fuzz_soak.md` remains historical at 11 rows; the post-gate release soak (`ZIPORA_RELEASE_FUZZ_SOAK=1`, `Makefile:540-554`: **1 hour per target across all 14 targets in parallel**) runs once after benchmark gates in Task 2.4.

---

## 7. Commit 1 (`4434e90`) Failed Candidate, Modified Option B (`69b7b4d`) Recovery, Quiet Recording & Preservation A/Bs

1. **Original Commit 1 (`4434e90`) pre-commit sanity attempts (`target/gate_logs/task22_archive_4434e90/`):**
   - Attempt 1 (`archive/01_sanity_attempt1_host_contention.log`, `2026-12-24 16:27:31–16:32:35 +08:00`, `RC=2`): proves a timing assertion failed in `succinct::bit_vector::tests::test_allocation_performance` (`from_blocks too slow: 1.47274ms vs Vec 191.86µs`; host contention is plausible, not proved).
   - Attempt 2 (`01_sanity.log`, `16:34:27–16:36:38 +08:00`, `RC=0`): passed (`lib_debug=3,384`, `lib_release=3,400`, `doctests=237`, `all_targets=4,180`).
2. **Archived Commit 1 (`4434e90`) failed hard-gate recording (`target/bench/task22_passes_archive_4434e90/`):**
   - Preceded by **2 pre-recording `HOST_BUSY` waits**: `archive/pass1_host_busy_1800s_174105.load` (`17:41:05`, `load1=11.29`, `3` compilers / `2` ext builds, `waited=1800s`) and `archive/pass1_host_busy_3600s_184146.load` (`18:41:46`, `load1=7.13`, `1` compiler / `2` ext builds, `waited=3585s`), plus **2 voided Pass 2 attempts**: `void/pass2_void_attempt1.load` (`20:24:23–20:26:31`, `peak_load1=4.11`) and `void/pass2_void_attempt2.load` (`20:27:17–20:29:21`, `peak_load1=4.16`).
   - Over 3 quiet passes (`20:22:14–20:34:35`, `starts 2.96/2.87/2.43`, `peaks 3.46/3.21/3.29`, `0` compilers/builds; `binary_sha256 = 10f058d8…`), merged archive `merged_attempt1_failed_hard_gate.json` (SHA-256 `1dd84001473095a58f43cf20792f0f49aed6bfc31562306a1b691591cd2305b9`) measured `tries/minimal_dawg/random_16b/build_sorted = 768.8588` vs `fst 1,524.4205 ns/key` = **`1.9827x < 2.00x` (HARD GATE FAIL)**. Stopped cleanly without committing a baseline.
3. **Modified Option B (`69b7b4d`) & Old-vs-New Paired A/B (`4434e90` vs `69b7b4d`):**
   - Preserved `4434e90` immutable per owner approval (`2026-12-24 21:53:19 CST`). Red-check (`target/gate_logs/task22/00_regression_red_check.log`) verified failures on `4434e90` before applying Commit 2 (`69b7b4d`, 3 files: hash-tagged registry lookup + builder/fuzz/test hardening).
   - Paired 6-round alternating A/B (`target/bench/task22_passes/ab_4434e90_vs_69b7b4d_random16b/ab_summary.json`, SHA-256 `9dbcf4dcb4aff628e676bc946fbf4e13919b4cd76c60385cb06b7bc13ddeb081`; `4434e90` `10f058d8…` vs `69b7b4d` `7510b0a1…`; `2026-12-24 22:50:52–23:33:17`, `starts 2.18–2.98`, `peaks 2.28–3.38`, `0` voids, `0` compilers/builds): `737.1926 -> 546.0480 ns/key` (**`-25.929%` on benchmark minima**, not necessarily wall time).
4. **Commit 2 (`69b7b4d`) 3-Pass Quiet Recording Telemetry (`target/bench/task22_passes/pass{1,2,3}.load`, `0` voids):**

| Pass | Log File | Time (`2026-12-24 +08:00`) | `start_load1` | `peak_load1` | `end_load1` | `max_compilers` / `ext_builds` | `vmstat` 1s (`id%`/`st%`) | `Normal` Buddy (`o9`/`o10`) | Disposition |
|---|---|---|---:|---:|---:|---:|---|---|---|
| Pass 1 | `pass1.load` | `23:33:17–23:35:23` | `2.69` | `3.93` | `3.43` | `0` / `0` | `90%/5%` → `92%/5%` | `1877/185` → `1859/185` | **KEPT (`VALID`)** |
| Pass 2 | `pass2.load` | `23:35:38–23:37:35` | `2.99` | `3.39` | `2.74` | `0` / `0` | `91%/6%` → `86%/7%` | `1872/185` → `1841/187` | **KEPT (`VALID`)** |
| Pass 3 | `pass3.load` | `23:38:21–23:40:24` | `2.86` | `3.67` | `3.36` | `0` / `0` | `84%/12%` → `90%/7%` | `1909/188` → `1895/189` | **KEPT (`VALID`)** |

5. **Wave 1 (`a20cc6b`) & Task 2.1 (`6fb127d`) Preservation Checks (`08b_v52_merged_validate.log` & `ab_w1_rank1`):**
   - **Wave 1 (`a20cc6b`, 17 Zipora rows):** `16 / 17` rows `<= +3.0%`; `1` row drifted (`rank_select/compact2048/rank1`: `44.8540 -> 46.5070`, `+3.69%`). Cleared via 6-pair alternating A/B (`target/bench/task22_passes/ab_w1_rank1/ab_summary.json`, SHA-256 `70eade4ef3f48df8f29c342a5031faed8d9dfea858e66980a0cc4f7196799161`; `d0f10f8` `ca84cc34…` vs `69b7b4d` `7510b0a1…`; `2026-12-24 23:40:47–23:41:38`, `starts 2.33–2.97`, `peaks 2.33–2.97`, `0` voids, `0` compilers/builds): `45.4000 -> 45.7040 ns/op` (**`+0.670% <= +3.0%` PASS**, no 12-pair extension).
   - **Task 2.1 (`6fb127d`, 5 search Zipora rows):** `0 / 5` drifted (`search/bmw/all_10k_queries` `+0.81%`, `1_term` `-0.33%`, `2_term` `-0.13%`, `3_term` `-1.16%`, `4_term` `+0.65%`). *(Note: `int_codecs/simd_bitpack256/decode_w24` shifted `+3.57%` vs `6fb127d` `0.0841 -> 0.0871`, remaining `+2.23% <= +3.0%` vs Stage A `a20cc6b` `0.0852`.)*

---

## 8. Task 2.2 Gate Matrix (`00..14`), Direct-Gate Failures, Waivers & Interleaved A/B Proofs

### 8.1 Complete Task 2.2 Gate Matrix (`target/gate_logs/task22/`)

| Gate | Commit | Result | Key Observations & Exact Evidence | Log / Artifacts |
|---|---|---|---|---|
| `00_fmt_check` | pre-`69b7b4d` | **`rc=0` PASS** *(narrow exception)* | Raw whole-repo `cargo fmt --all -- --check` `RC=1` (`96` pre-existing files byte-identical to `6fb127d`, `0` overlap with Task 2.2 files); scoped `9 / 9` Task 2.2 `.rs` files clean (`RC=0`) under owner-approved Task 2.2 formatting exception (`2026-12-24 17:41 CST`) | `00_fmt_{check,whole_repo,changed_only}.log` |
| `01_sanity` | pre-`69b7b4d` | **`rc=0` PASS** | `lib_debug=3,386 (+44)`, `lib_release=3,402 (+44)`, `doctests=237` passed + `8` ignored (`+6`), `all_targets=4,182 (+51)`, `89` Markdown doctests across `19` files; audits PASS with zero ceiling increases (`1,541` unsafe / `0` undoc, `10/12` honesty, `0` direct index / `fsa_load=0` (`48` `.get()`) / `130` exact in-bounds, `0` unwrap / `68/76` expect, `4/4` `dead_code`, `0` `println`, `22/22` clippy allows) | `01_sanity.log` |
| `02_msrv_1_95` | pre-`69b7b4d` | **`rc=0` PASS** | `cargo +1.95 check --locked --all-features` finished in `14.46s` | `02_msrv_1_95.log` |
| `03_audit` | pre-`69b7b4d` | **`rc=0` PASS** | `0` vulnerabilities, 2 allowed advisories (`RUSTSEC-2025-0141`, `RUSTSEC-2026-0253`), `cargo deny check`: advisories/bans/licenses/sources ok | `03_audit.log` |
| `04_no_default_features` | pre-`69b7b4d` | **`rc=0` PASS** | `3,037 passed; 0 failed; 5 ignored` (`4.00s`) | `04_no_default_features.log` |
| `05_aarch64_clippy` | pre-`69b7b4d` | **`rc=0` PASS** | Cross-target `aarch64-unknown-linux-gnu` clippy `-D warnings` (`7.65s`) | `05_aarch64_clippy.log` |
| `06a_miri_c12` | pre-`69b7b4d` | **`rc=0` PASS** | `165 passed; 2 ignored` (`102.35s`) + `1 passed` (`6.15s`) | `06a_miri_c12.log` |
| `06b_miri_cspp` | pre-`69b7b4d` | **`rc=0` PASS** | `27 passed` (`8.78s`) + `44 passed; 1 ignored` (`502.48s`) + `17 passed` (`36.05s`) | `06b_miri_cspp.log` |
| `07_fuzz_seed` | pre-`69b7b4d` | **`rc=0` PASS** | `test_b2_1_fuzz_seed_corpora_and_structure_aware_targets` `1 passed` (`0.01s`) | `07_fuzz_seed.log` |
| `07_fuzz_smoke_minimal_dawg` | pre-`69b7b4d` | **`rc=0` PASS** | `35,706` runs / `61 s` (`585 exec/s`, `cov: 751`, `ft: 2277`, `corp: 295/11205b`, `575` new units, `355 Mb` RSS, `0` crashes/OOMs) | `07_fuzz_smoke_minimal_dawg.log` |
| `08_v52_smoke` + `validate` | pre-`69b7b4d` | **`rc=0` PASS** | `73` rows / `33` comparisons in `16.19s` (`tier=smoke`); `1` positive + `9` negative self-test controls PASS | `08_v52_smoke{,_validate}.log` |
| `08b_v52_merged_validate` | `69b7b4d` | **`rc=0` PASS** | Merged 3-pass spec validation (`1+9` controls PASS), all Task 2.2 & preserved Task 2.1 hard gates PASS | `08b_v52_merged_validate.log` |
| `09_bench_v52` | `cfa0856` | **FAIL (`make rc=2`, owner-waived for 1 row only)** | Valid quiet Attempt 6 (`2026-12-25 22:51:16–22:53:51`, `load1 2.83/3.52/2.95`, `0` builds/exclusions): **`71 OK / 1 INFO(comp) / 1 REGRESSED`** (`tries/cspp_sorted/shared_prefix/lookup` `+20.5177%`); **owner-waived for this one row only** (`2026-12-25 23:55:15 CST`, §8.2) | `09_bench_v52.{log,load}` |
| `10_bench_e2e_search` | `cfa0856` | **`rc=0` PASS** | Valid quiet run (`2026-12-26 02:36:17–02:38:47`, `load1 2.94/3.40/2.67`, `0` exclusions) after 1 retry (`tantivy_bm25` `+9.35% -> +6.48%`, recall@10 `1.0000`, §8.3) | `10_bench_e2e_search.{log,load}` |
| `11_bench_core` + 12-pair A/B | `cfa0856` | **FAIL (`make rc=2`) & A/B FAIL (`+5.90515%`, owner-waived for 1 row only)** | Valid quiet run (`2026-12-26 02:38:48–02:40:54`, `load1 2.67/3.53/2.94`, `78 OK / 1 IMPROVED / 1 REGRESSED`, `hash_maps/zipora_hash_map/get_u64` `+10.6062%`) AND 12-pair A/B FAIL (`73.5375 -> 77.8800`, `+5.90515%`, `overall_pass=false`); **owner-waived for this one row only** (`2026-12-26 12:00:23 CST`, separate from Gate 09 waiver, §8.4) | `11_bench_core.{log,load}`, `ab_core_hashmap_get_u64_rounds/`, `11_bench_core_get_u64_static_diag.txt` |
| `12_bench_competitors` + §1.2 A/B | `cfa0856` | **Direct FAIL (`make rc=2`) → Cleared by §1.2 6-pair A/B (`3/3 PASS`)** | Valid quiet Attempt 7 (`2026-12-27 07:06:07–07:11:26`, `load1 2.73/3.56/2.89`, `169 OK / 9 INFO(comp) / 3 REGRESSED` on untouched modules); cleared by restarted 6-pair untouched-module fallback (`-6.193%`, `-6.272%`, `+1.907%`, all `<= +3.0%`, §8.5) | `12_bench_competitors.{log,load}`, `ab_competitor_gate12_untouched_rounds/` |
| Mandatory CSPP A/Bs (`core` & `competitor`) | `cfa0856` | **`rc=0` PASS (`12/12` in 6 pairs each)** | Touched-module `<= +3.0%` proof (`1d41cf8` vs `69b7b4d`, `--filter tries/cspp/`): all 6 `core_bench` rows (`-1.998%..+1.697%`) and all 6 `competitor_bench` rows (`-4.576%..+1.225%`) passed in 6 pairs each, no 12-pair extension (§8.6) | `ab_cspp_{core,competitor}_rounds/ab_summary.json` |
| `13_final_sanity` | `cb788d0` | **`rc=0` PASS** *(narrow fmt exception)* | Post-Commit-4 formatting (`13_fmt_whole_repo.log` `RC=1`: exact same `96` pre-existing files byte-identical to `6fb127d`, `0` overlap; `13_fmt_changed_only.log`: `9/9` touched `.rs` clean, `13_fmt_check.log` `RC=0` under owner exception) + full strict `make sanity` (`2026-12-28 00:51:31–00:53:18 CST`, `1m47s`, `RC=0`; `lib_debug=3,386`, `lib_release=3,402`, `doctests=237+10`, `all_targets=4,182`, `89` Markdown doctests across `19` files, `0` failures across `target/sanity/*.log`) | `target/gate_logs/task22/13_fmt_*.log`, `13_final_sanity.log` |
| `14_final_sanity_c5` | Commit 5 | *(executed immediately after Commit 5)* | Executed immediately after Commit 5 under distinct log names (`14_fmt_{check,whole_repo,changed_only}.log` and `14_final_sanity_c5.log`), preserving original Gate 13 logs intact (outcome not predicted here) | `target/gate_logs/task22/14_final_sanity_c5.log` |

### 8.2 Gate 09 (`09_bench_v52`) — Valid Failure, Single-Row Waiver, Voids & Waits

- **Binding disposition:** **FAIL (`comparator 1`, `make rc=2`, owner-waived on `2026-12-25 23:55:15 CST` for `tries/cspp_sorted/shared_prefix/lookup` at `cfa0856` Attempt 6 ONLY)**. Recorded strictly as FAIL (never PASS); never rerun on this waiver authority. Revisit `tries/cspp_sorted/shared_prefix/lookup` stability before the binding Task 2.3 recording under separate approval.
- **Attempt 6 telemetry & verdicts (`target/gate_logs/task22/09_bench_v52.{load,log}`):** `2026-12-25 22:51:16–22:53:51 CST`, `start_load1=2.83`, `peak_load1=3.52`, `end_load1=2.95` (`15` periodic samples + start + end; separate preflight), `0` compilers, `0` raw/effective external builds, `0` compilation lines, `0` BigLens exclusions; `vmstat st% 9% -> 14%`, `Normal` buddy `o9/o10 2063/125 -> 2088/133`. Verdicts: **`71 OK, 1 INFO(comp), 1 REGRESSED`** (`decode_w17` cleared on confirm-retry; `tries/fst/random_16b/lookup` `+18.09%` was `INFO(comp)`, while `tries/fst/shared_prefix/lookup` was `+0.08% OK`).
- **Regressed row & corrected same-run ratios:** Baseline `125.6475 × 1.09 = 136.955775 ns/op`. Initial `163.8200`, 5 retries `167.7825`, `169.5975`, `162.9625`, **`151.4275`**, `195.0625` (`+20.5177%`, `14.471725 ns/op` over cap). Because `bench_compare.py` writes retry-improved rows into `09_bench_v52_direct_full.json` without recomputing `same_run_comparisons`, actual initial same-run ratios are **`3.1435x`** vs `qp_trie` (`163.8200` vs `514.9725`) and **`0.8603x`** vs dynamic CSPP (`163.8200` vs `190.4300`) — not mixed-run `3.40x`/`0.795x`. `09_bench_v52_direct_validate.log` passed single-spec validation on the post-retry file without overriding the timing failure.
- **Same-binary variability (cause not proved):** Binary `7510b0a1…` matches disk, baseline, direct report, retries, and passes. The 3 quiet recording minima were `136.9850`, `171.7275`, and `125.6475 ns/op`; **only `1 / 42` stored trial minima met `136.955775` (pass 3's second-lowest trial was `140.7550`)**. `fst` `shared_prefix/lookup` pass spreads were `74.38%` (`pass1`), `9.60%` (`pass2`), and `3.66%` (`pass3`); Attempt 6 alone showed `1.04%` (`MinimalDawg`) and `1.06%` (`fst`). The 9% gate criterion is preserved unchanged.
- **Excluded Gate 09 void attempts (5 timed runs, `target/gate_logs/task22/void/09_bench_v52_void_attempt{1..5}.{log,load}`) & capacity waits (3 direct waits, separate from the 2 pre-recording waits in §7):**
  - Void Attempts 1–5: Attempt 1 (`2026-12-24 23:51:32–23:54:49`, `peak 5.85`, `make rc=0`), Attempt 2 (`23:58:05–00:31:29`, `peak 58.85`, `28` compilers / `2` ext builds, `make rc=2`), Attempt 3 (`2026-12-25 22:10:04–22:12:33`, preflight `21:26:47`, `peak 4.37`, `0` exclusions, `make rc=0`), Attempt 4 (`22:12:33–22:15:11`, `peak 4.90`, `0` exclusions, `make rc=2`), Attempt 5 (`22:15:26–22:17:48`, preflight `22:15:11`, `peak 11.09`, `0` exclusions, `make rc=2`).
  - Direct capacity waits: `09_bench_v52_host_busy_3585s_013140.load` (`01:31:40`, `load1=12.58`), `09_bench_v52_host_busy_025842.load` (`02:58:42`, `load1=18.71`), `09_bench_v52_host_busy_105909.load` (`09:58:56` preflight -> `10:59:09` timeout, `load1=17.73`, `1` compiler / `2` effective ext builds with verified idle BigLens `make serve` parent PID `3731339` / child `3732409` excluded under the `2026-12-25 09:43:49 CST` narrow exception; note full-hour extremes and `exit_rc=42` were not recorded in that 2-line snapshot). BigLens was absent on Attempts 3–6 (`0` exclusions).

### 8.3 Gate 10 (`10_bench_e2e_search`) — Pass, Retry & Separate Pre-Run Waits

- **Valid quiet PASS (`rc=0`, `target/gate_logs/task22/10_bench_e2e_search.{log,load}`):** `2026-12-26 02:36:17–02:38:47 CST`, `load1 2.94/3.40/2.67`, `0` compilers/builds/exclusions. All `7` rows and `5` summary checks passed after `1` confirm-retry (`tantivy_bm25` `+9.35% -> +6.48%`, posting bytes unchanged, reported `recall@10 = 1.0000`). Because `10_bench_e2e_search_direct_full.json` blends retry-improved Tantivy QPS with original Zipora fields, the true same-run speedups are **`1.793x`** (initial) and **`1.6848x`** (retry) — `20,003.33 / 11,457.88 = 1.7458x` is **not** a same-run speedup.
- **Pre-run capacity waits (kept separate from the retry and Gate 09 waits):** `void/10_bench_e2e_search_host_busy_005928.load` (`23:59:14–00:59:28`, `waited=3585s`, `exit_rc=42`, `0` exclusions) and `void/10_bench_e2e_search_host_busy_020010.load` (`01:00:02–02:00:10`, `waited=3585s`, `exit_rc=42`, `0` exclusions).

### 8.4 Gate 11 (`11_bench_core`) — Direct Failure, 12-Pair A/B Failure, Static Diagnostic & Separate Single-Row Waiver

- **Binding disposition:** **FAIL (`comparator 1`, `make rc=2`) AND 12-pair A/B FAIL (`+5.90515%`, `overall_pass=false`), owner-waived on `2026-12-26 12:00:23 CST` for `hash_maps/zipora_hash_map/get_u64` at `cfa0856` ONLY** — disclosed strictly separately from the Gate 09 waiver and recorded as FAIL (never PASS).
- **Direct run (`target/gate_logs/task22/11_bench_core.{log,load}`):** `2026-12-26 02:38:48–02:40:54 CST`, `load1 2.67/3.53/2.94`, `0` compilers/builds/exclusions/compiling lines; `78 OK / 1 IMPROVED / 1 REGRESSED`. Baseline `73.2328 × 1.09 = 79.823752 ns/op`; initial `85.8850`, retries `84.660`, `87.005`, `87.015`, **`81.0000`**, `90.5228` (`+10.6062%`, `1.176248 ns/op` over cap). All 6 existing `tries/cspp/*` rows landed `+3.10%` to `+8.50%`, passing the 9% direct bar only (separately proved `<= +3.0%` in §8.6).
- **12-pair alternating A/B (`target/bench/task22_passes/ab_core_hashmap_get_u64_rounds/ab_summary.json`, SHA-256 `d0e2fea31571f331c3867fb04d7200ed7f7a6238d0098bad4d9f7d131c786663`):** `pre_task_2.2` `1d41cf8` (`0e40edd7…`) vs `69b7b4d` (`6ba279ac…`), single-row filter `hash_maps/zipora_hash_map/get_u64`, `1M` keys, `4,000` ops/burst, `14` trials/run; first preflight `02:41:36`, timed window start `02:41:37`, `starts 1.88–2.94`, `peaks 2.05–3.10`, `0` voids/compilers/builds/exclusions, `24/24` benchmark commands exited `0`, `swpd ~20.59 GiB` (`21,585,712 KiB`), `Normal o10 = 13` on both sides (vs `799` in Stage A `d0f10f8` re-record — context only, not proof of causation).
  - Pre min `73.5375 ns/op` (`r02_pre`, allowed `75.743625`) vs post min `77.8800 ns/op` (`r03_post`) = **`1.0590515x` (`+5.90515%`, `overall_pass=false`, unchanged at 6 and 12 pairs)**. Context only (all 12 pairs retained; no basis to drop `r02_pre`): `1 / 168` pre and `0 / 168` post trial minima met `75.743625`, post won `7 / 12` paired round minima, ratio of round-min medians `+0.8883%`, median of paired ratios `-2.3413%`.
  - **Per-round Gate 11 A/B evidence** (`ab_core_hashmap_get_u64_rounds/r{01..12}_{pre,post}.{json,load}`; common across all 24 runs: `rc=0`, `quiet_ok=1`, `max_compilers=0`, `max_ext_builds=0`, `compiling_lines=0`, `excluded_samples=0`):

| Round | Order | Pre Min (`ns/op`) | Post Min (`ns/op`) | Pre `load1` (`s/pk/e`) | Pre `st%` | Pre `Normal o9/o10` | Post `load1` (`s/pk/e`) | Post `st%` | Post `Normal o9/o10` |
|---|---|---:|---:|---|---|---|---|---|---|
| `R01` | `pre→post` | `87.8623` | `94.2200` | `2.08/2.15/2.15` | `8%→9%` | `882/13→908/13` | `2.15/2.15/2.14` | `12%→12%` | `905/13→907/13` |
| `R02` | `post→pre` | **`73.5375`** | `83.0778` | `2.05/2.05/1.88` | `6%→6%` | `799/13→900/13` | `2.14/2.14/2.05` | `8%→13%` | `907/13→890/13` |
| `R03` | `pre→post` | `79.5450` | **`77.8800`** | `1.88/2.13/2.13` | `8%→7%` | `906/13→860/13` | `2.13/2.28/2.28` | `9%→9%` | `905/13→892/13` |
| `R04` | `post→pre` | `88.4100` | `85.6150` | `2.66/2.85/2.85` | `13%→11%` | `868/13→877/13` | `2.28/2.66/2.66` | `11%→13%` | `896/13→866/13` |
| `R05` | `pre→post` | `81.4275` | `78.5325` | `2.85/2.85/2.70` | `8%→10%` | `881/13→877/13` | `2.70/2.70/2.56` | `12%→8%` | `883/13→876/13` |
| `R06` | `post→pre` | `83.3600` | `86.8575` | `2.76/2.94/2.94` | `9%→11%` | `858/13→781/13` | `2.56/2.76/2.76` | `9%→9%` | `840/13→856/13` |
| `R07` | `pre→post` | `82.2625` | `79.7325` | `2.94/3.10/3.10` | `8%→8%` | `857/13→853/13` | `2.49/2.49/2.45` | `10%→8%` | `872/13→869/13` |
| `R08` | `post→pre` | `83.8475` | `89.5828` | `2.33/2.47/2.47` | `7%→14%` | `870/13→821/13` | `2.45/2.45/2.33` | `10%→7%` | `826/13→865/13` |
| `R09` | `pre→post` | `80.5200` | `78.4350` | `2.47/2.47/2.43` | `10%→8%` | `869/13→880/13` | `2.43/2.48/2.48` | `8%→7%` | `883/13→873/13` |
| `R10` | `post→pre` | `85.4550` | `82.5275` | `2.28/2.28/2.17` | `13%→7%` | `887/13→878/13` | `2.48/2.48/2.28` | `8%→7%` | `885/13→884/13` |
| `R11` | `pre→post` | `93.4550` | `89.5498` | `2.17/2.72/2.72` | `8%→16%` | `881/13→818/13` | `2.72/2.72/2.58` | `10%→10%` | `863/13→875/13` |
| `R12` | `post→pre` | `89.0350` | `89.9425` | `2.46/2.46/2.26` | `8%→7%` | `829/13→878/13` | `2.58/2.58/2.58` | `10%→6%` | `877/13→844/13` |
- **Read-only static binary diagnostic (`target/gate_logs/task22/11_bench_core_get_u64_static_diag.txt`, SHA-256 `6e681f37c15f56a23de0e5300fedc56b3f0ab94dd1b9e73dee77a48feabd4f03`):**
  - Comparing `1d41cf8` (`0e40edd7…`) and `69b7b4d` (`6ba279ac…`): `src/hash_map/mod.rs`, `benches/core_bench.rs`, and shared harness were not edited, though these are distinct executables. Complete `get` function (`0xb5320`): `934 / 934` bytes (`229` instructions) identical (`0xb5511` is a `ret`, not a loop header). Timed loop body `[0xc9e5c, 0xca1fc)`: `928 / 928` bytes (`218` instructions) identical with identical relative addresses and branch alignment. Corrected timer window `[0x116e7b, 0x117020)` (reached from `0x116e2c` inside function entry `0x111de0`): **`421` bytes, `83` instructions, `79` identical** (`4` differing instructions target the same `clock_gettime` import at GOT offset `0x27a0c8 -> 0x27a1c8`).
  - Across `1,592` `.text` functions (`1,588` nonzero, `1,499` below `0x261980`), `.text` grew `+256` bytes preserving burst-counter and clock offsets `mod 64` (not `mod 4096`). **Explicit limits:** do not describe the binaries or full harness as byte-identical and do not claim host noise is proved; static ELF inspection does not establish runtime heap layout, cache behavior, or the cause of the measured difference.

### 8.5 Gate 12 (`12_bench_competitors`) — Direct Failure Cleared by §1.2 Untouched-Module Fallback, Voids, Aborted A/B & Capacity Waits

- **Binding disposition:** **Direct FAIL (`Attempt 7`, `comparator 1`, `make rc=2`), cleared under approved §1.2 / `plan.md:1218–1219` 6-pair untouched-module fallback (`3 / 3 PASS`, no waiver required)**. Never presented as a direct pass.
- **Direct Attempt 7 (`target/gate_logs/task22/12_bench_competitors.{log,load}`, `12_bench_competitors_direct_full.json` SHA-256 `eba8c8be5324a90bed09048ca4eba72ad1f6e06522f94b7a46e07b8ee8715c9b`):** `2026-12-27 07:06:07–07:11:26 CST` (`319 s`, command `07:06:08–07:11:25`, `453 s` after preflight), `load1 2.73/3.56/2.89`, `33` checks, `0` compilers/builds/exclusions/compiling lines; **`169 OK, 9 INFO(comp), 3 REGRESSED`** after 5 confirm-retry rounds (`8/5/4/3/3`):
  - `hash_maps/gold_hash_map/get_u64`: `101.4450` vs `93.0200 ns/op` (`+9.0572%`, `0.0532 ns/op` over cap)
  - `hash_maps/gold_hash_map/get_str16`: `279.9275` vs `256.5050 ns/op` (`+9.1314%`, `0.33705 ns/op` over cap)
  - `suffix_array/construct`: `81.7969` vs `73.4332 ns/byte` (`+11.3895%`, `1.754712 ns/byte` over cap)
  - All 6 existing `tries/cspp/*` rows passed the 9% direct bar (all 3 lookups required retries; separately proved `<= +3.0%` in §8.6). `181` unique rows, `196` comparison keys, `93` space keys, exact CSPP sizes; no non-timing failure.
- **Untouched-module verification & host-drift corroboration:** Empty diff across both `6fb127d..HEAD` and `1d41cf8..69b7b4d` for `src/hash_map/mod.rs`, `src/algorithms/suffix_array.rs`, `benches/competitors/hash_maps.rs`, `benches/competitors/suffix_array.rs`, and shared harness. Corroborating same-run competitor slowdowns (`9 INFO(comp)`, including `std/get_u64 +26.60%`, `std/get_str16 +16.00%`, `suffix_crate/construct +11.76%`), `steal 7% -> 10%`, allocated swap `~17.48 GiB`, `Normal o9/o10 207/5 -> 205/6` (corroborating host drift without claiming active swap thrashing or pairing isolated retries with original competitors).
- **Cleared 6-pair restarted untouched-module A/B (`target/bench/task22_passes/ab_competitor_gate12_untouched_rounds/ab_summary.json`, SHA-256 `d9e5facdc9049bd5f374ca1975a2ac83e7050562ae317673a3f6bfa9a0acf20c`):**
  - Pinned binaries `1d41cf8` (`188f3582…`) vs `69b7b4d` (`bdb4abd9…`), exact 3-row filter, matching seeds/work/flags/lock. Executed in two quiet segments separated by a 6-hour wait gap (pairs 1–3 `10:14:14–11:04:18`, pairs 4–6 `17:15:49–17:18:44` CST Dec 27; not a continuous quiet window), alternating odd `pre->post` / even `post->pre`, `12/12` `rc=0`, `starts 2.06–2.98`, `peaks 2.20–3.86`, `0` compilers/builds/exclusions/compiling lines.

| Row | `1d41cf8` Pre Min | `69b7b4d` Post Min | Allowed Post (`1.03x`) | Delta | Verdict |
|---|---:|---:|---:|---:|---|
| `hash_maps/gold_hash_map/get_u64` (`ns/op`) | `102.5375` (`r5`) | `96.1875` (`r6`) | `105.613625` | **`-6.193%`** | **PASS** |
| `hash_maps/gold_hash_map/get_str16` (`ns/op`) | `287.2450` (`r5`) | `269.2300` (`r6`) | `295.86235` | **`-6.272%`** | **PASS** |
| `suffix_array/construct` (`ns/byte`) | `79.6462` (`r1`) | `81.1651` (`r1`) | `82.035586` | **`+1.907%`** | **PASS** |

  - **Per-round Gate 12 A/B evidence** (`ab_competitor_gate12_untouched_rounds/r{01..06}_{pre,post}.{json,load}`; common across all 12 runs: `rc=0`, `quiet_ok=1`, `max_compilers=0`, `max_ext_builds=0`, `compiling_lines=0`, `excluded_samples=0`; aborted archive excluded and never pooled):

| Round | Order | `get_u64` (`pre/post`) | `get_str16` (`pre/post`) | `sa/construct` (`pre/post`) | Pre `load1` (`s/pk/e`), `st%`, `o9/o10` | Post `load1` (`s/pk/e`), `st%`, `o9/o10` |
|---|---|---|---|---|---|---|
| `R01` | `pre→post` | `105.0550 / 105.2625` | `290.9250 / 304.7075` | **`79.6462` / `81.1651`** | `2.66/2.93/2.93`, `4%→10%`, `10/0→0/0` | `2.93/3.00/3.00`, `8%→10%`, `8/0→12/0` |
| `R02` | `post→pre` | `109.7450 / 109.7100` | `300.7250 / 295.0300` | `99.3633 / 101.8398` | `2.65/3.09/3.09`, `7%→9%`, `27/0→19/0` | `2.49/2.65/2.65`, `7%→9%`, `0/0→20/0` |
| `R03` | `pre→post` | `111.0423 / 113.3498` | `313.7973 / 314.8350` | `96.4887 / 94.7754` | `2.51/3.32/3.32`, `8%→7%`, `1547/51→1542/53` | `2.83/3.25/3.23`, `6%→6%`, `1547/53→1430/53` |
| `R04` | `post→pre` | `105.5375 / 108.3328` | `293.2675 / 282.5625` | `93.4006 / 91.7213` | `2.18/2.52/2.52`, `8%→8%`, `21/0→60/1` | `2.06/2.20/2.18`, `6%→7%`, `50/0→14/0` |
| `R05` | `pre→post` | **`102.5375`** `/ 102.9525` | **`287.2450`** `/ 304.8500` | `92.1047 / 90.6851` | `2.52/2.98/2.98`, `7%→2%`, `60/1→34/0` | `2.98/3.86/3.71`, `8%→4%`, `31/0→64/0` |
| `R06` | `post→pre` | `107.5850 /` **`96.1875`** | `301.4225 /` **`269.2300`** | `83.5778 / 87.1754` | `2.65/2.88/2.82`, `8%→6%`, `18/0→30/1` | `2.83/2.93/2.71`, `5%→10%`, `0/0→20/0` |

- **Excluded Gate 12 interruptions (kept strictly separate by category):**
  1. **6 paired A/B round-4 `rc=42` waits + 1 timed void (`ab_competitor_gate12_untouched_rounds/void/`):** `r04_attempt1_post` voided at `peak/end 4.09`; `6` separate `rc=42` waits ending Dec 27 `12:05:12`, `13:06:39`, `14:07:23`, `15:08:08`, `16:09:33`, `17:10:11` (`0 / 1,446` eligible records: `6` `< 3.0`, `27` compiler/build-free, `0` overlap/exclusions; Wait #6 `16:10:02–17:10:11`, `3,609 s` wall / `3,585 s` counter, `load1 2.16–72.25`, `make mutation` confirmed in `171011_procs.log`; `120512_procs.log` does not confirm command behind PID `2980255` and ignores implausible elapsed; `140723_procs.log` does not directly link Docker to Cargo).
  2. **Aborted A/B archive (`ab_competitor_gate12_untouched_rounds_void_r01_300/`, excluded in full from clearance, never pooled):** Discarded conservatively because `r01_pre.load` printed `3.00` despite `quiet_ok=1` (unrounded value unverifiable). Archive contains 8 executions: round 1, voided `r02_attempt1_post` (`peak 4.59`), quiet round 2 (disclosed: `get_u64` `96.4700` pre vs `104.2375` post = `+8.05%`), discarded round 3 pair (`post peak 4.66`), and lone `r03_pre`.
  3. **15 direct Gate 12 `rc=42` capacity waits (`target/gate_logs/task22/void/12_bench_competitors_host_busy_*.load`):** `0 / 3,615` eligible records (`17` `< 3.0`, `79` compiler/build-free, `0` overlap/exclusions): `6` Dec 26 before Attempts 1–2 (`13:12:32`..`18:17:09`), `5` Dec 26 before Attempts 3–4 (`19:47:49`..`23:50:48`), `2` Dec 27 before Attempt 5 (`01:50:59`, `02:51:44`), and `2` Dec 27 after Attempt 5 (`04:57:31`, `05:59:25`; Wait #15 `04:59:16–05:59:25`, `3,609 s` wall / `3,585 s` counter, `load1 4.74–60.91`, `make mutation` PID `4026690` / child `4026692`).
  4. **6 direct Gate 12 timed void attempts (`void/12_bench_competitors_void_attempt{1..6}.{log,load}`, all `comparator 1`, `make rc=2`, excluded from clearance):**
     - Attempt 1 (`Dec 26 18:37:24–18:43:22`, `358 s`, cmd 1 s inside, `2.84/4.31/2.65`, `3/37 >= 4`, `166 OK / 13 INFO / 2 REGRESSED`: `zipora_hash_map/get_u64 +11.07%`, `suffix_array/construct +15.54%`).
     - Attempt 2 (`Dec 26 18:43:22–18:47:39`, `257 s`, cmd 1 s inside, `2.65/5.14/3.81`, `5/27 >= 4`, `174 OK / 6 INFO / 1 REGRESSED`: `tries/cspp/url_paths/lookup +10.52%`).
     - Attempt 3 (`Dec 27 00:34:38–00:40:43`, `365 s`, cmd `00:34:39–00:40:42`, `2.92/4.53/4.45`, `2/37 >= 4`, `0` builds, `170 OK / 2 IMPROVED / 8 INFO / 1 REGRESSED`: `suffix_array/construct +23.16%`).
     - Attempt 4 (`Dec 27 00:41:59–00:50:49`, `530 s`, cmd `00:42:00–00:50:48`, `2.50/79.28/20.94`, `53/54 >= 4`; two separate void reasons: peak `79.28` had `0` detected builds, while `17` checks had 1 external build — `8` PID `1816709` + `9` PID `1839216` — without claiming coincidence/causation; `169 OK / 1 IMPROVED / 9 INFO / 2 REGRESSED`: `gold_hash_map/get_u64 +10.58%`, `suffix_array/construct +27.47%`).
     - Attempt 5 (`Dec 27 03:41:23–03:57:20`, `957 s`, cmd `03:41:24–03:57:19`, `2.80/62.68/13.90`, `80/96 >= 4`, `52/96` with `1–2` external builds — first build at `03:43:55` `load=3.76` before `6.18` at `03:44:06`, PIDs `3959581`/`3972309` then `4026690` on `42` checks; `155 OK / 22 INFO / 4 REGRESSED`: `gold_hash_map/get_u64 +15.30%`, `insert_str16 +9.42%`, `get_str16 +12.47%`, `suffix_array/construct +40.50%`; `14/9/5/4/4` retries).
     - Attempt 6 (`Dec 27 06:54:29–06:58:34`, `245 s`, cmd `06:54:30–06:58:33`, `2.43/38.36/38.36`, `8/26 >= 4`, `0` builds/compilers/exclusions; `173 OK / 7 INFO / 1 REGRESSED`: `gold_hash_map/get_str16 +11.10%`, `5/3/1/1/1` retries).

### 8.6 Mandatory Touched-Module `CsppTrie` Interleaved A/Bs (`core_bench` & `competitor_bench`, `plan.md:1190–1201`)

Because `src/fsa/cspp_trie.rs` was modified in Task 2.2, all 6 existing `tries/cspp/*` rows were tested unconditionally under the `<= +3.0%` (`post_min / pre_min <= 1.03`) alternating pre/post A/B protocol across both historical suites (`--filter tries/cspp/`, `1d41cf8` vs `69b7b4d`, matching `seed = 16267106025474105382`, matching lock/flags/compiler, exact CSPP space parity `15.697908 / 23.406252 / 9.601076 B/k`). **All `12 / 12` rows passed in 6 alternating pairs each (no 12-pair extension triggered):**

- **`core_bench` (`ab_cspp_core_1d41cf8_vs_69b7b4d`):** `target/bench/task22_passes/ab_cspp_core_rounds/ab_summary.json` (SHA-256 `85b7e6e21ff166eb080c2f9308bed05caa0930f7aa1eab2b6ec9775a0b399037`), `1d41cf8` `0e40edd7…` vs `69b7b4d` `6ba279ac…`; `2026-12-28 00:31:04–00:34:29 CST`, `starts 2.48–2.95`, `peaks 2.52–3.55`, `0` compilers/builds/exclusions, `12/12` `rc=0`.
- **`competitor_bench` (`ab_cspp_competitor_1d41cf8_vs_69b7b4d`):** `target/bench/task22_passes/ab_cspp_competitor_rounds/ab_summary.json` (SHA-256 `34f31daeb2329197097de564c1f8c018bbd66c2e8f0b6cfb387f5c2d4165c6c1`), `1d41cf8` `188f3582…` vs `69b7b4d` `bdb4abd9…`; `2026-12-28 00:35:00–00:38:05 CST`, `starts 2.45–2.84`, `peaks 2.70–3.07`, `0` voids, `0` `HOST_BUSY` timeouts (`r01_pre` waited `31 s` and `r01_post` waited `15 s` from preflight to start), `0` compilers/builds/exclusions, `12/12` `rc=0`. *(Note: `r03_pre` finished in `8.82 s` [`9 s` between command timestamps], so start/end checks without a 10 s intermediate sample are expected; not every execution had an intermediate 10 s sample.)*

| Existing CSPP Row | `core_bench` Pre → Post | Allowed (`1.03x`) | Core Delta | `competitor_bench` Pre → Post | Allowed (`1.03x`) | Comp Delta | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `tries/cspp/url_paths/build` (`ns/key`) | `100.9007` (`r5`) → `98.8848` (`r6`) | `103.927721` | **`-1.998%`** | `102.7402` (`r5`) → `101.6936` (`r6`) | `105.822406` | **`-1.019%`** | **PASS** |
| `tries/cspp/url_paths/lookup` (`ns/op`) | `427.4102` (`r1`) → `421.6020` (`r1`) | `440.232506` | **`-1.359%`** | `287.9800` (`r4`) → `277.5750` (`r4`) | `296.619400` | **`-3.613%`** | **PASS** |
| `tries/cspp/random_16b/build` (`ns/key`) | `82.9035` (`r1`) → `82.7528` (`r1`) | `85.390605` | **`-0.182%`** | `85.5826` (`r4`) → `83.7681` (`r2`) | `88.150078` | **`-2.120%`** | **PASS** |
| `tries/cspp/random_16b/lookup` (`ns/op`) | `406.9698` (`r3`) → `408.9460` (`r6`) | `419.178894` | **`+0.486%`** | `316.4075` (`r3`) → `320.2825` (`r1`) | `325.899725` | **`+1.225%`** | **PASS** |
| `tries/cspp/shared_prefix/build` (`ns/key`) | `85.6736` (`r2`) → `84.6117` (`r2`) | `88.243808` | **`-1.239%`** | `88.6926` (`r6`) → `84.6341` (`r2`) | `91.353378` | **`-4.576%`** | **PASS** |
| `tries/cspp/shared_prefix/lookup` (`ns/op`) | `328.4900` (`r1`) → `334.0640` (`r2`) | `338.344700` | **`+1.697%`** | `166.2400` (`r4`) → `164.5900` (`r1`) | `171.227200` | **`-0.993%`** | **PASS** |

- **Excluded CSPP `core_bench` interruptions (kept strictly separate from the 6 Gate 12 fallback waits and 15 direct waits):**
  - `1` timed void (`ab_cspp_core_rounds/void/r01_attempt1_pre.load`, `2026-12-27 17:18:44–17:19:51`, `start 2.82`, `peak 8.40`, `7 / 8` checks with external `make` PID `3600322`).
  - `7` separate `rc=42` capacity waits (`ab_cspp_core_rounds/void/r01_pre_host_busy_*.load`, ending Dec 27 `18:20:01`, `19:21:17`, `20:21:57`, `21:22:38`, `22:23:27`, `23:24:06`, and Dec 28 `00:24:52`; `0 / 1,687` eligible records: `32` `< 3.0`, `167` compiler/build-free, `0` overlap/exclusions; final wait `3,609 s` wall / `3,585 s` counter with external `make mutation` confirmed in `002452_procs.log`).
- **Limits:** These are comparisons of suite minima for the six existing `tries/cspp/*` rows, not paired per-round speedups, universal performance claims, or measurements of the new `build_from_sorted*` path.

### 8.7 Two-Stage Historical Release Policy (`Task 2.4`) & Deferred Work

- **Untouched historical assets:** `benches/baselines/bindiego/{core_bench,competitor_bench,e2e_search}.json`, `Cargo.lock`, `scripts/gate_baseline.txt`, `docs/review/fuzz_soak.md`, and the pinned toolchain (`rustc 1.100.1`) remain untouched.
- **Two-stage `v5.2.0` historical benchmark policy (Task 2.4; no release approval granted now):**
  1. **Stage 1 (Quiet direct checks):** Run all four benchmark suites (`make bench_v52`, `make bench_e2e_search`, `make bench_core`, `make bench_competitors`) sequentially in a quiet, low-steal window; if all four pass directly against committed baselines, zero waivers are needed.
  2. **Stage 2 (Host-drift A/B fallback & explicit owner gate):** If `bench_core` or `bench_competitors` misses on a valid quiet run, run same-session interleaved 6→12 round A/B comparing preserved Stage A `d0f10f8` binaries against `v5.2.0` release binaries on every failing Zipora row. Any unresolved `> +3.0%` Zipora regression is a hard blocker; otherwise present the A/B proof and host telemetry to the owner to choose either **(A)** an A/B-backed release waiver leaving historical baselines untouched, or **(B)** a full three-suite release re-baseline (`core_bench`, `competitor_bench`, `e2e_search`).
- **Post-gate release fuzz soak (`Makefile:540-554`):** `ZIPORA_RELEASE_FUZZ_SOAK=1` runs **1 hour per target across all 14 targets in parallel**, executed once after benchmark gates in Task 2.4.
- **Other deferred items (requiring separate owner approval):** `v5.2.0` version bump and `CHANGELOG.md` entry, Task 2.2 `tries/cspp_sorted/shared_prefix/lookup` stability investigation, `#5 select1 vs bitm` (`+4.15%` GAP) binding Task 2.3 review, and any `git push origin main`.
