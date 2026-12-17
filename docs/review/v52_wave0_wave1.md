# Zipora `v5.2.0` Stage A (Wave 0 + Wave 1) Review Ledger

> **Generated from committed JSON baselines at `d0f10f8` (`ae2c87e`, `829022f`) on `bindiego` (`AMD EPYC 7B13`, `PR_SET_THP_DISABLE = 1`, `BENCH_RUSTFLAGS`, `rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5`).**
> Committed source code (`a8bb608..HEAD`) is the authoritative source of truth for Stage A (see Disclosure 9 regarding untracked working plan `plan.md`).

---

## 1. Scope & Commit Table (`82cb1e7..HEAD`)

| Wave / Task | Commit | Summary |
|---|---|---|
| Wave 0 — Task 0.1 | `a8bb608` | `fix(entropy,ci): heap-build FastSymbolTable and pin miri_weak aarch64 clippy to stable (#46)` |
| Wave 0 — Task 0.2 | `7d35d9f` | `bench(v52): scaffold v52_bench harness, share comparison/zstd helpers, and decouple provenance` |
| Wave 0 — Task 0.3 (1/2) | `9a0c7b6` | `chore(deps): refresh Cargo.lock (zstd 1.6.0, ahash, lz4_flex, radix_trie, voracious_radix_sort)` |
| Wave 0 — Task 0.3 (2/2) | `e39ba8d` | `docs(bench): sync competitor versions, rustc 1.100.1 std strings, and shifted source citations` |
| Wave 1 — Task 1.1 | `f46150b` | `feat(succinct): add RankSelect2048 (<4% overhead) and v52_bench rank_select suite` |
| Wave 1 — Task 1.2 | `2afd098` | `feat(succinct): implement AdaptiveMultiDimensional::new and *_dim operations` |
| Wave 1 — Task 1.3 | `c7ffb1e` | `feat(compression): add SimdBitPack256 (BP256 AVX2/SSE2/scalar), audit packed, and wire v52_bench` |
| Wave 1 — Task 1.4 | `a6a129b` | `feat(entropy): add Huffman4x (ZH4X v1) and Tans (ZTNS v1), fuzz targets, format spec, and v52_bench entropy suite` |
| Wave 1 — Perf Opt | `d0f10f8` | `perf(succinct): optimize RankSelect2048::rank1 with branchless L2 and half-split popcount to beat bitm at 1 Gbit` |
| Stage A Baselines | `ae2c87e` | `bench(baselines): record quiet 3-pass Stage A baselines for all 4 suites at d0f10f8` |
| Stage A Re-record | `829022f` | `bench(baselines): re-record core_bench and e2e_search in quiet low-steal window at d0f10f8` |
| Step 2 Test Fixes | `bff151d` | `test(v52): strengthen Wave 1 unit tests with 9 reviewer coverage fixes` |

---

## 2. Historical 197-Comparison E3 Standing (`d0f10f8` / `829022f`)

- **Provenance across all 4 baselines (`core_bench.json`, `competitor_bench.json`, `e2e_search.json`, `v52_bench.json`):**
  - `git_commit`: `d0f10f8` (non-dirty)
  - `cargo_lock_sha256`: `7f08fa814c8e605b8f2fabf0ce0caee6665fb19072af2dba167f29471ba29c1a`
  - `rustc_vv`: `rustc 1.100.1 (20ddd0171 2026-11-25) (LLVM version: 23.1.5)`
  - `rustflags`: `-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32`
  - Row counts: `core_bench = 80`, `competitor_bench = 181` (`196` comparisons), `e2e_search = 7` (`1` comparison), `v52_bench = 37` (`20` comparisons).
- **Historical E3 standing:** **`80 / 197 LEADING`** (**`0` verdict flips** vs `0664ad6`), **`121 / 197` (`61.4%`)** faster/tied on primary (up from `120 / 197 = 60.9%` at `0664ad6`).
- **`e2e_search` summary (`829022f`):** Zipora **`20,083.97 QPS`** (`p50 = 20.52 us`, `p99 = 349.57 us`, **`1.6462x`** vs Tantivy `12,200.32 QPS`, **`2.3439x`** vs uncompressed `8,568.78 QPS`, `recall@10 = 1.0`).

---

## 3. Wave 1 Binding Hard Gates (`15 / 15 PASS`)

| # | Gate | Measured | Threshold | Margin / Ratio | Status |
|---:|---|---:|---:|---:|---|
| 1 | `rank_select/compact2048_overhead_pct` | `3.9064%` | `<= 4.0000%` | `-0.0936 pp` | **PASS** |
| 2 | `int_codecs/simd_bitpack256_bits_per_int <= 1.01 * bitpacking_4x_bpi` | `8.0390 bpi` | `<= 8.1509 bpi` | `0.9961x` | **PASS** |
| 3 | `entropy/huffman4x_bits_per_byte <= 1.01 * zstd_huf0_bpb` | `4.0188 bpb` | `<= 4.0527 bpb` | `1.0016x` | **PASS** |
| 4 | `entropy/tans_bits_per_byte <= 1.01 * zstd_fse_bpb` | `3.9780 bpb` | `<= 4.0141 bpb` | `1.0009x` | **PASS** |
| 5 | `entropy/huffman4x/encode_64kib <= 0.65 * huffman_o0/encode_64kib` | `1.2531 ns/B` | `<= 1.5117 ns/B` | `0.5388x` (`1.86x` speedup) | **PASS** |
| 6 | `entropy/huffman4x/decode_64kib <= 0.60 * huffman_o0/decode_64kib` | `0.8298 ns/B` | `<= 1.1647 ns/B` | `0.4275x` (`2.34x` speedup) | **PASS** |
| 7 | `entropy/tans/encode_64kib <= 0.65 * fse/encode_64kib` | `2.0683 ns/B` | `<= 2.4147 ns/B` | `0.5568x` (`1.80x` speedup) | **PASS** |
| 8 | `entropy/tans/decode_64kib <= 0.56 * fse/decode_64kib` | `1.4328 ns/B` | `<= 2.3328 ns/B` | `0.3439x` (`2.91x` speedup) | **PASS** |
| 9 | `LEADING`: `rank_select/compact2048/rank1` vs `vers_vecs::RsVec` | `44.8540` vs `56.9790 ns/op` | `<= +3.0%` / `<= +10.0%` | `-21.28%` / `-0.75%` | **PASS** |
| 10 | `LEADING`: `rank_select/compact2048/select1` vs `vers_vecs::RsVec` | `140.0168` vs `165.6623 ns/op` | `<= +3.0%` / `<= +10.0%` | `-15.48%` / `-0.75%` | **PASS** |
| 11 | `LEADING`: `rank_select/compact2048/select0` vs `vers_vecs::RsVec` | `149.0000` vs `145.3486 ns/op` | `<= +3.0%` / `<= +10.0%` | `+2.51%` / `-0.75%` | **PASS** |
| 12 | `LEADING`: `rank_select/compact2048/rank1` vs `bitm::RankSelect101111` | `44.8540` vs `50.3029 ns/op` | `<= +3.0%` / `<= +10.0%` | `-10.83%` / `+0.00%` | **PASS** |
| 13 | `LEADING`: `int_codecs/simd_bitpack256/encode_deltas` vs `bitpacking::BitPacker4x` | `0.2104` vs `0.2874 ns/int` | `<= +3.0%` / `<= +10.0%` | `-26.79%` / `-0.39%` | **PASS** |
| 14 | `LEADING`: `int_codecs/simd_bitpack256/decode_into` vs `bitpacking::BitPacker4x` | `0.0675` vs `0.0871 ns/int` | `<= +3.0%` / `<= +10.0%` | `-22.50%` / `-0.39%` | **PASS** |
| 15 | `LEADING`: `int_codecs/simd_bitpack256/decode_deltas` vs `bitpacking::BitPacker4x` | `0.2179` vs `0.2621 ns/int` | `<= +3.0%` / `<= +10.0%` | `-16.86%` / `-0.39%` | **PASS** |

---

## 4. All 20 `v52_bench` Comparisons (`17 / 20 LEADING`)

| # | Zipora Benchmark | Competitor | Zipora Min | Comp Min | Unit | Speedup | Primary Delta | Secondary Delta | Verdict |
|---:|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | `rank_select/compact2048/rank1` | `vers_vecs::RsVec` | `44.8540` | `56.9790` | `ns/op` | `1.27x` | `-21.28%` | `-0.75%` | **LEADING** |
| 2 | `rank_select/compact2048/select1` | `vers_vecs::RsVec` | `140.0168` | `165.6623` | `ns/op` | `1.18x` | `-15.48%` | `-0.75%` | **LEADING** |
| 3 | `rank_select/compact2048/select0` | `vers_vecs::RsVec` | `149.0000` | `145.3486` | `ns/op` | `0.98x` | `+2.51%` | `-0.75%` | **LEADING** |
| 4 | `rank_select/compact2048/rank1` | `bitm::RankSelect101111` | `44.8540` | `50.3029` | `ns/op` | `1.12x` | `-10.83%` | `+0.00%` | **LEADING** |
| 5 | `rank_select/compact2048/select1` | `bitm::RankSelect101111` | `140.0168` | `137.5818` | `ns/op` | `0.98x` | `+1.77%` | `+0.00%` | **LEADING** |
| 6 | `rank_select/compact2048/select0` | `bitm::RankSelect101111` | `149.0000` | `144.9040` | `ns/op` | `0.97x` | `+2.83%` | `+0.00%` | **LEADING** |
| 7 | `int_codecs/simd_bitpack256/encode_deltas` | `bitpacking::BitPacker4x` | `0.2104` | `0.2874` | `ns/int` | `1.37x` | `-26.79%` | `-0.39%` | **LEADING** |
| 8 | `int_codecs/simd_bitpack256/encode_deltas` | `bitpacking::BitPacker8x` | `0.2104` | `0.3355` | `ns/int` | `1.59x` | `-37.29%` | `+0.00%` | **LEADING** |
| 9 | `int_codecs/simd_bitpack256/decode_into` | `bitpacking::BitPacker4x` | `0.0675` | `0.0871` | `ns/int` | `1.29x` | `-22.50%` | `-0.39%` | **LEADING** |
| 10 | `int_codecs/simd_bitpack256/decode_into` | `bitpacking::BitPacker8x` | `0.0675` | `0.0644` | `ns/int` | `0.95x` | `+4.81%` | `+0.00%` | **GAP** *(soft bar)* |
| 11 | `int_codecs/simd_bitpack256/decode_deltas` | `bitpacking::BitPacker4x` | `0.2179` | `0.2621` | `ns/int` | `1.20x` | `-16.86%` | `-0.39%` | **LEADING** |
| 12 | `int_codecs/simd_bitpack256/decode_deltas` | `bitpacking::BitPacker8x` | `0.2179` | `0.7310` | `ns/int` | `3.35x` | `-70.19%` | `+0.00%` | **LEADING** |
| 13 | `entropy/huffman4x/encode_64kib` | `zstd_huf0` (raw libzstd) | `1.2531` | `0.8525` | `ns/byte` | `0.68x` | `+46.99%` | `+0.15%` | **GAP** *(within 1.50x soft bar)* |
| 14 | `entropy/huffman4x/encode_64kib` | `huffman-compress` | `1.2531` | `18.5539` | `ns/byte` | `14.81x` | `-93.25%` | `+0.26%` | **LEADING** |
| 15 | `entropy/tans/encode_64kib` | `zstd_fse` (raw libzstd) | `2.0683` | `2.0338` | `ns/byte` | `0.98x` | `+1.70%` | `+0.09%` | **LEADING** |
| 16 | `entropy/tans/encode_64kib` | `constriction` (ANS) | `2.0683` | `5.8319` | `ns/byte` | `2.82x` | `-64.53%` | `-1.77%` | **LEADING** |
| 17 | `entropy/huffman4x/decode_64kib` | `zstd_huf0` (raw libzstd) | `0.8298` | `0.5605` | `ns/byte` | `0.68x` | `+48.05%` | `+0.15%` | **GAP** *(within 1.50x soft bar)* |
| 18 | `entropy/huffman4x/decode_64kib` | `huffman-compress` | `0.8298` | `9.1580` | `ns/byte` | `11.04x` | `-90.94%` | `+0.26%` | **LEADING** |
| 19 | `entropy/tans/decode_64kib` | `zstd_fse` (raw libzstd) | `1.4328` | `1.8233` | `ns/byte` | `1.27x` | `-21.42%` | `+0.09%` | **LEADING** |
| 20 | `entropy/tans/decode_64kib` | `constriction` (ANS) | `1.4328` | `6.1235` | `ns/byte` | `4.27x` | `-76.60%` | `-1.77%` | **LEADING** |

---

## 5. Required Disclosures

1. **Single-commit recording departure from `plan.md:948`:** All four suites (`core_bench`, `competitor_bench`, `e2e_search`, and `v52_bench`) were recorded at `d0f10f8` (`ae2c87e`, `829022f`), departing from `plan.md:948` / Part I §1 which placed the three historical suites at `e39ba8d`. All four committed baselines share identical `git_commit = d0f10f8`, `cargo_lock_sha256`, `rustc_vv`, and `rustflags`.
2. **Three recording sessions (all timestamps `+08:00`):** The 12 kept passes spanned three quiet windows rather than one uninterrupted session due to external build contention on shared host `bindiego`:
   - `v52_bench` (3 passes): **2026-12-14 `22:01`** (`load1 = 1.61..2.29`, peak `2.34`, `0` external builds).
   - `competitor_bench` (3 kept passes; 2 noisy passes at peak `6.37` and `4.11` discarded): **2026-12-15 `08:30–08:53`** (`load1 = 2.10..2.84`, peak `3.81`, `st = 7–8%`, `0` external builds).
   - `core_bench` & `e2e_search` (3 kept passes each, executed directly from pre-built `d0f10f8` binaries with zero rebuild): **2026-12-16 `04:15–04:22`** (`load1 = 1.93..3.24`, peak `3.33`, `st = 5.0–6.5%`, `buddyinfo Normal o9/o10 = 3740–3891 / 768–807`, `0` external builds).
   - Hard gates 5–8 divide `v52_bench` entropy timings (Dec 14) by `competitor_bench` entropy timings (Dec 15). Their headroom above measured before tripping the thresholds (`0.65x`, `0.60x`, `0.65x`, `0.56x`) is **`16.7%` to `62.8%`** (`14.3%` to `38.6%` below the threshold: `0.5388x`, `0.4275x`, `0.5568x`, `0.3439x`), and cross-checking against `core_bench` from Dec 16 produces virtually identical ratios (`0.5375x`, `0.4281x`, `0.5571x`, `0.3427x`).
3. **`e2e_search` pass 2 starting load (`3.07`):** In `829022f` (`target/bench/stage_a_d0f10f8_rerecord/telemetry.json`), `e2e_search` pass 2 started at `load1 = 3.07` (slightly above the `< 3.0` start rule in `plan.md:958`, dropping to `2.56` by pass end with `st = 5.0%`, `id = 93.0%`, `0` external builds). Pass 2 supplied the two non-Zipora reference rows (`tantivy_bm25/all_10k_queries` and `uncompressed_baseline/all_10k_queries`, which would be `0.6%` and `2.1%` slower without pass 2); all five Zipora rows came from pass 3 (started at `load1 = 2.43`).
4. **Thin hard-gate margin on `select0` vs `vers_vecs::RsVec`:** Hard gate 11 (`rank_select/compact2048/select0` vs `vers_vecs::RsVec`) passes under the 3-pass-minimum binding rule at **`+2.51%`** (`149.0000` vs `145.3486 ns/op`) against the `+3.0%` `LEADING` threshold (`0.49 pp` margin). Per individual pass in `target/bench/stage_a_d0f10f8/`, the same-run delta was **`-9.3%`**, **`-4.0%`**, and **`+9.3%`**.
5. **Soft bars & `decode_into` vs `BitPacker8x` root cause (`plan.md:165`):**
   - `int_codecs/simd_bitpack256/decode_into` vs `bitpacking::BitPacker8x` lands as a soft-bar **`GAP` at `+4.81%`** (`0.0675` vs `0.0644 ns/int`, `+3.1 ps/int` = `+310 ns` per 100k-int call; `BitPackedStream::decode_deltas` beats `BitPacker8x` by `3.35x` / `-70.19%`).
   - **Disassembly & `decode_w8` proof (`target/bench/saved_d0f10f8_bins/v52_bench-43ae1bdbbda94778`):** On full-block `int_codecs/simd_bitpack256/decode_w8` (`n = 99,840 = 390 * 256`, zero partial tail, identical width-8 AVX2 kernel `au8::<false>` [124 lines of AVX2 assembly] and identical `validate()` + fn-pointer dispatch), `SimdBitPack256` measures **`0.0579 ns/int`** (`10.1%` faster than `BitPacker8x` `0.0644 ns/int`). The `+4.81%` overhead on `decode_into` (`n = 100,000 = 390 * 256 + 160`) comes from three safety/packaging differences absent from `BitPacker8x`'s unchecked pre-padded per-block slice API: (a) per-call `validate()` scanning all `391` width bytes (`src/compression/simd_bitpack.rs:1005-1025, 1190`); (b) per-block indirect `#[inline(never)]` fn-pointer call (`call *(%r8,%rax,8)` at `0x1afd5b`, retained to prevent opt-level=0 stack frame blowup); and (c) the `160`-int partial tail block (`0x1afe09..0x1aff1b`), which zero-initializes a `1 KiB` stack buffer (`memset`), performs a second feature check + `vzeroupper` (`0x1afe90`) + indirect call (`0x1aff05`), and copies `640 B` (`memcpy`), whereas the `BitPacker8x` benchmark pre-pads its output buffer to `100,096` ints and unpacks directly in place.
   - `Huffman4x` vs raw C `zstd_huf0` (`<= 1.50x` soft bar): **`1.47x`** (`+46.99%`) encode and **`1.48x`** (`+48.05%`) decode — both **inside** the `1.50x` soft bar, with E3 verdict `GAP` against the `<= +3.0%` parity rule.
   - `Tans` vs raw C `zstd_fse`: **`2 / 2 LEADING`** (`+1.70%` encode, **`-21.42%` / `1.27x` faster** decode).
6. **`hash_maps/gold_hash_map/insert_u64` attribution:** The `+5.62%` delta vs `0664ad6` (`72.4650 -> 76.5350 ns/op`, `+4.63%` vs `3731290`) is **session variance**, not code layout: the identical `core_bench-be4c60f4e028ab19` binary measured `[72.7, 70.3, 74.9]` ns on Dec 14 and `[81.2, 76.5, 81.7]` ns on Dec 16 (`76.5350 ns/op` committed baseline).
7. **`Huffman4x` 8 KiB two-symbol decode table (`dtable2`):** `src/entropy/huffman_4x.rs:33, 801-816` builds an `8 KiB` two-symbol `dtable2` (`[u32; 2048]`) alongside the `4 KiB` single-symbol `dtable` (`[u16; 2048]`) for fast 2-symbol-per-lookup decoding (`decode_4x2_fast_loop`). `plan.md:177` and the module's top doc comment describe only the `4 KiB` table.
8. **Noisy multi-width gated rows (`decode_w{8,17,24,31}`):** Four ordinary gated width rows in `v52_bench.json` varied `12.2%–31.5%` across the 3 kept passes (`decode_w24 +31.46%`, `decode_w31 +23.79%`, `decode_w8 +13.13%`, `decode_w17 +12.20%`) against their `9.0%` gate (`make bench_v52` retries failing rows up to 5 times). If `make bench_v52` ever fails on them after retries, lengthen the measurement bursts for those rows and re-record `v52_bench.json` only.
9. **`plan.md` divergence:** Untracked working plan `plan.md` does not reflect post-review Wave 1 refinements (packed `L2Entry(u64)` branchless `rank1` in `compact_2048.rs`, `dtable2` 2-symbol fast loop in `huffman_4x.rs`, and consolidated `d0f10f8` recording order). **Committed code (`a8bb608..HEAD`) is the authoritative source of truth for Stage A** (pending user decision on whether to also update untracked `plan.md`).
10. **Pre-existing untouched flaky test under parallel load:** During Step 3's initial parallel `--release --lib --all-features` run (`loadavg ~30–39`), untouched `concurrency::pipeline::tests::test_batch_collector_timeout_checker` (`src/concurrency/pipeline/tests.rs:116-140`; `git log 82cb1e7..HEAD -- src/concurrency/` is empty) failed once (`left: 0, right: 1`; 50 ms timeout vs 100 ms sleep / ~37 ms margin). Immediate standalone (`1/1`) and full `--release --lib --all-features` (`3358 passed; 0 failed`) re-runs passed cleanly. Step 5 runs all gates strictly sequentially to avoid self-induced host load.

---

## 6. Step 4b Quiet-Host 6-Round Interleaved A/B Results

> **[Pending Step 4b quiet-host run]** — Preserved binaries verified intact (`target/bench/saved_d0f10f8_bins/` and `target/bench/saved_pre_wave1_bins/`). Until the 6-round interleaved A/B runs complete on a quiet host (`load1 < 3.0`, `0` external builds), the cause of `core_bench` `entropy/huffman_o2/decode_64kib` (`+6.48%` vs `0664ad6`) and `suffix_array/construct` (`+7.61%` vs `0664ad6`) is **not measured**, and the three `competitor_bench` cap-test rows (`entropy/huffman_o2/encode_64kib`, `entropy/zstd_fse/decode_64kib`, `suffix_array/libsais_c/search_query`) remain unchanged in `tests/memory_footprint_e6.rs`.

---

## 7. Non-Timing Verification Summary (`bff151d`)

- **Step 2 test-only commit (`bff151d`):** 9 reviewer coverage fixes strictly inside `#[cfg(test)]` across `huffman_4x.rs`, `tans.rs`, `simd_bitpack.rs`, `compact_2048.rs` (`23/23` debug & release lib tests pass; all 4 mutation checks verified FAIL -> byte-for-byte restore).
- **Step 3 gates (`bff151d`):** Clippy (`--all-targets --all-features`, `--no-default-features`, AArch64 `--target aarch64-unknown-linux-gnu`), all 5 static audits (`unsafe`, `api_honesty`, `index` [0 direct / 130 exact in-bounds], `unwrap`, `hygiene`), `cargo doc -D warnings`, doctests (`231`), `doc_tests.py`, MSRV `1.95`, `make audit`, `make miri_simd` (`0` UB), `--no-default-features --lib`, `make feature_matrix`, `v52_bench --smoke`, and `make fuzz_smoke` across **all 13 fuzz targets × 60s** (`8,251,098` total runs, `1024 MiB` RSS/malloc cap, `0` crashes/leaks/OOMs) all **PASS**.
- **Test count ratchet (`scripts/gate_baseline.txt`):** `lib_debug = 3342` (`+109`), `lib_release = 3358` (`+109`), `doctests = 231` (`+2`), `all_targets = 4097` (`+172`).
