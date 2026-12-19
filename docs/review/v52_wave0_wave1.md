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
| Step 4a Docs Sync | `58d0f3c` | `docs(v52,tests): sync E1/E2/E3/E4/README tables, CHANGELOG, v52 ledger, and E6 provenance checks` |
| Step 4b A/B & Caps | `710218b` | `docs(v52,tests): record Step 4b interleaved A/B results, fix ledger disclosure 5, and update ab_disclosed caps` |
| Step 5 Closing | `d8b18d5` | `docs(v52,tests): update all_targets ratchet to 4131, complete Step 4b/5 ledger, and fix E6 cap comment` |
| Step 5 Quiet Runs | `62bcbb7` | `docs(v52): record valid quiet bench_core/bench_competitors runs, void runs, and remove unmeasured cause labels` |
| Flaky Test Fix | `90888b9` | `test(concurrency): widen test_batch_collector_timeout_checker sleep from 100ms to 500ms` |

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

1. **Single-commit recording departure from `plan.md:948`:** All four suites (`core_bench`, `competitor_bench`, `e2e_search`, and `v52_bench`) were recorded at `d0f10f8` (`ae2c87e`, `829022f`), departing from `plan.md:948` / Part I §1 which placed the three historical suites at `e39ba8d` (explicitly approved by `binwu` on `2026-12-19`). All four committed baselines share identical `git_commit = d0f10f8`, `cargo_lock_sha256`, `rustc_vv`, and `rustflags`.
2. **Three recording sessions (all timestamps `+08:00`):** The 12 kept passes spanned three quiet windows rather than one uninterrupted session due to external build contention on shared host `bindiego`:
   - `v52_bench` (3 passes): **2026-12-14 `22:01`** (`load1 = 1.61..2.29`, peak `2.34`, `0` external builds).
   - `competitor_bench` (3 kept passes; 2 noisy passes at peak `6.37` and `4.11` discarded): **2026-12-15 `08:30–08:53`** (`load1 = 2.10..2.84`, peak `3.81`, `st = 7–8%`, `0` external builds).
   - `core_bench` & `e2e_search` (3 kept passes each, executed directly from pre-built `d0f10f8` binaries with zero rebuild): **2026-12-16 `04:15–04:22`** (`load1 = 1.93..3.24`, peak `3.33`, `st = 5.0–6.5%`, `buddyinfo Normal o9/o10 = 3740–3891 / 768–807`, `0` external builds).
   - Hard gates 5–8 divide `v52_bench` entropy timings (Dec 14) by `competitor_bench` entropy timings (Dec 15). Their headroom above measured before tripping the thresholds (`0.65x`, `0.60x`, `0.65x`, `0.56x`) is **`16.7%` to `62.8%`** (`14.3%` to `38.6%` below the threshold: `0.5388x`, `0.4275x`, `0.5568x`, `0.3439x`), and cross-checking against `core_bench` from Dec 16 produces virtually identical ratios (`0.5375x`, `0.4281x`, `0.5571x`, `0.3427x`).
3. **`e2e_search` pass 2 starting load (`3.07`):** In `829022f` (`target/bench/stage_a_d0f10f8_rerecord/telemetry.json`), `e2e_search` pass 2 started at `load1 = 3.07` (slightly above the `< 3.0` start rule in `plan.md:958`, dropping to `2.56` by pass end with `st = 5.0%`, `id = 93.0%`, `0` external builds). Pass 2 supplied the two non-Zipora reference rows (`tantivy_bm25/all_10k_queries` and `uncompressed_baseline/all_10k_queries`, which would be `0.6%` and `2.1%` slower without pass 2); all five Zipora rows came from pass 3 (started at `load1 = 2.43`).
4. **Thin hard-gate margin on `select0` vs `vers_vecs::RsVec`:** Hard gate 11 (`rank_select/compact2048/select0` vs `vers_vecs::RsVec`) passes under the 3-pass-minimum binding rule at **`+2.51%`** (`149.0000` vs `145.3486 ns/op`) against the `+3.0%` `LEADING` threshold (`0.49 pp` margin). Per individual pass in `target/bench/stage_a_d0f10f8/`, the same-run delta was **`-9.3%`**, **`-4.0%`**, and **`+9.3%`**.
5. **Soft bars & `decode_into` vs `BitPacker8x` (`plan.md:165`):**
   - `int_codecs/simd_bitpack256/decode_into` vs `bitpacking::BitPacker8x` lands as a soft-bar **`GAP` at `+4.81%`** on the 3-pass-minimum baseline (`0.0675` vs `0.0644 ns/int`, `+3.1 ps/int` = `+310 ns` per 100k-int call; `BitPackedStream::decode_deltas` beats `BitPacker8x` by `3.35x` / `-70.19%`). The gap is not stable across individual passes in `target/bench/stage_a_d0f10f8/pass*_v52_bench.json`: **`+0.15%`** (`0.0675` vs `0.0674`), **`+11.54%`** (`0.0725` vs `0.0650`), and **`+12.27%`** (`0.0723` vs `0.0644`).
   - **Disassembly observations (`target/bench/saved_d0f10f8_bins/v52_bench-43ae1bdbbda94778`):** On full-block `int_codecs/simd_bitpack256/decode_w8` (`n = 99,840 = 390 * 256`, zero partial tail, identical width-8 AVX2 kernel `au8::<false>` [124 lines of AVX2 assembly]), `SimdBitPack256` measures **`0.0579 ns/int`** (`10.1%` faster than `BitPacker8x` `0.0644 ns/int`; per-pass `0.0579`, `0.0655`, `0.0616 ns/int`). Candidate causes (not measured separately) differentiating `decode_into` (`n = 100,000 = 390 * 256 + 160`) from `BitPacker8x`'s unchecked pre-padded per-block slice API are: (a) per-call `validate()` scanning all `391` width bytes (`src/compression/simd_bitpack.rs:1005-1025, 1190`); (b) per-block indirect `#[inline(never)]` fn-pointer call (`call *(%r8,%rax,8)` at `0x1afd5b`, retained to prevent opt-level=0 stack frame blowup); and (c) the `160`-int partial tail block (`0x1afe09..0x1aff1b`), which zero-initializes a `1 KiB` stack buffer (`memset`), performs a second feature check + `vzeroupper` (`0x1afe90`) + indirect call (`0x1aff05`), and copies `640 B` (`memcpy`), whereas the `BitPacker8x` benchmark pre-pads its output buffer to `100,096` ints and unpacks directly in place. Note that (a) and (b) are also present in `decode_w8` (`0.0579 ns/int`), so (a) and (b) alone do not explain the `+4.81%` gap, and (c) has not been isolated by measurement. (`plan.md:165` requires only recording a miss as a known `GAP`.)
   - `Huffman4x` vs raw C `zstd_huf0` (`<= 1.50x` soft bar): **`1.47x`** (`+46.99%`) encode and **`1.48x`** (`+48.05%`) decode — both **inside** the `1.50x` soft bar, with E3 verdict `GAP` against the `<= +3.0%` parity rule.
   - `Tans` vs raw C `zstd_fse`: **`2 / 2 LEADING`** (`+1.70%` encode, **`-21.42%` / `1.27x` faster** decode).
6. **`hash_maps/gold_hash_map/insert_u64` attribution:** The `+5.62%` delta vs `0664ad6` (`72.4650 -> 76.5350 ns/op`, `+4.63%` vs `3731290`) is **session variance**, not code layout: the identical `core_bench-be4c60f4e028ab19` binary measured `[72.7, 70.3, 74.9]` ns on Dec 14 and `[81.2, 76.5, 81.7]` ns on Dec 16 (`76.5350 ns/op` committed baseline).
7. **`Huffman4x` 8 KiB two-symbol decode table (`dtable2`):** `src/entropy/huffman_4x.rs:33, 801-816` builds an `8 KiB` two-symbol `dtable2` (`[u32; 2048]`) alongside the `4 KiB` single-symbol `dtable` (`[u16; 2048]`) for fast 2-symbol-per-lookup decoding (`decode_4x2_fast_loop`). `plan.md:177` and the module's top doc comment describe only the `4 KiB` table.
8. **Noisy multi-width gated rows (`decode_w{8,17,24,31}`):** Four ordinary gated width rows in `v52_bench.json` varied `12.2%–31.5%` across the 3 kept passes (`decode_w24 +31.46%`, `decode_w31 +23.79%`, `decode_w8 +13.13%`, `decode_w17 +12.20%`) against their `9.0%` gate (`make bench_v52` retries failing rows up to 5 times). If `make bench_v52` ever fails on them after retries, lengthen the measurement bursts for those rows and re-record `v52_bench.json` only.
9. **`plan.md` divergence:** Untracked working plan `plan.md` does not reflect post-review Wave 1 refinements (packed `L2Entry(u64)` branchless `rank1` in `compact_2048.rs`, `dtable2` 2-symbol fast loop in `huffman_4x.rs`, and consolidated `d0f10f8` recording order). **Committed code (`a8bb608..HEAD`) is the authoritative source of truth for Stage A** (confirmed by `binwu` on `2026-12-19`; untracked `plan.md` left as-is).
10. **Pre-existing flaky test under parallel load:** During Step 3's initial parallel `--release --lib --all-features` run (`loadavg ~30–39`), untouched `concurrency::pipeline::tests::test_batch_collector_timeout_checker` (`src/concurrency/pipeline/tests.rs:116-140`) failed once (`left: 0, right: 1`; 50 ms timeout vs 100 ms sleep / ~37 ms margin). Immediate standalone (`1/1`) and full `--release --lib --all-features` (`3358 passed; 0 failed`) re-runs passed cleanly, and it passed in all sequential Step 5 `make sanity` runs. On `2026-12-19`, per `binwu`'s decision, commit `90888b9` widened the test sleep from `100 ms` to `500 ms` in a separate one-line test-only commit.

---

## 6. Step 4b Quiet-Host Interleaved A/B Results (`target/bench/step4b_ab/`)

- **Method:** Interleaved rounds per row (`A, B, ...` for `core_bench`; `A, B, C, ...` for `competitor_bench`) with `--filter <row>` and explicit `ZIPORA_BENCH_GIT_COMMIT` matching each binary's provenance. Every kept round (`108 / 108` invocations) started with `load1 < 4.0` and `0` compiler/build processes (`target/bench/step4b_ab/summary.json`, `target/gate_logs/step4b_ab.log`). Decisions use the **minimum** of 6 rounds per binary (reporting median as well), automatically extending to **12 rounds** when `d0f10f8`'s 6-round minimum exceeds an older binary's minimum by `> +3.0%`.
- **Dropped measurements on runner aborts (files overwritten):** Six full rounds and three single measurements of `core_bench:suffix_array/construct` (attempts at `16:01`, `16:07`, between `16:20` and `16:27`, and a first round-12 measurement of the old binary, `107.2225 ns/byte`), plus one partial round of `competitor_bench:entropy/zstd_fse/decode_64kib`, were dropped when the runner aborted on load spikes and overwritten on restart. Counting every dropped value changes neither minimum for `suffix_array/construct`: old stays `105.6517 ns/byte` and new stays `107.4618 ns/byte`, so the result stays **`+1.71%`**.
- **Binary provenance (all built with identical `BENCH_RUSTFLAGS` and `rustc 1.100.1 (20ddd0171 2026-11-25)`):**
  - **New `core_bench-be4c60f4e028ab19`** (`target/bench/saved_d0f10f8_bins/`, `sha256 = bbd2f309fe6b158e...`, clean `d0f10f8`, lock `7f08fa81...`, post-Wave-1).
  - **New `competitor_bench-b5fa5199f34dd1a6`** (`target/bench/saved_d0f10f8_bins/`, `sha256 = 08a4c30abe7e80d7...`, clean `d0f10f8`, lock `7f08fa81...`, `zstd 1.6.0`, post-Wave-1).
  - **Old `core_bench-7e234cab98227a15`** (`target/bench/saved_pre_wave1_bins/`, `sha256 = bb32dab20fb01877...`, `82cb1e7-dirty`, built `2026-12-09 22:18 +08:00`, lock `4e95219e...`): dirty tree on `82cb1e7` built during Task 0.1 pre-commit verification (`a8bb608` committed `2026-12-10 10:22`), containing the uncommitted Task 0.1 edit to `src/entropy/huffman/interleaved.rs`, before the `Cargo.lock` refresh and Wave 1.
  - **Old `competitor_bench-f2111c9e2b36ee8b`** (`target/bench/saved_pre_wave1_bins/`, `sha256 = 960c632654918fca...`, `a8bb608-dirty`, built `2026-12-10 10:45 +08:00`, lock `4e95219e...`, `zstd 1.5.7`): dirty tree on `a8bb608` built during Task 0.2 pre-commit verification (`7d35d9f` committed `2026-12-10 10:58`), containing the uncommitted Task 0.2 benchmark helper extraction (`benches/common/{comparisons,zstd_raw}.rs`, `benches/v52_bench.rs`), before the `Cargo.lock` refresh (`zstd 1.6.0`) and Wave 1.
  - **Old `competitor_bench-0d811c669b4a8431`** (`target/bench/saved_pre_wave1_bins/`, `sha256 = bb7e9cef16838771...`, `9a0c7b6-dirty`, built `2026-12-10 11:20 +08:00`, lock `7f08fa81...`, `zstd 1.6.0`, verified from `target/bench/competitor_smoke_bench.json`): dirty tree on `9a0c7b6` built during Task 0.3 Commit 2 (`e39ba8d` committed `2026-12-10 11:21`), containing the uncommitted Task 0.3 competitor metadata/version-string sync (`benches/competitors/comparisons.rs`, `scripts/gen_e3_summary.py`), **post-lock-refresh (`zstd 1.6.0`)** and **pre-Wave-1**.

### 6.1 `core_bench` Rows (No Cap Changes Needed)

1. **`core_bench:entropy/huffman_o2/decode_64kib`** (`+6.48%` vs `0664ad6` `7.1362 -> 7.5987 ns/byte`; `-1.72%` vs `3731290`; `competitor_bench` copy is flat at **`+0.61%`** vs `0664ad6`; Dec 9 single-pass `target/bench/core_bench.json` from `82cb1e7-dirty` measured `7.2816 ns/byte` = `+2.04%` vs `0664ad6`):
   - **6 interleaved rounds** (round-start `load1`: `2.97..3.47`, observed `load1`: `2.97..3.47`, `0` builds):
     - `82cb1e7-dirty`: `[8.7468, 8.8583, 8.9299, 8.2983, 8.9708, 8.8199]` -> **min `8.2983`**, med `8.8391` `ns/byte`
     - `d0f10f8`: `[8.6061, 9.3204, 8.0087, 9.1064, 8.8515, 8.0872]` -> **min `8.0087`**, med `8.7288` `ns/byte`
   - **Delta (`d0f10f8` vs `82cb1e7-dirty`):** **min `-3.49%`**, med `-1.25%` (`d0f10f8` is faster on both min and median; no regression vs pre-Wave-1; nothing here separates specific sub-causes).
2. **`core_bench:suffix_array/construct`** (`+7.61%` vs `0664ad6` `75.0797 -> 80.7949 ns/byte`; `-1.09%` vs `3731290`; `competitor_bench` copy is flat at **`-2.06%`** vs `0664ad6`; Dec 9 single-pass `target/bench/core_bench.json` from `82cb1e7-dirty` measured `79.6378 ns/byte` = `+6.07%` vs `0664ad6` and only `1.4%` below `d0f10f8`, showing most of the shift existed before the lock refresh and Wave 1):
   - **12 interleaved rounds** (auto-extended from 6 rounds after 6-round min delta was `+3.88%`; round-start `load1`: `2.60..3.89`, post-round observed `load1` reached `6.50` after `r5` and `8.62` after `r12` from transient non-build spikes, `0` builds):
     - `82cb1e7-dirty`: `[128.2298, 117.7640, 136.3218, 118.0154, 110.1904, 105.6517, 112.7190, 122.6880, 121.5300, 124.5726, 117.3984, 112.7139]` -> **min `105.6517`**, med `117.8897` `ns/byte`
     - `d0f10f8`: `[135.5957, 110.7512, 125.3761, 120.5757, 117.4172, 109.7523, 123.8601, 107.7985, 117.2766, 138.6680, 110.2406, 107.4618]` -> **min `107.4618`**, med `117.3469` `ns/byte`
   - **Delta (`d0f10f8` vs `82cb1e7-dirty`):** **min `+1.71%`** (within `3%`), med **`-0.46%`** (no measurable regression vs pre-Wave-1; nothing here separates specific sub-causes).
   - **Sittings & baseline comparability:** The 12 kept rounds were taken in **3 sittings** (`16:28–16:31`, `16:46–16:49`, and `17:04` `+08:00`), with the runner modified between the first two sittings (adding per-pair resume inside a row and a brief wait for `load1 < 4.0` to settle). All A/B values (`105..139 ns/byte`: `105.6517..138.6680`) are **`31%..72%` above the committed baseline (`80.7949 ns/byte`)**, and each binary's values span **`29%`** (`105.6517..136.3218` old, `107.4618..138.6680` new). The A/B shows no difference larger than a few percent; its numbers cannot be compared with the baseline.

### 6.2 `competitor_bench` Cap Rows vs `3731290` (`ab_disclosed` Updated in `tests/memory_footprint_e6.rs`)

3. **`competitor_bench:entropy/huffman_o2/encode_64kib`** (Zipora row; `+8.005%` vs `3731290` `3.1631 -> 3.4163 ns/byte`; old cap `8.0%` -> **new cap `8.5%`**):
   - **6 interleaved rounds** (round-start `load1`: `3.55..3.70`, observed `load1`: `3.55..3.70`, `0` builds):
     - `a8bb608-dirty` (`zstd 1.5.7`, pre-lock): `[3.4019, 3.3812, 3.4010, 3.3591, 3.3849, 3.3975]` -> **min `3.3591`**, med `3.3912` `ns/byte`
     - `9a0c7b6-dirty` (`zstd 1.6.0`, post-lock, pre-Wave-1): `[3.4558, 3.4729, 3.4598, 3.4902, 3.4967, 3.4721]` -> **min `3.4558`**, med `3.4725` `ns/byte`
     - `d0f10f8` (`zstd 1.6.0`, Wave 1): `[3.4283, 3.3736, 3.3742, 3.3646, 3.3743, 3.3707]` -> **min `3.3646`**, med `3.3739` `ns/byte`
   - **Deltas:** `d0f10f8` vs `9a0c7b6-dirty` = **min `-2.64%`**, med `-2.84%` (passes the `<= +3.0%` Zipora cap rule cleanly — `d0f10f8` is faster); `d0f10f8` vs `a8bb608-dirty` = **min `+0.16%`**, med `-0.51%`; `9a0c7b6-dirty` vs `a8bb608-dirty` = min `+2.88%`, med `+2.40%`.
4. **`competitor_bench:entropy/zstd_fse/decode_64kib`** (third-party raw C `libzstd`; `+8.49%` vs `3731290` `1.6776 -> 1.8201 ns/byte`; old cap `5.0%` [implicit default] -> **new cap `9.0%`**):
   - **12 interleaved rounds** (auto-extended from 6 rounds due to `+8.99%` total delta vs `a8bb608-dirty`; round-start `load1`: `3.09..3.65`, observed `load1`: `3.09..3.65`, `0` builds):
     - `a8bb608-dirty` (`zstd 1.5.7`): `[1.6762, 1.6768, 1.6776, 1.6760, 1.6772, 1.6759, 1.6772, 1.6780, 1.6786, 1.6757, 1.8614, 1.6769]` -> **min `1.6757`**, med `1.6770` `ns/byte`
     - `9a0c7b6-dirty` (`zstd 1.6.0`, pre-Wave-1): `[1.8050, 1.8103, 1.8089, 1.8077, 1.8109, 1.8085, 1.8066, 1.8076, 1.8068, 1.8158, 1.8079, 1.8086]` -> **min `1.8050`**, med `1.8082` `ns/byte`
     - `d0f10f8` (`zstd 1.6.0`, Wave 1): `[1.8349, 1.8355, 1.8266, 1.8352, 1.8303, 1.8344, 1.8370, 1.8483, 1.8340, 1.8428, 1.8306, 1.8520]` -> **min `1.8266`**, med `1.8350` `ns/byte`
   - **Deltas:** `9a0c7b6-dirty` vs `a8bb608-dirty` (`zstd 1.5.7 -> 1.6.0`) = **min `+7.72%`**, med `+7.82%`; `d0f10f8` vs `9a0c7b6-dirty` (Wave 1) = **min `+1.20%`**, med `+1.48%`; `d0f10f8` vs `a8bb608-dirty` (total) = **min `+9.01%`**, med `+9.42%`. Isolates the shift primarily to the upstream `zstd 1.5.7 -> 1.6.0` dependency upgrade in `9a0c7b6`.
5. **`competitor_bench:suffix_array/libsais_c/search_query`** (third-party C `libsais_c`; `+130.74%` vs `3731290` `1332.3300 -> 3074.2000 ns/op`; old cap `126.0%` -> **new cap `131.0%`**):
   - **6 interleaved rounds** (round-start `load1`: `2.46..3.09`, observed `load1`: `2.46..3.09`, `0` builds):
     - `a8bb608-dirty`: `[4168.6500, 3999.7600, 3845.8700, 3853.3290, 3790.6400, 3820.0400]` -> **min `3790.6400`**, med `3849.5995` `ns/op`
     - `9a0c7b6-dirty`: `[4080.9200, 3791.0100, 3676.7100, 3884.0010, 3516.7000, 3706.7600]` -> **min `3516.7000`**, med `3748.8850` `ns/op`
     - `d0f10f8`: `[4141.8610, 3854.4000, 3425.1300, 3633.4490, 3430.8200, 3654.3500]` -> **min `3425.1300`**, med `3643.8995` `ns/op`
   - **Deltas:** `d0f10f8` vs `a8bb608-dirty` = **min `-9.64%`**, med `-5.34%`; `d0f10f8` vs `9a0c7b6-dirty` = **min `-2.60%`**, med `-2.80%`; `9a0c7b6-dirty` vs `a8bb608-dirty` = min `-7.23%`, med `-2.62%` (`d0f10f8` is the fastest of the three binaries in the interleaved A/B).

---

## 7. Step 5 Verification & Gate Summary (`710218b` / `d8b18d5`)

- **Step 2 test-only commit (`bff151d`):** 9 reviewer coverage fixes strictly inside `#[cfg(test)]` across `huffman_4x.rs`, `tans.rs`, `simd_bitpack.rs`, `compact_2048.rs` (all 4 mutation checks verified FAIL -> byte-for-byte restore).
- **Test count ratchet (`scripts/gate_baseline.txt`):** `lib_debug = 3342` (`+109`), `lib_release = 3358` (`+109`), `doctests = 231` (`+2`), `all_targets = 4131` (`+206`; updated from `4097` in `d8b18d5`, verified `OK` in `target/gate_logs/sanity_closing.log`).

### 7.1 Gate Matrix (`10 / 12` Step 5 Gates PASS; `bench_core` & `bench_competitors` Waived by User — Baselines Unchanged)

All Step 5 gates ran strictly sequentially (`rustc 1.100.1 (20ddd0171 2026-11-25)`), with `make fuzz_smoke` carried from `bff151d` (`src/` non-test code, `benches/`, `fuzz/`, and `Cargo.*` unchanged since `bff151d`; `90888b9` edits only `#[cfg(test)]` `src/concurrency/pipeline/tests.rs:133`). All four pre-built benchmark binaries are **byte-for-byte identical** (`sha256`) to the `d0f10f8` binaries in `target/bench/saved_d0f10f8_bins/` that recorded the committed baselines (`v52_bench`: `ca84cc34...`, `e2e_search_bench`: `66a37aa1...`, `core_bench`: `bbd2f309...`, `competitor_bench`: `08a4c30a...`).

| Gate | Command | Commit | Result | Details & Log |
|---|---|---|---|---|
| Sanity (`710218b`) | `make sanity` | `710218b` | **PASS** | `3342/3358/231/4131` (`all_targets` `INCREASE (+34)` prior to `d8b18d5`); all 5 static audits + `perf_table.py --check` + `doc_tests.py` PASS (`target/gate_logs/sanity.log`) |
| Sanity (`d8b18d5`) | `make sanity` | `d8b18d5` | **PASS** | `3342/3358/231/4131`, all `OK` including `all_targets = 4131 OK` (`load1 = 3.32 -> 4.51`; `target/gate_logs/sanity_closing.log`) |
| Sanity (`62bcbb7`) | `make sanity` | `62bcbb7` | **PASS** | `3342/3358/231/4131`, all `OK` (`load1 = 1.48 -> 36.87`; `target/gate_logs/sanity_docs_closing.log`) |
| MSRV 1.95 | `cargo +1.95 check --locked --all-features` | `710218b` | **PASS** | Clean check in `3.00s` (`target/gate_logs/msrv_1_95.log`) |
| Security Audit | `make audit` | `710218b` | **PASS** | `cargo audit` (2 allowed advisories: `RUSTSEC-2025-0141` `bincode 1.3.3`, `RUSTSEC-2026-0253` `lru 0.16.4`; yanked `pin-project-lite` cleared) + `cargo deny check` ok (`target/gate_logs/audit.log`) |
| Miri SIMD | `make miri_simd` | `710218b` | **PASS** | `86 passed, 0 failed, 1 ignored` (`bit_ops` 27, `stream_vbyte` 21+1, `simd_bitpack` 4, `simd_search` 34), `0` UB (`target/gate_logs/miri_simd.log`) |
| AArch64 Clippy | `cargo +stable clippy --locked --target aarch64-unknown-linux-gnu --no-default-features --features simd,mmap,serde,lz4,async,ffi,avx512 --lib -- -D warnings` | `710218b` | **PASS** | `0` warnings (`target/gate_logs/aarch64_clippy.log`) |
| No-Default Lib Tests | `cargo test --locked --no-default-features --lib` | `710218b` | **PASS** | `2993 passed, 0 failed, 5 ignored` (`target/gate_logs/no_default_features_lib.log`) |
| Feature Matrix | `make feature_matrix` | `710218b` | **PASS** | All feature combinations + MSRV check PASS (`target/gate_logs/feature_matrix.log`) |
| `v52_bench` Smoke | `cargo bench --locked --bench v52_bench -- --smoke` | `710218b` | **PASS** | `37` benchmarks (`20` comparisons) in `4.63s` (`target/gate_logs/v52_smoke.log`) |
| Fuzz Smoke | `make fuzz_smoke` (13 targets × 60s) | `bff151d` | **PASS** | `8,251,098` total runs, `1024 MiB` RSS/malloc cap, `0` crashes/leaks/OOMs (`src/` non-test code, `benches/`, `fuzz/`, `Cargo.*` unchanged since `bff151d`) |
| `bench_v52` | `make bench_v52` | `710218b` | **PASS** | `load1 = 2.37 -> 1.89` (`0` builds); `7` width rows retried (`decode_w24` through retry 5); `0` rows over threshold (`target/gate_logs/bench_v52.log`) |
| `bench_e2e_search` | `make bench_e2e_search` | `710218b` | **PASS** | `load1 = 2.42 -> 3.79` (`0` builds); `4` Zipora rows retried once (retry 1/3); `0` rows over threshold (`zipora_qps_top10 = 19,128.86`, `-4.76%`, `recall@10 = 1.0`; `target/gate_logs/bench_e2e_search.log`) |
| `bench_core` | `make bench_core` | `d8b18d5` | **WAIVED** *(valid quiet run failed; waived by `binwu` 2026-12-19)* | `load1 = 2.26 -> 3.06`, `peak = 3.31` across `31` 10s samples (`2.30..3.31`), `0` external builds; `15` rows retried; **`9` rows** over `+9.00%` after 5 retries (`target/gate_logs/bench_core.log`; byte-identical `d0f10f8` binary) |
| `bench_competitors` | `make bench_competitors` | `d8b18d5` | **WAIVED** *(valid quiet run failed; waived by `binwu` 2026-12-19)* | `load1 = 2.68 -> 2.84`, `peak = 3.06` across `33` 10s samples (`2.10..3.06`), `0` external builds; `13` rows retried; **`5` Zipora rows** over `+9.00%` after 5 retries alongside `13` third-party `INFO(comp)` rows over threshold (`target/gate_logs/bench_competitors.log`; byte-identical `d0f10f8` binary) |

### 7.2 Step 5 `bench_core` & `bench_competitors` Waiver, Valid Quiet Runs & Void Runs (Baselines Unchanged)

**User waiver (`binwu`, `2026-12-19 11:27 +08:00`):** `make bench_core` and `make bench_competitors` are waived for this Stage A push (departing from the plan rule requiring all final benchmark gates to pass), leaving the committed `829022f` baselines untouched, on three measured grounds: (1) **byte-identical binaries** — the binaries that ran (`core_bench-be4c60f4e028ab19`, `sha256 = bbd2f309fe6b158ecb38316e94f799946c3418a42322f4c08e454e1ca81de47e`; `competitor_bench-b5fa5199f34dd1a6`, `sha256 = 08a4c30abe7e80d7906000204a8e1e4a19c0da18fc5b5305ef5983da4c0edd55`) are byte-identical to the `d0f10f8` binaries in `target/bench/saved_d0f10f8_bins/` that recorded the baselines; (2) **same slowdown on the pre-Wave-1 binary** — in the Step 4b interleaved A/B (`target/bench/step4b_ab/summary.json`, §6), `suffix_array/construct` measured `105.6517 ns/byte` on `82cb1e7-dirty` and `107.4618 ns/byte` on `d0f10f8`, vs `79.6378 ns/byte` on `82cb1e7-dirty` on Dec 9 and `80.7949 ns/byte` in the `d0f10f8` baseline (both about `33%` slower in the current host state); and (3) **same slowdown on third-party code** — in the counted quiet `bench_competitors` run (`load1 = 2.10..3.06`, `0` external builds), `13` third-party `INFO(comp)` rows also ended over their `+9.00%` threshold (e.g., `hash_maps/std/get_u64` `+31.21%`, `hash_maps/hashbrown_ahash/get_u64` `+18.49%`, `suffix_array/suffix_crate/construct` `+17.19%`) alongside the `5` Zipora rows (`suffix_array/construct` `+20.75%`), and `9` rows ended over `+9.00%` in the counted quiet `bench_core` run (`load1 = 2.30..3.31`; `suffix_array/construct` `+27.85%`).

**Measured facts across the valid quiet runs and earlier void runs:**
- Both `core_bench` (`sha256 = bbd2f309fe6b158ecb38316e94f799946c3418a42322f4c08e454e1ca81de47e`) and `competitor_bench` (`sha256 = 08a4c30abe7e80d7906000204a8e1e4a19c0da18fc5b5305ef5983da4c0edd55`) are **byte-identical** to the `d0f10f8` binaries in `target/bench/saved_d0f10f8_bins/` that recorded the committed baselines.
- In the valid quiet `bench_competitors` run (`target/gate_logs/bench_competitors.log`, `load1 = 2.10..3.06`, `0` external builds), **`13` third-party `INFO(comp)` rows** also ended over their `+9.00%` threshold alongside the `5` Zipora rows (`rank_select/sucds_rank9sel/select0 +12.55%`, `rank_select/vers_vecs_rsvec/select0 +9.99%`, `tries/fst/random_16b/{build_sorted +14.69%, lookup +13.38%}`, `tries/radix_trie/random_16b/lookup +10.88%`, `hash_maps/hashbrown_ahash/{get_u64 +18.49%, get_str16 +10.92%}`, `hash_maps/std/{get_u64 +31.21%, insert_str16 +11.39%, get_str16 +16.49%}`, `suffix_array/suffix_crate/{construct +17.19%, search_query +9.12%}`, `suffix_array/libsais_c/search_query +9.39%`).
- Logged host observations at start of the two valid runs (recorded directly in `START_VMSTAT` / `START_BUDDYINFO` lines of the gate logs):
  - `bench_core.log`: `vmstat` `st = 10%`, `swpd = 20,884,024 KiB`; `/proc/buddyinfo Node 0, zone Normal` `o9 = 366`, `o10 = 17`.
  - `bench_competitors.log`: `vmstat` `st = 18%`, `swpd = 20,759,356 KiB`; `/proc/buddyinfo Node 0, zone Normal` `o9 = 375`, `o10 = 16`.
- Per reviewer policy, baselines were **not** re-recorded.

**Valid quiet runs (`start load1 < 3.0`, `peak load1 < 4.0` across all 10-second samples, `0` external builds):**

- **`make bench_core` (`d8b18d5`, `target/gate_logs/bench_core.log`, `load1`: start `2.26`, 31 samples `2.30..3.31`, end `3.06`, `peak = 3.31`, `0` external builds, `15` rows retried, `9` rows over `+9.00%` after 5 retries):**
  - `rank_select/interleaved256/select0`: base `142.3950`, best `164.4320 ns/op` (`+15.48%`); init `164.560`, r1..r5 `170.896 / 164.432 / 166.048 / 167.474 / 170.134`
  - `tries/dat/url_paths/lookup`: base `614.2400`, best `671.5325 ns/op` (`+9.33%`); init `720.690`, r1..r5 `727.837 / 671.533 / 737.418 / 777.460 / 711.878`
  - `tries/cspp/url_paths/lookup`: base `429.5860`, best `469.9640 ns/op` (`+9.40%`); init `515.312`, r1..r5 `522.232 / 469.964 / 480.190 / 484.704 / 494.346`
  - `tries/cspp/shared_prefix/lookup`: base `331.0622`, best `378.2120 ns/op` (`+14.24%`); init `388.758`, r1..r5 `378.212 / 379.800 / 387.220 / 406.778 / 397.258`
  - `hash_maps/zipora_hash_map/get_u64`: base `73.2328`, best `80.4750 ns/op` (`+9.89%`); init `90.698`, r1..r5 `92.270 / 84.213 / 80.475 / 98.267 / 95.585`
  - `hash_maps/zipora_hash_map/insert_str16`: base `50.5250`, best `55.6450 ns/op` (`+10.13%`); init `77.795`, r1..r5 `56.650 / 56.500 / 63.307 / 55.645 / 58.748`
  - `hash_maps/zipora_hash_map/get_str16`: base `103.1775`, best `117.9225 ns/op` (`+14.29%`); init `134.305`, r1..r5 `127.165 / 117.922 / 127.142 / 120.760 / 129.803`
  - `suffix_array/construct`: base `80.7949`, best `103.2949 ns/byte` (`+27.85%`); init `110.863`, r1..r5 `104.469 / 107.423 / 108.307 / 115.884 / 103.295`
  - `suffix_array/search_query`: base `983.6300`, best `1077.0500 ns/op` (`+9.50%`); init `1182.551`, r1..r5 `1131.070 / 1154.650 / 1208.610 / 1200.420 / 1077.050`
- **`make bench_competitors` (`d8b18d5`, `target/gate_logs/bench_competitors.log`, `load1`: start `2.68`, 33 samples `2.10..3.06`, end `2.84`, `peak = 3.06`, `0` external builds, `13` rows retried, `5` Zipora rows over `+9.00%` after 5 retries):**
  - `tries/cspp/shared_prefix/lookup`: base `168.4050`, best `190.8400 ns/op` (`+13.32%`); init `199.290`, r1..r5 `195.972 / 193.615 / 190.840 / 208.958 / 202.798`
  - `hash_maps/zipora_hash_map/get_u64`: base `59.6675`, best `65.4175 ns/op` (`+9.64%`); init `69.802`, r1..r5 `69.297 / 71.093 / 72.683 / 65.418 / 67.260`
  - `hash_maps/gold_hash_map/get_u64`: base `93.0200`, best `102.0575 ns/op` (`+9.72%`); init `104.450`, r1..r5 `106.495 / 105.007 / 111.032 / 107.835 / 102.058`
  - `hash_maps/gold_hash_map/get_str16`: base `256.5050`, best `280.2875 ns/op` (`+9.27%`); init `288.067`, r1..r5 `300.685 / 292.920 / 280.288 / 294.280 / 289.095`
  - `suffix_array/construct`: base `73.4332`, best `88.6673 ns/byte` (`+20.75%`); init `89.877`, r1..r5 `88.667 / 91.185 / 103.798 / 97.064 / 89.015`

**Void runs (`load1 >= 4.0` during run; logs preserved under `target/gate_logs/`):**
- `bench_core` (4 void runs):
  - `target/gate_logs/bench_core_attempt1_spiked.log` (`710218b`): `load1 = 2.10 -> 57.71` (`8` rows failed)
  - `target/gate_logs/bench_core_void2_spiked.log` (`710218b`): `load1 = 2.69 -> 49.44` (`11` rows failed)
  - `target/gate_logs/bench_core_void3_peak6_31.log` (`d8b18d5`): `load1 = 2.38 -> 4.00`, `peak = 6.31`, `0` external builds (`7` rows failed)
  - `target/gate_logs/bench_core_void_20261218_192030_peak64.99.log` (`62bcbb7`, `03:13 +08:00` optional try): `load1 = 2.37 -> 64.99`, `peak = 64.99`, `0` external builds (`11` rows failed)
- `bench_competitors` (3 void runs):
  - `target/gate_logs/bench_competitors_void1_spiked.log` (`710218b`): `load1 = 2.28 -> 52.74` (`7` Zipora rows failed; `25` third-party `INFO(comp)` rows over threshold)
  - `target/gate_logs/bench_competitors_void_20261218_114508_peak68.36.log` (`d8b18d5`): `load1 = 2.97 -> 20.92`, `peak = 68.36`, `0` external builds (`8` Zipora rows failed)
  - `target/gate_logs/bench_competitors_void_20261218_115956_peak9.84.log` (`d8b18d5`): `load1 = 2.22 -> 9.84`, `peak = 9.84`, `0` external builds (`5` Zipora rows failed)
