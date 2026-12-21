# Zipora `v5.2.0` Stage B (Wave 2) Review Ledger

> **Scope:** Stage B / Wave 2 (`v5.2.0`). Recorded on `bindiego` (`x86_64`, `AMD EPYC 7B13`, `64` logical cores, `pinned_core = 23`, `PR_SET_THP_DISABLE = 1`, `BENCH_RUSTFLAGS = "-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32"`, `rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5`).
> **Provenance (`benches/baselines/bindiego/v52_bench.json`):** `git_commit = bead4fd` (non-dirty), `cargo_lock_sha256 = 7f08fa814c8e605b8f2fabf0ce0caee6665fb19072af2dba167f29471ba29c1a`, `binary_sha256 = 72f5db0766892bae9b962ccb467c5782c44198a2969fc22535cc4d2046573fb0`.
> **Historical 197-comparison baselines (`core_bench.json`, `competitor_bench.json`, `e2e_search.json`)** remain untouched at Stage A (`d0f10f8` / `829022f`, see [`docs/review/v52_wave0_wave1.md`](v52_wave0_wave1.md)).

---

## 1. Commit Stack (`a20cc6b..HEAD`)

| Task | Commit | Summary |
|---|---|---|
| Task 2.1 (Commit 1) | `771d0a9` | `docs: note Stage A waiver in e1.md and document Huffman4x 8 KiB dtable2` |
| Task 2.1 (Commit 2) | `3e6cc83` | `feat(search): add public BmwIndex with 8-width CompactTfList and v52_bench search suite` |
| Task 2.1 (Commit 2b) | `bead4fd` | `bench(v52): 64-byte align decode_into output buffers on both sides` |
| Task 2.1 (Commit 3) | `5312c2e` | `bench(v52): record Task 2.1 v52_bench baseline (43 rows, 21 comparisons)` |
| Task 2.1 (Commit 4) | *(this commit)* | `docs(review): initialize docs/review/v52_wave2.md with Task 2.1 results` |

Saved pre-Wave-2 `d0f10f8` reference binaries (preserved outside `target/`): `/usr/local/google/home/binwu/ace/zipora_saved_bins/d0f10f8/{core_bench-be4c60f4e028ab19,competitor_bench-b5fa5199f34dd1a6,e2e_search_bench-2fe0bbd7fca7dbc9,v52_bench-43ae1bdbbda94778}`.

---

## 2. Task 2.1 (`zipora::search`) — Hard Gates & Soft Bars

All metrics below are verbatim from `benches/baselines/bindiego/v52_bench.json` (3-pass minimum of Run 2 on `bead4fd`, `43` benchmark rows, `21` same-run comparisons) and `target/gate_logs/task21_r2/preservation_and_hard_gates.log`.

| Check | Class | Measured (`v52_bench.json`) | Threshold | Margin / Note | Status |
|---|---|---:|---:|---|---|
| Exact BM25 `recall@10` | **HARD** | `1.0000` | `== 1.0` | Asserted (`(recall - 1.0).abs() < 1e-9`) over 1,000 queries vs exhaustive BM25 in `benches/v52/search.rs:296` on every spec pass, plus unit tests in `src/search/bmw.rs` | **PASS** |
| `search/bmw/all_10k_queries` vs `tantivy_bm25` | **HARD** | `49,582.7651 ns/q` (`20,168.3 QPS`) vs `84,491.6017 ns/q` (`11,835.5 QPS`) | `>= 1.50x` | **`1.7041x`** (`primary_delta_pct = -41.32%`) | **PASS** |
| `search/bmw/all_10k_queries` vs `tantivy_bm25` | SOFT | `1.7041x` | `>= 1.60x` | `+0.1041x` above soft bar | **PASS** |
| `search/bmw_postings_plus_bmw_bytes_per_posting` | **HARD** | `1.6903 B/p` (`1.690262`) | `<= 1.75 B/p` | `-0.0597 B/p` below hard cap (`postings_only = 1.2208 B/p` vs Tantivy `1.2269 B/p`) | **PASS** |
| `search/bmw_total_bytes_per_posting` | SOFT | `2.0121 B/p` (`2.012129`) | `<= 2.05 B/p` | `-0.0379 B/p` below soft bar | **PASS** |
| E3 secondary space comparison (`postings+tf+bmw` vs Tantivy postings) | Expected `GAP` | `1.6903 B/p` vs `1.2269 B/p` (`+37.76%`) | `<= +10.0%` for `LEADING` | Expected E3 `GAP` (design spec §3.5): Zipora's secondary metric sums postings + 8-width `CompactTfList` + BMW block-max metadata, whereas Tantivy's `space_usage().postings()` excludes Tantivy's separate skip/block-max metadata | **EXPECTED GAP** |

### Per-Term-Count Search Latencies (`v52_bench.json`, `N = 100,000` docs, `4,096` terms, `10,000` queries)

| Benchmark Row | `min` (`ns/query`) | `median` (`ns/query`) | `p95` (`ns/query`) | `spread` |
|---|---:|---:|---:|---:|
| `search/bmw/all_10k_queries` | `49,582.7651` | `52,562.5468` | `61,159.2170` | `23.35%` |
| `search/bmw/1_term_queries` | `5,883.6400` | `6,069.1924` | `6,710.3124` | `14.05%` |
| `search/bmw/2_term_queries` | `34,827.6492` | `35,665.8864` | `37,255.7932` | `6.97%` |
| `search/bmw/3_term_queries` | `55,370.6808` | `56,180.3488` | `58,586.8008` | `5.81%` |
| `search/bmw/4_term_queries` | `102,169.9708` | `104,912.1312` | `120,945.1240` | `18.38%` |
| `search/tantivy_bm25/all_10k_queries` | `84,491.6017` | `85,042.4748` | `92,189.9433` | `9.11%` |

---

## 3. Full `v52_bench` Comparison Standing (`18 / 21 LEADING`)

Wave 1 standing improved from **`17 / 20` (`d0f10f8`) to `18 / 20` (`bead4fd`)**: after 64-byte aligning `decode_into` output buffers on both sides (Commit 2b), `SimdBitPack256::decode_into` (`0.0607 ns/int`) beats `bitpacking::BitPacker8x::decode_into` (`0.0624 ns/int`) at `1.0280x` (`-2.72%`, `LEADING`). Adding the expected-`GAP` search comparison brings the suite total to **`18 / 21 LEADING`**.

| # | Category | Operation | Zipora Variant | Competitor | Unit | Zipora Min | Comp Min | Speedup | Primary Delta | Secondary (Z vs C) | Sec Delta | E3 Verdict |
|---:|---|---|---|---|---|---:|---:|---:|---:|---|---:|---|
| 1 | `rank_select` | `rank1 (1 Gbit)` | `RankSelect2048` | `vers_vecs::RsVec` | `ns/op` | `46.2380` | `56.0470` | `1.2121x` | `-17.50%` | `103.9064%` vs `104.6875%` | `-0.75%` | **LEADING** |
| 2 | `rank_select` | `select1 (1 Gbit)` | `RankSelect2048` | `vers_vecs::RsVec` | `ns/op` | `141.4002` | `153.9135` | `1.0885x` | `-8.13%` | `103.9064%` vs `104.6875%` | `-0.75%` | **LEADING** |
| 3 | `rank_select` | `select0 (1 Gbit)` | `RankSelect2048` | `vers_vecs::RsVec` | `ns/op` | `139.7920` | `151.6496` | `1.0848x` | `-7.82%` | `103.9064%` vs `104.6875%` | `-0.75%` | **LEADING** |
| 4 | `rank_select` | `rank1 (1 Gbit)` | `RankSelect2048` | `bitm::RankSelect101111` | `ns/op` | `46.2380` | `51.3840` | `1.1113x` | `-10.01%` | `103.9064%` vs `103.9063%` | `+0.00%` | **LEADING** |
| 5 | `rank_select` | `select1 (1 Gbit)` | `RankSelect2048` | `bitm::RankSelect101111` | `ns/op` | `141.4002` | `137.9446` | `0.9756x` | `+2.51%` | `103.9064%` vs `103.9063%` | `+0.00%` | **LEADING** |
| 6 | `rank_select` | `select0 (1 Gbit)` | `RankSelect2048` | `bitm::RankSelect101111` | `ns/op` | `139.7920` | `151.8864` | `1.0865x` | `-7.96%` | `103.9064%` vs `103.9063%` | `+0.00%` | **LEADING** |
| 7 | `int_codecs` | `encode_deltas (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker4x` | `ns/int` | `0.2104` | `0.2822` | `1.3413x` | `-25.44%` | `8.0390` vs `8.0702 bpi` | `-0.39%` | **LEADING** |
| 8 | `int_codecs` | `encode_deltas (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker8x` | `ns/int` | `0.2104` | `0.3372` | `1.6027x` | `-37.60%` | `8.0390` vs `8.0390 bpi` | `+0.00%` | **LEADING** |
| 9 | `int_codecs` | `decode_into (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker4x` | `ns/int` | `0.0607` | `0.0815` | `1.3427x` | `-25.52%` | `8.0390` vs `8.0702 bpi` | `-0.39%` | **LEADING** |
| 10 | `int_codecs` | `decode_into (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker8x` | `ns/int` | `0.0607` | `0.0624` | `1.0280x` | `-2.72%` | `8.0390` vs `8.0390 bpi` | `+0.00%` | **LEADING** |
| 11 | `int_codecs` | `decode_deltas (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker4x` | `ns/int` | `0.2177` | `0.2665` | `1.2242x` | `-18.31%` | `8.0390` vs `8.0702 bpi` | `-0.39%` | **LEADING** |
| 12 | `int_codecs` | `decode_deltas (SimdBitPack256)` | `SimdBitPack256` | `bitpacking::BitPacker8x` | `ns/int` | `0.2177` | `0.7354` | `3.3780x` | `-70.40%` | `8.0390` vs `8.0390 bpi` | `+0.00%` | **LEADING** |
| 13 | `entropy` | `encode_64kib (Huffman4x)` | `Huffman4x` | `zstd_huf0 (raw libzstd)` | `ns/byte` | `1.2123` | `0.8522` | `0.7030x` | `+42.26%` | `4.0188` vs `4.0126 bpb` | `+0.16%` | `GAP` |
| 14 | `entropy` | `encode_64kib (Huffman4x)` | `Huffman4x` | `huffman-compress` | `ns/byte` | `1.2123` | `18.4833` | `15.2465x` | `-93.44%` | `4.0188` vs `4.0083 bpb` | `+0.26%` | **LEADING** |
| 15 | `entropy` | `encode_64kib (Tans)` | `Tans` | `zstd_fse (raw libzstd)` | `ns/byte` | `2.0651` | `2.0395` | `0.9876x` | `+1.26%` | `3.9780` vs `3.9744 bpb` | `+0.09%` | **LEADING** |
| 16 | `entropy` | `encode_64kib (Tans)` | `Tans` | `constriction (ANS)` | `ns/byte` | `2.0651` | `5.8145` | `2.8156x` | `-64.48%` | `3.9780` vs `4.0498 bpb` | `-1.77%` | **LEADING** |
| 17 | `entropy` | `decode_64kib (Huffman4x)` | `Huffman4x` | `zstd_huf0 (raw libzstd)` | `ns/byte` | `0.8313` | `0.5606` | `0.6744x` | `+48.29%` | `4.0188` vs `4.0126 bpb` | `+0.16%` | `GAP` |
| 18 | `entropy` | `decode_64kib (Huffman4x)` | `Huffman4x` | `huffman-compress` | `ns/byte` | `0.8313` | `9.1084` | `10.9568x` | `-90.87%` | `4.0188` vs `4.0083 bpb` | `+0.26%` | **LEADING** |
| 19 | `entropy` | `decode_64kib (Tans)` | `Tans` | `zstd_fse (raw libzstd)` | `ns/byte` | `1.4319` | `1.8234` | `1.2734x` | `-21.47%` | `3.9780` vs `3.9744 bpb` | `+0.09%` | **LEADING** |
| 20 | `entropy` | `decode_64kib (Tans)` | `Tans` | `constriction (ANS)` | `ns/byte` | `1.4319` | `6.1636` | `4.3045x` | `-76.77%` | `3.9780` vs `4.0498 bpb` | `-1.77%` | **LEADING** |
| 21 | `search` | `all_10k_queries (BmwIndex vs Tantivy BM25)` | `BmwIndex` | `tantivy (BM25)` | `ns/query` | `49,582.7651` | `84,491.6017` | `1.7041x` | `-41.32%` | `1.6903` vs `1.2269 B/p` | `+37.76%` | `GAP` *(expected)* |

---

## 4. Wave 1 Preservation, Output Alignment Fix & Disclosure 8 (`decode_w*`) Telemetry

### 4.1 First Recording (`3e6cc83`) A/B Failure & Alignment Root Cause

- The initial Task 2.1 recording on `3e6cc83` (archived intact at `target/bench/task21_passes/run1_3e6cc83/`, `binary_sha256 = bf4fe6ce8ad953233239098b582c37c40894281d8251e4961f82637a5e53ba3b`, `12` quiet A/B rounds logged in `run1_3e6cc83/ab_telemetry.json` with `peak_load1 <= 3.30`, `peak_builds = 0`) stopped before Commit 3 because the 12-round interleaved A/B against `d0f10f8` reported `+11.13%` to `+21.34%` on 6 of 7 `decode_w*` rows despite zero edits to `src/compression/simd_bitpack.rs`. *(Note: Run 1's per-round A/B JSONs and the subsequent filter-padding inversion diagnostic ran into a temporary directory prior to Step 2.1.6b and are not persisted on disk; Run 1's merged uncommitted baseline `run1_3e6cc83/merged_v52_bench_uncommitted.json` — where unaligned `decode_into` measured `0.0680 ns/int` vs `bitpacking_8x/decode_into` `0.0671 ns/int` — and `ab_telemetry.json` remain on disk.)*
- **Cause of the flip:** `benches/common/datasets.rs:542` disables glibc `mmap` (`mallopt(M_MMAP_MAX, 0)`), placing plain `Vec<u32>` output buffers (`400 KiB` for `100,000` elements) on the `brk` heap at either `0 mod 32` or `16 mod 32` depending on preceding allocations (such as `--filter` argument parsing or benchmark registration order). The microarchitectural cache-line-split explanation for why `16 mod 32` output buffers ran ~11–18% slower on 256-bit AVX2 stores is **inferred, not measured**.
- **Fix (Commit 2b, `bead4fd`):** `benches/v52/int_codecs.rs` now allocates 15 extra `u32` elements and slices at `align_offset(64)` (asserting `as_ptr().addr().is_multiple_of(64)`) outside the timed closures for all three `decode_into` output buffers on both sides: Zipora `bp_out`, Zipora `w_out`, and competitor `bp_out`.
- **Real-caller caveat *(inferred, not measured)*:** Under glibc's default allocator settings (`M_MMAP_MAX` unmodified), a `Vec<u32>` larger than `128 KiB` is `mmap`-allocated separately and starts 16 bytes after a page boundary (`inferred, not measured`). The 64-byte-aligned `v52_bench` timings (`0.0607 ns/int` on `decode_into`, compared against `0.0680 ns/int` in archived Run 1 `3e6cc83`) therefore represent a best-case aligned-output measurement for callers that allocate large unaligned `Vec<u32>` buffers.

### 4.2 Commit 2b (`bead4fd`) Filter-Padding Alignment Check (`PASS`, limit `9.0%`)

Persisted on disk at `target/bench/task21_passes/align_check_plain.json` and `target/bench/task21_passes/align_check_padded.json` (`git_commit = bead4fd`, `binary_sha256 = 72f5db07...`):

| Row | `align_check_plain.json` (`ns/int`) | `align_check_padded.json` (`ns/int`) | Delta |
|---|---:|---:|---:|
| `int_codecs/simd_bitpack256/decode_into` | `0.0606` | `0.0619` | `+2.15%` |
| `int_codecs/simd_bitpack256/decode_w1` | `0.0525` | `0.0533` | `+1.52%` |
| `int_codecs/simd_bitpack256/decode_w4` | `0.0562` | `0.0543` | `-3.38%` |
| `int_codecs/simd_bitpack256/decode_w8` | `0.0591` | `0.0590` | `-0.17%` |
| `int_codecs/simd_bitpack256/decode_w13` | `0.0685` | `0.0684` | `-0.15%` |
| `int_codecs/simd_bitpack256/decode_w17` | `0.0736` | `0.0738` | `+0.27%` |
| `int_codecs/simd_bitpack256/decode_w24` | `0.0873` | `0.0872` | `-0.11%` |
| `int_codecs/simd_bitpack256/decode_w31` | `0.0962` | `0.1001` | `+4.05%` |
| `int_codecs/bitpacking_8x/decode_into` | `0.0646` | `0.0650` | `+0.62%` |

Max difference is `+4.05%` (`decode_w31`, within the `9.0%` limit set in Step 2.1.6b); 8 of 9 rows differ by `<= 3.38%`, and all 9 rows stay in the fast aligned regime in both runs.

### 4.3 Stage A Disclosure 8 (`decode_w*`) Spread Telemetry & `plan.md:74` Correction

Per-pass and merged `decode_w*` / `decode_into` measurements from Run 2 (`target/bench/task21_passes/pass{1,2,3}.json` and `benches/baselines/bindiego/v52_bench.json`):

| Row | `pass1` min / spread | `pass2` min / spread | `pass3` min / spread | Merged `v52_bench.json` min / spread |
|---|---:|---:|---:|---:|
| `decode_into` | `0.0607` / `39.50%` | `0.0611` / `56.85%` | `0.0611` / `18.08%` | `0.0607` / `39.50%` |
| `decode_w1` | `0.0559` / `6.93%` | `0.0595` / `26.72%` | `0.0553` / `8.29%` | `0.0553` / `8.29%` |
| `decode_w4` | `0.0560` / `9.69%` | `0.0608` / `45.35%` | `0.0564` / `7.50%` | `0.0560` / `9.69%` |
| `decode_w8` | `0.0604` / `20.27%` | `0.0654` / `22.89%` | `0.0606` / `14.27%` | `0.0604` / `20.27%` |
| `decode_w13` | `0.0691` / `13.15%` | `0.0714` / `18.81%` | `0.0667` / `21.92%` | `0.0667` / `21.92%` |
| `decode_w17` | `0.0813` / `14.16%` | `0.0737` / `36.96%` | `0.0737` / `11.52%` | `0.0737` / `36.96%` |
| `decode_w24` | `0.0899` / `35.41%` | `0.0904` / `24.41%` | `0.0887` / `28.34%` | `0.0887` / `28.34%` |
| `decode_w31` | `0.0957` / `30.81%` | `0.0998` / `20.69%` | `0.0962` / `31.27%` | `0.0957` / `30.81%` |

- **`plan.md:74` corrected:** Lengthening bursts to `128 × 8` and aligning buffers did **not** eliminate within-run spread (`20.27%–36.96%` persisted on `decode_w8..w31`, reflecting shared-host VM jitter across the working set). What made `--filter` confirmation retries fail in Stage A was the ±15–18% bimodal `brk`-heap alignment flip; after Commit 2b, `08_bench_v52` cleared in 49 s after just 1 confirmation retry (`decode_into` and `decode_w13` both passed on retry 1/5).

### 4.4 Run 2 Wave 1 Preservation Check & Interleaved A/B (`d0f10f8` vs `bead4fd`)

- **Preservation check (`target/gate_logs/task21_r2/preservation_and_hard_gates.log`):** 4 Wave 1 rows exceeded `+3.0%` vs the Stage A `d0f10f8` baseline (`rank_select/compact2048/rank1` `+3.09%`, `decode_w4` `+6.06%`, `decode_w8` `+4.32%`, `decode_w24` `+4.11%`). All 4 were merged automatically with all 7 `decode_w*` rows (`8` unique rows total) into the interleaved A/B.
- **Load-checked 6-round interleaved A/B (`target/gate_logs/task21_r2/ab_output.log`, per-round JSONs in `target/bench/task21_passes/ab_rounds/`, telemetry in `target/bench/task21_passes/ab_telemetry.json`):** `6/6` rounds kept on first attempt (`load1_start` in `[2.55, 2.82]`, `peak_load1 = 2.82 < 4.0`, `peak_builds = 0`), **PASS (`<= +3.0%` on all 8 rows)**:

| Row | `d0f10f8` `old_min` | `bead4fd` `new_min` | Delta | `new_med_spread` | Verdict |
|---|---:|---:|---:|---:|---|
| `int_codecs/simd_bitpack256/decode_w1` | `0.0605` | `0.0514` | `-15.04%` | `5.16%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w4` | `0.0643` | `0.0536` | `-16.64%` | `7.11%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w8` | `0.0696` | `0.0572` | `-17.82%` | `9.34%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w13` | `0.0774` | `0.0660` | `-14.73%` | `11.48%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w17` | `0.0853` | `0.0723` | `-15.24%` | `21.68%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w24` | `0.0933` | `0.0846` | `-9.32%` | `17.78%` | **PASS** |
| `int_codecs/simd_bitpack256/decode_w31` | `0.1066` | `0.0919` | `-13.79%` | `26.42%` | **PASS** |
| `rank_select/compact2048/rank1` | `45.2400` | `46.2080` | `+2.14%` | `10.67%` | **PASS** |

### 4.5 Run 2 Recording Host Telemetry (`target/bench/task21_passes/`)

- **Pre-recording check (`host_precheck.log`, `2026-12-20T17:18:36+08:00`):** `loadavg = 2.50, 11.29, 11.38`, `vmstat` second line `id = 93%`, `st = 3%`, `swpd = 18,239,068 KiB`, `buddyinfo Node 0 Normal`: `order 9 = 901`, `order 10 = 12`, `builds = 0`.
- **Recording passes (`1` pass discarded, `3` kept):**

| Pass | Log File | Time (`+08:00`) | `start_load1` | `peak_load1` | `max_builds` | Disposition |
|---|---|---|---:|---:|---:|---|
| Pass 1 | `pass1.load` | `17:18:38–17:19:20` | `2.50` | `3.22` | `0` | **KEPT** |
| Pass 2 | `pass2.load` | `17:19:20–17:20:11` | `2.90` | `3.27` | `0` | **KEPT** |
| Pass 3 (attempt 1) | `discarded_pass3_attempt1.load` | `17:20:11–17:21:03` | `3.27` | `5.12` | `0` | **DISCARDED** (`start >= 3.0` / `peak >= 4.0`) |
| Pass 3 (attempt 2) | `pass3.load` | `17:22:58–17:23:41` | `2.76` | `3.05` | `0` | **KEPT** |

---

## 5. Non-Timing & Regression Gate Matrix

### 5.1 Commit 2 (`3e6cc83`) Non-Timing & Smoke Gates (`target/gate_logs/task21/`)

| Gate | Command / Scope | Result | Key Observations | Log |
|---|---|---|---|---|
| `01_sanity` | `make sanity` | **`rc=0` PASS** | `3,374` lib tests (`0` failed), `232` doctests, `10` markdown doctests, all static audits & test-count ratchet passed without raising any ceiling | `target/gate_logs/task21/01_sanity.log` |
| `02_msrv_1_95` | `cargo +1.95 check --locked --all-features` | **`rc=0` PASS** | Finished in `22.84s` | `target/gate_logs/task21/02_msrv_1_95.log` |
| `03_audit` | `make audit` | **`rc=0` PASS** | `0` vulnerabilities | `target/gate_logs/task21/03_audit.log` |
| `04_no_default_features` | `cargo test --locked --no-default-features --lib` | **`rc=0` PASS** | `3,009` passed, `0` failed, `5` ignored | `target/gate_logs/task21/04_no_default_features.log` |
| `05_aarch64_clippy` | `cargo clippy --locked --target aarch64-unknown-linux-gnu --lib -- -D warnings` | **`rc=0` PASS** | Clean cross-target clippy | `target/gate_logs/task21/05_aarch64_clippy.log` |
| `06_miri_c12` | `make miri_c12` | **`rc=0` PASS** | `165` passed (`101.17s`) + `1` passed (`6.16s`) | `target/gate_logs/task21/06_miri_c12.log` |
| `07_v52_smoke` | `v52_bench --smoke` | **`rc=0` PASS** | `43` rows, `21` comparisons in `5.09s` | `target/gate_logs/task21/07_v52_smoke.log` |

### 5.2 Commit 2b (`bead4fd`) & Commit 3 (`5312c2e`) Gates (`target/gate_logs/task21_r2/`)

| Gate | Commit | Result | Key Observations | Log |
|---|---|---|---|---|
| `01_sanity` | `bead4fd` | **`rc=0` PASS** | `3,374` lib tests, `232` doctests, `10` md doctests, all audits PASS | `target/gate_logs/task21_r2/01_sanity.log` |
| `07_v52_smoke` | `bead4fd` | **`rc=0` PASS** | `43` rows, `21` comparisons in `5.11s` | `target/gate_logs/task21_r2/07_v52_smoke.log` |
| `08_bench_v52` | `5312c2e` | **`rc=0` PASS** | `load1=2.13, builds=0`; all `43` rows PASS after 1 confirm-retry (`decode_into`, `decode_w13`) | `target/gate_logs/task21_r2/08_bench_v52.log` |
| `09_bench_e2e_search` | `5312c2e` | **`rc=0` PASS** | `load1=2.98, builds=0`; all `7` rows PASS (`0` retries) | `target/gate_logs/task21_r2/09_bench_e2e_search.log` |
| `10_bench_core` | `5312c2e` | **`rc=0` PASS** | `load1=2.57, builds=0`; all `80` rows PASS after 1 confirm-retry (`se256/select0`, `dat/url_paths/lookup`, `zipora_hash_map/get_str16`); `suffix_array/construct` `+0.41%` (`81.1275` vs `80.7949`) | `target/gate_logs/task21_r2/10_bench_core.log` |
| `11_bench_competitors` | `5312c2e` | **`rc=2` → §1.2 A/B PASS** | `load1=2.76, builds=0, st=8%`; `180/181` rows PASS; only untouched `suffix_array/construct` tripped `+10.44% > +9.00%` (`81.0968` vs `73.4332 ns/byte`) alongside 8 third-party `INFO(comp)` rows (`+9.26%` to `+18.37%`). Cleared via §1.2 6-round interleaved A/B below | `target/gate_logs/task21_r2/11_bench_competitors.log` |
| `12_final_sanity` | Commit 4 | *(run immediately after Commit 4)* | Logged to `target/gate_logs/task21_r2/12_final_sanity.log` and `summary.txt` | `target/gate_logs/task21_r2/12_final_sanity.log` |

### 5.3 §1.2 Interleaved A/B Clearance for `competitor_bench` `suffix_array/construct`

- **Untouched module verification:** `git diff d0f10f8..HEAD -- src/algorithms/suffix_array.rs` is empty.
- **Host slowdown corroboration during `11_bench_competitors` (`target/gate_logs/task21_r2/11_bench_competitors.log`):** 8 unrelated third-party `INFO(comp)` rows also exceeded `+9.0%` in the same run (`tries/fst/random_16b/lookup` `+9.80%`, `tries/qp_trie/random_16b/lookup` `+9.26%`, `hash_maps/hashbrown_ahash/get_u64` `+15.34%`, `hash_maps/std/get_u64` `+15.64%`, `hash_maps/std/get_str16` `+10.15%`, `entropy/zstd_l1/decode_64kib` `+13.07%`, `entropy/zstd_l3/decode_64kib` `+15.81%`, `suffix_array/divsufsort_rust/search_query` `+18.37%`).
- **6-round alternating interleaved A/B (`d0f10f8` `binary_sha256 = 08a4c30a...` vs `bead4fd` `binary_sha256 = 3429224d...`):**
  - Persisted artifacts: `target/bench/task21_passes/ab_competitor_rounds/{old,new}_{0..5}_1.json`, `target/bench/task21_passes/ab_competitor_telemetry.json`, and `target/gate_logs/task21_r2/ab_competitor_output.log`.
  - All `6/6` quiet rounds kept on first attempt (`load1_start` in `[2.42, 3.77]`, `peak_load1` in `[2.88, 3.93] < 4.0`, `peak_builds = 0`, alternating `old_then_new` / `new_then_old`):
    - Round 0 (`old_then_new`): `old = 83.109`, `new = 79.950 ns/byte` (`peak_load1 = 2.88`)
    - Round 1 (`new_then_old`): `new = 79.943`, `old = 84.637 ns/byte` (`peak_load1 = 3.13`)
    - Round 2 (`old_then_new`): `old = 88.777`, `new = 84.680 ns/byte` (`peak_load1 = 3.56`)
    - Round 3 (`new_then_old`): `new = 93.486`, `old = 77.658 ns/byte` (`peak_load1 = 3.93`)
    - Round 4 (`old_then_new`): `old = 83.417`, `new = 85.485 ns/byte` (`peak_load1 = 3.77`)
    - Round 5 (`new_then_old`): `new = 81.784`, `old = 88.736 ns/byte` (`peak_load1 = 3.36`)
  - **Result (`ab_competitor_output.log`):** `old_min = 77.6584 ns/byte`, `new_min = 79.9433 ns/byte`, **`delta = +2.94% <= +3.0%`** (`new_med_spread = 10.88%`, round-min median `new = 83.232` vs `old = 84.027 ns/byte`, `-0.95%`) → **`INTERLEAVED A/B: PASS`**. Historical `competitor_bench.json` remains untouched.
