# Verified Performance

Every performance and space figure in this document is generated directly from the committed benchmark baselines under [`benches/baselines/bindiego/`](../benches/baselines/bindiego/) by [`scripts/perf_table.py`](../scripts/perf_table.py) and verified in CI / `make sanity` (`python3 scripts/perf_table.py --check`).

For full per-benchmark methodology, dataset specifications, hardware pinning, THP sensitivity analysis, and header-level provenance (`git_commit`, `rustflags`, `cargo_lock_sha256`, `binary_sha256`, and `rustc_vv`), see:
- **[Stage 14 Core Benchmarks & E1.1 Systemic BM25 Search](review/e1.md)** (`benches/core_bench.rs`, `benches/e2e_search_bench.rs`)
- **[Stage 15 Competitor Benchmark Matrix & E3 Standing Table](review/e2_e3.md)** (`benches/competitor_bench.rs`)
- **[Stage 16 Optimization Ledger](review/e4.md)**

## Reproducing Benchmarks

```bash
# Run core benchmark suite and verify against benches/baselines/<host>/core_bench.json
make bench_core

# Run competitor benchmark suite and verify against benches/baselines/<host>/competitor_bench.json
make bench_competitors

# Run end-to-end BM25 search benchmark against tantivy
make bench_e2e_search

# Verify that README.md, README_cn.md, docs/PERFORMANCE.md, CLAUDE.md, and GEMINI.md match baselines
python3 scripts/perf_table.py --check
```

## Baseline Summary

<!-- BEGIN GENERATED PERF TABLE (scripts/perf_table.py) -->
Measured on reference host `bindiego` (AMD EPYC 7B13, 64 logical cores, pinned core 23, `rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5`, `THP-off` via `PR_SET_THP_DISABLE`, `-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32`).
Across all **197** head-to-head comparisons in [`docs/review/e2_e3.md`](docs/review/e2_e3.md) and [`docs/review/e4.md`](docs/review/e4.md), Zipora is **`LEADING` on 80/197** (primary within `-3.0%` and secondary space `<= +10.0%`) and **faster or tied on primary on 120/197 (60.9%)**.

### Head-to-Head Competitor Highlights (`benches/baselines/bindiego/competitor_bench.json` & `e2e_search.json`)

| Family | Zipora Operation | Zipora (`min`) | Space / Secondary | Competitor | Competitor (`min`) | Speedup |
|---|---|---:|---:|---|---:|---:|
| Rank/Select (`1 Gbit`) | `RankSelectInterleaved256::rank1` | `35.96 ns/op` | `131.25% of raw` | `sucds::Rank9Sel` | `44.42 ns/op` | **`1.24x`** |
| Rank/Select (`1 Gbit`) | `RankSelectSE256::select1` | `143.68 ns/op` | `137.50% of raw` | `sucds::Rank9Sel` | `214.47 ns/op` | **`1.49x`** |
| Elias-Fano (`100k`) | `EliasFano::next_geq` (uniform) | `22.63 ns/op` | `8.62 bits/elem` | `sucds::EliasFano` | `47.91 ns/op` | **`2.12x`** |
| Elias-Fano (`100k`) | `OptimalPartitionedEliasFano::next_geq` | `20.67 ns/op` | `5.55 bits/elem` | `vers-vecs::EliasFanoVec` | `60.88 ns/op` | **`2.95x`** |
| Elias-Fano (`100k`) | `ClusteredEliasFano::get` (dense) | `3.70 ns/op` | `2.51 bits/elem` | `sucds::EliasFano` | `8.10 ns/op` | **`2.19x`** |
| Tries (`1M` keys) | `DoubleArrayTrie::contains` (shared prefix) | `235.25 ns/op` | `25.60 B/key` | `qp-trie::Trie` | `517.61 ns/op` | **`2.20x`** |
| Tries (`1M` keys) | `CsppTrie::contains` (shared prefix) | `164.35 ns/op` | `9.60 B/key` | `radix_trie::Trie` | `1010.63 ns/op` | **`6.15x`** |
| Hash Maps (`1M` keys) | `ZiporaHashMap<[u8; 16], u64>::get` | `77.26 ns/op` | `52.43 B/entry` | `hashbrown::HashMap` (`ahash`) | `185.60 ns/op` | **`2.40x`** |
| Hash Maps (`1M` keys) | `ZiporaHashMap<u64, u64>::get` | `65.29 ns/op` | `35.65 B/entry` | `std::collections::HashMap` | `90.87 ns/op` | **`1.39x`** |
| Entropy (`64 KiB`) | `HuffmanDecoder::decode` (O0) | `1.94 ns/byte` | `4.01 bits/B` | `huffman-compress` | `10.06 ns/byte` | **`5.18x`** |
| Entropy (`64 KiB`) | `Rans64Decoder<ParallelX4>::decode` | `2.24 ns/byte` | `4.05 bits/B` | `constriction` ANS | `6.14 ns/byte` | **`2.75x`** |
| Integer Codecs (`100k`) | `StreamVByte::encode_deltas` (SSSE3) | `0.47 ns/int` | `10.00 bits/int` | `stream-vbyte` SIMD | `1.32 ns/int` | **`2.80x`** |
| Integer Codecs (`100k`) | `StreamVByte::decode_into` (SSSE3) | `0.19 ns/int` | `10.00 bits/int` | `stream-vbyte` SIMD | `0.24 ns/int` | **`1.29x`** |
| Radix Sort (`10M`) | `RadixSort::sort_u32` (hybrid MSB+LSD) | `5.70 ns/elem` | `7.96 B/elem` | `voracious_radix_sort` | `10.08 ns/elem` | **`1.77x`** |
| String Search (`64 KiB`) | `simd_strchr` (128B AVX2) | `646.48 ns/call` | `0 B aux` | `memchr::memchr` | `635.94 ns/call` | **`0.98x`** |
| String Search (`64 KiB`) | `simd_strstr` (128B AVX2) | `650.78 ns/call` | `0 B aux` | `memchr::memmem` | `1665.31 ns/call` | **`2.56x`** |
| Systemic Search (`100k` docs) | `Zipora BMW` top-10 (`p50 = 20.85 us`) | `20,450.1 QPS` | `1.221 B/posting` (postings) | `tantivy` v0.26.2 (`p50 = 54.40 us`) | `12,040.0 QPS` | **`1.70x`** (`2.34x` vs uncompressed) |

### Additional Core Suite Baselines (`benches/baselines/bindiego/core_bench.json`)

- **BM25 & Fieldnorm Scoring**: `Bm25BatchScorer` AVX2 batch `0.4741 ns/doc`, `FieldnormEncoder::build_score_table` `0.1687 ns/cell` (`1.0 B/doc` fieldnorms).
- **Memory Pools**: `LockFreeMemoryPool` 64B alloc+free `8.985 ns/op` (1T) / `8.975 ns/op` (4T).
- **Rank9 (`1 Gbit`)**: `Rank9::rank1` `45.06 ns/op` at `25.00%` space overhead.
- **Suffix Array (`10M` bytes, SA-IS)**: construction `75.08 ns/byte` (`5.05 B/byte`), `search_range` query `1013.55 ns/op`.
<!-- END GENERATED PERF TABLE (scripts/perf_table.py) -->
