# Verified Performance

Every performance and space figure in this document is generated directly from the committed benchmark baselines under [`benches/baselines/bindiego/`](../benches/baselines/bindiego/) by [`scripts/perf_table.py`](../scripts/perf_table.py) and verified in CI / `make sanity` (`python3 scripts/perf_table.py --check`).

For full per-benchmark methodology, dataset specifications, hardware pinning, THP sensitivity analysis, and header-level provenance (`git_commit`, `rustflags`, `cargo_lock_sha256`, and `binary_sha256`), see:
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
Measured on reference host `bindiego` (AMD EPYC 7B13, 64 logical cores, pinned core 23, `THP-off` via `PR_SET_THP_DISABLE`, `-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32`).
Across all **197** head-to-head comparisons in [`docs/review/e2_e3.md`](docs/review/e2_e3.md) and [`docs/review/e4.md`](docs/review/e4.md), Zipora is **`LEADING` on 79/197** (primary within `-3.0%` and secondary space `<= +10.0%`) and **faster or tied on primary on 118/197 (59.9%)**.

### Head-to-Head Competitor Highlights (`benches/baselines/bindiego/competitor_bench.json` & `e2e_search.json`)

| Family | Zipora Operation | Zipora (`min`) | Space / Secondary | Competitor | Competitor (`min`) | Speedup |
|---|---|---:|---:|---|---:|---:|
| Rank/Select (`1 Gbit`) | `RankSelectInterleaved256::rank1` | `36.08 ns/op` | `131.25% of raw` | `sucds::Rank9Sel` | `43.35 ns/op` | **`1.20x`** |
| Rank/Select (`1 Gbit`) | `RankSelectSE256::select1` | `146.36 ns/op` | `137.50% of raw` | `sucds::Rank9Sel` | `206.31 ns/op` | **`1.41x`** |
| Elias-Fano (`100k`) | `EliasFano::next_geq` (uniform) | `21.73 ns/op` | `8.62 bits/elem` | `sucds::EliasFano` | `47.48 ns/op` | **`2.18x`** |
| Elias-Fano (`100k`) | `OptimalPartitionedEliasFano::next_geq` | `21.00 ns/op` | `5.55 bits/elem` | `vers-vecs::EliasFanoVec` | `61.71 ns/op` | **`2.94x`** |
| Elias-Fano (`100k`) | `ClusteredEliasFano::get` (dense) | `3.45 ns/op` | `2.51 bits/elem` | `sucds::EliasFano` | `8.13 ns/op` | **`2.36x`** |
| Tries (`1M` keys) | `DoubleArrayTrie::contains` (shared prefix) | `233.98 ns/op` | `25.60 B/key` | `qp-trie::Trie` | `559.99 ns/op` | **`2.39x`** |
| Tries (`1M` keys) | `CsppTrie::contains` (shared prefix) | `170.31 ns/op` | `9.60 B/key` | `radix_trie::Trie` | `1036.06 ns/op` | **`6.08x`** |
| Hash Maps (`1M` keys) | `ZiporaHashMap<[u8; 16], u64>::get` | `73.56 ns/op` | `52.43 B/entry` | `hashbrown::HashMap` (`ahash`) | `182.05 ns/op` | **`2.48x`** |
| Hash Maps (`1M` keys) | `ZiporaHashMap<u64, u64>::get` | `64.42 ns/op` | `35.65 B/entry` | `std::collections::HashMap` | `91.49 ns/op` | **`1.42x`** |
| Entropy (`64 KiB`) | `HuffmanDecoder::decode` (O0) | `1.92 ns/byte` | `4.01 bits/B` | `huffman-compress` | `9.48 ns/byte` | **`4.94x`** |
| Entropy (`64 KiB`) | `Rans64Decoder<ParallelX4>::decode` | `2.45 ns/byte` | `4.05 bits/B` | `constriction` ANS | `6.11 ns/byte` | **`2.49x`** |
| Integer Codecs (`100k`) | `StreamVByte::encode_deltas` (SSSE3) | `0.48 ns/int` | `10.00 bits/int` | `stream-vbyte` SIMD | `1.29 ns/int` | **`2.68x`** |
| Integer Codecs (`100k`) | `StreamVByte::decode_into` (SSSE3) | `0.18 ns/int` | `10.00 bits/int` | `stream-vbyte` SIMD | `0.24 ns/int` | **`1.29x`** |
| Radix Sort (`10M`) | `RadixSort::sort_u32` (hybrid MSB+LSD) | `5.66 ns/elem` | `7.99 B/elem` | `voracious_radix_sort` | `10.19 ns/elem` | **`1.80x`** |
| String Search (`64 KiB`) | `simd_strchr` (128B AVX2) | `648.20 ns/call` | `0 B aux` | `memchr::memchr` | `636.95 ns/call` | **`0.98x`** |
| String Search (`64 KiB`) | `simd_strstr` (128B AVX2) | `649.91 ns/call` | `0 B aux` | `memchr::memmem` | `1668.04 ns/call` | **`2.57x`** |
| Systemic Search (`100k` docs) | `Zipora BMW` top-10 (`p50 = 20.48 us`) | `20,467.0 QPS` | `1.221 B/posting` (postings) | `tantivy` v0.26.2 (`p50 = 54.52 us`) | `12,100.5 QPS` | **`1.69x`** (`2.29x` vs uncompressed) |

### Additional Core Suite Baselines (`benches/baselines/bindiego/core_bench.json`)

- **BM25 & Fieldnorm Scoring**: `Bm25BatchScorer` AVX2 batch `0.4747 ns/doc`, `FieldnormEncoder::build_score_table` `0.1716 ns/cell` (`1.0 B/doc` fieldnorms).
- **Memory Pools**: `LockFreeMemoryPool` 64B alloc+free `9.296 ns/op` (1T) / `9.202 ns/op` (4T).
- **Rank9 (`1 Gbit`)**: `Rank9::rank1` `44.23 ns/op` at `25.00%` space overhead.
- **Suffix Array (`10M` bytes, SA-IS)**: construction `78.79 ns/byte` (`5.05 B/byte`), `search_range` query `1240.29 ns/op`.
<!-- END GENERATED PERF TABLE (scripts/perf_table.py) -->
