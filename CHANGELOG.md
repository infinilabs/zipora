# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Entropy stack-frame lint (`#46`, `a8bb608`)**: Built `FastSymbolTable` in `src/entropy/huffman/interleaved.rs` via heap-allocated `vec![[HuffmanEncSymbol::default(); 256]; 257].into_boxed_slice().try_into()` (preserving the fixed-size `Box<[[HuffmanEncSymbol; 256]; 257]>` alias with zero extra bounds checks on the hot path and zero new `.expect()` calls), resolving nightly `clippy::large_unopt_stack_frames` (`529,159 > 512,000` bytes).

### CI & Dependencies
- **Weekly Miri/TSan AArch64 clippy stability (`#46`, `a8bb608`)**: Pinned the `aarch64-unknown-linux-gnu` clippy step inside `make miri_weak` (`Makefile`) and `.github/workflows/adversarial.yml` (`weekly_miri_tsan`) to `+stable` so nightly-only clippy lints no longer block Miri/TSan runs.
- **`Cargo.lock` refresh (`9a0c7b6`)**: Refreshed MSRV `1.95`-compatible dependencies (`49` locked package updates including `zstd-sys 2.2.0+zstd.1.6.0`, `zstd 0.14.5`, `ahash 0.8.16`, `lz4_flex 0.14.2`, `radix_trie 0.3.1`, `voracious_radix_sort 1.2.2`, `memchr 2.8.4`), clearing the yanked `pin-project-lite` audit warning (`make audit` passing with `2` allowed advisories: `RUSTSEC-2025-0141`, `RUSTSEC-2026-0253`).

### Benchmarks & Provenance
- **Decoupled `v52_bench` harness (`7d35d9f`)**: Added `benches/v52_bench.rs` with shared `benches/common/{comparisons,zstd_raw}.rs` helpers, decoupled `v52_bench` from cross-suite commit coupling in `scripts/bench_compare.py` while retaining standalone provenance enforcement (`cargo_lock_sha256`, `rustflags`, `rustc_vv`), and added paired positive/negative provenance tests in `tests/memory_footprint_e6.rs`.
- **Stage A quiet-host 3-pass re-baseline (`e39ba8d`, `ae2c87e`, `829022f`)**: Synced competitor metadata (fixing stale `std 1.97.1 -> 1.100.1` strings and live `zstd-sys`/`radix_trie` versions) and re-recorded `core_bench`, `competitor_bench`, `e2e_search`, and `v52_bench` baselines on `bindiego` (`rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5`, `d0f10f8`). Historical E3 standing remains **`80/197 LEADING`** (`0` verdict flips; `121/197 = 61.4%` primary faster/tied); `e2e_search` measures **`20,083.97 QPS`** (`1.65x` vs `tantivy` `12,200.32 QPS`, `2.34x` vs uncompressed `8,568.78 QPS`, `recall@10 = 1.0`).

## [5.1.1] - 2026-12-03

### Benchmarks & Provenance
- **Rust `1.100.1` (`LLVM 23.1.5`) 3-pass quiet-host re-baseline (`REL-R1`, `0664ad6` / `02e6df9`)**: Re-baselined `core_bench`, `competitor_bench`, and `e2e_search` on `bindiego` (`AMD EPYC 7B13`, `PR_SET_THP_DISABLE = 1`, `BENCH_RUSTFLAGS`) under `rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5` as the per-row minimum over 3 quiet full passes (`start load1 < 3.0`, `peak load1 < 4.0`, `0` concurrent builds), and stated the compiler version next to all published numbers in `README.md`, `README_cn.md`, `docs/PERFORMANCE.md`, and `docs/review/{e1,e2_e3,e4}.md`.
  - E3 standing moved from `79/197` (`v5.1.0` on `rustc 1.97.1`) to **`80/197 LEADING`** (`120/197 = 60.9%` primary faster/tied; `zipora_hash_map/{get_u64,insert_u64}` vs `hashbrown+ahash` flipped `GAP -> LEADING`, `gold_hash_map/get_u64` vs `std` flipped `LEADING -> GAP`); `e2e_search` measured `20,450.10 QPS` (`1.70x` vs `tantivy` `12,039.95 QPS`, `2.34x` vs uncompressed `8,721.77 QPS`, `recall@10 = 1.0`).
- **`search_and_scoring/bm25_score_single` under `rustc 1.99.1–1.100.1` (`REL-R1`)**: Assembly diffing (`1.97.1` vs `1.100.1`) and inline-asm stack-slot ablations (`docs/review/e4.md` §2.4) confirmed that `Bm25BatchScorer::score()` itself did not regress (LLVM 23 actually hoists `idf_k1p1` out of RIP-relative memory into `%xmm3`; standalone `Bm25BatchScorer::score()` probes are flat at `1.057 -> 1.073 ns/doc` without `black_box` and `1.469 -> 1.484 ns/doc` with `black_box`). The `+15..18%` shift (`2.281 -> 2.685 ns/doc` core, `2.286 -> 2.634 ns/doc` competitor) comes from LLVM 23 `StackColoring` assigning the inlined benchmark caller's two `std::hint::black_box()` temporaries to separate 64B cache lines (`0xa0(%rsp)` / `0x1e0(%rsp)` vs shared `0x180(%rsp)` in `1.97.1`), preventing Zen 3 Store Coalescing Buffer coalescing. Documented and re-baselined without altering library code or the benchmark harness.
- **Compiler version provenance (`REL-R2`, `0664ad6`)**: `build.rs` now captures compile-time `rustc -Vv` into `ZIPORA_BUILD_RUSTC_VV`, all three benchmark binaries record `host_metadata.rustc_vv`, and `scripts/bench_compare.py` prints baseline vs current compiler versions and fails closed with a `COMPILER MISMATCH` diagnostic when they differ (without disabling `--confirm-retries`).

### CI
- **`Latest Dependencies` job (`REL-R3`, `8cf82a7`)**: Updated `.github/workflows/ci.yml` `latest_deps` to skip `test_s54_r1_provenance_across_checkouts_dirty_trees_and_retries_not_disabled` (which intentionally asserts that workspace `Cargo.lock` matches the committed baseline lockfile) after `cargo update`, added `--no-fail-fast`, and added an explicit `--doc` test step so all test binaries and doctests run against updated dependencies.

## [5.1.0] - 2026-12-01

### Format and API Compatibility
- **Wire formats**: No wire-format or on-disk format changes since `v5.0.2`. All golden format tests (`tests/format_spec_golden_tests.rs`, 22/22) and serialized representations (`EliasFano`, `PartitionedEliasFano`, `OptimalPartitionedEliasFano`, `ClusteredEliasFano`, `FseEncoder`/`FseDecoder`, `HuffmanEncoder`/`HuffmanDecoder`, `Rans64*`, `ZoSortedStrVec` ZOSV v1, `GroupVarint`, `DataInput`/`DataOutput`) remain byte-for-byte compatible.
- **Public API changes since `v5.0.2`**:
  - Added `SuffixArray::as_u32_slice(&self) -> &[u32]`.
  - Deprecated `SuffixArray::as_slice(&self) -> &[usize]` (`#[deprecated(since = "5.1.0")]`; see Behavior Changes and Resource Notes).
  - Added defaulted trait method `DataInput::borrow_bytes(&mut self, len: usize) -> Result<Option<&[u8]>>` (implemented on `SliceDataInput`, `MmapDataInput`, and `MemoryMappedInput` for `StandardMmap` / `HugepageMmap`).
  - Added defaulted trait method `SerializableType::deserialize_vec<I: DataInput>(input: &mut I, len: usize, out: &mut Vec<Self>) -> Result<bool>` (symmetric with `SerializableType::serialize_slice`).
  - Implemented `DataInput::{remaining_bytes, position, has_remaining}` on `MemoryMappedInput`.

### Performance
Measured on reference host `bindiego` (`AMD EPYC 7B13`, `PR_SET_THP_DISABLE = 1`, `BENCH_RUSTFLAGS`, **`rustc 1.97.1 (8bab26f4f 2026-07-14), LLVM 22.1.6`**) comparing the quiet-host 3-pass per-row-minimum `bd5680e` (`c7d5e10`) baselines against the Task 3.0 `9fe2ea4` (`a0693e8`) baselines (E3 standing improved from **`67/197`** to **`79/197 LEADING`**, with **`119/197`** primary faster/tied and `12` `GAP -> LEADING` flips with `0` regressions; note that release commit `ac08040` subsequently updated compiler compatibility to `rustc 1.100.1`, whose re-baselined numbers are tracked under `[5.1.1]` above):

- **Task 3.1 — `SuffixArray` (`ea2da2c`)**: Stored suffix entries as `u32` (halving SA memory from `9.05 -> 5.05 B/byte`, `-44.19%`) and replaced two-pass search with one-pass LCP-carried `equal_range` + 8-byte comparisons and software prefetch.
  - `suffix_array/search_query`: `1732.11 -> 990.99 ns/op` (`-42.79%` competitor) / `1621.91 -> 1056.11 ns/op` (`-34.88%` core); `suffix_array/construct` moved `91.00 -> 74.60 ns/byte` (`-18.01%` competitor) / `87.76 -> 77.43 ns/byte` (`-11.77%` core; flat within noise in 10-round interleaved A/B). Flips `suffix_array` from `0/8` to `5/8` `LEADING`.
- **Task 3.2 — `ZiporaHashMap` (`52d3559`, `0cb99eb`, `13867ea`)**: Replaced eager `CacheOptimizedAllocator` with lazy `OnceLock`, removed unused fields (`776 -> 480 B` struct), fused SwissTable SSE2 match/availability group probing, moved grow/slow paths cold, and kept non-grow `SmallInline` / tombstone inserts hot.
  - Improved: `hash_maps/zipora_hash_map/insert_u64` `47.40 -> 26.09 ns/op` (`-44.96%` competitor, flipping `LEADING` vs `std` and approaching `hashbrown+ahash` `24.89 ns/op`) / `69.41 -> 34.53 ns/op` (`-50.25%` core); `insert_str16` `56.76 -> 47.65 ns/op` (`-16.05%` competitor) / `77.76 -> 50.44 ns/op` (`-35.13%` core); `get_u64` `77.79 -> 73.96 ns/op` (`-4.92%` competitor) / `78.32 -> 75.60 ns/op` (`-3.46%` core; side-by-side `a0693e8` vs `544b1ab` `-4.61%` core / `-10.28%` competitor min); `get_str16` `110.72 -> 75.69 ns/op` (`-31.64%` competitor) / `129.48 -> 108.21 ns/op` (`-16.43%` core); `SmallInline` insert `-23..-44%` in micro A/B.
  - Still trailing `hashbrown+ahash` (known, owner-accepted): `insert_str16` (`47.65` vs `32.29 ns/op`, `+43..51%`) and `get_u64` (`73.96` vs `52.87 ns/op`, `+8..40%`).
- **Task 3.3 — `SecureMemoryPool` (`a80381e`, `a225757`)**: Replaced global `RwLock<HashMap>` with per-chunk atomic state (40-bit generation sequence) and thread-local free cache.
  - `memory_pools/secure_pool/alloc_free_1t`: `117.33 -> 46.59 ns/op` (`-60.29%` competitor) / `131.72 -> 53.84 ns/op` (`-59.12%` core).
  - `memory_pools/secure_pool/alloc_free_4t`: `116.43 -> 46.05 ns/op` (`-60.45%` competitor) / `132.42 -> 53.69 ns/op` (`-59.46%` core).
  - `memory_pools/secure_bytes_per_256b_slot`: `402.19 -> 336.06 B/slot` (`-16.44%`).
- **Task 3.4 — `EliasFano` / `OptimalPartitionedEliasFano` (`b41c2c3`, `9f3d098`)**: Inlined `EliasFano::get`/select, added an in-memory 256-entry `index_hints` table on OPEF (skipped for `<= 8` chunks, rebuilt on deserialize), and inlined `OpefCursor::advance_to_index`.
  - `opef_cursor_advance_to_index`: uniform `45.85 -> 29.01 ns/op` (`-36.73%` comp) / `46.91 -> 29.72 ns/op` (`-36.65%` core); zipf_clustered `45.48 -> 25.51 ns/op` (`-43.91%` comp) / `45.67 -> 24.86 ns/op` (`-45.57%` core); dense `41.36 -> 24.27 ns/op` (`-41.33%` comp) / `41.52 -> 24.46 ns/op` (`-41.09%` core).
  - `elias_fano/zipf_clustered/opef_next_geq`: `26.25 -> 20.97 ns/op` (`-20.11%` comp) / `26.90 -> 21.04 ns/op` (`-21.78%` core).
  - `elias_fano/{uniform,zipf_clustered,dense}/ef_select`: `18.00 -> 15.79` (`-12.31%`), `19.46 -> 17.31` (`-11.03%`), `14.11 -> 11.53 ns/op` (`-18.29%` comp); `elias_fano/{uniform,zipf_clustered,dense}/ef_next_geq` (`core_bench`): `22.69 -> 20.88` (`-7.95%`), `30.63 -> 28.41` (`-7.28%`), `14.75 -> 13.35 ns/op` (`-9.53%`). Flips 4 `elias_fano` rows to `LEADING`.
- **Task 3.5 — Entropy Coding (`9aeb680`, `f507247`)**: 5-way branchless 64-bit refills and lazily initialized 2-symbol `OnceLock` LUT (`output_length >= 2048` on reuse or `>= 16384` one-shot) in `HuffmanDecoder`; in-place reused encoder-only `FseTable`, lazy `OnceLock` `EntropyStats`, compile-time reciprocal LUT (`freq <= 512`), and 8-lane histogram (`>= 2 KiB`) in `FseEncoder`.
  - `entropy/huffman_o0/decode_64kib`: `3.5397 -> 1.9119 ns/byte` (`-45.99%` comp) / `3.4970 -> 1.9246 ns/byte` (`-44.96%` core).
  - `entropy/fse/encode_64kib`: `3.9360 -> 3.7273 ns/byte` (`-5.30%` comp) / `3.9056 -> 3.7126 ns/byte` (`-4.94%` core).
- **Task 3.6 — `GroupVarint` Decode (`aa4e243`)**: Added `#[target_feature(enable = "ssse3,popcnt")]` decode kernels computing group byte lengths via hardware `POPCNT` (`5 + popcnt(ctrl) + popcnt(ctrl & 0xAA)`), keeping the `LENGTH_TABLE` fallback when `popcnt` is unavailable.
  - `int_codecs/group_varint/decode_deltas`: `0.7950 -> 0.6427 ns/int` (`-19.16%` comp) / `0.7951 -> 0.6703 ns/int` (`-15.70%` core).
- **Task 3.7 — `Bm25BatchScorer::batch_score_with_prefetch` (`07560d9`, `d74098a`)**: Added direct SSE2/AVX2/AVX-512 SIMD scoring kernels packing checked scalar fieldnorm lookups without microcoded `vpgather*`, plus inline `n == 1` fast path and width-aware AVX2/AVX-512 routing.
  - `search_and_scoring/bm25_batch_score_with_prefetch`: `1.0928 -> 0.4715 ns/doc` (`-56.85%` comp) / `1.0944 -> 0.4862 ns/doc` (`-55.57%` core).
  - `e2e_search`: `zipora_bmw/1_term_queries` `5984.92 -> 5359.32 ns/q` (`-10.45%`), `2_term_queries` `35704.74 -> 33440.84 ns/q` (`-6.34%`), `3_term_queries` `57077.29 -> 54427.16 ns/q` (`-4.64%`), `zipora_qps_top10` `19,531.79 -> 20,269.65 QPS` (`+3.78%`, `1.68x` vs `tantivy`, `recall@10 = 1.0`).
- **Task 3.8 — `CsppTrie` & `ConcurrentCsppTrie` (`beb46c2`, `16ac388`)**: Added baseline SSE2 16-byte `label_search16`, eliminated duplicate child searches and eager stack zeroing in `CsppTrie::insert`, and added inline SIMD `bytes_eq_short` zpath comparison.
  - `tries/cspp/url_paths/{build,lookup}`: `170.91 -> 94.00 ns/key` (`-45.00%` comp) / `172.32 -> 92.25 ns/key` (`-46.46%` core); lookup `474.59 -> 281.37 ns/op` (`-40.71%` comp) / `574.54 -> 431.68 ns/op` (`-24.86%` core).
  - `tries/cspp/random_16b/{build,lookup}`: `101.36 -> 81.46 ns/key` (`-19.64%` comp) / `101.33 -> 79.09 ns/key` (`-21.95%` core); lookup `366.88 -> 319.43 ns/op` (`-12.93%` comp) / `477.19 -> 398.58 ns/op` (`-16.47%` core).
  - `tries/cspp/shared_prefix/{build,lookup}`: `162.87 -> 81.42 ns/key` (`-50.01%` comp) / `162.31 -> 81.43 ns/key` (`-49.83%` core); lookup `254.19 -> 186.86 ns/op` (`-26.49%` comp) / `411.10 -> 351.71 ns/op` (`-14.45%` core). Flips `url_paths/build` and `shared_prefix/build` vs `qp_trie` to `LEADING`.
- **Task 3.9 — I/O & Serialization (`6062028`, `6663f6b`)**: Added bulk Pod `Vec<T>` deserialization (`SerializableType::deserialize_vec` + `DataInput::borrow_bytes`, inline small-vector copies, stack-buffered short streaming reads, 64 KiB read-ahead cap for untrusted lengths) and allocation-free `MemoryMappedInput` reads.
  - Micro A/B (`16ac388 -> 6663f6b`): `Vec<u64>` (1M) deserialize `-72..-77%`, `Vec<Vec<u32>>` deserialize `-69..-71%`, slice Pod vectors of 4+ elements `-13..-90%`, `MemoryMappedInput` reads `-27..-99%`.
- **Task 3.10 — Containers & Algorithms (`a256390`..`544b1ab`)**:
  - `SortedUintVec`: replaced `black_box` and BMI2 `pext` with shift-mask (`get` `-23..-56%` in micro A/B).
  - `FastVec`: sampled adaptive SIMD telemetry at 1/4096 bulk calls (`fill`/`copy_from_slice`/`extend_from_slice` `-74..-99%` on short/medium slices).
  - `IntVec<T>`: order-preserving sign-bit bias for signed integers (`i32` crossing zero packs ~11.1 bits/elem instead of 32 bits; `intvec_get_i32_random` `-9..-16%`).
  - `SortableStrVec`: `LazyLock`-cached `SortConfig` (`new` `-96..-99%`), iterative 8-byte prefix-key sorting with ordered-input fast path, bounded LCP scan, tiny `n <= 8` inline sort, and streak/next-word-gated 3-way partition with `BAD_SPLIT_BUDGET = 3` fallback (`sort` `-43..-61%` on random/URLs, `-55..-92%` on ladders/deep dirs/shared prefixes).
  - `ZoSortedStrVec`: removed dead `boundaries` field and moved `get()`/`iter()` to single-`select1` boundaries (`get` `-5..-61%`, `iter` `-44..-84%`).
  - `LruMap`: gated `SystemTime::now()` behind `enable_access_tracking` (`get` `-50..-60%`, `put` `-27..-32%` when disabled).
  - `LoserTree`, `set_operations`, `external_sort`, and `MultiWayMerge`: O(1) `is_empty` (`-47%`) + `take()` instead of `clone()` (`-10..-12%`), register-accumulated `intersection_bit_mask` (`-64..-81%`), reused external-sort serialization buffer without temp-run `sync_all` (`-69..-70%`), and branchless `u32`-slot loser tree in `MultiWayMerge::merge()` (`-15..-39%` unique `k=8..256`, `-65..-91%` on ties/runs).

### Behavior Changes
- **`MemoryMappedInput` / `Vec<T>::deserialize` error & cursor semantics (`T39-R2`, `6062028`, `6663f6b`)**:
  - An over-long vector length on `MemoryMappedInput` now returns `ZiporaError::Io` instead of `ZiporaError::OutOfBounds` and leaves the input cursor positioned immediately after the length prefix.
  - On truncated payloads, cursor position after a failed `Vec<T>::deserialize` on `SliceDataInput` or third-party `DataInput` implementations may differ from earlier element-by-element reads due to bulk / bounded chunked read-ahead (capped at 64 KiB ahead of input).
- **Signed `IntVec<T>` packing (`c91eb76`)**: Signed integer types (`i8`/`i16`/`i32`/`i64`) now apply an order-preserving sign-bit bias inside `IntVec` so small negative values pack tightly alongside small positive values (`IntVec` has no serialized wire format; `PackedInt::to_u64` is unchanged).
- **`ZoSortedStrVec` embedded NUL preservation (`b4a24fb`)**: `ZoSortedStrVec::get` and iterators now slice each entry using `select1(i + 1)` boundaries rather than scanning for a terminating `\0`, so strings containing embedded `\0` bytes are preserved verbatim (ZOSV v1 wire format unchanged).
- **`MultiWayMerge::merge()` tie stability (`538a076`, `8f2b7d2`, `77056ae`)**: Equal-key ties across input sources are now broken deterministically by ascending source order (`source_id`).
- **`SuffixArray` storage and `SuffixArrayCompressor` stats (`ea2da2c`)**:
  - `SuffixArray` stores 32-bit `u32` offsets (`4 B/suffix`). `as_slice()` is deprecated (`#[deprecated(since = "5.1.0")]`) and lazily materializes an `8 B/suffix` `OnceLock<Box<[usize]>>` copy on first call; use `as_u32_slice()` instead.
  - `SuffixArray::memory_usage()` and `estimate_memory()` now report the `4 B/suffix` layout (`memory_usage()` does not count the lazily materialized `as_slice()` copy).
  - `SuffixArrayCompressor` (`src/compression/suffix_array.rs`) still computes `original_sa_size` as `raw_suffix_array.len() * size_of::<usize>()` (`8 B/suffix`), so its reported `storage_compression_ratio` remains relative to an 8-byte-per-suffix array.
- **`SecureMemoryPool` validation, `clear()`, and stats (`a80381e`, `a225757`)**:
  - `SecureMemoryPool::validate()` now validates pool configuration and the calling thread's free cache rather than scanning all live allocations.
  - `SecureMemoryPool::clear()` drains the calling thread's free cache and leaves live handles valid.
  - `dealloc_count` no longer increments on rejected frees; a corrupted chunk discovered on pop is freed rather than leaked; error message text changed while keeping `ZiporaError::InvalidData`.
- **`SortableStrVec::new()` env caching (`0c2eeb7`)**: `SortConfig` environment variables are read once via `LazyLock`; changes to environment variables after first use are ignored.
- **`LruMap` timestamps (`861b34c`)**: `SystemTime::now()` queries are now gated behind `enable_access_tracking` (default `true`; disabling it via config avoids per-access syscalls and leaves access timestamps unset).

### Resource Notes
- `SortableStrVec::sort()` allocates `16` bytes per string of temporary memory (`Vec<(u64, usize)>`) for `n > 8` (`n <= 8` sorts inline with zero allocation); release builds previously sorted the offset array in place.
- `MultiWayMerge::merge()` pre-reserves its output `Vec` from source `remaining_hint()` values.
- `OptimalPartitionedEliasFano` adds an in-memory `#[serde(skip)]` 256-entry `index_hints: Box<[u32]>` table (plus 1 trailing sentinel, skipped for `<= 8` chunks) rebuilt on deserialize (`+0.1267 bits/elem` at `100k` elements, counted in `size_bytes()` and `bits_per_element()`, and reflected in `HybridPostingList` where OPEF is selected: `uniform` `8.407 -> 8.534`, `zipf_clustered` `5.421 -> 5.548`, `dense` unchanged at `2.515`; plain `EliasFano` footprint is unchanged).
- `SuffixArray::as_slice()` lazily allocates `8 B/suffix` (`len * size_of::<usize>()`) on first call (not included in `memory_usage()`).

### Known Slower Cases (Accepted)
- **`Bm25BatchScorer::batch_score_with_prefetch` tiny batches (`T37-R1`)**: Batches of `n = 2` (`+29% / +32%` default / bench flags), `n = 3` (`+18% / +13%`), mixed `0..3` (`+11% / +65%`), and `--no-default-features` builds at `n = 2..8` (`+10..49%`) are slower than the old scalar loop (`n = 1` is flat and `n >= 4` is `-5..-56%` faster).
- **Short `Vec<u64>` streaming deserialization under `target-cpu` flags (`T39-R1`)**: Mixed `0..8`-element `Vec<u64>` reads from non-borrowing streams (`+5..9%`) and empty vectors (`+0.3 ns`) under `BENCH_RUSTFLAGS` (faster under default flags; vectors of `4+` elements on slices and all `64+` streams are `-13..-94%` faster).
- **Signed `IntVec` build cost (`c91eb76`, Task 3.10)**: Applying the order-preserving sign-bit bias during construction slows `intvec_build_i32_10k` (`+7%` under default flags, `+17%` under `BENCH_RUSTFLAGS`; in exchange, mixed-sign `i32` data packs to `~11.1 bits/elem` vs `32 bits/elem` and `intvec_get_i32_random` is `-9..-16%` faster).
- **`MultiWayMerge::merge` short / round-robin / skewed shapes (`T310-R5`)**: Many very short sources (`256 x 8` `+24..45%`, `1,000 x 32` `+9..16%`), perfectly interleaved 8-way round-robin (`+6..9%` default, `+28..29%` bench flags), and single-dominant skewed 8-way under bench flags (`+15..16%`, faster under default flags).
- **`SortableStrVec` crafted adversarial input & isolated push loop (`T310-R6`)**: A 3-stray adversary hitting `BAD_SPLIT_BUDGET = 3` runs `1.25–1.57x` slower than `6663f6b` while guaranteeing `O(n log n)` scaling (`ipnsort` fallback); isolated fresh-vec `ssv_push_2000` shows glibc malloc-bin sensitivity to the freed 32 KiB sort scratch buffer while combined `ssv_push_sort_2000` is `-44..-51%` faster.
- **`ZiporaHashMap` gaps vs `hashbrown+ahash` & `T32-R2`**: `ZiporaHashMap` still trails `hashbrown+ahash` on `insert_str16` (`+43..51%`) and `get_u64` (`+8..40%`); `small_inline_fallback_churn_pair` is `+7..8%` under `BENCH_RUSTFLAGS` (`+1%` default).

### Benchmark Methodology, Dependencies, and CI (Task 3.0)
- **Measurement integrity (`7912274`, `a0693e8`)**: Replaced hardcoded memory-pool and radix-sort space constants with fresh-process `/proc/self/smaps_rollup` + `VmHWM` `--space-probe` measurements (updating the `radix_sort/lsd_u32` vs in-place `rdst` `4.06 B/elem` comparison from `LEADING` to `GAP`), equalized `divsufsort_rust` / `cdivsufsort_c` / `libsais_c` `search_query` harnesses onto identical `sa_equal_range` binary search, and split `CORPUS_TF_BLOCK` / `BMW_BLOCK_SIZE` in `benches/e2e_search_bench.rs`.
- **Dependencies & CI (`61caf29`, `b0c39bd`, `a0693e8`)**: Refreshed `Cargo.lock` (`rustix 1.1.6` removing the `RUSTSEC-2026-0486` ignore in `deny.toml`, `memchr 2.8.3`, `aho-corasick 1.1.5`, `zstd 0.14.4`, `cbindgen 0.29.4`), fixed `zstd 0.14.4` no-content-size frame test and `cbindgen` banner comparison in `tests/ffi_c_smoke.rs`, bumped `actions/cache` to `v6` in CI, and updated for Rust `1.100.1` (indexed `as_chunks` in BM25 SIMD kernels, removed duplicate unused `[dependencies]` `cbindgen` keeping it in `[build-dependencies]`, and added Cargo `1.100` build-dir layout v2 support in benchmark scripts).

## [5.0.2] - 2026-11-12

### ⚠️ Data-loss advisory
- **`SortedUintVec` / `ZipOffsetBlobStore`, values ≥ 2^`sample_width`**: every release from 1.1.1 (where
  these types were introduced) through 5.0.1 built such vectors without error. `SortedUintVecBuilder::finish`
  kept only the low `sample_width` bits of each block's first value and returned `Ok`, so every value in
  that block read back wrong.
  - **Every configuration is affected:**

    | Config | Sample width | Affected values / store content |
    |---|---|---|
    | `SortedUintVecConfig::memory_optimized()` | 24-bit | ≥ 16 MiB |
    | `SortedUintVecConfig::default()` | 32-bit | ≥ 4 GiB |
    | `SortedUintVecConfig::performance_optimized()` | 40-bit | ≥ 1 TiB |
    | `ZipOffsetBlobStoreConfig::compression_optimized()` | 24-bit | ≥ 16 MiB |
    | `ZipOffsetBlobStoreConfig::default()`, `security_optimized()`, `NestLoudsTrieBlobStore`'s default | 32-bit | ≥ 4 GiB |
    | `ZipOffsetBlobStoreConfig::performance_optimized()` | 40-bit | ≥ 1 TiB |

    `ZipOffsetBlobStore` keeps its record offsets in a `SortedUintVec`, so a store whose content reached
    the size in the table was written with wrong offsets.
  - **Symptoms:** such a store still loads, because the optional file checksum covers the record bytes, not
    the offset index. Reading an affected record either fails (checksum, zstd or bounds error) or silently
    returns bytes from another position. That can happen even with per-record checksums, when the wrong
    offset lands on the start of another record (for example with fixed-size records).
  - **Detection and repair:** 5.0.2 cannot repair these files.
    - A store file smaller than 2^`sample_width` bytes is unaffected.
      `ZipOffsetBlobStore::config().offset_config.sample_width` reports the width after loading.
    - Rebuild larger stores, and any `SortedUintVec` that held values ≥ 2^`sample_width`, from the source data.
  - **New errors:** `SortedUintVecBuilder::finish` now returns `Err(InvalidData)` for such input, and so do
    `ZipOffsetBlobStoreBuilder::finish`, `BatchZipOffsetBlobStoreBuilder::finish` and
    `NestLoudsTrieBlobStore::finalize`. To build larger stores, use a wider `offset_config.sample_width`
    (up to 64), for example `ZipOffsetBlobStoreConfig::performance_optimized()`.
- **`LruPageCache`**: in 5.0.0 and 5.0.1, dropping an `LruPageCache` (or `SingleLruPageCache`) discarded
  data passed to `write` that had not yet been written back by `flush_file`, `close_file` or eviction.
  Files written that way may be missing those writes. 5.0.2 writes the dirty pages of file-backed files
  back on drop.

### Changed
- `memchr` 2.7 is now a regular dependency, used by the bounded substring searches below. It was a
  dev-dependency before; default builds already pulled it in through `serde_json` (`serde` feature).
- `sorted_intersect_adaptive`, `sorted_intersect_simd`, `sorted_intersect_count` and
  `sorted_intersect_galloping` (`zipora::algorithms`) now document their precondition: both inputs must be
  sorted strictly ascending (no duplicates), as `sorted_union_count` already required. Behaviour is
  unchanged. With duplicates or unsorted input the calls still return, but the result is unspecified: the
  SIMD kernels may report a value more than once, and results can differ between CPUs.

### Fixed
- **Silent truncation and overflow**:
  - **`EliasFano::from_sorted` / `from_sorted_u64`** (and the `HybridPostingList` constructors when they pick
    plain Elias-Fano) now panic with `EliasFano: high_len_bits … exceeds the u32 sample range` when the
    upper-bits array would need more than 2^32 bits. This needs at least about 1.43 × 10^9 values.
    - Previously the `u32` select-sample counters overflowed: debug builds panicked with an arithmetic
      overflow, and release builds stored truncated samples or looped forever.
    - These constructors return `Self`, so this is a panic, not an `Err`.
    - Serializing (`serde`) an `EliasFano` with close to 2^32 elements no longer overflows a `u32`
      counter (debug: panic; release: endless loop).
  - **`SortedUintVecBuilder::finish`** returns `Err(InvalidData)` ("block minimum … too large for
    sample_width …") when a block's first value needs more than `sample_width` bits (see the advisory).
  - **Varints:** `MemoryMappedInput`'s `DataInput::read_var_int` and `ZReorderMap`'s run-length varint reader
    (`ZReorderMap::open`, `rewind` and iteration) reject a 10th varint byte greater than `0x01` with
    `Err(InvalidData)`.
    - Previously its high bits were silently dropped and a wrong value was returned. Longer encodings were
      already rejected.
    - During iteration, such an entry ends the iteration, as other malformed entries already did.
  - **`EntropyBitOps::pack_bits(stream: &mut u64, value, offset, width)`** also rejects `offset + width > 64`
    with `Err(InvalidData)`, in addition to `width > 32` and `offset > 64`. Previously such calls panicked
    with an arithmetic overflow in debug builds and returned `Ok(())` without writing anything in release
    builds.
- **`LruPageCache`**:
  - **Drop:** dropping an `LruPageCache` (or `SingleLruPageCache`) writes back the dirty cached pages of
    file-backed files, as `flush_file` does.
    - Errors are only logged (`log::warn!`) and nothing is synced to disk. Call `flush_file` or
      `close_file` to see errors.
    - Pages of virtual files (`register_file(-1)`) are discarded, as before.
  - **Statistics:** a page load no longer also counts as a hit.
    - Misses used to call `record_miss` and also `record_hit(InitialFree)` (plus `record_hit(EvictedOthers)`
      when a page was evicted). So `total_hits`, `hit_ratio` and `miss_ratio` in `stats()` were inflated for
      `read`, `write`, `prefetch` and the methods built on them.
    - A cold read now reports a hit ratio of 0 instead of 0.5. The per-type `hit_counts` are unchanged.
  - **16 TiB limit:** `read`, `write`, `prefetch` and `invalidate_range` (and `read_batch`,
    `read_with_prefetch` and the `SingleLruPageCache` wrappers) return `Err(InvalidData)` for byte ranges
    that start at or extend past 16 TiB (2^32 pages × 4096 bytes), or whose end overflows `u64`.
    - Previously the 32-bit page id wrapped. Such reads returned an empty buffer, writes that crossed
      16 TiB were silently dropped, and writes at or above it panicked (debug) or tried to allocate about
      16 TiB (release).
    - `FileManager::write_page` now returns `Err(OutOfMemory)` instead of aborting when a virtual file
      cannot grow.
- **Containers**:
  - **`impl Extend<T> for FastVec<T>`**, and therefore `FromIterator` (`collect()`), panics with
    `FastVec capacity overflow` when an element cannot be stored (capacity overflow or allocation failure)
    instead of silently dropping it. The inherent `FastVec::extend` still returns `Result`; use it, or the
    fallible `FastVec::reserve`, to handle the failure.
  - **`EasyHashMap`** growth and `shrink_to_fit` replace the table only after every entry was copied.
    `get_or_insert` / `get_or_insert_with` return the insertion error instead of panicking (`key exists in
    map after put call`).
- **Worst-case complexity**:
  - **`CacheObliviousSort::sort`** no longer has quadratic paths.
    - Data larger than L1 and at most L2 is sorted with `slice::sort_unstable`. The old Lomuto quicksort
      with a last-element pivot took n(n−1)/2 comparisons and n levels of recursion on sorted,
      reverse-sorted and all-equal input; n = 20,000 overflowed a 2 MiB stack. This path stays unstable,
      so equal elements may come out in a different order than in 5.0.1.
    - Data that fits in L1 uses insertion sort only up to 16 elements and the stable `slice::sort` above
      that. Output is unchanged.
  - **`AdvancedRadixSort`'s MSD radix sort** (`force_strategy: Some(SortingStrategy::MsdRadix)`) finishes
    buckets whose keys share a prefix longer than 64 bytes with the stable `slice::sort` (O(n log n))
    instead of insertion sort (O(n²)). Output is unchanged.
  - **Substring search** now takes O(n + m) time on adversarial input (for example a haystack of `a`s and
    a needle `a…ab`) instead of O(n·m): about 1.4 s before for a 1 MiB haystack and a 64 KiB needle.
    Results are unchanged.
    - `zipora::string::SimdStringSearch::sse42_strstr`, `zipora::string::sse42_strstr` (every dispatch
      tier) and `FastStr::find` count the bytes spent verifying candidate matches. Once that exceeds
      `2 * haystack.len() + 256`, they finish with `memchr::memmem::find`.
    - `zipora::io::simd_memory` (`SimdStringSearch::find_pattern`, `find_pattern`, `search::sse42_strstr`
      for needles over 32 bytes, and `search::scalar_strstr`) uses `memchr::memmem`.
    - `compression::SimdPatternMatcher::find_pattern_matches` uses `memchr::memmem` for patterns over
      35 bytes, and for every pattern on its scalar tier.
- **Other fixes**:
  - `zipora::memory::align_to_cache_line(size, cache_line_size)` panics with `cache_line_size must be a
    power of two` unless `cache_line_size` is a power of two. Previously `0` underflowed (debug panic;
    release returned 0) and other values returned a misaligned size.
  - `MultiWayMerge::supports_parallel()` returns `false`. It returned `true`, but the merge never ran in
    parallel.
  - `ConcurrentLruMap` picks shards with a per-map, randomly seeded `RandomState` instead of the fixed-key
    `DefaultHasher`, so keys cannot be steered into one shard. Shard assignment, and therefore which
    entries a full shard evicts, now differs between maps and between runs.
  - `ZiporaTrie` (Patricia) `contains` uses the same lookup as `get` (no observable change today).
  - **`PaZipCompressor::compress`:** with `enable_multithreading` (the default), on inputs of at least
    1 MiB (and at least `multithreading_threshold`) it appends to `output` instead of replacing its
    contents, fixing the 5.0.1 known issue. In both this path and the sequential one,
    `stats.bytes_output` (and `compression_ratio`) now count only the bytes written by the call; they used
    to be based on `output.len()`, which included bytes already in `output`.
  - `Rans64Decoder::decode` reserves output space with `try_reserve_exact` and never beyond
    `output_length`. Allocation failures return `Err`.
  - `VersionManager::min_version()` no longer advances past the version of a live reader token. Readers
    and writers are counted as active before they read their version, and `min_version` only advances
    (never decreases) under the token-chain lock.
  - **`ThreadLocalMemoryPool::allocate`**, called from a thread-local destructor on a thread that had not
    yet used any `ThreadLocalMemoryPool`, falls back to a standalone allocation instead of aborting the
    process.
    - This needs `panic = "unwind"` (the default). The fallback catches a panic raised inside the
      `thread_local` crate, and that panic is still reported to the panic hook, once per thread.
    - With `panic = "abort"`, such an allocation still aborts.
  - `FixedCapacityMemoryPool` with `secure_clear` zeroes freed blocks with word-sized volatile writes
    (faster; same result).
  - `FseEncoder` encodes single-worker batches inline, and falls back to inline encoding instead of
    panicking when a worker thread cannot be spawned. Output is unchanged.
  - `NestLoudsTrieBlobStore::put_with_key` applies trie relocations even when the insert fails.
    `key_count`, `total_key_size` and `average_key_length` no longer count repeated puts of the same key.
- **Build and platforms**:
  - Removed from `build.rs`: unused `cargo:rustc-cfg` flags (19 fixed names plus per-feature
    `zipora_has_*` flags), the build-time `rustc` feature probes and the `-lpthread` link directive.
  - Removed dead Windows code (it never compiled, since `winapi` is not a dependency). Added a
    crate-level `compile_error!` on Windows and a "Supported platforms" section to the README.
  - CI runs the library tests natively on `aarch64`.

## [5.0.1] - 2026-11-06

### ⚠️ Data-loss advisory
- **PA-Zip reference mode** (`PaZipCompressorConfig::reference_compliant()` or any config with
  `use_reference_encoding = true`): streams written by 5.0.0 could not be decompressed. 5.0.1
  decodes those streams (they contain literal runs only), and reference-mode configs now emit the
  standard PA-Zip stream. Re-read and verify any data written with these configs.
- **PA-Zip default config, inputs ≥ 1 MiB**: `compress` duplicated earlier blocks in its output
  (multithreaded path). Such 5.0.0 streams decode (with 5.0.0 or 5.0.1) to `B1 | B1B2 | … | B1…Bn`,
  whose last part is the original input. To recover an N-byte input, decompress and keep the
  **last N bytes**. If N was not stored, derive it from the decoded length D:
  N = D − 32768 · n · (n − 1) for the unique n with 65536 · (n − 1) < N ≤ 65536 · n (try n = 16, 17, …).
  `DictZipBlobStore` usually stored such records raw (the duplicated stream was larger than the input).
- **FSE `parallel_blocks: Some(0 | 1)`**: for inputs larger than `2 × block_size`, `FseEncoder::compress`
  in 5.0.0 omitted the 1-byte `0xF5` single-block framing prefix. If `FseDecoder::decompress` rejects
  such a stream with "unknown FSE stream mode byte", prepend `0xF5` and decode again. Streams of
  smaller inputs are already framed and decode as is.
- **NestLoudsTrieBlobStore**: with DoubleArray tries (`memory_optimized()`), ~10% of keys became
  unreachable after later inserts, and `remove(id)` could delete other keys (also with Patricia,
  via duplicate keys). Rebuild such stores from source.

### Security & Soundness (two intentional breaking changes, permitted as soundness fixes)
- `ffi::types::CString` fields are now private (safe code could make `Drop` free a forged pointer).
  Use `as_ptr()`, `len()`, `is_empty()`. The struct is not declared in `include/zipora.h`, so C
  callers are unaffected.
- `CsppTrie`/`ConcurrentCsppTrie::{get_value, set_value}` now require `T: bytemuck::Pod` and
  `size_of::<T>() <= valsize` (safe code could read invalid `bool`/`char`/references or write
  padding; oversized writes corrupted the neighbouring key). Integer and byte-array value types
  (`u8`..`u64`, `[u8; N]`) are unaffected.
- Fixed use-after-free reachable from safe code in `VersionManager` tokens (dropped, moved or
  TLS-cached managers), `ThreadLocalMemoryPool` slabs and `FixedCapacityAllocation`; a safe-code
  heap overflow in `ThreadLocalMemoryPool` (block reused for a larger size class); data races and
  double allocation in `FixedCapacityMemoryPool`; misaligned `SecureMemoryPool` pointers
  (`GoldHashIdx<_, u128>` now works); non-volatile secret zeroing; unsound
  `tokio::runtime::Handle` field read; panic-safety double drops in `SmallMap::clear` and
  `AutoGrowCircularQueue::pop_bulk`; integer-to-pointer provenance loss in `MinimalSso`.

### Changed
- `PaZipCompressor::decompress` now takes `&self` (was `&mut self`). The reference-encoding flags
  (`use_reference_encoding`, `use_suffix_array_local_match`) are now no-ops: every config emits the
  standard PA-Zip stream.
- `FixedCapacityMemoryPool`: a `FixedCapacityAllocation` keeps the pool's arena alive, so dropping it
  after the pool is dropped or moved is safe. `new()` rejects `total_blocks >= u32::MAX`.
- `ThreadLocalMemoryPool`: caches are per pool instance (no longer one thread-local cache shared by all
  pools). Requests above 4096 bytes or above `arena_size / 4` are served as standalone,
  zero-initialized heap allocations (requests above `arena_size / 4` previously panicked or returned
  `Err`; 4097 bytes up to `arena_size / 4` previously came from the arena). Blocks are 16-byte
  aligned. `new()` rejects `arena_size == 0` and `arena_size > u32::MAX`.
- `SecureMemoryPool` honors `config.alignment` (minimum 8 bytes; `small_secure()` now uses 16). Fresh
  chunks are zero-initialized; recycled chunks are zeroed on return when `zero_on_free` is set (the
  default) and on allocation when `zero_on_alloc` is set. With `zero_on_free`, the final free wipes
  the payload with volatile writes.
- `NestLoudsTrieBlobStore::new` returns `Err(NotSupported)` for
  `TrieStrategy::{Louds, CompressedSparse, CriticalBit}`, whose node ids the store cannot resolve
  reliably. `len()` no longer depends on `enable_statistics`, and `remove(id)`
  deletes the key only when `id` is that key's latest record.
- `CsppTrie::{get_value, set_value}` also panic when `valpos` is not a value-slot offset (a multiple of
  `valsize`). The `Pod` bound also applies to `get_value_by_key`, `set_value_by_key` and
  `CsppTrieIterator::value`.
- `TokenManager` no longer caches writer tokens: every writer acquisition counts as a cache miss, so
  writer hit rates are 0. Cached reader tokens are returned only to the manager that issued them.
- `AdaptiveMultiDimensional::dimensions()` returns 1 for instances built with the deprecated `new_dual`.
- The optional `tokio` dependency (`async` feature) now requires `>= 1.49`.

### Known issues
- With `enable_multithreading` (the default), `PaZipCompressor::compress` replaces the contents of
  `output` for inputs ≥ 1 MiB instead of appending to it as it does for smaller inputs. Pass an empty
  buffer; this will be fixed in 5.0.2.

### Fixed
- FSE `parallel_blocks: Some(0|1)` produced undecodable streams; parallel compression spawned one
  OS thread per block; `block_size: 0` panicked.
- rANS x2/x4/x8 and contextual Huffman decoders preallocated a caller-supplied `output_length`.
- `OneWriteMultiRead` could grant concurrent writers; a read-only `TokenManager` could hand out
  a cached writer token.
- `DictZipBlobStore::get` no longer clones the whole compressor per read.

### Deprecated
- `AdaptiveMultiDimensional::new_dual` (indexed only the first bit vector; use
  `RankSelectMixedIL256`).

## [5.0.0] - 2026-10-30

### BREAKING CHANGES

- **Rust Edition & MSRV**:
  Updated crate to Rust `edition = "2024"` with `rust-version = "1.95"`.
- **API Honesty & Surface Cleanup**:
  Removed unimplemented stub types and presets (`NestTrieDawg`, unimplemented trie/hash-map strategy presets), restricted internal `simd::isa` to `pub(crate)`, and standardized `SuffixArray` construction on linear-time SA-IS.
- **Succinct & Trie Memory Layouts**:
  - `DoubleArrayTrie` now uses a `12 B/state` layout incorporating free-list/output links (`DoubleArrayTrieMap<V>` stores values in a dense side table).
  - `RankSelectInterleaved256` unpadded `InterleavedLine` from `64 B` to `40 B` (`25.00%` rank-only overhead, `31.25%` with `select1` + `select0` caches, supporting up to $2^{40}$ bits).
  - `EliasFano` serialization (`EliasFanoWire`) clamps deserialized lengths against `high_bits` popcount and `low_bits` capacity to reject forged wire headers.
- **Optional `zstd` Upgrade**:
  Upgraded optional `zstd` dependency from `0.13` to `0.14.3` (`zstd-safe 8.2.0`, `zstd-sys 2.1.2+zstd.1.5.7`; no `zstd` types are re-exported in Zipora's public API).

### Added

- **Concurrent & Value-Mapped Tries**:
  Added `CsppTrie` (Compressed Sparse Parallel Patricia trie), `ConcurrentCsppTrie` (multi-writer, lock-free readers with `crossbeam-epoch` reclamation), and `DoubleArrayTrieMap<V>`, plus lazy prefix and fuzzy edit-distance iterators.
- **Search-Engine & BM25 Primitives**:
  Added `FieldnormEncoder` (Lucene SmallFloat `1.0 B/doc` fieldnorms), `Bm25BatchScorer` (AVX2/AVX-512 SIMD batch scoring with software prefetch), `PartitionedEliasFano` / `OptimalPartitionedEliasFano` / `ClusteredEliasFano` cursor `advance_to_index`, and `HybridPostingList` Block-Max WAND cursor primitives.
- **Entropy & Integer Codecs**:
  Added 64-bit `Rans64Encoder` / `Rans64Decoder` (`X1`/`X2`/`X4`/`X8` interleaved streams), SSSE3 `StreamVByte` quad encode/decode with fused delta prefix sums, and SSSE3 `GroupVarint`.
- **Verification & Regression Infrastructure**:
  Added 11 `cargo-fuzz` targets with committed seed corpora and a 1-hour parallel soak (`oom=0, timeout=0, crash=0`), Miri strict-provenance and weak-memory test suites, ThreadSanitizer concurrency/pool/CSPP gates, executable markdown doctests (`89/89` across `README*.md` and `docs/*.md`), and native per-binary benchmark gates (`core_bench`, `competitor_bench`, `e2e_search_bench`).

### Changed

- **`ZiporaHashMap` (SwissTable Group Probing)**:
  Rebuilt `StandardTable` with 16-way SSE2 control-byte probing (`17 B/slot` `MaybeUninit<(K, V)>`) and panic-safe `ClearSlotsGuard`/`ClearInlineGuard` resize/drop paths, eliminating `u64` space overhead relative to `hashbrown`/`std::collections::HashMap`.
- **`LockFreeMemoryPool` (Thread-Local Magazines)**:
  Added an $O(1)$ `SIZE_CLASS_LUT` and 16-slot per-bin thread-local magazines (`ThreadMagazine`) with `Arc`/`Weak` pool-switch, thread-exit, and `Drop` flushing plus double-free tag validation prior to magazine caching.
- **`DoubleArrayTrie::build_from_sorted`**:
  Replaced recursive incremental insertion with a top-down explicit-stack bulk range-partitioning builder using `search_head` free-slot scanning and zero `relocate` calls.
- **Entropy Coding (`Huffman`, `ContextualHuffmanEncoder`, `FSE`, `rANS`)**:
  Added 11-bit (`O0`) and 10-bit (`O1`/`O2`) fast decode LUTs with 64-bit word bit-flushing, bounded `ContextualEncodeCache` dense tree tables, 4-state lockstep 64-bit rANS (`rcp40` + `6 B` decode entries), and `6 B` `FseDecSlot` tables.
- **`AdvancedRadixSort` & `SuffixArray` & SIMD String Search**:
  Added cache-conscious MSB+L2 hybrid in-cache LSD radix sort with panic-safe `(K, V)` ping-pong buffers, packed `WordBitVec` + `Bucket2Table` galloping `SuffixArray::search_range`, and 4x-unrolled 128-byte AVX2 `strchr`/`strstr`.
- **Smart-Pointer & Bulk `Pod` Serialization (`io::smart_ptr`, `io::data_output`)**:
  Replaced recursive pointer-graph serialization/deserialization with iterative traversal bounded on `2 MiB` stacks, single-probe `PtrHasher` ID registration, and bulk little-endian `Pod` slice writes.

### Security & Soundness Fixes

- **Dependency Advisories (`make audit`)**:
  Upgraded `zstd` to `0.14.3` (`zstd-safe 8.2.0`, `zstd-sys 2.1.2+zstd.1.5.7`), resolving 4 vulnerabilities (`RUSTSEC-2026-0391`, `RUSTSEC-2026-0398`, `RUSTSEC-2026-0403`, `RUSTSEC-2026-0410`) and 10 `zstd-safe` `unsound` advisories (`RUSTSEC-2026-0395..0402`, `0404..0406`); upgraded `tokio` to `>= 1.54.1` (`RUSTSEC-2026-0386`).
- **Untrusted Input Bounds (`blob_store` & `entropy`)**:
  Bounded all `SortedUintVec::read_from` and `ZipOffsetBlobStore` header-driven allocations by remaining reader bytes to prevent crafted-header OOM/overflow DoS. Added prefix-free / dyadic Kraft weight validation in `HuffmanTree::deserialize`, single-symbol bit verification in `ContextualHuffmanEncoder`, and non-empty stream checks when `output_size > 0` across `X1`–`X8` and single-threaded decoders.
- **Filesystem & Memory Safety**:
  Hardened `MmapVec` against symlink attacks (`O_NOFOLLOW`) with cleanup on failed map, verified `100%` `// SAFETY:` / `# Safety` documentation across all `1,427` production `unsafe` blocks (`scripts/unsafe_audit.py`), and eliminated unchecked direct slice indexing in production code (`scripts/index_audit.py`).

### Known Limitations / Untested Hardware Paths

- **AVX-512 (`avx512` feature on `x86_64`)**:
  AVX-512 code paths compile cleanly on `x86_64` and are gated at runtime behind `is_x86_feature_detected!` + OS `XCR0` state checks (`src/simd/cpu_features.rs`). However, the reference verification host (`bindiego`, AMD EPYC 7B13 Zen 3) supports `avx`/`avx2` without `avx512f`, and Miri runs with `-C target-cpu=haswell`; the AVX-512 instruction bodies have **never been executed on AVX-512 hardware or an emulator**. To restrict runtime dispatch strictly to hardware-verified AVX2/SSE/scalar paths on AVX-512 machines, depend on Zipora with `default-features = false` and omit `"avx512"` (`features = ["simd", "mmap", "zstd", "serde", "lz4", "async"]`).
- **ARM64 / AArch64 (`aarch64-unknown-linux-gnu`)**:
  Cross-target support for `aarch64-unknown-linux-gnu` is verified via `cargo clippy --target aarch64-unknown-linux-gnu --lib -- -D warnings` (`make miri_weak`); it is **compiled only and has never been executed on ARM hardware or QEMU**.

## [4.2.0] - 2026-09-14

### BREAKING CHANGES

- **ZipOffsetBlobStore Record Size**:
  `ZipOffsetBlobStore::size()` now returns the uncompressed length of the record rather than the compressed zstd frame size. The builder now uses `zstd::bulk::compress` so frame headers reliably include the uncompressed content size.
- **NestLoudsTrieBlobStore Error Propagation**:
  `NestLoudsTrieBlobStore::get_by_prefix` now propagates read errors instead of silently dropping keys.

### Changed

- **LockFreeMemoryPool Out-of-Band Header**:
  Added an 8-byte out-of-band `AtomicU32` block header (`BLOCK_HEADER`, `link_slot()`) to every allocated block. The Treiber free-list next-pointer is stored in this header rather than in user memory, eliminating concurrent read races with caller memory writes. User allocations are offset by 8 bytes (fewer blocks per `memory_size`).
- **Huffman Order-1 Compression**:
  Fixed an inverted priority queue in the Huffman code generator (`Ord` reversal combined with `Reverse` created a max-heap, forcing every tree into a depth-255 chain and causing Order-1 compression to always fall back to uncompressed 8-bit literals). 4.2.0 Order-1 output is now compressed; 4.1.0 emitted a byte copy; streams remain cross-decodable as serialized trees carry explicit code bits.
- **Linear DoubleArrayTrie Construction**:
  Implemented `DaFreeList`, threading unused cells into a doubly-linked list (`base` predecessor, `check` successor) with a high-water mark fallback. Construction of `ZiporaTrie` with DoubleArray strategy is now linear (random 20k keys reduced from 5.9 s to 66 ms, scaling ~2x per doubling up to 160k+ keys).
- **Criterion Benchmark Declarations**:
  Explicitly declared `harness = false` across all 30 benchmark targets in `Cargo.toml` so `cargo bench` correctly executes criterion runners instead of default libtest stubs.
- **Note on Commit `8511e20`**:
  Commit `8511e20` was labelled `[C8]` in its subject; it is tracked in `plan.md` as `[A1.8]` (pre-push finding).

### Fixed

- **Memory Management (`LockFreeMemoryPool` & `SecureMemoryPool`)**:
  - `LockFreeMemoryPool`: Fixed a critical heap corruption bug where fast bins carved blocks at request size but recycled them by size class, resulting in an 8-byte overrun into adjacent live allocations upon reuse.
  - `LockFreeMemoryPool`: Eliminated data race in Treiber stack pop where concurrent user writes overlapped with atomic free-list pointer reads; verified clean under ThreadSanitizer (`make tsan_pool`).
  - `SecureMemoryPool`: Fixed recycled-chunk zeroing (`zero_on_free`) and footer alignment padding (`2707e30`, `6ffcfdb`).
- **Blob Stores (`ZipOffsetBlobStore`, `NestLoudsTrieBlobStore`, `DictZip`)**:
  - `ZipOffsetBlobStore`: Fixed `get` dispatch for `checksum_level = 1` which previously fell through to uncompressed reads and returned raw zstd frames.
  - `NestLoudsTrieBlobStore`: Removed in-memory `pending_blobs` `HashMap` workaround; reads now serve directly from the sealed compressed store after `finalize()`.
  - `ZipOffsetBlobStore`: Fixed builder `finish()` which previously discarded records due to missing offset table serialization and a checksum algorithm mismatch (31-multiply hash vs CRC32C).
  - `DictZip`: Fixed entropy-layer decode (`b4a0848`).
  - `ReorderMap`: Rejects zero-length entries instead of corrupting offsets (`7494a6e`).
- **Radix Sort (`AdvancedRadixSort`)**:
  - Fixed out-of-bounds panic during LSD radix sort on 64-bit keys (`8511e20`, tracked as `[A1.8]`). The AVX2 digit counting kernel now performs native 64-bit vector shifts (`_mm256_srl_epi64` / `_mm256_and_si256`) instead of truncating keys to 32 bits, correctly handling shifts >= 32 and eliminating auxiliary heap vector allocations.
- **Tries (`ZiporaTrie` / `DoubleArrayTrie`)**:
  - `stats()` now accurately reports active states instead of counting empty free-list slots.
  - `shrink_to_fit()` now unlinks and truncates trailing free cells, lowering the high-water mark while preserving insertability.
  - Fixed `state_move` out-of-bounds access on freed states (`3c06c97`).
  - Fixed Patricia trie node recycling on removal to prevent node leaks (`a51cef3`).
- **Succinct Data Structures**:
  - Fixed Elias-Fano boundary handling for `next_geq(u64::MAX)`.
  - Fixed 32-bit overflow in `is_run_heavy` calculation for Clustered Elias-Fano (`76b5347`).
- **Containers**:
  - `FastVec`: Replaced `memcmp`-based `PartialEq` with element-wise comparisons to ensure correct IEEE 754 float semantics (`-0.0` vs `+0.0`, `NaN`) (`7f9f955`).
  - `FastVec`: Implemented `ExactSizeIterator` and `FusedIterator` for `IntoIter` (`9d69809`).
  - `ZiporaHashMap`: Enforced table resize at the configured load factor instead of 100% capacity (`bb0d937`).
  - `LruMap`: Resolved allocate-then-evict race condition under concurrency (`a3d2b1b`).
  - `SortedUintVec`: Fixed multi-word bitfield packing and unpacking for fields wider than 64 bits (`098eb6c`).
  - `ZipIntVec`: Resolved arithmetic overflow when `min == max` (`5b3e002`).
  - `UintVecMin0`: Fixed in-place re-layout on grow (`a949bdf`).
  - `SetOps`: Dedupes with the caller's comparator rather than default equality (`b1a9d1f`).
- **String & SIMD Search**:
  - Fixed SSE4.2 string search where `_SIDD_CMP_EQUAL_ORDERED` was mis-encoded as `_SIDD_CMP_EQUAL_EACH` (0x08 vs 0x0C), restoring full functionality to SSE4.2 `strchr` and `strstr` (`13bdb90`, `11d1f39`).
- **I/O & Variable-Length Integers**:
  - `var_int`: Rejects overflowing 10-byte encodings instead of wrapping (`7c86e6e`).
  - `VectoredIO` & `StreamBuffer`: Handled short reads and short writes correctly (`4f96392`, `42cdc89`).
- **Entropy & Compression**:
  - `FseEncoder`: Added validation for uncompressed size headers to prevent multi-gigabyte allocation denial-of-service from malformed input (`21c8e52`). Reject truncated trailing blocks with explicit error (`721c77a`).
  - `StreamVByte` / `GroupVarint`: Added input-bounded reservation size in raw decode to prevent allocation DoS (`d1fc85b`).
- **Concurrency & System**:
  - `instance_tls`: Unified duplicate global registries, ensuring thread-local IDs are recycled upon drop (`fce9dd2`).
  - `cpu_features`: Corrected XCR0 OS-support detection for AVX/AVX-512 features (`c3b1539`).
