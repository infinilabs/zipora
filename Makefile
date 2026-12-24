# Zipora Project Makefile
#
# Default features: simd, mmap, zstd, serde, lz4, async, avx512
# Optional: ffi, criterion
#
# Usage:
#   make             # Build and test (debug + release)
#   make sanity      # Quick build+test in 3 feature configs
#   make bench_all   # Run all benchmarks

.PHONY: all build build_debug build_release
.PHONY: test test_debug test_release test_simd_base64
.PHONY: bench bench_all bench_core bench_competitors bench_v52 bench_smoke bench_e2e_search bench_compare bench_avx512 bench_fsa bench_io bench_serialization
.PHONY: safety_tests miri_tests miri_full miri_pool miri_algorithms
.PHONY: miri_cspp miri_core miri_simd miri_string miri_io miri_thread miri_ffi miri_c12 miri_scalar miri_weak miri_sync
.PHONY: tsan_cspp tsan_pool tsan_concurrency
.PHONY: fuzz_seed fuzz_smoke fuzz_soak
.PHONY: format clippy doc
.PHONY: dev validate ci pre_commit release_prep publish sanity feature_matrix
.PHONY: unsafe_audit api_honesty index_audit unwrap_audit hygiene_audit perf_table
.PHONY: clean update outdated audit help

CARGO := cargo

# Miri target features and target dirs (S21-R4).
#
# Under Miri, is_x86_feature_detected! reports exactly the target features the
# crate was compiled with, so the build flags decide which SIMD kernels Miri
# executes. On x86_64 hosts every miri_* target therefore builds with the
# flags below. They are the rustflags of the maintainer's gitignored
# .cargo/config.toml, so a clean checkout gets the same Miri coverage as a
# checkout that has that file. MIRI_SCALAR=1 builds with no target flags
# instead, so the scalar fallbacks are Miri-checked too (see miri_scalar);
# SSE2 is part of the x86_64 baseline, so SSE2 kernels still run in that
# build. A RUSTFLAGS variable, even an empty one, overrides rustflags from any
# .cargo/config.toml, so neither build depends on that file. Each build has
# its own target dir, so switching between them does not force a full
# rebuild. Other hosts build both with no target flags.
#
# Neither build runs the SIMD arms of simd_dispatch!/simd_feature_check! (both
# macros compile them out under cfg(miri)), code selected through CpuFeatures
# (its detection returns all-false under cfg(miri)), or code behind a has_*()
# helper that returns false under cfg!(miri). AVX-512 kernels are excluded from
# MIRI_SIMD_RUSTFLAGS (haswell has none), except where a target adds a dedicated
# +avx512f Miri step (see miri_c12). The miri_cspp, miri_simd, miri_string,
# miri_io, miri_algorithms, and miri_c12 comments say which #[target_feature]
# kernels their suites run; the miri_core and miri_pool suites run none in
# either build.
ifeq ($(shell uname -m),x86_64)
MIRI_SIMD_RUSTFLAGS := -C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt
MIRI_AVX512_RUSTFLAGS := -C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt,+avx512f
endif
ifdef MIRI_SCALAR
MIRI_RUSTFLAGS :=
MIRI_TARGET_DIR := target/miri-scalar
else
MIRI_RUSTFLAGS := $(MIRI_SIMD_RUSTFLAGS)
MIRI_TARGET_DIR := target/miri-simd
endif
MIRI_ENV := RUSTFLAGS="$(MIRI_RUSTFLAGS)" CARGO_TARGET_DIR=$(MIRI_TARGET_DIR)
CARGO_MIRI := $(MIRI_ENV) cargo +nightly miri

# =============================================================================
# BUILD
# =============================================================================

all: build test

build: build_debug build_release

build_debug:
	$(CARGO) build

build_release:
	$(CARGO) build --release

# =============================================================================
# TEST
# =============================================================================

test: test_debug test_release

test_debug:
	$(CARGO) test --lib --bins --tests

test_release:
	$(CARGO) test --release --lib --bins --tests

test_simd_base64:
	$(CARGO) test --release --test simd_base64_tests -- --nocapture

# =============================================================================
# BENCHMARK
# =============================================================================
#
# Benchmark runner configuration (S37-R2 / S38-R4 / S39-R4 / Rule B3):
# - Reference host: `bindiego` (AMD EPYC 7B13, 64 logical cores across 4 Zen 3 CCDs)
# - Pinned CPU core: self-pinned (`pid = 0` only) via `select_primary_core` (default core 23
#   on interior CCD 2; override via `ZIPORA_BENCH_PIN_CORE`)
# - Compiler flags: `BENCH_RUSTFLAGS` pins `-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt`,
#   `-C codegen-units=1`, and `-C llvm-args=-align-loops=32` so unrelated code motion or CGU
#   re-partitioning does not shift tight-loop alignment or cross-CGU inlining.
# - Baselines under `benches/baselines/<host>/` are never auto-written by the gate;
#   pass `UPDATE_BASELINE=1` (which forwards `-- --save-baseline`) explicitly to record or refresh a baseline.
ifeq ($(shell uname -m),x86_64)
BENCH_RUSTFLAGS := -C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32
else
BENCH_RUSTFLAGS := -C target-cpu=native -C codegen-units=1 -C llvm-args=-align-loops=32
endif
BENCH_GIT_COMMIT = $$(c=$$(git rev-parse --short=7 HEAD 2>/dev/null || echo unknown); git diff --quiet HEAD -- src Cargo.toml Cargo.lock benches/core_bench.rs benches/competitor_bench.rs benches/e2e_search_bench.rs benches/common benches/competitors benches/v52_bench.rs benches/v52 2>/dev/null || c="$$c-dirty"; echo "$$c")

bench:
	RUSTFLAGS="$(BENCH_RUSTFLAGS)" $(CARGO) bench

bench_all:
	RUSTFLAGS="$(BENCH_RUSTFLAGS)" $(CARGO) bench --release

# Canonical Phase E core benchmark suite (plan.md §1.6 E1 + B3).
# Exact command:
#   RUSTFLAGS="-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32" \
#     cargo bench --locked --bench core_bench
#   python3 scripts/bench_compare.py --suite core_bench --confirm-retries 5
bench_core:
	RUSTFLAGS="$(BENCH_RUSTFLAGS)" ZIPORA_BENCH_GIT_COMMIT="$(BENCH_GIT_COMMIT)" $(CARGO) bench --locked --bench core_bench $(if $(UPDATE_BASELINE),-- --save-baseline,)
	python3 scripts/bench_compare.py --suite core_bench $(if $(UPDATE_BASELINE),,--confirm-retries 5)

# Canonical Phase E competitor benchmark matrix (plan.md §1.6 E2 + E3 + B3).
# Exact command:
#   RUSTFLAGS="-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32" \
#     cargo bench --locked --bench competitor_bench
#   python3 scripts/bench_compare.py --suite competitor_bench --confirm-retries 5
bench_competitors:
	RUSTFLAGS="$(BENCH_RUSTFLAGS)" ZIPORA_BENCH_GIT_COMMIT="$(BENCH_GIT_COMMIT)" $(CARGO) bench --locked --bench competitor_bench $(if $(UPDATE_BASELINE),-- --save-baseline,)
	python3 scripts/bench_compare.py --suite competitor_bench $(if $(UPDATE_BASELINE),,--confirm-retries 5)

bench_v52:
	RUSTFLAGS="$(BENCH_RUSTFLAGS)" ZIPORA_BENCH_GIT_COMMIT="$(BENCH_GIT_COMMIT)" $(CARGO) bench --locked --bench v52_bench $(if $(UPDATE_BASELINE),-- --save-baseline,)
	python3 scripts/bench_compare.py --suite v52_bench $(if $(UPDATE_BASELINE),,--confirm-retries 5)

# Fast smoke tier of the core benchmark suite (~2s, reduced dataset sizes).
bench_smoke:
	RUSTFLAGS="$(BENCH_RUSTFLAGS)" ZIPORA_BENCH_GIT_COMMIT="$(BENCH_GIT_COMMIT)" $(CARGO) bench --locked --bench core_bench -- --smoke

bench_compare:
	python3 scripts/bench_compare.py --suite core_bench --confirm-retries 5

# Systemic end-to-end search benchmark (plan.md §1.6 E1.1 / G15).
# Exact command:
#   RUSTFLAGS="-C target-cpu=haswell -C target-feature=+bmi2,+avx2,+popcnt -C codegen-units=1 -C llvm-args=-align-loops=32" \
#     cargo bench --locked --bench e2e_search_bench
#   python3 scripts/bench_compare.py --suite e2e_search --confirm-retries 3
bench_e2e_search:
	RUSTFLAGS="$(BENCH_RUSTFLAGS)" ZIPORA_BENCH_GIT_COMMIT="$(BENCH_GIT_COMMIT)" $(CARGO) bench --locked --bench e2e_search_bench $(if $(UPDATE_BASELINE),-- --save-baseline,)
	python3 scripts/bench_compare.py --suite e2e_search $(if $(UPDATE_BASELINE),,--confirm-retries 3)

bench_avx512:
	$(CARGO) bench --release --bench avx512_bench

bench_fsa:
	$(CARGO) bench --bench fsa_infrastructure_bench

bench_serialization:
	$(CARGO) bench --release --bench memory_performance --bench memory_pools_bench --bench adaptive_mmap_bench

bench_io:
	$(CARGO) test --release test_stream_performance_comparison -- --nocapture
	$(CARGO) test --release test_combined_stream_operations -- --nocapture
	$(CARGO) test --release test_stress_operations -- --nocapture
	$(CARGO) bench --release --bench memory_performance --bench memory_pools_bench --bench adaptive_mmap_bench

# =============================================================================
# SAFETY & MIRI
# =============================================================================

safety_tests:
	$(CARGO) test container_safety_tests -- --nocapture
	$(CARGO) test enhanced_memory_safety -- --nocapture

miri_tests:
	@if command -v rustup >/dev/null 2>&1; then \
		if ! rustup toolchain list | grep -q nightly; then \
			rustup install nightly; \
		fi; \
		if ! rustup component list --toolchain nightly | grep -q "miri.*installed"; then \
			rustup +nightly component add miri; \
		fi; \
		$(CARGO_MIRI) test enhanced_memory_safety --quiet || \
		$(CARGO_MIRI) test enhanced_memory_safety --verbose; \
	else \
		echo "Error: rustup not found"; \
		exit 1; \
	fi

# run_miri_tests.sh calls cargo itself; MIRI_ENV hands it the target flags
# and target dir.
miri_full:
	@if [ -x "./run_miri_tests.sh" ]; then \
		$(MIRI_ENV) ./run_miri_tests.sh full; \
	else \
		echo "Error: run_miri_tests.sh not found or not executable"; \
		exit 1; \
	fi

# ConcurrentCsppTrie multi-writer soundness campaign (plan.md Phase 4.3).
# Run periodically (CI is build-only by policy): Miri catches data races/UB
# at small scale; TSAN stresses the full contended tests. crossbeam_sanitize
# switches crossbeam-epoch to its sanitizer-friendly paths (its fence-based
# protocol otherwise triggers a known TSAN false positive in Local::drop).
# Tree Borrows: crossbeam-epoch's int-to-pointer casts (atomic.rs Pointable)
# are not Stacked-Borrows-compatible (violation in ITS internal.rs Local
# deref); the crate is fine under the newer Tree Borrows aliasing model.
# ignore-leaks: crossbeam-epoch's static global collector queue is never
# torn down at process exit (known upstream; their Miri CI does the same).
# CSPP trie & fast_search Miri suite (fsa::fast_search, fsa::cspp_trie, and
# fsa::cspp_trie_concurrent).
# `fsa::fast_search` runs baseline SSE2 `label_search16` in both builds (and
# `sse4_2_search_byte` in the default haswell build); `fsa::cspp_trie::tests`
# exercises AVX2 `bytes_eq_short` in the default build and SSE2 `bytes_eq_short`
# under MIRI_SCALAR=1 (skipping the 10k-key `test_cspp_trie_large_dataset`);
# `ConcurrentCsppTrie` runs baseline SSE2 `label_search16` in both builds.
miri_cspp:
	MIRIFLAGS="-Zmiri-tree-borrows" \
	$(CARGO_MIRI) test --lib fsa::fast_search -- --test-threads=1
	$(CARGO_MIRI) test --lib fsa::cspp_trie::tests -- --test-threads=1 --skip test_cspp_trie_large_dataset
	MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-ignore-leaks" \
	$(CARGO_MIRI) test --lib fsa::cspp_trie_concurrent -- --test-threads=1

# Token and version bookkeeping (fsa::version_sync, fsa::token) and
# ThreadLocalMemoryPool under Miri: the 5.0.1/5.0.2 fixes for the min_version
# race, cross-manager token caching and per-pool slab ownership. The first two
# run under the default flags. threadlocal_pool embeds a SecureMemoryPool, so it
# needs miri_cspp's flags (crossbeam-epoch: Tree Borrows, leak check off) plus
# -Zmiri-disable-isolation (SystemTime::now()). Three runs, about a minute each.
miri_sync:
	$(CARGO_MIRI) test --lib fsa::version_sync -- --test-threads=1
	$(CARGO_MIRI) test --lib fsa::token -- --test-threads=1
	MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-ignore-leaks -Zmiri-disable-isolation" \
	$(CARGO_MIRI) test --lib memory::threadlocal_pool -- --test-threads=1

tsan_cspp:
	CARGO_TARGET_DIR=target-tsan \
	RUSTFLAGS="-Zsanitizer=thread --cfg crossbeam_sanitize" \
	TSAN_OPTIONS="suppressions=$(CURDIR)/tsan.supp" \
	$(CARGO) +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu \
		--release --lib fsa::cspp_trie_concurrent

# LockFreeMemoryPool, FixedCapacityMemoryPool, and SecureMemoryPool TSAN stress (plan.md 6.3, S3, Task 3.3).
# Same recipe as tsan_cspp; drives all three pools' multi-threaded alloc/free stress
# tests under the thread sanitizer. Run periodically — CI is build-only by policy.
tsan_pool:
	CARGO_TARGET_DIR=target-tsan \
	RUSTFLAGS="-Zsanitizer=thread --cfg crossbeam_sanitize" \
	TSAN_OPTIONS="suppressions=$(CURDIR)/tsan.supp" \
	$(CARGO) +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu \
		--release --lib memory::lockfree
	CARGO_TARGET_DIR=target-tsan \
	RUSTFLAGS="-Zsanitizer=thread --cfg crossbeam_sanitize" \
	TSAN_OPTIONS="suppressions=$(CURDIR)/tsan.supp" \
	$(CARGO) +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu \
		--release --lib memory::fixed_capacity_pool
	CARGO_TARGET_DIR=target-tsan \
	RUSTFLAGS="-Zsanitizer=thread --cfg crossbeam_sanitize" \
	TSAN_OPTIONS="suppressions=$(CURDIR)/tsan.supp" \
	$(CARGO) +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu \
		--release --lib memory::secure_pool

# Thread and concurrency TSAN stress (plan.md C10). Runs src/thread and
# src/concurrency (atomic_ext, linux_futex, instance_tls, work_stealing,
# fiber_pool, parallel_trie, pipeline) under the thread sanitizer.
tsan_concurrency:
	CARGO_TARGET_DIR=target-tsan \
	RUSTFLAGS="-Zsanitizer=thread --cfg crossbeam_sanitize" \
	TSAN_OPTIONS="suppressions=$(CURDIR)/tsan.supp" \
	$(CARGO) +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu \
		--release --lib thread::
	CARGO_TARGET_DIR=target-tsan \
	RUSTFLAGS="-Zsanitizer=thread --cfg crossbeam_sanitize" \
	TSAN_OPTIONS="suppressions=$(CURDIR)/tsan.supp" \
	$(CARGO) +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu \
		--release --lib concurrency::

# Periodic Miri job (plan.md 6.2). CI is build-only by policy, so this is
# the manual/weekly equivalent: unsafe-heavy container + hash-map cores
# under Miri (uint_vec tail reads, hash-map probe/migration, circular queue).
miri_core:
	$(CARGO_MIRI) test --lib containers::uint_vec_min0
	$(CARGO_MIRI) test --lib hash_map::zipora_hash_map
	$(CARGO_MIRI) test --lib containers::specialized::circular_queue
	$(CARGO_MIRI) test --lib containers::fast_vec

# Memory-pool allocators under Miri (plan.md C3 / D8). These modules are the
# crate's largest unsafe surface and their defects are layout and provenance
# bugs that no assertion in the default suite can see: C3.1 (a block header
# written past the end of the arena) and C3.2 (dealloc with an alignment the
# allocation never had) were both found this way.
#
# The two UB-by-design tests that used to sit #[ignore]d in
# tests/security_memory_pool.rs are NOT here: they demonstrate use after
# return to the pool, and a pool does not hand recycled memory back to the
# system, so there is no dead allocation for Miri to flag. They are deleted;
# see the header of tests/memory_pool_contract.rs.
#
# `memory::cache` needs -Zmiri-disable-isolation: detect_numa_nodes() reads
# /sys/devices/system/node, and Miri's isolation blocks `open`.
# `memory::secure_pool` needs -Zmiri-disable-isolation (SystemTime::now() in
# SecureChunk::new) plus -Zmiri-tree-borrows -Zmiri-ignore-leaks (crossbeam-epoch).
#
# The eight lines are eight separate Miri runs and the whole target takes the
# better part of an hour. make stops at the first failing line, so a failure in
# an early suite means the later ones did not run at all -- read the output for
# eight `test result:` lines before calling the target green.
miri_pool:
	$(CARGO_MIRI) test --lib memory::fixed_capacity_pool
	$(CARGO_MIRI) test --lib memory::five_level_pool
	$(CARGO_MIRI) test --lib memory::lockfree_pool -- --test-threads=1
	$(CARGO_MIRI) test --lib memory::bump
	MIRIFLAGS="-Zmiri-disable-isolation" $(CARGO_MIRI) test --lib memory::cache -- --test-threads=1
	$(CARGO_MIRI) test --lib memory::simd_ops
	$(CARGO_MIRI) test --lib memory::prefetch
	MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-tree-borrows -Zmiri-ignore-leaks" $(CARGO_MIRI) test --lib memory::secure_pool -- --test-threads=1

# SIMD-adjacent modules under Miri. `bit_ops.rs` (`has_popcnt()`),
# `simd_search.rs` (`has_avx2()`/`has_sse2()`), and
# `StreamVByte::resolve_decode_into()` return their scalar tiers under
# `cfg!(miri)`, while `StreamVByte::{encode_deltas,encode_raw,decode_deltas}`
# and `GroupVarint::{encode_deltas,decode_deltas}` dispatch via
# `is_x86_feature_detected!("ssse3")` (exercising their SSSE3 kernels under
# Miri on x86_64), and `simd_bitpack` tests scalar, SSE2, and AVX2 kernels
# directly across all 33 bit widths.
miri_simd:
	$(CARGO_MIRI) test --lib algorithms::bit_ops
	$(CARGO_MIRI) test --lib compression::stream_vbyte
	$(CARGO_MIRI) test --lib compression::simd_bitpack
	$(CARGO_MIRI) test --lib algorithms::simd_search

# src/algorithms under Miri (plan.md S20-R10, S21-R4). Two Miri runs, and make
# stops at the first failing one: read the output for two `test result:` lines
# before calling the target green. Tests with large inputs run smaller under
# cfg(miri).
#
# Run 1, Stacked Borrows with the leak check on: every algorithms:: test except
# the MIRI_RADIX_CROSSBEAM tests. -Zmiri-disable-isolation: the external_sort
# tests write their runs to a temp directory named after SystemTime::now(), and
# isolation blocks both the clock (the first error is clock_gettime with
# REALTIME) and the file system.
#
# Run 2, Tree Borrows: the MIRI_RADIX_CROSSBEAM tests, selected by exact name.
# Nine of them drop a SecureMemoryPool (AdvancedRadixSort's default config owns
# one, and its Drop pins an epoch) and four run a rayon pool. Under Stacked
# Borrows each stops inside crossbeam-epoch (internal.rs, Local::element_of),
# the violation miri_cspp also avoids with Tree Borrows. Under Tree Borrows
# each passes and then fails Miri's leak check. Every leaked allocation is made
# inside crossbeam-epoch and belongs to its static global collector, which is
# never dropped: each thread's Local, and the nodes of the collector's bag
# queue (its first node, and one per sealed bag that an exiting thread hands
# over). So -Zmiri-ignore-leaks turns the leak check off for these 13 tests
# only. The `integer-to-pointer cast` warnings point into crossbeam-epoch's
# atomic.rs. A new radix_sort test that drops a SecureMemoryPool or runs a
# rayon pool stops in run 1 with that Stacked Borrows violation: add it to
# MIRI_RADIX_CROSSBEAM.
#
# The default build runs the three AVX2 kernels in simd_merge and the SSE4.1
# kernels in simd_set_intersect and simd_set_union in run 1, and
# count_digits_avx2_bmi2 (radix_sort/advanced.rs) in run 2, so that one is
# checked under Tree Borrows only. MIRI_SCALAR=1 runs their scalar code. The
# simd_search and bit_ops kernels take their scalar code in both builds (see
# miri_simd).
#
# Measured (S21-R4, AMD EPYC 7B13, clean checkout, busy shared host): real
# 21m34s including the build. Run 1: 284 passed, 2 ignored, finished in
# 808 s. Run 2: 13 passed; its "finished in 166s" is Miri's virtual clock,
# because run 2 keeps isolation on. MIRI_SCALAR=1: run 1 finished in 686 s,
# run 2 passed 13.
MIRI_RADIX_CROSSBEAM := \
	test_advanced_algorithm_trait \
	test_advanced_radix_sort_forced_strategy \
	test_advanced_radix_sort_parallel \
	test_advanced_radix_sort_strings \
	test_advanced_radix_sort_u32_large \
	test_advanced_radix_sort_u32_simple \
	test_advanced_radix_sort_u64 \
	test_advanced_radix_sort_u64_random_simd \
	test_memory_pool_integration \
	test_phase_times_tracking \
	test_s20_r3_parallel_merge_tree_stable_and_matches_std \
	test_s20_r3b_radix_sort_parallel_path_and_used_parallel \
	test_s21_r1_advanced_radix_sort_reports_the_path_that_ran
miri_algorithms:
	MIRIFLAGS="-Zmiri-disable-isolation" \
	$(CARGO_MIRI) test --lib algorithms:: -- --test-threads=1 \
		$(foreach t,$(MIRI_RADIX_CROSSBEAM),--skip algorithms::radix_sort::tests::$(t))
	MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-ignore-leaks" \
	$(CARGO_MIRI) test --lib -- --test-threads=1 --exact \
		$(foreach t,$(MIRI_RADIX_CROSSBEAM),algorithms::radix_sort::tests::$(t))

# src/string under Miri (S21-R2, S21-R4). One run with the default MIRIFLAGS:
# Stacked Borrows, with isolation and the leak check on. The default build runs
# eleven #[target_feature] kernels: hash_avx2 and hash_sse2 (fast_str.rs), and
# the SSE4.2 and AVX2 strchr/strstr/multi-search/strcmp kernels
# (simd_search.rs). MIRI_SCALAR=1 runs only hash_sse2. Neither build runs the
# bmi2_string_ops kernels or unicode.rs's is_ascii_simd: both are selected
# through CpuFeatures.
miri_string:
	$(CARGO_MIRI) test --lib string:: -- --test-threads=1

# src/io and src/memory/mmap_vec under Miri (S22-R7). Two runs, both with
# Stacked Borrows, the leak check on, and -Zmiri-disable-isolation (data_output,
# range_stream, mmap's BufferedIO tests, and mmap_vec's
# test_c9_f9_create_rejects_read_only_config create temporary files; tests that
# reach OS mmap/mprotect are marked #[cfg_attr(miri, ignore = ...)] or
# #[cfg(not(miri))]). In the default build, the direct sse42_* tests in
# io::simd_memory::search run sse42_strchr_impl, sse42_strstr_impl,
# sse42_multi_search_impl and sse42_strcmp_impl, and the direct kernel test in
# io::simd_validation::checksum runs crc32c_sse42; MIRI_SCALAR=1 runs their
# scalar fallbacks instead.
miri_io:
	MIRIFLAGS="-Zmiri-disable-isolation" $(CARGO_MIRI) test --lib io:: -- --test-threads=1
	MIRIFLAGS="-Zmiri-disable-isolation" $(CARGO_MIRI) test --lib memory::mmap_vec:: -- --test-threads=1

# src/thread under Miri (plan.md C10). Checks atomic_ext (AsAtomic, lock-free
# RMW helpers), linux_futex (FutexMutex, FutexCondvar, FutexRwLock via Miri's
# emulated SYS_futex), and instance_tls (InstanceTls, TlsPool, lifecycle/drop
# cleanup). Inline x86_64 assembly is skipped under cfg(miri).
miri_thread:
	$(CARGO_MIRI) test --lib thread:: -- --test-threads=1

# src/ffi under Miri (plan.md C11). Checks all 30 FFI unit tests under Stacked
# Borrows with leak checking enabled (null, misaligned, overflow length,
# embedded-NUL error strings, re-entrant callback unregistration, CResult mapping,
# CBuffer/CString lifecycle, FastVec/MemoryPool/BlobStore/SuffixArray/RadixSort).
miri_ffi:
	$(CARGO_MIRI) test --lib --features ffi ffi:: -- --test-threads=1

# Stage 13 (plan.md C12) subsystems under Miri: system:: (excluding process::,
# which spawns OS subprocesses), simd::, scoring::, config::, cache::,
# statistics::, and the C12.1 IntVec width-validation test.
# In scoring::, public entry points call has_avx2()/has_avx512f() which return
# false under cfg!(miri), so batch_score() exercises its scalar fallback while
# batch_score_with_prefetch() exercises its x86_64 baseline SSE2 path (inline
# SSE2 for 2<=n<8 and batch_score_with_prefetch_sse2_raw for n>=8) in both
# builds (scalar fallback when compiled without feature="simd"). Direct kernel
# tests in scoring::bm25::tests execute batch_score_with_prefetch_scalar and
# batch_score_with_prefetch_sse2 in both builds, batch_score_avx2 and
# batch_score_with_prefetch_avx2 under MIRI_SIMD_RUSTFLAGS, and the extra
# +avx512f step below executes batch_score_with_prefetch_avx512 (skipped under
# MIRI_SCALAR=1; batch_score_avx512 uses _mm512_i32gather_ps which Miri does
# not implement).
# -Zmiri-disable-isolation is enabled because cache::simple_tests and
# config::tests write temporary files and read environment variables.
miri_c12:
	MIRIFLAGS="-Zmiri-disable-isolation" \
	$(CARGO_MIRI) test --lib -- --test-threads=1 \
		--skip system::process:: \
		--skip succinct:: \
		system:: simd:: scoring:: \
		config::memory:: config::nest_louds_trie:: config::tests:: \
		cache::buffer:: cache::simple_tests:: \
		statistics:: \
		containers::specialized::int_vec::tests::test_c12_1_int_vec_from_slice_returns_err_instead_of_aborting_on_invalid_element_width
ifneq ($(MIRI_AVX512_RUSTFLAGS),)
ifndef MIRI_SCALAR
	RUSTFLAGS="$(MIRI_AVX512_RUSTFLAGS)" CARGO_TARGET_DIR=target/miri-avx512 \
	$(CARGO) +nightly miri test --lib -- --test-threads=1 \
		scoring::bm25::tests::test_t37_r1_prefetch_simd_kernels_bit_identical
endif
endif

# The suites whose #[target_feature] kernels differ between the two builds,
# rebuilt with no target features (MIRI_SCALAR=1, target/miri-scalar), so the
# scalar code those kernels replace is Miri-checked too. miri_core and
# miri_pool run no #[target_feature] kernel in either build, while miri_simd
# exercises SSSE3 in stream_vbyte and AVX2/SSE2/scalar directly in
# simd_bitpack within a single build, so they are not repeated. Which kernels
# miri_tests and miri_full run in each build has not been fully measured.
miri_scalar:
	$(MAKE) --no-print-directory MIRI_SCALAR=1 miri_cspp miri_string miri_io miri_algorithms miri_c12

# Weak-memory correctness and AArch64 compilation gate (plan.md B2.2 / S52-R3):
# - Miri weak-memory / preemption / many-seeds stress on LockFreeMemoryPool (seeds 0..64),
#   ConcurrentCsppTrie, WorkStealingQueue concurrent owner+thief steal (seeds 0..16), and Pipeline.
# - AArch64 (`aarch64-unknown-linux-gnu`) clippy check with `-D warnings`
#   (compiled only; never executed on ARM hardware or QEMU).
miri_weak:
	@echo "=== B2.2: LockFreeMemoryPool weak-memory store-buffering & magazine steal stress (0..64 seeds) ==="
	MIRIFLAGS="-Zmiri-many-seeds=0..64" \
	$(CARGO_MIRI) test --lib -- --test-threads=1 --exact \
		memory::lockfree_pool::tests::test_s49_r2_owner_pop_vs_steal_no_duplicate_blocks \
		memory::lockfree_pool::tests::test_s50_r1_push_vs_drain_store_buffering_no_lost_blocks
	$(CARGO_MIRI) test --lib -- --test-threads=1 --exact \
		memory::lockfree_pool::tests::test_s50_r1_push_does_not_overwrite_undrained_slots
	@echo "=== B2.2: ConcurrentCsppTrie weak-memory contended CAS & split stress ==="
	MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-ignore-leaks -Zmiri-many-seeds=0..4" \
	$(CARGO_MIRI) test --lib -- --test-threads=1 --exact \
		fsa::cspp_trie_concurrent::tests::test_contended_root_fastnode_cas \
		fsa::cspp_trie_concurrent::tests::test_concurrent_trie_multithreaded
	@echo "=== B2.2: WorkStealingQueue concurrent owner/thief steal & Pipeline weak-memory stress ==="
	MIRIFLAGS="-Zmiri-many-seeds=0..16" \
	$(CARGO_MIRI) test --lib -- --test-threads=1 --exact \
		concurrency::work_stealing::tests::test_s52_r3_concurrent_owner_push_pop_and_thief_steal_weak_memory
	MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-many-seeds=0..4" \
	$(CARGO_MIRI) test --lib -- --test-threads=1 --exact \
		concurrency::work_stealing::tests::test_c10_ws1_balanced_tasks_are_popped_by_owner_and_single_worker_executor \
		concurrency::work_stealing::tests::test_c10_ws5_steal_takes_single_queued_stealable_task \
		concurrency::pipeline::tests::test_s25_r7_multithreaded_execute_stream_payload_writes_and_concurrent_stage_stats
	@echo "=== B2.2: AArch64 (aarch64-unknown-linux-gnu) clippy gate (compiled only; never executed) ==="
	RUSTFLAGS="" $(CARGO) +stable clippy --locked --target aarch64-unknown-linux-gnu \
		--no-default-features --features simd,mmap,serde,lz4,async,ffi,avx512 --lib -- -D warnings

# =============================================================================
# FUZZING (plan.md 6.1 / B2.1) — requires: cargo install cargo-fuzz; nightly toolchain
# =============================================================================

FUZZ_TARGETS = fuzz_zip_offset_load fuzz_simple_zip_build fuzz_mixed_len_build \
	fuzz_huffman_decode fuzz_rans_decode fuzz_fse_decompress \
	fuzz_double_array_trie fuzz_uint_vec \
	fuzz_hybrid_posting_list fuzz_double_array_trie_map fuzz_blob_store_roundtrip \
	fuzz_huffman4x_decode fuzz_tans_decode fuzz_minimal_dawg

# 1 GiB, not the libFuzzer default of 2 GiB and not the 4 GiB this used to
# pass: a decoder that turns a few bytes of input into a multi-gigabyte
# allocation is the bug we want reported, and a limit at or above the output
# ceiling of the format hides exactly that class. The FSE decoder could be
# driven to a 4 GiB allocation from 26 bytes of input and fuzzing never
# flagged it.
FUZZ_RSS_LIMIT_MB = 1024

# Deterministic seed corpus generator (plan.md B2.1): writes one minimal valid
# artifact per fuzz target from the real encoders into fuzz/corpus/<target>/seed_0001.bin.
fuzz_seed:
	ZIPORA_WRITE_FUZZ_SEEDS=1 $(CARGO) test --locked --test format_spec_golden_tests \
		test_b2_1_fuzz_seed_corpora_and_structure_aware_targets -- --exact --nocapture

# Quick smoke: 60s per target, sequential.
fuzz_smoke: fuzz_seed
	@for t in $(FUZZ_TARGETS); do \
		echo "=== $$t (60s) ==="; \
		cargo +nightly fuzz run $$t fuzz/corpus/$$t -- -max_total_time=60 -rss_limit_mb=$(FUZZ_RSS_LIMIT_MB) -malloc_limit_mb=$(FUZZ_RSS_LIMIT_MB) -print_final_stats=1 || exit 1; \
	done

# Soak: 1 hour per target, all in parallel (needs ~8 cores).
# Uses /tmp/zipora_fuzz_soak/corpus/<target> as the writable corpus directory so
# the committed fuzz/corpus/<target>/seed_0001.bin seeds stay clean, collects
# every background PID, and exits non-zero if any job fails (S52-R2).
fuzz_soak: fuzz_seed
	@cargo +nightly fuzz build || exit 1; rm -rf /tmp/zipora_fuzz_soak || exit 1; pids=""; fail=0; \
	for t in $(FUZZ_TARGETS); do \
		mkdir -p /tmp/zipora_fuzz_soak/corpus/$$t /tmp/zipora_fuzz_soak/logs; \
		cargo +nightly fuzz run $$t /tmp/zipora_fuzz_soak/corpus/$$t fuzz/corpus/$$t \
			-- -max_total_time=3600 -rss_limit_mb=$(FUZZ_RSS_LIMIT_MB) -malloc_limit_mb=$(FUZZ_RSS_LIMIT_MB) -print_final_stats=1 \
			> /tmp/zipora_fuzz_soak/logs/$$t.log 2>&1 & \
		pids="$$pids $$!"; \
	done; \
	for p in $$pids; do wait $$p || fail=1; done; \
	exit $$fail

# =============================================================================
# CODE QUALITY
# =============================================================================

format:
	$(CARGO) fmt --all

clippy:
	$(CARGO) clippy --all-targets -- -D warnings

doc:
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --locked --no-deps --all-features
	python3 scripts/doc_tests.py

# =============================================================================
# WORKFLOWS
# =============================================================================

dev: format clippy build test safety_tests

validate: dev doc

ci: format clippy build test safety_tests

pre_commit: format clippy test_debug safety_tests

# Authoritative pre-publish release gate (Rule F4 / plan.md §1.7):
# `make release_prep` is the only path to `cargo publish`. It runs `sanity`,
# B4 `feature_matrix`, B5 `audit`, B2.2 `miri_weak`, A3's adversarial set
# (`miri_core`, `miri_simd`, `miri_cspp`, `miri_sync`, `tsan_cspp`, `tsan_pool`, `fuzz_smoke`),
# AArch64 check, `memory::secure_pool` under Miri, and optional `fuzz_soak`
# (`ZIPORA_RELEASE_FUZZ_SOAK=1` for releases touching decoders), followed by
# `cargo publish --dry-run --locked`.
release_prep: sanity feature_matrix audit miri_core miri_simd miri_cspp miri_sync miri_weak tsan_cspp tsan_pool fuzz_smoke
	@if command -v aarch64-linux-gnu-gcc >/dev/null 2>&1; then \
		RUSTFLAGS="" $(CARGO) check --locked --target aarch64-unknown-linux-gnu --all-features; \
	else \
		RUSTFLAGS="" $(CARGO) check --locked --target aarch64-unknown-linux-gnu --no-default-features --features simd,mmap,serde,lz4,async,ffi,avx512 --lib; \
	fi
	MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-ignore-leaks -Zmiri-disable-isolation" \
		$(CARGO_MIRI) test --lib memory::secure_pool -- --test-threads=1
	@if [ "$${ZIPORA_RELEASE_FUZZ_SOAK:-0}" = "1" ]; then $(MAKE) fuzz_soak; fi
	$(CARGO) publish --dry-run --locked

publish: release_prep
	$(CARGO) publish --locked

unsafe_audit:
	python3 scripts/unsafe_audit.py

api_honesty:
	python3 scripts/api_honesty.py

index_audit:
	python3 scripts/index_audit.py

unwrap_audit:
	python3 scripts/unwrap_audit.py

hygiene_audit:
	python3 scripts/hygiene_audit.py

perf_table:
	python3 scripts/perf_table.py --check

# Feature-matrix and MSRV 1.95 gate (Rule B4):
# - --no-default-features (clippy --lib --bins --tests + unit tests)
# - each of simd, mmap, zstd, lz4, serde, async, ffi, avx512 alone
# - --all-features
# - cargo +1.95 check --locked --all-features
FEATURE_MATRIX_SINGLE := simd mmap zstd lz4 serde async ffi avx512
feature_matrix:
	@echo "=== B4: --no-default-features clippy (--lib --bins --tests) ==="
	$(CARGO) clippy --locked --lib --bins --tests --no-default-features -- -D warnings
	@echo "=== B4: --no-default-features unit tests (--lib) ==="
	$(CARGO) test --locked --no-default-features --lib
	@for f in $(FEATURE_MATRIX_SINGLE); do \
		echo "=== B4: single feature --no-default-features --features $$f ==="; \
		$(CARGO) clippy --locked --lib --bins --tests --no-default-features --features $$f -- -D warnings || exit 1; \
		$(CARGO) test --locked --no-default-features --features $$f --lib || exit 1; \
	done
	@echo "=== B4: --all-features clippy ==="
	$(CARGO) clippy --locked --all-targets --all-features -- -D warnings
	@echo "=== B4: MSRV 1.95 check (--all-features) ==="
	$(CARGO) +1.95 check --locked --all-features

# Sanity check: clippy gate + audits + tests + drift guard (Rule B8)
# Every cargo command uses --locked: the gate runs against the committed
# Cargo.lock and fails if Cargo.toml no longer matches it, instead of
# re-resolving dependencies.
sanity:
	@echo "=== Clippy (all targets, all features, deny warnings) ==="
	$(CARGO) clippy --locked --all-targets --all-features -- -D warnings
	@echo "=== Unsafe Code Audit (B7) ==="
	python3 scripts/unsafe_audit.py
	@echo "=== API Honesty Audit (D1) ==="
	python3 scripts/api_honesty.py
	@echo "=== Decoder Indexing Safety Audit (D10.1) ==="
	python3 scripts/index_audit.py
	@echo "=== Production Unwrap Audit (Rule D10 / S2-R1) ==="
	python3 scripts/unwrap_audit.py
	@echo "=== Phase D Hygiene Audit (Rules D6 / D7 / D11) ==="
	python3 scripts/hygiene_audit.py
	@echo "=== Performance Table & README Claims Audit (Rules E7 / F2 / G7) ==="
	python3 scripts/perf_table.py --check
	@echo "=== No default features (guard feature-gated cfg attrs) ==="
	$(CARGO) clippy --locked --lib --bins --tests --no-default-features -- -D warnings
	@echo "=== Docs gate (Rule B6: RUSTDOCFLAGS=-D warnings) ==="
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --locked --no-deps --all-features
	@mkdir -p target/sanity
	@echo "=== Tests: debug (--all-features --tests) ==="
	$(CARGO) test --locked --all-features --tests 2>&1 | tee target/sanity/debug_tests.log
	@echo "=== Tests: release lib (--all-features --release) ==="
	$(CARGO) test --locked --release --lib --all-features 2>&1 | tee target/sanity/release_lib.log
	@echo "=== Tests: doctests (--doc) ==="
	$(CARGO) test --locked --doc 2>&1 | tee target/sanity/doctests.log
	@echo "=== Tests: markdown doctests (README & docs/*.md) ==="
	python3 scripts/doc_tests.py
	@echo "=== Test counts and drift guard (B8) ==="
	python3 scripts/check_gate_drift.py target/sanity
	@echo "=== Sanity: PASS ==="


# =============================================================================
# MAINTENANCE
# =============================================================================

clean:
	$(CARGO) clean
	@rm -f bench_results.txt benchmark_output.txt benchmark_results.txt
	@rm -f benchmark_summary.txt final_bench_results.txt cpp_impl_bench_results.txt
	@rm -f *_bench_results.txt *_benchmark_*.txt
	@rm -rf target/criterion

# Cargo.lock is committed, so dependency versions change only in a commit.
# Refresh policy: monthly and before each release, run `make update`, then
# `make sanity` (which uses --locked, so it tests the new lock), and commit
# Cargo.lock on its own, with the sanity result in the message. Between
# refreshes, the CI job latest_deps builds and tests without the lock.
update:
	$(CARGO) update

outdated:
	@if command -v cargo-outdated >/dev/null 2>&1; then \
		$(CARGO) outdated; \
	else \
		echo "Install: cargo install cargo-outdated"; \
	fi

# Supply-chain audit gate (Rule B5): cargo audit + cargo deny check.
audit:
	$(CARGO) audit
	$(CARGO) deny check

# =============================================================================
# HELP
# =============================================================================

help:
	@echo "Zipora Makefile"
	@echo ""
	@echo "  all              Build and test (debug + release)"
	@echo "  build            Build debug + release"
	@echo "  test             Test debug + release"
	@echo "  sanity           Clippy gate + 3 feature configs x debug+release"
	@echo ""
	@echo "  bench            Run all benchmarks"
	@echo "  bench_all        Run all benchmarks (release)"
	@echo "  bench_avx512     Run AVX-512 benchmarks only"
	@echo ""
	@echo "  safety_tests     Container safety tests"
	@echo "  miri_tests       Miri memory safety (needs nightly)"
	@echo "  miri_full        Miri via run_miri_tests.sh full"
	@echo "  miri_core        Miri on the container and hash-map cores"
	@echo "  miri_cspp        Miri on ConcurrentCsppTrie (races/UB, small scale)"
	@echo "  miri_pool        Miri on the memory pools (layout/provenance UB)"
	@echo "  miri_simd        Miri on bit_ops, stream_vbyte, simd_bitpack, simd_search"
	@echo "  miri_string      Miri on src/string"
	@echo "  miri_algorithms  Miri on src/algorithms (Tree Borrows for 13 radix tests)"
	@echo "  miri_scalar      miri_cspp/string/algorithms with no target features"
	@echo "                   (miri_* build with haswell features on x86_64)"
	@echo "  tsan_cspp        TSAN stress on ConcurrentCsppTrie (needs nightly + rust-src)"
	@echo ""
	@echo "  format           rustfmt"
	@echo "  clippy           Clippy lints"
	@echo "  doc              Generate docs"
	@echo ""
	@echo "  dev              format + clippy + build + test + safety"
	@echo "  ci               Same as dev"
	@echo "  release_prep     Full release pipeline"
	@echo "  clean            Remove build artifacts"
	@echo ""
	@echo "Features: simd mmap zstd serde lz4 async avx512 (default)"
	@echo "Optional: ffi criterion"
