//! Shared competitor configurations, report schema, and same-run comparison helpers.

#![allow(dead_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::harness::{BenchRecord, HostMetadata};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompetitorConfigMeta {
    pub crate_name: String,
    pub version: String,
    pub features: Vec<String>,
    pub api_used: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SameRunComparison {
    pub category: String,
    pub operation: String,
    pub zipora_bench: String,
    pub zipora_variant: String,
    pub competitor_bench: String,
    pub competitor_name: String,
    pub primary_unit: String,
    pub zipora_primary_min: f64,
    pub competitor_primary_min: f64,
    pub primary_speedup_ratio: f64,
    pub primary_delta_pct: f64,
    pub secondary_metric: String,
    pub zipora_secondary: f64,
    pub competitor_secondary: f64,
    pub secondary_delta_pct: f64,
    pub e3_verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompetitorBenchReport {
    pub suite: String,
    pub tier: String,
    pub seed: u64,
    pub entropy_block_source: String,
    pub host_metadata: HostMetadata,
    pub competitor_configs: BTreeMap<String, CompetitorConfigMeta>,
    pub dataset_sizes: BTreeMap<String, u64>,
    pub space_metrics: BTreeMap<String, f64>,
    pub same_run_comparisons: Vec<SameRunComparison>,
    pub benchmarks: Vec<BenchRecord>,
}

type CompetitorSpec = (
    &'static str,
    &'static str,
    &'static str,
    &'static [&'static str],
    &'static str,
    &'static str,
);

const COMPETITOR_SPECS: &[CompetitorSpec] = &[
    (
        "sucds",
        "sucds",
        "0.10.0",
        &["std", "intrinsics"],
        "bit_vectors::Rank9Sel::new(bv).select1_hints().select0_hints() & mii_sequences::EliasFanoBuilder::build().enable_rank()",
        "Broadword bit operations accelerated via hardware intrinsics feature",
    ),
    (
        "vers-vecs",
        "vers-vecs",
        "1.10.2",
        &["simd"],
        "RsVec::from_bit_vec(BitVec::from_vec) & EliasFanoVec::from_slice",
        "Hardware POPCNT/PDEP/TZCNT + SIMD feature enabled",
    ),
    (
        "bitm",
        "bitm",
        "0.5.2",
        &[],
        "RankSelect101111::<CombinedSampling, CombinedSampling>::build(Box<[u64]>)",
        "3-level interleaved rank index (3.125% rank overhead + CombinedSampling select)",
    ),
    (
        "fst",
        "fst",
        "0.4.7",
        &["default"],
        "fst::Set::from_iter(sorted_keys) & Set::contains(&[u8])",
        "Finite-state transducer minimal acyclic deterministic automaton over sorted keys",
    ),
    (
        "qp-trie",
        "qp-trie",
        "0.8.2",
        &["default"],
        "qp_trie::Trie::<&[u8], ()>::insert & Trie::contains_key(&[u8])",
        "Quad-bit popcount patricia trie borrowing key slices (&[u8]); bytes/key includes node heap + key backing bytes",
    ),
    (
        "radix_trie",
        "radix_trie",
        "0.3.1",
        &[],
        "radix_trie::Trie::<&[u8], ()>::insert & Trie::get(&[u8])",
        "16-way nibble-compressed radix tree with boxed child pointers and Nibblet vectors; bytes/key includes node heap + key backing bytes",
    ),
    (
        "hashbrown+ahash",
        "hashbrown",
        "0.16.1",
        &["inline-more", "raw-entry", "equivalent"],
        "hashbrown::HashMap::<K, u64, ahash::RandomState>::with_capacity_and_hasher & insert / get",
        "Google SwissTable (AVX2 16-way control byte group probing) with ahash v0.8.16",
    ),
    (
        "std::collections::HashMap",
        "std",
        "1.100.1",
        &["SipHash13"],
        "std::collections::HashMap::<K, u64>::with_capacity & insert / get",
        "Standard library SwissTable (hashbrown backend) with default SipHash-1-3 RandomState",
    ),
    (
        "mimalloc",
        "mimalloc",
        "0.1.52",
        &[],
        "<mimalloc::MiMalloc as GlobalAlloc>::alloc / dealloc",
        "Microsoft mimalloc thread-local free-list allocator invoked directly via GlobalAlloc",
    ),
    (
        "tikv-jemallocator",
        "tikv-jemallocator",
        "0.6.1",
        &["default"],
        "<tikv_jemallocator::Jemalloc as GlobalAlloc>::alloc / dealloc",
        "jemalloc thread-cached arena allocator invoked directly via GlobalAlloc",
    ),
    (
        "std::alloc::System",
        "std",
        "1.100.1",
        &["glibc_ptmalloc"],
        "<std::alloc::System as GlobalAlloc>::alloc / dealloc",
        "OS system allocator (glibc ptmalloc2 with per-thread tcache)",
    ),
    (
        "zstd",
        "zstd",
        "0.14.5",
        &["default"],
        "zstd::bulk::Compressor::new(level).compress(&[u8]) & zstd::bulk::Decompressor::new().decompress(&[u8], capacity)",
        "Whole-block LZ77 + FSE + 4-stream Huffman compressor at levels 1 and 3 with reused ZSTD_CCtx / ZSTD_DCtx (not an order-0 coder; raw huff0/FSE stages are benchmarked separately under zstd_huf0 and zstd_fse)",
    ),
    (
        "zstd_huf0",
        "zstd-sys",
        "2.2.0+zstd.1.6.0",
        &["bmi2"],
        "HUF_compress4X_repeat & HUF_decompress4X_hufOnly_wksp (HUF_flags_bmi2 = 1)",
        "Raw libzstd huff0 4-stream Order-0 Huffman entropy stage (table build + header + 4X stream encode/decode, no LZ77)",
    ),
    (
        "zstd_fse",
        "zstd-sys",
        "2.2.0+zstd.1.6.0",
        &["bmi2"],
        "HIST_count_wksp + FSE_normalizeCount + FSE_writeNCount + FSE_buildCTable_wksp + FSE_compress_usingCTable & FSE_decompress_wksp_bmi2",
        "Raw libzstd FSE (Finite State Entropy / tANS) Order-0 entropy stage (table build + header + stream encode/decode, no LZ77)",
    ),
    (
        "constriction",
        "constriction",
        "0.5.0",
        &["std"],
        "DefaultAnsCoder (AnsCoder<u32, u64>) + SmallContiguousCategoricalEntropyModel (PRECISION=12) + SmallContiguousLookupDecoderModel (PRECISION=12)",
        "64-bit state / 32-bit word rANS coder with 12-bit (4096-entry) O(1) lookup decoder table",
    ),
    (
        "huffman-compress",
        "huffman-compress",
        "0.7.0",
        &[],
        "CodeBuilder::from_iter(weights).finish() -> Book::<u8>::encode(&mut BitVec, &u8) & Tree::<u8>::decoder(&BitVec, len)",
        "Static Order-0 Huffman codebook (BTreeMap<u8, BitVec>) + arena binary tree decoder over bit-vec v0.8.0",
    ),
    (
        "stream-vbyte",
        "stream-vbyte",
        "0.4.1",
        &[],
        "stream_vbyte::encode::encode::<Scalar> & stream_vbyte::decode::decode::<Scalar>",
        "stream-vbyte v0.4.1 Scalar backend + delta pass (baseline reference; see stream-vbyte-simd for SSSE3/SSE4.1)",
    ),
    (
        "stream-vbyte-simd",
        "stream-vbyte",
        "0.4.1",
        &["ssse3", "sse4.1"],
        "stream_vbyte::encode::encode::<SvbCrateSimd> & stream_vbyte::decode::decode::<SvbCrateSimd>",
        "stream-vbyte v0.4.1 Encoder/Decoder trait implementation using stable-Rust SSE4.1/SSSE3 intrinsics matching upstream x86::Sse41 / x86::Ssse3",
    ),
    (
        "bitpacking",
        "bitpacking",
        "0.9.3",
        &["bitpacker1x", "bitpacker4x", "bitpacker8x"],
        "bitpacking::BitPacker4x::{num_bits_sorted, compress_sorted, decompress, decompress_sorted}",
        "Quickwit/Tantivy SIMD bit-packing (128-int blocks, SSE3 4-lane BitPacker4x with SIMD delta integration)",
    ),
    (
        "voracious_radix_sort",
        "voracious_radix_sort",
        "1.2.2",
        &[],
        "<[T] as voracious_radix_sort::RadixSort>::voracious_sort",
        "Single-threaded hybrid MSD/Ska/LSD radix sort over u32, u64, and Radixable<u64> (u64, u64) pairs",
    ),
    (
        "rdst",
        "rdst",
        "0.20.11",
        &[],
        "slice.radix_sort_builder().with_single_threaded_tuner().sort()",
        "Single-threaded adaptive LSB/Ska radix sort with RadixKey for u32, u64, and (u64, u64) pairs",
    ),
    (
        "std::slice::sort_unstable",
        "std",
        "1.100.1",
        &["ipnsort"],
        "<[T]>::sort_unstable & <[T]>::sort_unstable_by_key",
        "Standard library in-place pattern-defeating quicksort (ipnsort)",
    ),
    (
        "suffix",
        "suffix",
        "1.3.0",
        &[],
        "suffix::SuffixTable::new(&str) & SuffixTable::positions(&str)",
        "BurntSushi pure-Rust SA-IS suffix array construction and binary search",
    ),
    (
        "divsufsort",
        "divsufsort",
        "2.0.0",
        &[],
        "divsufsort::sort(&[u8]) & bench-side equal_range (lower+upper bound) over the returned SA",
        "Pure-Rust port of Yuta Mori's libdivsufsort induced-sorting suffix array construction",
    ),
    (
        "cdivsufsort",
        "cdivsufsort",
        "2.0.0",
        &[],
        "cdivsufsort::sort(&[u8]) & bench-side equal_range (lower+upper bound) over the returned SA",
        "C FFI binding to Yuta Mori's libdivsufsort reference implementation",
    ),
    (
        "libsais",
        "libsais",
        "0.2.0",
        &[],
        "libsais::SuffixArrayConstruction::for_text(&[u8]).in_owned_buffer32().single_threaded().run() & bench-side equal_range (lower+upper bound) over the returned SA",
        "C FFI binding to Ilya Grebnov's libsais induced-sorting suffix array construction (single-threaded)",
    ),
    (
        "memchr",
        "memchr",
        "2.8.4",
        &["std"],
        "memchr::memchr(u8, &[u8]), memchr::memmem::find(&[u8], &[u8]), & memchr::memmem::Finder::find(&[u8])",
        "BurntSushi AVX2/SSE2 vectorized byte and substring search",
    ),
    (
        "aho-corasick",
        "aho-corasick",
        "1.1.5",
        &["std", "perf-literal"],
        "aho_corasick::AhoCorasick::new([needle]).unwrap().find(&[u8])",
        "BurntSushi Aho-Corasick automaton with SIMD prefilter",
    ),
];

const V52_EXTRA_COMPETITOR_SPECS: &[CompetitorSpec] = &[(
    "tantivy",
    "tantivy",
    "0.26.2",
    &[],
    "Index::create_in_ram + IndexRecordOption::WithFreqs + BooleanQuery(Occur::Should) + TopDocs::with_limit(10).order_by_score()",
    "Tantivy in-RAM single-segment BM25 block-max WAND search engine (v52_bench search suite)",
)];

pub fn build_competitor_configs() -> BTreeMap<String, CompetitorConfigMeta> {
    let mut m = BTreeMap::new();
    for &(key, crate_name, version, features, api_used, notes) in COMPETITOR_SPECS {
        m.insert(
            key.to_string(),
            CompetitorConfigMeta {
                crate_name: crate_name.to_string(),
                version: version.to_string(),
                features: features.iter().map(|s| (*s).to_string()).collect(),
                api_used: api_used.to_string(),
                notes: notes.to_string(),
            },
        );
    }
    m
}

pub fn build_competitor_configs_for(keys: &[&str]) -> BTreeMap<String, CompetitorConfigMeta> {
    let mut all = build_competitor_configs();
    for &(key, crate_name, version, features, api_used, notes) in V52_EXTRA_COMPETITOR_SPECS {
        all.insert(
            key.to_string(),
            CompetitorConfigMeta {
                crate_name: crate_name.to_string(),
                version: version.to_string(),
                features: features.iter().map(|s| (*s).to_string()).collect(),
                api_used: api_used.to_string(),
                notes: notes.to_string(),
            },
        );
    }
    let mut out = BTreeMap::new();
    for &key in keys {
        let meta = all
            .get(key)
            .unwrap_or_else(|| panic!("unknown competitor config key: {key}"));
        out.insert(key.to_string(), meta.clone());
    }
    out
}

pub fn find_min(records: &[BenchRecord], name: &str) -> Option<f64> {
    records
        .iter()
        .find(|r| r.name == name)
        .map(|r| r.min_ns_per_op)
}

#[allow(clippy::too_many_arguments)]
pub fn push_comparison(
    out: &mut Vec<SameRunComparison>,
    records: &[BenchRecord],
    category: &str,
    operation: &str,
    zipora_bench: &str,
    zipora_variant: &str,
    competitor_bench: &str,
    competitor_name: &str,
    primary_unit: &str,
    secondary_metric: &str,
    zipora_secondary: f64,
    competitor_secondary: f64,
) {
    let (Some(z_min), Some(c_min)) = (
        find_min(records, zipora_bench),
        find_min(records, competitor_bench),
    ) else {
        return;
    };
    let primary_speedup_ratio = if z_min > 0.0 { c_min / z_min } else { 1.0 };
    let primary_delta_pct = if c_min > 0.0 {
        (z_min - c_min) / c_min * 100.0
    } else {
        0.0
    };
    let secondary_delta_pct = if competitor_secondary > 0.0 {
        (zipora_secondary - competitor_secondary) / competitor_secondary * 100.0
    } else {
        0.0
    };
    let e3_verdict = if primary_delta_pct <= 3.0 && secondary_delta_pct <= 10.0 {
        "LEADING"
    } else {
        "GAP"
    };
    out.push(SameRunComparison {
        category: category.to_string(),
        operation: operation.to_string(),
        zipora_bench: zipora_bench.to_string(),
        zipora_variant: zipora_variant.to_string(),
        competitor_bench: competitor_bench.to_string(),
        competitor_name: competitor_name.to_string(),
        primary_unit: primary_unit.to_string(),
        zipora_primary_min: (z_min * 1e4).round() / 1e4,
        competitor_primary_min: (c_min * 1e4).round() / 1e4,
        primary_speedup_ratio: (primary_speedup_ratio * 1e4).round() / 1e4,
        primary_delta_pct: (primary_delta_pct * 1e2).round() / 1e2,
        secondary_metric: secondary_metric.to_string(),
        zipora_secondary: (zipora_secondary * 1e4).round() / 1e4,
        competitor_secondary: (competitor_secondary * 1e4).round() / 1e4,
        secondary_delta_pct: (secondary_delta_pct * 1e2).round() / 1e2,
        e3_verdict: e3_verdict.to_string(),
    });
}
