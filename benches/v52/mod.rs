//! Wave 1 / Wave 2 head-to-head `v52_bench` benchmark modules (Option A).

use std::collections::BTreeMap;

use crate::common::{BenchRecord, SameRunComparison, push_comparison};

pub mod int_codecs;
pub mod rank_select;

pub use int_codecs::*;
pub use rank_select::bench_v52_rank_select;

pub fn build_v52_comparisons(
    records: &[BenchRecord],
    space: &BTreeMap<String, f64>,
) -> Vec<SameRunComparison> {
    let mut out = Vec::new();
    let sp = |key: &str, default: f64| space.get(key).copied().unwrap_or(default);

    // 1. Wave 1A: RankSelect2048 vs vers_vecs::RsVec & bitm::RankSelect101111
    let z_compact_total_pct = 100.0 + sp("rank_select/compact2048_overhead_pct", 0.0);
    let vers_total_pct = 100.0 + sp("rank_select/vers_vecs_rsvec_overhead_pct", 0.0);
    let bitm_total_pct = 100.0 + sp("rank_select/bitm_rs101111_overhead_pct", 0.0);

    for (comp_prefix, comp_label, comp_space) in [
        (
            "rank_select/vers_vecs_rsvec",
            "vers_vecs::RsVec",
            vers_total_pct,
        ),
        (
            "rank_select/bitm_rs101111",
            "bitm::RankSelect101111",
            bitm_total_pct,
        ),
    ] {
        for (op, z_bench, c_op) in [
            ("rank1 (1 Gbit)", "rank_select/compact2048/rank1", "rank1"),
            (
                "select1 (1 Gbit)",
                "rank_select/compact2048/select1",
                "select1",
            ),
            (
                "select0 (1 Gbit)",
                "rank_select/compact2048/select0",
                "select0",
            ),
        ] {
            push_comparison(
                &mut out,
                records,
                "rank_select",
                op,
                z_bench,
                "RankSelect2048",
                &format!("{comp_prefix}/{c_op}"),
                comp_label,
                "ns/op",
                "total_space_pct_of_raw",
                z_compact_total_pct,
                comp_space,
            );
        }
    }

    // 2. Wave 1B: SimdBitPack256 vs bitpacking::BitPacker4x & BitPacker8x
    let z_bp_bpi = sp("int_codecs/simd_bitpack256_bits_per_int", 0.0);
    let bp4_bpi = sp("int_codecs/bitpacking_4x_bits_per_int", 0.0);
    let bp8_bpi = sp("int_codecs/bitpacking_8x_bits_per_int", 0.0);
    for op in ["encode_deltas", "decode_into", "decode_deltas"] {
        for (c_prefix, c_label, c_bpi) in [
            (
                "int_codecs/bitpacking_4x",
                "bitpacking::BitPacker4x",
                bp4_bpi,
            ),
            (
                "int_codecs/bitpacking_8x",
                "bitpacking::BitPacker8x",
                bp8_bpi,
            ),
        ] {
            push_comparison(
                &mut out,
                records,
                "int_codecs",
                &format!("{op} (SimdBitPack256)"),
                &format!("int_codecs/simd_bitpack256/{op}"),
                "SimdBitPack256",
                &format!("{c_prefix}/{op}"),
                c_label,
                "ns/int",
                "bits_per_int",
                z_bp_bpi,
                c_bpi,
            );
        }
    }

    out
}
