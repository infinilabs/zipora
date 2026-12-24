//! Wave 1 / Wave 2 head-to-head `v52_bench` benchmark modules (Option A).

use std::collections::BTreeMap;

use crate::common::{BenchRecord, SameRunComparison, push_comparison};

pub mod entropy;
pub mod int_codecs;
pub mod rank_select;
pub mod search;
pub mod tries;

pub use entropy::*;
pub use int_codecs::*;
pub use rank_select::bench_v52_rank_select;
pub use search::bench_v52_search;
pub use tries::bench_v52_tries;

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

    // 3. Wave 1B: Entropy Codecs (Huffman4x vs zstd_huf0 & huffman-compress; Tans vs zstd_fse & constriction)
    let z_h4x_bpb = sp("entropy/huffman4x_bits_per_byte", 0.0);
    let z_tans_bpb = sp("entropy/tans_bits_per_byte", 0.0);
    let huf0_bpb = sp("entropy/zstd_huf0_bits_per_byte", 0.0);
    let zfse_bpb = sp("entropy/zstd_fse_bits_per_byte", 0.0);
    let hc_bpb = sp("entropy/huffman_compress_bits_per_byte", 0.0);
    let con_bpb = sp("entropy/constriction_ans_bits_per_byte", 0.0);
    for (op, suf) in [
        ("encode_64kib", "encode_64kib"),
        ("decode_64kib", "decode_64kib"),
    ] {
        for (c_prefix, c_label, c_bpb) in [
            ("entropy/zstd_huf0", "zstd_huf0 (raw libzstd)", huf0_bpb),
            ("entropy/huffman_compress", "huffman-compress", hc_bpb),
        ] {
            push_comparison(
                &mut out,
                records,
                "entropy",
                &format!("{op} (Huffman4x)"),
                &format!("entropy/huffman4x/{suf}"),
                "Huffman4x",
                &format!("{c_prefix}/{suf}"),
                c_label,
                "ns/byte",
                "bits_per_byte",
                z_h4x_bpb,
                c_bpb,
            );
        }
        for (c_prefix, c_label, c_bpb) in [
            ("entropy/zstd_fse", "zstd_fse (raw libzstd)", zfse_bpb),
            ("entropy/constriction_ans", "constriction (ANS)", con_bpb),
        ] {
            push_comparison(
                &mut out,
                records,
                "entropy",
                &format!("{op} (Tans)"),
                &format!("entropy/tans/{suf}"),
                "Tans",
                &format!("{c_prefix}/{suf}"),
                c_label,
                "ns/byte",
                "bits_per_byte",
                z_tans_bpb,
                c_bpb,
            );
        }
    }

    // 4. Wave 2.1: BmwIndex vs tantivy 0.26.2 (BM25 top-10)
    let z_bmw_bpp = sp("search/bmw_postings_plus_bmw_bytes_per_posting", 0.0);
    let t_post_bpp = sp("search/tantivy_postings_bytes_per_posting", 0.0);
    push_comparison(
        &mut out,
        records,
        "search",
        "all_10k_queries (BmwIndex vs Tantivy BM25)",
        "search/bmw/all_10k_queries",
        "BmwIndex",
        "search/tantivy_bm25/all_10k_queries",
        "tantivy (BM25)",
        "ns/query",
        "postings_plus_bmw_bytes_per_posting",
        z_bmw_bpp,
        t_post_bpp,
    );

    // 5. Wave 2.2: MinimalDawg vs fst::Set & CsppTrie::build_from_sorted vs qp_trie::Trie
    for dist in ["url_paths", "random_16b", "shared_prefix"] {
        let dawg_bpk = sp(&format!("tries/minimal_dawg_{dist}_bytes_per_key"), 0.0);
        let fst_bpk = sp(&format!("tries/fst_{dist}_bytes_per_key"), 0.0);
        let cspp_sorted_bpk = sp(&format!("tries/cspp_sorted_{dist}_bytes_per_key"), 0.0);
        let qp_bpk = sp(&format!("tries/qp_trie_{dist}_bytes_per_key"), 0.0);

        push_comparison(
            &mut out,
            records,
            "tries",
            &format!("build_sorted ({dist}, MinimalDawg)"),
            &format!("tries/minimal_dawg/{dist}/build_sorted"),
            "MinimalDawg",
            &format!("tries/fst/{dist}/build_sorted"),
            "fst::Set",
            "ns/key",
            "bytes_per_key",
            dawg_bpk,
            fst_bpk,
        );
        push_comparison(
            &mut out,
            records,
            "tries",
            &format!("lookup ({dist}, MinimalDawg)"),
            &format!("tries/minimal_dawg/{dist}/lookup"),
            "MinimalDawg",
            &format!("tries/fst/{dist}/lookup"),
            "fst::Set",
            "ns/op",
            "bytes_per_key",
            dawg_bpk,
            fst_bpk,
        );
        push_comparison(
            &mut out,
            records,
            "tries",
            &format!("build_sorted ({dist}, CsppTrie sorted)"),
            &format!("tries/cspp_sorted/{dist}/build_sorted"),
            "CsppTrie (sorted)",
            &format!("tries/qp_trie/{dist}/build"),
            "qp_trie::Trie",
            "ns/key",
            "bytes_per_key",
            cspp_sorted_bpk,
            qp_bpk,
        );
        push_comparison(
            &mut out,
            records,
            "tries",
            &format!("lookup ({dist}, CsppTrie sorted)"),
            &format!("tries/cspp_sorted/{dist}/lookup"),
            "CsppTrie (sorted)",
            &format!("tries/qp_trie/{dist}/lookup"),
            "qp_trie::Trie",
            "ns/op",
            "bytes_per_key",
            cspp_sorted_bpk,
            qp_bpk,
        );
    }

    out
}
