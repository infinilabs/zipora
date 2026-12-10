// Same-run E3 comparison table construction for `competitor_bench`.

use std::collections::BTreeMap;

use crate::common::{BenchRecord, SameRunComparison, push_comparison};

#[rustfmt::skip]
pub fn build_same_run_comparisons(
    records: &[BenchRecord],
    space: &BTreeMap<String, f64>,
) -> Vec<SameRunComparison> {
    let mut out = Vec::new();
    let sp = |key: &str, default: f64| space.get(key).copied().unwrap_or(default);

    // 1. Rank/Select
    let z_se_total_pct = 100.0 + sp("rank_select/se256_overhead_pct", 0.0);
    let z_rsi_total_pct = 100.0 + sp("rank_select/interleaved256_overhead_pct", 0.0);
    let sucds_total_pct = 100.0 + sp("rank_select/sucds_rank9sel_overhead_pct", 0.0);
    let vers_total_pct = 100.0 + sp("rank_select/vers_vecs_rsvec_overhead_pct", 0.0);
    let bitm_total_pct = 100.0 + sp("rank_select/bitm_rs101111_overhead_pct", 0.0);

    for (comp_prefix, comp_label, comp_space) in [
        ("rank_select/sucds_rank9sel", "sucds::Rank9Sel", sucds_total_pct),
        ("rank_select/vers_vecs_rsvec", "vers_vecs::RsVec", vers_total_pct),
        ("rank_select/bitm_rs101111", "bitm::RankSelect101111", bitm_total_pct),
    ] {
        for (op, z_bench, z_var, z_sp, c_op) in [
            ("rank1 (1 Gbit)", "rank_select/interleaved256/rank1", "RankSelectInterleaved256", z_rsi_total_pct, "rank1"),
            ("rank1 (1 Gbit, SE256)", "rank_select/se256/rank1", "RankSelectSE256", z_se_total_pct, "rank1"),
            ("select1 (1 Gbit)", "rank_select/se256/select1", "RankSelectSE256", z_se_total_pct, "select1"),
            ("select0 (1 Gbit)", "rank_select/se256/select0", "RankSelectSE256", z_se_total_pct, "select0"),
        ] {
            push_comparison(&mut out, records, "rank_select", op, z_bench, z_var, &format!("{comp_prefix}/{c_op}"), comp_label, "ns/op", "total_space_pct_of_raw", z_sp, comp_space);
        }
    }

    // 2. Elias-Fano (100k elements across uniform, zipf_clustered, dense)
    for dist_name in ["uniform", "zipf_clustered", "dense"] {
        let z_ef_bpe = sp(&format!("elias_fano/{dist_name}/ef_bits_per_elem"), 0.0);
        let z_opef_bpe = sp(&format!("elias_fano/{dist_name}/opef_bits_per_elem"), 0.0);
        let z_cef_bpe = sp(&format!("elias_fano/{dist_name}/cef_bits_per_elem"), 0.0);
        let sucds_bpe = sp(&format!("elias_fano/{dist_name}/sucds_ef_bits_per_elem"), 0.0);
        let vers_bpe = sp(&format!("elias_fano/{dist_name}/vers_ef_bits_per_elem"), 0.0);

        let (best_z_bench, best_z_var, best_z_bpe) = match dist_name {
            "uniform" => (format!("elias_fano/{dist_name}/ef_next_geq"), "EliasFano", z_ef_bpe),
            "zipf_clustered" => (format!("elias_fano/{dist_name}/opef_next_geq"), "OptimalPartitionedEliasFano", z_opef_bpe),
            _ => (format!("elias_fano/{dist_name}/cef_next_geq"), "ClusteredEliasFano", z_cef_bpe),
        };

        for (comp_suffix, comp_label, comp_bpe) in [
            ("sucds_ef", "sucds::EliasFano", sucds_bpe),
            ("vers_ef", "vers_vecs::EliasFanoVec", vers_bpe),
        ] {
            push_comparison(&mut out, records, "elias_fano", &format!("next_geq ({dist_name}, EF)"), &format!("elias_fano/{dist_name}/ef_next_geq"), "EliasFano", &format!("elias_fano/{dist_name}/{comp_suffix}_next_geq"), comp_label, "ns/op", "bits_per_elem", z_ef_bpe, comp_bpe);
            if best_z_var != "EliasFano" {
                push_comparison(&mut out, records, "elias_fano", &format!("next_geq ({dist_name}, best variant)"), &best_z_bench, best_z_var, &format!("elias_fano/{dist_name}/{comp_suffix}_next_geq"), comp_label, "ns/op", "bits_per_elem", best_z_bpe, comp_bpe);
            }
            for (op_title, z_suf, z_var, z_bpe) in [
                (format!("select / get ({dist_name}, EF)"), "ef_select", "EliasFano", z_ef_bpe),
                (format!("select / get ({dist_name}, CEF)"), "cef_select", "ClusteredEliasFano", z_cef_bpe),
                (format!("advance_to_index ({dist_name}, OPEF)"), "opef_cursor_advance_to_index", "OptimalPartitionedEliasFano", z_opef_bpe),
            ] {
                push_comparison(&mut out, records, "elias_fano", &op_title, &format!("elias_fano/{dist_name}/{z_suf}"), z_var, &format!("elias_fano/{dist_name}/{comp_suffix}_select"), comp_label, "ns/op", "bits_per_elem", z_bpe, comp_bpe);
            }
        }
    }

    // 3. Tries (1,000,000 keys across url_paths, random_16b, shared_prefix)
    for dist_name in ["url_paths", "random_16b", "shared_prefix"] {
        let dat_bpk = sp(&format!("tries/dat_{dist_name}_bytes_per_key"), 0.0);
        let cspp_bpk = sp(&format!("tries/cspp_{dist_name}_bytes_per_key"), 0.0);
        let fst_bpk = sp(&format!("tries/fst_{dist_name}_bytes_per_key"), 0.0);
        let qp_bpk = sp(&format!("tries/qp_trie_{dist_name}_bytes_per_key"), 0.0);
        let radix_bpk = sp(&format!("tries/radix_trie_{dist_name}_bytes_per_key"), 0.0);

        for (comp_build, comp_lookup, comp_label, comp_bpk) in [
            (format!("tries/fst/{dist_name}/build_sorted"), format!("tries/fst/{dist_name}/lookup"), "fst::Set", fst_bpk),
            (format!("tries/qp_trie/{dist_name}/build"), format!("tries/qp_trie/{dist_name}/lookup"), "qp_trie::Trie", qp_bpk),
            (format!("tries/radix_trie/{dist_name}/build"), format!("tries/radix_trie/{dist_name}/lookup"), "radix_trie::Trie", radix_bpk),
        ] {
            push_comparison(&mut out, records, "tries", &format!("build ({dist_name}, DAT)"), &format!("tries/dat/{dist_name}/build_sorted"), "DoubleArrayTrie", &comp_build, comp_label, "ns/key", "bytes_per_key", dat_bpk, comp_bpk);
            push_comparison(&mut out, records, "tries", &format!("build ({dist_name}, CSPP)"), &format!("tries/cspp/{dist_name}/build"), "CsppTrie", &comp_build, comp_label, "ns/key", "bytes_per_key", cspp_bpk, comp_bpk);
            push_comparison(&mut out, records, "tries", &format!("lookup ({dist_name}, DAT)"), &format!("tries/dat/{dist_name}/lookup"), "DoubleArrayTrie", &comp_lookup, comp_label, "ns/op", "bytes_per_key", dat_bpk, comp_bpk);
            push_comparison(&mut out, records, "tries", &format!("lookup ({dist_name}, CSPP)"), &format!("tries/cspp/{dist_name}/lookup"), "CsppTrie", &comp_lookup, comp_label, "ns/op", "bytes_per_key", cspp_bpk, comp_bpk);
        }
    }

    // 4. Hash Maps (1,000,000 u64 and [u8; 16] keys)
    for (key_kind, z_bpe_key, g_bpe_key, hb_bpe_key, std_bpe_key) in [
        ("u64", "hash_maps/zipora_u64_bytes_per_entry", "hash_maps/gold_u64_bytes_per_entry", "hash_maps/hashbrown_u64_bytes_per_entry", "hash_maps/std_u64_bytes_per_entry"),
        ("str16", "hash_maps/zipora_str16_bytes_per_entry", "hash_maps/gold_str16_bytes_per_entry", "hash_maps/hashbrown_str16_bytes_per_entry", "hash_maps/std_str16_bytes_per_entry"),
    ] {
        let (z_bpe, g_bpe, hb_bpe, std_bpe) = (sp(z_bpe_key, 0.0), sp(g_bpe_key, 0.0), sp(hb_bpe_key, 0.0), sp(std_bpe_key, 0.0));
        for (comp_prefix, comp_label, comp_bpe) in [
            ("hash_maps/hashbrown_ahash", "hashbrown+ahash", hb_bpe),
            ("hash_maps/std", "std::collections::HashMap", std_bpe),
        ] {
            for op_name in ["insert", "get"] {
                push_comparison(&mut out, records, "hash_maps", &format!("{op_name}_{key_kind} (ZiporaHashMap)"), &format!("hash_maps/zipora_hash_map/{op_name}_{key_kind}"), "ZiporaHashMap", &format!("{comp_prefix}/{op_name}_{key_kind}"), comp_label, "ns/op", "bytes_per_entry", z_bpe, comp_bpe);
                push_comparison(&mut out, records, "hash_maps", &format!("{op_name}_{key_kind} (GoldHashMap)"), &format!("hash_maps/gold_hash_map/{op_name}_{key_kind}"), "GoldHashMap", &format!("{comp_prefix}/{op_name}_{key_kind}"), comp_label, "ns/op", "bytes_per_entry", g_bpe, comp_bpe);
            }
        }
    }

    // 5. Memory Pools (10,000 ops of 256B alloc+free, 1T & 4T)
    let lf_slot = sp("memory_pools/lockfree_bytes_per_256b_slot", 256.0);
    let sec_slot = sp("memory_pools/secure_bytes_per_256b_slot", 384.0);
    let mi_slot = sp("memory_pools/mimalloc_bytes_per_256b_slot", 256.0);
    let je_slot = sp("memory_pools/jemalloc_bytes_per_256b_slot", 256.0);
    let sys_slot = sp("memory_pools/system_bytes_per_256b_slot", 272.0);

    for (comp_prefix, comp_label, comp_slot) in [
        ("memory_pools/mimalloc", "mimalloc::MiMalloc", mi_slot),
        ("memory_pools/jemalloc", "tikv_jemallocator::Jemalloc", je_slot),
        ("memory_pools/system_alloc", "std::alloc::System", sys_slot),
    ] {
        for threads in ["1t", "4t"] {
            push_comparison(&mut out, records, "memory_pools", &format!("alloc_free_{threads} (LockFreeMemoryPool)"), &format!("memory_pools/lockfree_pool/alloc_free_{threads}"), "LockFreeMemoryPool", &format!("{comp_prefix}/alloc_free_{threads}"), comp_label, "ns/op", "bytes_per_256b_slot", lf_slot, comp_slot);
            push_comparison(&mut out, records, "memory_pools", &format!("alloc_free_{threads} (SecureMemoryPool)"), &format!("memory_pools/secure_pool/alloc_free_{threads}"), "SecureMemoryPool", &format!("{comp_prefix}/alloc_free_{threads}"), comp_label, "ns/op", "bytes_per_256b_slot", sec_slot, comp_slot);
        }
    }

    // 6. Entropy Coding (64 KiB synthetic enwik8-like block)
    let (huff_o0_bpb, huff_o1_bpb, huff_o2_bpb) = (
        sp("entropy/huffman_o0_bits_per_byte", 0.0),
        sp("entropy/huffman_o1_bits_per_byte", 0.0),
        sp("entropy/huffman_o2_bits_per_byte", 0.0),
    );
    let (fse_bpb, rans_x1_bpb, rans_x4_bpb) = (
        sp("entropy/fse_bits_per_byte", 0.0),
        sp("entropy/rans64_x1_bits_per_byte", 0.0),
        sp("entropy/rans64_x4_bits_per_byte", 0.0),
    );
    let (hc_bpb, cons_bpb, zstd_huf0_bpb, zstd_fse_bpb, zstd_l1_bpb, zstd_l3_bpb) = (
        sp("entropy/huffman_compress_bits_per_byte", 0.0),
        sp("entropy/constriction_ans_bits_per_byte", 0.0),
        sp("entropy/zstd_huf0_bits_per_byte", 0.0),
        sp("entropy/zstd_fse_bits_per_byte", 0.0),
        sp("entropy/zstd_l1_bits_per_byte", 0.0),
        sp("entropy/zstd_l3_bits_per_byte", 0.0),
    );

    for (z_enc, z_dec, z_var, z_bpb) in [
        ("entropy/huffman_o0/encode_64kib", "entropy/huffman_o0/decode_64kib", "HuffmanEncoder (O0)", huff_o0_bpb),
        ("entropy/huffman_o1/encode_x1_64kib", "entropy/huffman_o1/decode_64kib", "ContextualHuffmanEncoder (O1 x1)", huff_o1_bpb),
        ("entropy/huffman_o1/encode_x4_64kib", "entropy/huffman_o1/decode_64kib", "ContextualHuffmanEncoder (O1 x4)", huff_o1_bpb),
        ("entropy/huffman_o2/encode_64kib", "entropy/huffman_o2/decode_64kib", "ContextualHuffmanEncoder (O2)", huff_o2_bpb),
    ] {
        for (c_prefix, c_label, c_bpb) in [
            ("entropy/huffman_compress", "huffman-compress", hc_bpb),
            ("entropy/zstd_huf0", "libzstd::huff0 (4X)", zstd_huf0_bpb),
            ("entropy/zstd_l1", "zstd (level 1, LZ77+entropy)", zstd_l1_bpb),
            ("entropy/zstd_l3", "zstd (level 3, LZ77+entropy)", zstd_l3_bpb),
        ] {
            push_comparison(&mut out, records, "entropy", &format!("encode_64kib ({z_var})"), z_enc, z_var, &format!("{c_prefix}/encode_64kib"), c_label, "ns/byte", "bits_per_byte", z_bpb, c_bpb);
            push_comparison(&mut out, records, "entropy", &format!("decode_64kib ({z_var})"), z_dec, z_var, &format!("{c_prefix}/decode_64kib"), c_label, "ns/byte", "bits_per_byte", z_bpb, c_bpb);
        }
    }

    for (z_enc, z_dec, z_var, z_bpb) in [
        ("entropy/fse/encode_64kib", "entropy/fse/decode_64kib", "FseEncoder", fse_bpb),
        ("entropy/rans64_x1/encode_64kib", "entropy/rans64_x1/decode_64kib", "Rans64Encoder<ParallelX1>", rans_x1_bpb),
        ("entropy/rans64_x4/encode_64kib", "entropy/rans64_x4/decode_64kib", "Rans64Encoder<ParallelX4>", rans_x4_bpb),
    ] {
        for (c_prefix, c_label, c_bpb) in [
            ("entropy/constriction_ans", "constriction::DefaultAnsCoder", cons_bpb),
            ("entropy/zstd_fse", "libzstd::FSE (tANS)", zstd_fse_bpb),
            ("entropy/zstd_l1", "zstd (level 1, LZ77+entropy)", zstd_l1_bpb),
            ("entropy/zstd_l3", "zstd (level 3, LZ77+entropy)", zstd_l3_bpb),
        ] {
            push_comparison(&mut out, records, "entropy", &format!("encode_64kib ({z_var})"), z_enc, z_var, &format!("{c_prefix}/encode_64kib"), c_label, "ns/byte", "bits_per_byte", z_bpb, c_bpb);
            push_comparison(&mut out, records, "entropy", &format!("decode_64kib ({z_var})"), z_dec, z_var, &format!("{c_prefix}/decode_64kib"), c_label, "ns/byte", "bits_per_byte", z_bpb, c_bpb);
        }
    }

    // 7. Integer Codecs (100,000 sorted u32 integers)
    let svb_bpi = sp("int_codecs/stream_vbyte_bits_per_int", 0.0);
    let gv_bpi = sp("int_codecs/group_varint_bits_per_int", 0.0);
    let svb_crate_bpi = sp("int_codecs/stream_vbyte_crate_bits_per_int", 0.0);
    let svb_simd_bpi = sp("int_codecs/stream_vbyte_simd_bits_per_int", svb_crate_bpi);
    let bp_bpi = sp("int_codecs/bitpacking_4x_bits_per_int", 0.0);

    for (comp_prefix, comp_label, comp_bpi) in [
        ("int_codecs/stream_vbyte_crate", "stream_vbyte::Scalar", svb_crate_bpi),
        ("int_codecs/stream_vbyte_simd", "stream_vbyte::Ssse3/Sse41", svb_simd_bpi),
        ("int_codecs/bitpacking_4x", "bitpacking::BitPacker4x", bp_bpi),
    ] {
        for op in ["encode_deltas", "decode_into", "decode_deltas"] {
            push_comparison(&mut out, records, "int_codecs", &format!("{op} (StreamVByte)"), &format!("int_codecs/stream_vbyte/{op}"), "StreamVByte", &format!("{comp_prefix}/{op}"), comp_label, "ns/int", "bits_per_int", svb_bpi, comp_bpi);
        }
        for op in ["encode_deltas", "decode_deltas"] {
            push_comparison(&mut out, records, "int_codecs", &format!("{op} (GroupVarint)"), &format!("int_codecs/group_varint/{op}"), "GroupVarint", &format!("{comp_prefix}/{op}"), comp_label, "ns/int", "bits_per_int", gv_bpi, comp_bpi);
        }
    }

    // 8. Radix Sort (10,000,000 elements: u32, u64, (u64, u64))
    for (kind, z_bench, z_var, z_space_key, comp_suffix, vor_space_key, rdst_space_key, std_space_key) in [
        ("u32", "radix_sort/lsd_u32", "RadixSort::sort_u32", "radix_sort/zipora_u32_bytes_per_elem", "u32", "radix_sort/voracious_u32_bytes_per_elem", "radix_sort/rdst_u32_bytes_per_elem", "radix_sort/std_u32_bytes_per_elem"),
        ("u64", "radix_sort/lsd_u64", "RadixSort::sort_u64", "radix_sort/zipora_u64_bytes_per_elem", "u64", "radix_sort/voracious_u64_bytes_per_elem", "radix_sort/rdst_u64_bytes_per_elem", "radix_sort/std_u64_bytes_per_elem"),
        ("(u64, u64)", "radix_sort/kv_u64_u64", "KeyValueRadixSort<u64, u64>", "radix_sort/zipora_kv_bytes_per_elem", "kv_u64_u64", "radix_sort/voracious_kv_bytes_per_elem", "radix_sort/rdst_kv_bytes_per_elem", "radix_sort/std_kv_bytes_per_elem"),
    ] {
        let (z_bpe, vor_bpe, rdst_bpe, std_bpe) = (sp(z_space_key, 0.0), sp(vor_space_key, 0.0), sp(rdst_space_key, 0.0), sp(std_space_key, 0.0));
        for (c_prefix, c_label, c_bpe) in [
            ("radix_sort/voracious", "voracious_radix_sort", vor_bpe),
            ("radix_sort/rdst", "rdst (single-threaded)", rdst_bpe),
            ("radix_sort/std_unstable", "[T]::sort_unstable", std_bpe),
        ] {
            push_comparison(&mut out, records, "radix_sort", &format!("sort_{kind} ({z_var})"), z_bench, z_var, &format!("{c_prefix}/{comp_suffix}"), c_label, "ns/elem", "bytes_per_elem", z_bpe, c_bpe);
        }
    }

    // 9. Suffix Array (10,000,000 bytes construct + 100,000 16B substring queries)
    let sa_z_bpb = sp("suffix_array/zipora_bytes_per_byte", 5.0);
    for (c_prefix, c_label, c_space_key) in [
        ("suffix_array/suffix_crate", "suffix::SuffixTable", "suffix_array/suffix_crate_bytes_per_byte"),
        ("suffix_array/divsufsort_rust", "divsufsort (Rust)", "suffix_array/divsufsort_rust_bytes_per_byte"),
        ("suffix_array/cdivsufsort_c", "cdivsufsort (C)", "suffix_array/cdivsufsort_c_bytes_per_byte"),
        ("suffix_array/libsais_c", "libsais (C, 1T)", "suffix_array/libsais_c_bytes_per_byte"),
    ] {
        let c_bpb = sp(c_space_key, 5.0);
        push_comparison(&mut out, records, "suffix_array", "construct (10M bytes)", "suffix_array/construct", "SuffixArray", &format!("{c_prefix}/construct"), c_label, "ns/byte", "bytes_per_byte", sa_z_bpb, c_bpb);
        push_comparison(&mut out, records, "suffix_array", "search_query (10M bytes, 16B pattern)", "suffix_array/search_query", "SuffixArray", &format!("{c_prefix}/search_query"), c_label, "ns/op", "bytes_per_byte", sa_z_bpb, c_bpb);
    }

    // 10. String Search (64 KiB strchr & strstr)
    push_comparison(&mut out, records, "search_and_scoring", "strchr_64kib (SimdStringSearch)", "search_and_scoring/simd_strchr_64kib", "SimdStringSearch::sse42_strchr", "search_and_scoring/memchr_strchr_64kib", "memchr::memchr", "ns/call", "aux_bytes", 0.0, 0.0);
    for (c_bench, c_label) in [
        ("search_and_scoring/memmem_strstr_64kib", "memchr::memmem::find"),
        ("search_and_scoring/memmem_finder_strstr_64kib", "memchr::memmem::Finder"),
        ("search_and_scoring/aho_corasick_strstr_64kib", "aho_corasick::AhoCorasick"),
    ] {
        push_comparison(&mut out, records, "search_and_scoring", "strstr_64kib (SimdStringSearch)", "search_and_scoring/simd_strstr_64kib", "SimdStringSearch::sse42_strstr", c_bench, c_label, "ns/call", "aux_bytes", 0.0, 0.0);
    }

    out
}
