//! Wave 1B: Entropy Codecs (`Huffman4x` vs `zstd_huf0` & `huffman-compress`; `Tans` vs `zstd_fse` & `constriction`).

use std::collections::BTreeMap;
use std::hint::black_box;

use bit_vec::BitVec as HuffmanBitVec;
use constriction::stream::{
    Decode as ConstrictionDecode, model::SmallContiguousCategoricalEntropyModel,
    stack::DefaultAnsCoder,
};
use huffman_compress::CodeBuilder as HuffmanCompressBuilder;
use zipora::entropy::{Huffman4xWorkspace, TansWorkspace};

use crate::common::zstd_raw::{ZstdFseWorkspace, ZstdHuf0Workspace};
use crate::common::*;

pub fn bench_v52_entropy(
    records: &mut Vec<BenchRecord>,
    space: &mut BTreeMap<String, f64>,
    sizes: SuiteSizes,
) {
    let block_size = sizes.entropy_block_bytes;
    let block = gen_enwik_like_block(block_size, SEED_BASE ^ 0x07);
    let mut params = BenchParams::fast(block_size as u64, block_size as u64).with_threshold(9.0);
    params.warmup_calls = 8;
    params.trials = 11;
    params.bursts_per_trial = 8;

    let mut freqs = [0u32; 256];
    for &b in &block {
        freqs[b as usize] += 1;
    }

    // 1. Zipora Huffman4x (reused workspace + reused buffers, exact apples-to-apples with zstd_huf0)
    {
        let mut ws = Huffman4xWorkspace::new();
        let mut h4x_compressed = Vec::with_capacity(block_size + 256);
        ws.compress_into(&block, &mut h4x_compressed).unwrap();
        let mut h4x_check = Vec::with_capacity(block_size);
        ws.decompress_into(&h4x_compressed, &mut h4x_check, block_size)
            .unwrap();
        assert_eq!(h4x_check, block);
        record_space_metric(
            space,
            "entropy/huffman4x_bits_per_byte",
            (h4x_compressed.len() as f64 * 8.0) / (block_size as f64),
        );

        let mut comp_buf = Vec::with_capacity(block_size + 256);
        let mut decomp_buf = Vec::with_capacity(block_size);
        measure_bench(
            records,
            "entropy",
            "entropy/huffman4x/encode_64kib",
            "ns/byte",
            params,
            || {
                let written = ws.compress_into(black_box(&block), &mut comp_buf).unwrap();
                black_box(written);
            },
        );
        measure_bench(
            records,
            "entropy",
            "entropy/huffman4x/decode_64kib",
            "ns/byte",
            params,
            || {
                let decoded = ws
                    .decompress_into(black_box(&h4x_compressed), &mut decomp_buf, block_size)
                    .unwrap();
                black_box(decoded);
            },
        );
    }

    // 2. Zipora Tans (reused workspace + reused buffers, exact apples-to-apples with zstd_fse)
    {
        let mut ws = TansWorkspace::new();
        let mut tans_compressed = Vec::with_capacity(block_size + 512);
        ws.compress_into(&block, &mut tans_compressed).unwrap();
        let mut tans_check = Vec::with_capacity(block_size);
        ws.decompress_into(&tans_compressed, &mut tans_check, block_size)
            .unwrap();
        assert_eq!(tans_check, block);
        record_space_metric(
            space,
            "entropy/tans_bits_per_byte",
            (tans_compressed.len() as f64 * 8.0) / (block_size as f64),
        );

        let mut comp_buf = Vec::with_capacity(block_size + 512);
        let mut decomp_buf = Vec::with_capacity(block_size);
        measure_bench(
            records,
            "entropy",
            "entropy/tans/encode_64kib",
            "ns/byte",
            params,
            || {
                let written = ws.compress_into(black_box(&block), &mut comp_buf).unwrap();
                black_box(written);
            },
        );
        measure_bench(
            records,
            "entropy",
            "entropy/tans/decode_64kib",
            "ns/byte",
            params,
            || {
                let decoded = ws
                    .decompress_into(black_box(&tans_compressed), &mut decomp_buf, block_size)
                    .unwrap();
                black_box(decoded);
            },
        );
    }

    // 3. Competitor: huffman-compress (exact mirror of benches/competitors/entropy.rs:275-325)
    {
        let mut huff_weights: BTreeMap<u8, u32> = BTreeMap::new();
        for &b in &block {
            *huff_weights.entry(b).or_insert(0) += 1;
        }
        let (hc_book, hc_tree) = HuffmanCompressBuilder::from_iter(huff_weights).finish();
        let mut hc_compressed = HuffmanBitVec::with_capacity(block_size * 8);
        for &b in &block {
            hc_book.encode(&mut hc_compressed, &b).unwrap();
        }
        let hc_bytes = hc_compressed.len().div_ceil(8);
        record_space_metric(
            space,
            "entropy/huffman_compress_bits_per_byte",
            (hc_bytes as f64 * 8.0) / (block_size as f64),
        );
        let mut hc_params = params;
        hc_params.warmup_calls = 2;
        hc_params.trials = 7;
        hc_params.bursts_per_trial = 2;
        measure_bench(
            records,
            "entropy",
            "entropy/huffman_compress/encode_64kib",
            "ns/byte",
            hc_params,
            || {
                let mut buf = HuffmanBitVec::with_capacity(block_size * 8);
                for b in black_box(&block) {
                    hc_book.encode(&mut buf, b).unwrap();
                }
                black_box(buf.len());
            },
        );
        measure_bench(
            records,
            "entropy",
            "entropy/huffman_compress/decode_64kib",
            "ns/byte",
            hc_params,
            || {
                let mut out = Vec::with_capacity(block_size);
                out.extend(hc_tree.decoder(black_box(&hc_compressed), block_size));
                black_box(out.len());
            },
        );
    }

    // 4. Competitor: constriction ANS (exact mirror of benches/competitors/entropy.rs:327-389)
    {
        let probs_f64: Vec<f64> = freqs.iter().map(|&c| c as f64).collect();
        let enc_model =
            SmallContiguousCategoricalEntropyModel::from_floating_point_probabilities_perfect(
                &probs_f64,
            )
            .unwrap();
        let dec_model = enc_model.to_lookup_decoder_model();
        let mut init_coder =
            DefaultAnsCoder::with_write_backend(Vec::with_capacity(block_size / 4));
        init_coder
            .encode_iid_symbols_reverse(block.iter().map(|&b| b as usize), enc_model.as_view())
            .unwrap();
        let compressed: Vec<u32> = init_coder.into_compressed().unwrap();
        record_space_metric(
            space,
            "entropy/constriction_ans_bits_per_byte",
            ((compressed.len() * 4) as f64 * 8.0) / (block_size as f64),
        );
        measure_bench(
            records,
            "entropy",
            "entropy/constriction_ans/encode_64kib",
            "ns/byte",
            params,
            || {
                let mut coder =
                    DefaultAnsCoder::with_write_backend(Vec::with_capacity(block_size / 4));
                coder
                    .encode_iid_symbols_reverse(
                        black_box(&block).iter().map(|&b| b as usize),
                        enc_model.as_view(),
                    )
                    .unwrap();
                black_box(coder.into_compressed().unwrap().len());
            },
        );
        measure_bench(
            records,
            "entropy",
            "entropy/constriction_ans/decode_64kib",
            "ns/byte",
            params,
            || {
                let mut coder =
                    DefaultAnsCoder::from_compressed_slice(black_box(&compressed)).unwrap();
                let mut out = Vec::with_capacity(block_size);
                for sym in coder.decode_iid_symbols(block_size, &dec_model) {
                    out.push(sym.unwrap() as u8);
                }
                black_box(out.len());
            },
        );
    }

    // 5. Competitor: libzstd raw huff0 (shared ZstdHuf0Workspace)
    {
        let mut huf0_wksp = ZstdHuf0Workspace::new();
        let max_dst = block_size + (block_size >> 8) + 256;
        let mut huf0_compressed = vec![0u8; max_dst];
        let huf0_len = huf0_wksp.compress(&block, &mut huf0_compressed);
        huf0_compressed.truncate(huf0_len);
        let mut huf0_check = vec![0u8; block_size];
        huf0_wksp.decompress(&huf0_compressed, &mut huf0_check);
        assert_eq!(huf0_check, block);
        record_space_metric(
            space,
            "entropy/zstd_huf0_bits_per_byte",
            (huf0_compressed.len() as f64 * 8.0) / (block_size as f64),
        );
        let mut huf0_comp_buf = vec![0u8; max_dst];
        let mut huf0_decomp_buf = vec![0u8; block_size];
        measure_bench(
            records,
            "entropy",
            "entropy/zstd_huf0/encode_64kib",
            "ns/byte",
            params,
            || {
                black_box(huf0_wksp.compress(black_box(&block), &mut huf0_comp_buf));
            },
        );
        measure_bench(
            records,
            "entropy",
            "entropy/zstd_huf0/decode_64kib",
            "ns/byte",
            params,
            || {
                black_box(huf0_wksp.decompress(black_box(&huf0_compressed), &mut huf0_decomp_buf));
            },
        );
    }

    // 6. Competitor: libzstd raw FSE (shared ZstdFseWorkspace)
    {
        let mut fse_wksp = ZstdFseWorkspace::new();
        let max_dst = block_size + (block_size >> 7) + 1024;
        let mut zfse_compressed = vec![0u8; max_dst];
        let zfse_len = fse_wksp.compress(&block, &mut zfse_compressed);
        zfse_compressed.truncate(zfse_len);
        let mut zfse_check = vec![0u8; block_size];
        fse_wksp.decompress(&zfse_compressed, &mut zfse_check);
        assert_eq!(zfse_check, block);
        record_space_metric(
            space,
            "entropy/zstd_fse_bits_per_byte",
            (zfse_compressed.len() as f64 * 8.0) / (block_size as f64),
        );
        let mut zfse_comp_buf = vec![0u8; max_dst];
        let mut zfse_decomp_buf = vec![0u8; block_size];
        measure_bench(
            records,
            "entropy",
            "entropy/zstd_fse/encode_64kib",
            "ns/byte",
            params,
            || {
                black_box(fse_wksp.compress(black_box(&block), &mut zfse_comp_buf));
            },
        );
        measure_bench(
            records,
            "entropy",
            "entropy/zstd_fse/decode_64kib",
            "ns/byte",
            params,
            || {
                black_box(fse_wksp.decompress(black_box(&zfse_compressed), &mut zfse_decomp_buf));
            },
        );
    }
}
