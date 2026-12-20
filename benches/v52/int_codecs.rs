//! Wave 1B: Integer Bit-Packing (`SimdBitPack256` vs `bitpacking::BitPacker4x` & `BitPacker8x`,
//! plus 7 ordinary gated multi-width decode rows `decode_w{1,4,8,13,17,24,31}`).

use std::collections::BTreeMap;
use std::hint::black_box;

use bitpacking::{BitPacker, BitPacker4x, BitPacker8x};
use zipora::compression::{BitPackedStream, SimdBitPack256};

use crate::common::*;

pub fn bench_v52_int_codecs(
    records: &mut Vec<BenchRecord>,
    space: &mut BTreeMap<String, f64>,
    sizes: SuiteSizes,
) {
    trim_allocator_arena();
    let n = sizes.int_codec_elements;
    let sorted_u32 = gen_uniform_sparse(n, 120, SEED_BASE ^ 0x08);
    let mut params = BenchParams::fast(n as u64, n as u64).with_threshold(9.0);
    params.trials = 11;
    params.bursts_per_trial = 8;

    let mut svb_into_params = BenchParams::fast(n as u64, (n * 32) as u64).with_threshold(9.0);
    svb_into_params.warmup_calls = 2;
    svb_into_params.trials = 11;
    svb_into_params.bursts_per_trial = 4;

    let mut svb_deltas_params = BenchParams::fast(n as u64, (n * 16) as u64).with_threshold(9.0);
    svb_deltas_params.warmup_calls = 2;
    svb_deltas_params.trials = 11;
    svb_deltas_params.bursts_per_trial = 4;

    // 1. Zipora SimdBitPack256 (1 instance)
    {
        let bp_stream = BitPackedStream::encode_deltas(&sorted_u32);
        record_space_metric(
            space,
            "int_codecs/simd_bitpack256_bits_per_int",
            ((bp_stream.data.len() + bp_stream.widths.len()) as f64 * 8.0) / (n as f64),
        );
        let mut bp_out_backing = vec![0u32; n + 15];
        let bp_out_off = bp_out_backing.as_ptr().align_offset(64);
        let bp_out = &mut bp_out_backing[bp_out_off..bp_out_off + n];
        assert!(bp_out.as_ptr().addr().is_multiple_of(64));

        measure_bench(
            records,
            "int_codecs",
            "int_codecs/simd_bitpack256/encode_deltas",
            "ns/int",
            params,
            || {
                let encoded = BitPackedStream::encode_deltas(black_box(&sorted_u32));
                black_box(encoded.data.len() + encoded.widths.len());
            },
        );
        measure_bench(
            records,
            "int_codecs",
            "int_codecs/simd_bitpack256/decode_into",
            "ns/int",
            svb_into_params,
            || {
                for _ in 0..32usize {
                    let decoded = black_box(&bp_stream).decode_into(bp_out).unwrap();
                    black_box(decoded);
                }
            },
        );
        measure_bench(
            records,
            "int_codecs",
            "int_codecs/simd_bitpack256/decode_deltas",
            "ns/int",
            svb_deltas_params,
            || {
                for _ in 0..16usize {
                    let decoded = black_box(&bp_stream).decode_deltas().unwrap();
                    black_box(decoded.len());
                }
            },
        );

        // 7 ordinary gated multi-width decode rows (`max_regression_pct: 9.0`).
        let num_w_blocks = (n / SimdBitPack256::BLOCK_LEN).max(1);
        let w_elems = num_w_blocks * SimdBitPack256::BLOCK_LEN;
        let mut w_params =
            BenchParams::fast(w_elems as u64, (w_elems * 128) as u64).with_threshold(9.0);
        w_params.warmup_calls = 4;
        w_params.trials = 11;
        w_params.bursts_per_trial = 8;
        let mut w_out_backing = vec![0u32; w_elems + 15];
        let w_out_off = w_out_backing.as_ptr().align_offset(64);
        let w_out = &mut w_out_backing[w_out_off..w_out_off + w_elems];
        assert!(w_out.as_ptr().addr().is_multiple_of(64));
        for w in [1u8, 4, 8, 13, 17, 24, 31] {
            let mask = (1u32 << w) - 1;
            let raw_w: Vec<u32> = (0..w_elems)
                .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9) ^ (w as u32)) & mask)
                .collect();
            let stream_w = BitPackedStream::encode_raw(&raw_w);
            assert!(stream_w.widths.iter().all(|&bw| bw == w));
            let row_name = format!("int_codecs/simd_bitpack256/decode_w{w}");
            measure_bench(records, "int_codecs", &row_name, "ns/int", w_params, || {
                for _ in 0..128usize {
                    let decoded = black_box(&stream_w).decode_into(w_out).unwrap();
                    black_box(decoded);
                }
            });
        }
    }

    // 2. Competitors: bitpacking::BitPacker4x & BitPacker8x
    bench_bitpacker_impl::<BitPacker4x>(
        records,
        space,
        "bitpacking_4x",
        &sorted_u32,
        n,
        params,
        svb_into_params,
        svb_deltas_params,
    );
    bench_bitpacker_impl::<BitPacker8x>(
        records,
        space,
        "bitpacking_8x",
        &sorted_u32,
        n,
        params,
        svb_into_params,
        svb_deltas_params,
    );
}

#[allow(clippy::too_many_arguments)]
fn bench_bitpacker_impl<B: BitPacker>(
    records: &mut Vec<BenchRecord>,
    space: &mut BTreeMap<String, f64>,
    label_key: &str,
    sorted_u32: &[u32],
    n: usize,
    params: BenchParams,
    svb_into_params: BenchParams,
    svb_deltas_params: BenchParams,
) {
    let bitpacker = B::new();
    let bp_block = B::BLOCK_LEN;
    let num_blocks = n.div_ceil(bp_block);
    let padded_len = num_blocks * bp_block;
    let mut padded_sorted = sorted_u32.to_vec();
    let last_val = *sorted_u32.last().unwrap_or(&0);
    padded_sorted.resize(padded_len, last_val);

    let mut bp_num_bits = Vec::with_capacity(num_blocks);
    let mut bp_compressed = vec![0u8; padded_len * 4];
    let mut bp_len = 0usize;
    let mut init_val = 0u32;
    for b_idx in 0..num_blocks {
        let chunk = &padded_sorted[b_idx * bp_block..(b_idx + 1) * bp_block];
        let nb = bitpacker.num_bits_sorted(init_val, chunk);
        bp_num_bits.push(nb);
        bp_len += bitpacker.compress_sorted(init_val, chunk, &mut bp_compressed[bp_len..], nb);
        init_val = chunk[bp_block - 1];
    }
    bp_compressed.truncate(bp_len);
    record_space_metric(
        space,
        &format!("int_codecs/{label_key}_bits_per_int"),
        ((bp_compressed.len() + bp_num_bits.len()) as f64 * 8.0) / (n as f64),
    );
    let mut bp_out_backing = vec![0u32; padded_len + 15];
    let bp_out_off = bp_out_backing.as_ptr().align_offset(64);
    let bp_out = &mut bp_out_backing[bp_out_off..bp_out_off + padded_len];
    assert!(bp_out.as_ptr().addr().is_multiple_of(64));

    measure_bench(
        records,
        "int_codecs",
        &format!("int_codecs/{label_key}/encode_deltas"),
        "ns/int",
        params,
        || {
            let src = black_box(&padded_sorted);
            let mut num_bits_vec = Vec::with_capacity(num_blocks);
            let mut out_buf = vec![0u8; padded_len * 4];
            let mut pos = 0usize;
            let mut initial = 0u32;
            for b_idx in 0..num_blocks {
                let chunk = &src[b_idx * bp_block..(b_idx + 1) * bp_block];
                let nb = bitpacker.num_bits_sorted(initial, chunk);
                num_bits_vec.push(nb);
                pos += bitpacker.compress_sorted(initial, chunk, &mut out_buf[pos..], nb);
                initial = chunk[bp_block - 1];
            }
            out_buf.truncate(pos);
            black_box(out_buf.len() + num_bits_vec.len());
        },
    );
    measure_bench(
        records,
        "int_codecs",
        &format!("int_codecs/{label_key}/decode_into"),
        "ns/int",
        svb_into_params,
        || {
            for _ in 0..32usize {
                let comp = black_box(&bp_compressed);
                let nbs = black_box(&bp_num_bits);
                let mut pos = 0usize;
                for (b_idx, &nb) in nbs.iter().enumerate() {
                    let dst = &mut bp_out[b_idx * bp_block..(b_idx + 1) * bp_block];
                    pos += bitpacker.decompress(&comp[pos..], dst, nb);
                }
                black_box(pos);
            }
        },
    );
    measure_bench(
        records,
        "int_codecs",
        &format!("int_codecs/{label_key}/decode_deltas"),
        "ns/int",
        svb_deltas_params,
        || {
            for _ in 0..16usize {
                let comp = black_box(&bp_compressed);
                let nbs = black_box(&bp_num_bits);
                let mut out = vec![0u32; padded_len];
                let mut pos = 0usize;
                let mut initial = 0u32;
                for (b_idx, &nb) in nbs.iter().enumerate() {
                    let dst = &mut out[b_idx * bp_block..(b_idx + 1) * bp_block];
                    pos += bitpacker.decompress_sorted(initial, &comp[pos..], dst, nb);
                    initial = dst[bp_block - 1];
                }
                out.truncate(n);
                black_box(pos + out.len());
            }
        },
    );
}
