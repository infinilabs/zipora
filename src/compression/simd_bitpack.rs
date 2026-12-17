//! 256-integer SIMD vertical bit-packing (`BP256`, 8 lanes × 32 `u32`s per block).
//!
//! # Layout (`BP256`)
//! Every block encodes `BLOCK_LEN = 256` `u32`s in `32 * bit_width` bytes (`bit_width ∈ 0..=32`):
//! 8 vertical interleaved lanes (`lane = i & 7`), each packing 32 little-endian `bit_width`-bit
//! values consecutively into `bit_width` `u32` words. Byte layout is identical across AVX2,
//! SSE2, and scalar backends.
//!
//! # Narrow `bit_width` and Tail-Padding Contract
//! - `compress` / `compress_sorted` explicitly mask each value or delta to its low `bit_width`
//!   bits (deterministic, non-corrupting across all tiers). Call `num_bits` / `num_bits_sorted`
//!   for lossless width selection.
//! - `compress_sorted` / `decompress_sorted` use `wrapping_sub` / `wrapping_add`, so arbitrary
//!   `u32` sequences including wraparound round-trip losslessly at width `32`.
//! - Final partial blocks in [`BitPackedStream`] pad to 256 elements (`32 * last_width` bytes,
//!   e.g. 10 elements at width 20 uses 640 bytes); use [`crate::compression::stream_vbyte::StreamVByte`]
//!   for very short lists (`< 256` integers).

use crate::error::{Result, ZiporaError};

/// Fixed block size in `u32` elements (`8` lanes × `32` ints).
pub const BLOCK_LEN: usize = 256;

/// Zero-allocation 256-integer SIMD bit-packer (`BP256`).
pub struct SimdBitPack256;

/// Stream of `BP256`-encoded blocks with per-block bit widths.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BitPackedStream {
    /// Bit width (`0..=32`) for each 256-integer block (`len == count.div_ceil(256)`).
    pub widths: Vec<u8>,
    /// Concatenated `BP256` block payloads (`len == sum(w * 32)`).
    pub data: Vec<u8>,
    /// Exact logical number of encoded `u32` elements.
    pub count: usize,
}

#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline(always)]
const fn width_mask(w: u8) -> u32 {
    match w {
        0 => 0,
        32 => u32::MAX,
        _ => (1u32 << w) - 1,
    }
}

#[inline]
fn check_block_args(packed_len: usize, bit_width: u8) -> Result<usize> {
    if bit_width > 32 {
        return Err(ZiporaError::invalid_data(format!(
            "SimdBitPack256 bit_width must be <= 32, got {bit_width}"
        )));
    }
    let expected = (bit_width as usize) * 32;
    if packed_len < expected {
        return Err(ZiporaError::invalid_data(format!(
            "SimdBitPack256 buffer too small: need {expected} bytes for width {bit_width}, got {packed_len}"
        )));
    }
    Ok(expected)
}

// --- Scalar 8-lane reference kernels (100% safe, zero audited bracket indexing) ---

#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline]
fn write_lane_words(packed: &mut [u8], words: &[[u32; 8]], w: usize) {
    for (chunk, word8) in packed
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(words.iter().take(w))
    {
        for (dst4, &val) in chunk.as_chunks_mut::<4>().0.iter_mut().zip(word8.iter()) {
            *dst4 = val.to_le_bytes();
        }
    }
}

#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline]
fn read_lane_words(packed: &[u8], words: &mut [[u32; 8]; 32], w: usize) {
    for (chunk, word8) in packed
        .as_chunks::<32>()
        .0
        .iter()
        .zip(words.iter_mut().take(w))
    {
        for (src4, dst_val) in chunk.as_chunks::<4>().0.iter().zip(word8.iter_mut()) {
            *dst_val = u32::from_le_bytes(*src4);
        }
    }
}

#[cfg(any(not(target_arch = "x86_64"), test))]
fn compress_scalar_from_groups(groups: &[[u32; 8]; 32], packed: &mut [u8], bit_width: u8) {
    let w = bit_width as usize;
    if w == 0 {
        return;
    }
    if w == 32 {
        write_lane_words(packed, groups, 32);
        return;
    }
    let mask = width_mask(bit_width);
    let mut out_words = [[0u32; 8]; 32];
    for (g, grp) in groups.iter().enumerate() {
        let bit_pos = g * w;
        let word_idx = bit_pos / 32;
        let shift = (bit_pos % 32) as u32;
        for (lane, &raw) in grp.iter().enumerate() {
            let v = raw & mask;
            out_words[word_idx][lane] |= v << shift;
            if shift as usize + w > 32 {
                out_words[word_idx + 1][lane] |= v >> (32 - shift);
            }
        }
    }
    write_lane_words(packed, &out_words, w);
}

#[cfg(any(not(target_arch = "x86_64"), test))]
fn compress_scalar(values: &[u32; 256], packed: &mut [u8], bit_width: u8) {
    let mut groups = [[0u32; 8]; 32];
    for (grp, chunk) in groups.iter_mut().zip(values.as_chunks::<8>().0.iter()) {
        *grp = *chunk;
    }
    compress_scalar_from_groups(&groups, packed, bit_width);
}

#[cfg(any(not(target_arch = "x86_64"), test))]
fn compress_sorted_scalar(initial: u32, values: &[u32; 256], packed: &mut [u8], bit_width: u8) {
    let mut groups = [[0u32; 8]; 32];
    let mut prev = initial;
    for (grp, chunk) in groups.iter_mut().zip(values.as_chunks::<8>().0.iter()) {
        for (dst, &cur) in grp.iter_mut().zip(chunk.iter()) {
            *dst = cur.wrapping_sub(prev);
            prev = cur;
        }
    }
    compress_scalar_from_groups(&groups, packed, bit_width);
}

#[cfg(any(not(target_arch = "x86_64"), test))]
fn decompress_scalar(packed: &[u8], out: &mut [u32; 256], bit_width: u8) {
    let w = bit_width as usize;
    if w == 0 {
        out.fill(0);
        return;
    }
    let mut in_words = [[0u32; 8]; 32];
    read_lane_words(packed, &mut in_words, w);
    if w == 32 {
        for (chunk, word8) in out.as_chunks_mut::<8>().0.iter_mut().zip(in_words.iter()) {
            *chunk = *word8;
        }
        return;
    }
    let mask = width_mask(bit_width);
    for (g, chunk) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let bit_pos = g * w;
        let word_idx = bit_pos / 32;
        let shift = (bit_pos % 32) as u32;
        for (lane, dst) in chunk.iter_mut().enumerate() {
            let mut v = in_words[word_idx][lane] >> shift;
            if shift as usize + w > 32 {
                v |= in_words[word_idx + 1][lane] << (32 - shift);
            }
            *dst = v & mask;
        }
    }
}

#[cfg(any(not(target_arch = "x86_64"), test))]
fn decompress_sorted_scalar(initial: u32, packed: &[u8], out: &mut [u32; 256], bit_width: u8) {
    decompress_scalar(packed, out, bit_width);
    let mut acc = initial;
    for slot in out.iter_mut() {
        acc = acc.wrapping_add(*slot);
        *slot = acc;
    }
}

// --- x86_64 SSE2 (2×4-lane) & AVX2 (8-lane, fused prefix sum) specialized across W = 0..=32 ---

#[cfg(target_arch = "x86_64")]
mod x86_kernels {
    use std::arch::x86_64::*;

    macro_rules! for_32_groups {
        ($mac:ident, $w:literal, $($ctx:tt)*) => {
            $mac!(0, $w, $($ctx)*);  $mac!(1, $w, $($ctx)*);  $mac!(2, $w, $($ctx)*);  $mac!(3, $w, $($ctx)*);
            $mac!(4, $w, $($ctx)*);  $mac!(5, $w, $($ctx)*);  $mac!(6, $w, $($ctx)*);  $mac!(7, $w, $($ctx)*);
            $mac!(8, $w, $($ctx)*);  $mac!(9, $w, $($ctx)*);  $mac!(10, $w, $($ctx)*); $mac!(11, $w, $($ctx)*);
            $mac!(12, $w, $($ctx)*); $mac!(13, $w, $($ctx)*); $mac!(14, $w, $($ctx)*); $mac!(15, $w, $($ctx)*);
            $mac!(16, $w, $($ctx)*); $mac!(17, $w, $($ctx)*); $mac!(18, $w, $($ctx)*); $mac!(19, $w, $($ctx)*);
            $mac!(20, $w, $($ctx)*); $mac!(21, $w, $($ctx)*); $mac!(22, $w, $($ctx)*); $mac!(23, $w, $($ctx)*);
            $mac!(24, $w, $($ctx)*); $mac!(25, $w, $($ctx)*); $mac!(26, $w, $($ctx)*); $mac!(27, $w, $($ctx)*);
            $mac!(28, $w, $($ctx)*); $mac!(29, $w, $($ctx)*); $mac!(30, $w, $($ctx)*); $mac!(31, $w, $($ctx)*);
        };
    }

    macro_rules! avx2_pack_step {
        ($g:literal, $w:literal, $src_ptr:expr, $dst_ptr:expr, $mask:expr, $acc:expr, $sorted:expr, $prev:expr) => {{
            const G: usize = $g;
            const W: usize = $w;
            const ELEM_OFF: usize = G * 8;
            const BIT_POS: usize = G * W;
            const WORD_IDX: usize = BIT_POS / 32;
            const BYTE_OFF: usize = WORD_IDX * 32;
            const SHIFT: i32 = (BIT_POS % 32) as i32;
            const RSHIFT: i32 = if SHIFT == 0 { 0 } else { 32 - SHIFT };
            // SAFETY: caller guarantees `$src_ptr` points to 256 `u32`s and `$dst_ptr` has `32 * W` bytes.
            let raw = _mm256_loadu_si256($src_ptr.add(ELEM_OFF).cast::<__m256i>());
            let v_unmasked = if $sorted {
                let shifted = _mm256_alignr_epi8::<12>(
                    raw,
                    _mm256_permute2x128_si256::<0x21>($prev, raw),
                );
                $prev = raw;
                _mm256_sub_epi32(raw, shifted)
            } else {
                raw
            };
            let v = _mm256_and_si256(v_unmasked, $mask);
            if SHIFT == 0 {
                $acc = v;
            } else {
                $acc = _mm256_or_si256($acc, _mm256_slli_epi32::<SHIFT>(v));
            }
            if SHIFT + (W as i32) >= 32 {
                _mm256_storeu_si256($dst_ptr.add(BYTE_OFF).cast::<__m256i>(), $acc);
                if SHIFT + (W as i32) > 32 {
                    $acc = _mm256_srli_epi32::<RSHIFT>(v);
                }
            }
        }};
    }

    macro_rules! avx2_unpack_step {
        ($g:literal, $w:literal, $src_ptr:expr, $dst_ptr:expr, $mask:expr, $cur:expr, $sorted:expr, $carry:expr) => {{
            const G: usize = $g;
            const W: usize = $w;
            const ELEM_OFF: usize = G * 8;
            const BIT_POS: usize = G * W;
            const WORD_IDX: usize = BIT_POS / 32;
            const BYTE_OFF: usize = WORD_IDX * 32;
            const NEXT_BYTE_OFF: usize = (WORD_IDX + 1) * 32;
            const SHIFT: i32 = (BIT_POS % 32) as i32;
            const LO_BITS: i32 = if SHIFT == 0 { 0 } else { 32 - SHIFT };
            if SHIFT == 0 {
                $cur = _mm256_loadu_si256($src_ptr.add(BYTE_OFF).cast::<__m256i>());
            }
            let v = if SHIFT + (W as i32) <= 32 {
                if SHIFT == 0 {
                    _mm256_and_si256($cur, $mask)
                } else {
                    _mm256_and_si256(_mm256_srli_epi32::<SHIFT>($cur), $mask)
                }
            } else {
                let lo = _mm256_srli_epi32::<SHIFT>($cur);
                $cur = _mm256_loadu_si256($src_ptr.add(NEXT_BYTE_OFF).cast::<__m256i>());
                _mm256_and_si256(
                    _mm256_or_si256(lo, _mm256_slli_epi32::<LO_BITS>($cur)),
                    $mask,
                )
            };
            let out_v = if $sorted {
                // Fused 8-lane Kogge-Stone wrapping prefix sum with 1-cycle decoupled carry.
                let t1 = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
                let t2 = _mm256_add_epi32(t1, _mm256_slli_si256::<8>(t1));
                let s = _mm256_shuffle_epi32::<0xFF>(t2);
                let s_lo = _mm256_castsi256_si128(s);
                let s_hi = _mm256_extracti128_si256::<1>(s);
                let tot = _mm_add_epi32(s_lo, s_hi);
                let c_hi = _mm_add_epi32($carry, s_lo);
                let offset = _mm256_set_m128i(c_hi, $carry);
                $carry = _mm_add_epi32($carry, tot);
                _mm256_add_epi32(t2, offset)
            } else {
                v
            };
            _mm256_storeu_si256($dst_ptr.add(ELEM_OFF).cast::<__m256i>(), out_v);
        }};
    }

    macro_rules! sse2_pack_step {
        ($g:literal, $w:literal, $src_ptr:expr, $dst_ptr:expr, $mask:expr, $acc0:expr, $acc1:expr, $sorted:expr, $prev1:expr) => {{
            const G: usize = $g;
            const W: usize = $w;
            const ELEM_OFF0: usize = G * 8;
            const ELEM_OFF1: usize = ELEM_OFF0 + 4;
            const BIT_POS: usize = G * W;
            const WORD_IDX: usize = BIT_POS / 32;
            const BYTE_OFF0: usize = WORD_IDX * 32;
            const BYTE_OFF1: usize = BYTE_OFF0 + 16;
            const SHIFT: i32 = (BIT_POS % 32) as i32;
            const RSHIFT: i32 = if SHIFT == 0 { 0 } else { 32 - SHIFT };
            let raw0 = _mm_loadu_si128($src_ptr.add(ELEM_OFF0).cast::<__m128i>());
            let raw1 = _mm_loadu_si128($src_ptr.add(ELEM_OFF1).cast::<__m128i>());
            let (v0_raw, v1_raw) = if $sorted {
                let s0 = _mm_or_si128(_mm_slli_si128::<4>(raw0), _mm_srli_si128::<12>($prev1));
                let s1 = _mm_or_si128(_mm_slli_si128::<4>(raw1), _mm_srli_si128::<12>(raw0));
                $prev1 = raw1;
                (_mm_sub_epi32(raw0, s0), _mm_sub_epi32(raw1, s1))
            } else {
                (raw0, raw1)
            };
            let v0 = _mm_and_si128(v0_raw, $mask);
            let v1 = _mm_and_si128(v1_raw, $mask);
            if SHIFT == 0 {
                $acc0 = v0;
                $acc1 = v1;
            } else {
                $acc0 = _mm_or_si128($acc0, _mm_slli_epi32::<SHIFT>(v0));
                $acc1 = _mm_or_si128($acc1, _mm_slli_epi32::<SHIFT>(v1));
            }
            if SHIFT + (W as i32) >= 32 {
                _mm_storeu_si128($dst_ptr.add(BYTE_OFF0).cast::<__m128i>(), $acc0);
                _mm_storeu_si128($dst_ptr.add(BYTE_OFF1).cast::<__m128i>(), $acc1);
                if SHIFT + (W as i32) > 32 {
                    $acc0 = _mm_srli_epi32::<RSHIFT>(v0);
                    $acc1 = _mm_srli_epi32::<RSHIFT>(v1);
                }
            }
        }};
    }

    macro_rules! sse2_unpack_step {
        ($g:literal, $w:literal, $src_ptr:expr, $dst_ptr:expr, $mask:expr, $cur0:expr, $cur1:expr, $sorted:expr, $carry:expr) => {{
            const G: usize = $g;
            const W: usize = $w;
            const ELEM_OFF0: usize = G * 8;
            const ELEM_OFF1: usize = ELEM_OFF0 + 4;
            const BIT_POS: usize = G * W;
            const WORD_IDX: usize = BIT_POS / 32;
            const BYTE_OFF0: usize = WORD_IDX * 32;
            const BYTE_OFF1: usize = BYTE_OFF0 + 16;
            const NEXT_BYTE_OFF0: usize = (WORD_IDX + 1) * 32;
            const NEXT_BYTE_OFF1: usize = NEXT_BYTE_OFF0 + 16;
            const SHIFT: i32 = (BIT_POS % 32) as i32;
            const LO_BITS: i32 = if SHIFT == 0 { 0 } else { 32 - SHIFT };
            if SHIFT == 0 {
                $cur0 = _mm_loadu_si128($src_ptr.add(BYTE_OFF0).cast::<__m128i>());
                $cur1 = _mm_loadu_si128($src_ptr.add(BYTE_OFF1).cast::<__m128i>());
            }
            let (v0, v1) = if SHIFT + (W as i32) <= 32 {
                if SHIFT == 0 {
                    (_mm_and_si128($cur0, $mask), _mm_and_si128($cur1, $mask))
                } else {
                    (
                        _mm_and_si128(_mm_srli_epi32::<SHIFT>($cur0), $mask),
                        _mm_and_si128(_mm_srli_epi32::<SHIFT>($cur1), $mask),
                    )
                }
            } else {
                let lo0 = _mm_srli_epi32::<SHIFT>($cur0);
                let lo1 = _mm_srli_epi32::<SHIFT>($cur1);
                $cur0 = _mm_loadu_si128($src_ptr.add(NEXT_BYTE_OFF0).cast::<__m128i>());
                $cur1 = _mm_loadu_si128($src_ptr.add(NEXT_BYTE_OFF1).cast::<__m128i>());
                (
                    _mm_and_si128(_mm_or_si128(lo0, _mm_slli_epi32::<LO_BITS>($cur0)), $mask),
                    _mm_and_si128(_mm_or_si128(lo1, _mm_slli_epi32::<LO_BITS>($cur1)), $mask),
                )
            };
            let (out0, out1) = if $sorted {
                let a0 = _mm_add_epi32(v0, _mm_slli_si128::<4>(v0));
                let a1 = _mm_add_epi32(a0, _mm_slli_si128::<8>(a0));
                let a_tot = _mm_shuffle_epi32::<0xFF>(a1);
                let b0 = _mm_add_epi32(v1, _mm_slli_si128::<4>(v1));
                let b1 = _mm_add_epi32(b0, _mm_slli_si128::<8>(b0));
                let b_tot = _mm_shuffle_epi32::<0xFF>(b1);
                let tot = _mm_add_epi32(a_tot, b_tot);
                let r0 = _mm_add_epi32(a1, $carry);
                let c0 = _mm_add_epi32($carry, a_tot);
                let r1 = _mm_add_epi32(b1, c0);
                $carry = _mm_add_epi32($carry, tot);
                (r0, r1)
            } else {
                (v0, v1)
            };
            _mm_storeu_si128($dst_ptr.add(ELEM_OFF0).cast::<__m128i>(), out0);
            _mm_storeu_si128($dst_ptr.add(ELEM_OFF1).cast::<__m128i>(), out1);
        }};
    }

    macro_rules! define_per_width_kernels {
        ($(($w:literal, $ap:ident, $au:ident, $sp:ident, $su:ident)),+ $(,)?) => {
            $(
                /// # Safety
                /// Caller must ensure `avx2` is supported on the CPU and `packed.len() >= 32 * $w`.
                #[inline(never)]
                #[target_feature(enable = "avx2")]
                #[allow(unused_assignments)] // unrolled 32-group macro initializes and updates accumulators/prev across all steps
                unsafe fn $ap<const SORTED: bool>(initial: u32, values: &[u32; 256], packed: &mut [u8]) {
                    let mask = _mm256_set1_epi32(((1u32 << $w) - 1) as i32);
                    let mut acc = _mm256_setzero_si256();
                    let mut prev = _mm256_set1_epi32(initial as i32);
                    let src_ptr = values.as_ptr();
                    let dst_ptr = packed.as_mut_ptr();
                    // SAFETY: `values` has 256 `u32`s and caller guarantees `packed.len() >= 32 * $w`.
                    unsafe {
                        for_32_groups!(avx2_pack_step, $w, src_ptr, dst_ptr, mask, acc, SORTED, prev);
                    }
                }

                /// # Safety
                /// Caller must ensure `avx2` is supported on the CPU and `packed.len() >= 32 * $w`.
                #[inline(never)]
                #[target_feature(enable = "avx2")]
                #[allow(unused_assignments)] // unrolled 32-group macro initializes and updates cur/carry across all steps
                unsafe fn $au<const SORTED: bool>(initial: u32, packed: &[u8], out: &mut [u32; 256]) {
                    let mask = _mm256_set1_epi32(((1u32 << $w) - 1) as i32);
                    let mut cur = _mm256_setzero_si256();
                    let mut carry = _mm_set1_epi32(initial as i32);
                    let src_ptr = packed.as_ptr();
                    let dst_ptr = out.as_mut_ptr();
                    // SAFETY: caller guarantees `packed.len() >= 32 * $w` and `out` has 256 `u32`s.
                    unsafe {
                        for_32_groups!(avx2_unpack_step, $w, src_ptr, dst_ptr, mask, cur, SORTED, carry);
                    }
                }

                /// # Safety
                /// Caller must ensure `sse2` is supported on the CPU and `packed.len() >= 32 * $w`.
                #[inline(never)]
                #[target_feature(enable = "sse2")]
                #[allow(unused_assignments)] // unrolled 32-group macro initializes and updates accumulators/prev1 across all steps
                unsafe fn $sp<const SORTED: bool>(initial: u32, values: &[u32; 256], packed: &mut [u8]) {
                    let mask = _mm_set1_epi32(((1u32 << $w) - 1) as i32);
                    let mut acc0 = _mm_setzero_si128();
                    let mut acc1 = _mm_setzero_si128();
                    let mut prev1 = _mm_set1_epi32(initial as i32);
                    let src_ptr = values.as_ptr();
                    let dst_ptr = packed.as_mut_ptr();
                    // SAFETY: `values` has 256 `u32`s and caller guarantees `packed.len() >= 32 * $w`.
                    unsafe {
                        for_32_groups!(sse2_pack_step, $w, src_ptr, dst_ptr, mask, acc0, acc1, SORTED, prev1);
                    }
                }

                /// # Safety
                /// Caller must ensure `sse2` is supported on the CPU and `packed.len() >= 32 * $w`.
                #[inline(never)]
                #[target_feature(enable = "sse2")]
                #[allow(unused_assignments)] // unrolled 32-group macro initializes and updates cur0/cur1/carry across all steps
                unsafe fn $su<const SORTED: bool>(initial: u32, packed: &[u8], out: &mut [u32; 256]) {
                    let mask = _mm_set1_epi32(((1u32 << $w) - 1) as i32);
                    let mut cur0 = _mm_setzero_si128();
                    let mut cur1 = _mm_setzero_si128();
                    let mut carry = _mm_set1_epi32(initial as i32);
                    let src_ptr = packed.as_ptr();
                    let dst_ptr = out.as_mut_ptr();
                    // SAFETY: caller guarantees `packed.len() >= 32 * $w` and `out` has 256 `u32`s.
                    unsafe {
                        for_32_groups!(sse2_unpack_step, $w, src_ptr, dst_ptr, mask, cur0, cur1, SORTED, carry);
                    }
                }
            )+

            struct Avx2Table<const SORTED: bool>;
            impl<const SORTED: bool> Avx2Table<SORTED> {
                const PACK: [unsafe fn(u32, &[u32; 256], &mut [u8]); 31] = [$($ap::<SORTED>,)+];
                const UNPACK: [unsafe fn(u32, &[u8], &mut [u32; 256]); 31] = [$($au::<SORTED>,)+];
            }

            struct Sse2Table<const SORTED: bool>;
            impl<const SORTED: bool> Sse2Table<SORTED> {
                const PACK: [unsafe fn(u32, &[u32; 256], &mut [u8]); 31] = [$($sp::<SORTED>,)+];
                const UNPACK: [unsafe fn(u32, &[u8], &mut [u32; 256]); 31] = [$($su::<SORTED>,)+];
            }

            /// # Safety
            /// Caller must ensure `avx2` is supported, `bit_width` in `1..=31`, and `packed.len() >= 32 * bit_width`.
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn dispatch_avx2_pack<const SORTED: bool>(initial: u32, values: &[u32; 256], packed: &mut [u8], bit_width: u8) {
                if let Some(&f) = Avx2Table::<SORTED>::PACK.get((bit_width - 1) as usize) {
                    // SAFETY: caller guarantees `avx2` support, `bit_width` in `1..=31`, and `packed.len() >= 32 * bit_width`.
                    unsafe { f(initial, values, packed) };
                }
            }

            /// # Safety
            /// Caller must ensure `avx2` is supported, `bit_width` in `1..=31`, and `packed.len() >= 32 * bit_width`.
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn dispatch_avx2_unpack<const SORTED: bool>(initial: u32, packed: &[u8], out: &mut [u32; 256], bit_width: u8) {
                if let Some(&f) = Avx2Table::<SORTED>::UNPACK.get((bit_width - 1) as usize) {
                    // SAFETY: caller guarantees `avx2` support, `bit_width` in `1..=31`, and `packed.len() >= 32 * bit_width`.
                    unsafe { f(initial, packed, out) };
                }
            }

            /// # Safety
            /// Caller must ensure `sse2` is supported, `bit_width` in `1..=31`, and `packed.len() >= 32 * bit_width`.
            #[inline]
            #[target_feature(enable = "sse2")]
            unsafe fn dispatch_sse2_pack<const SORTED: bool>(initial: u32, values: &[u32; 256], packed: &mut [u8], bit_width: u8) {
                if let Some(&f) = Sse2Table::<SORTED>::PACK.get((bit_width - 1) as usize) {
                    // SAFETY: caller guarantees `sse2` support, `bit_width` in `1..=31`, and `packed.len() >= 32 * bit_width`.
                    unsafe { f(initial, values, packed) };
                }
            }

            /// # Safety
            /// Caller must ensure `sse2` is supported, `bit_width` in `1..=31`, and `packed.len() >= 32 * bit_width`.
            #[inline]
            #[target_feature(enable = "sse2")]
            unsafe fn dispatch_sse2_unpack<const SORTED: bool>(initial: u32, packed: &[u8], out: &mut [u32; 256], bit_width: u8) {
                if let Some(&f) = Sse2Table::<SORTED>::UNPACK.get((bit_width - 1) as usize) {
                    // SAFETY: caller guarantees `sse2` support, `bit_width` in `1..=31`, and `packed.len() >= 32 * bit_width`.
                    unsafe { f(initial, packed, out) };
                }
            }
        };
    }

    // One private #[inline(never)] function per width isolates dev-profile stack frames instead of
    // summing all 31 unrolled arms into a single function frame.
    define_per_width_kernels!(
        (1, ap1, au1, sp1, su1),
        (2, ap2, au2, sp2, su2),
        (3, ap3, au3, sp3, su3),
        (4, ap4, au4, sp4, su4),
        (5, ap5, au5, sp5, su5),
        (6, ap6, au6, sp6, su6),
        (7, ap7, au7, sp7, su7),
        (8, ap8, au8, sp8, su8),
        (9, ap9, au9, sp9, su9),
        (10, ap10, au10, sp10, su10),
        (11, ap11, au11, sp11, su11),
        (12, ap12, au12, sp12, su12),
        (13, ap13, au13, sp13, su13),
        (14, ap14, au14, sp14, su14),
        (15, ap15, au15, sp15, su15),
        (16, ap16, au16, sp16, su16),
        (17, ap17, au17, sp17, su17),
        (18, ap18, au18, sp18, su18),
        (19, ap19, au19, sp19, su19),
        (20, ap20, au20, sp20, su20),
        (21, ap21, au21, sp21, su21),
        (22, ap22, au22, sp22, su22),
        (23, ap23, au23, sp23, su23),
        (24, ap24, au24, sp24, su24),
        (25, ap25, au25, sp25, su25),
        (26, ap26, au26, sp26, su26),
        (27, ap27, au27, sp27, su27),
        (28, ap28, au28, sp28, su28),
        (29, ap29, au29, sp29, su29),
        (30, ap30, au30, sp30, su30),
        (31, ap31, au31, sp31, su31),
    );

    /// # Safety
    /// Caller must ensure `avx2` is supported on the CPU and `packed.len() >= 32 * (bit_width as usize)` with `bit_width <= 32`.
    #[target_feature(enable = "avx2")]
    #[allow(unused_assignments)] // `prev` is unused on the final iteration and when `SORTED == false`
    pub unsafe fn compress_avx2_inner<const SORTED: bool>(
        initial: u32,
        values: &[u32; 256],
        packed: &mut [u8],
        bit_width: u8,
    ) {
        if bit_width == 0 {
            return;
        }
        if bit_width == 32 {
            let mut prev = _mm256_set1_epi32(initial as i32);
            let src_ptr = values.as_ptr();
            let dst_ptr = packed.as_mut_ptr();
            for g in 0..32usize {
                // SAFETY: `g < 32`, `values` has 256 `u32`s and `packed` has `>= 1024` bytes.
                unsafe {
                    let raw = _mm256_loadu_si256(src_ptr.add(g * 8).cast::<__m256i>());
                    let out_v = if SORTED {
                        let shifted = _mm256_alignr_epi8::<12>(
                            raw,
                            _mm256_permute2x128_si256::<0x21>(prev, raw),
                        );
                        prev = raw;
                        _mm256_sub_epi32(raw, shifted)
                    } else {
                        raw
                    };
                    _mm256_storeu_si256(dst_ptr.add(g * 32).cast::<__m256i>(), out_v);
                }
            }
            return;
        }
        // SAFETY: `bit_width` is in `1..=31`, `values` has 256 `u32`s, and `packed.len() >= 32 * bit_width`.
        unsafe {
            dispatch_avx2_pack::<SORTED>(initial, values, packed, bit_width);
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` is supported on the CPU and `packed.len() >= 32 * (bit_width as usize)` with `bit_width <= 32`.
    #[target_feature(enable = "avx2")]
    #[allow(unused_assignments)] // `carry` is unused on the final iteration and when `SORTED == false`
    pub unsafe fn decompress_avx2_inner<const SORTED: bool>(
        initial: u32,
        packed: &[u8],
        out: &mut [u32; 256],
        bit_width: u8,
    ) {
        if bit_width == 0 {
            out.fill(if SORTED { initial } else { 0 });
            return;
        }
        if bit_width == 32 {
            let mut carry = _mm_set1_epi32(initial as i32);
            let src_ptr = packed.as_ptr();
            let dst_ptr = out.as_mut_ptr();
            for g in 0..32usize {
                // SAFETY: `g < 32`, `packed` has `>= 1024` bytes and `out` has 256 `u32`s.
                unsafe {
                    let v = _mm256_loadu_si256(src_ptr.add(g * 32).cast::<__m256i>());
                    let out_v = if SORTED {
                        let t1 = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
                        let t2 = _mm256_add_epi32(t1, _mm256_slli_si256::<8>(t1));
                        let s = _mm256_shuffle_epi32::<0xFF>(t2);
                        let s_lo = _mm256_castsi256_si128(s);
                        let s_hi = _mm256_extracti128_si256::<1>(s);
                        let tot = _mm_add_epi32(s_lo, s_hi);
                        let c_hi = _mm_add_epi32(carry, s_lo);
                        let offset = _mm256_set_m128i(c_hi, carry);
                        carry = _mm_add_epi32(carry, tot);
                        _mm256_add_epi32(t2, offset)
                    } else {
                        v
                    };
                    _mm256_storeu_si256(dst_ptr.add(g * 8).cast::<__m256i>(), out_v);
                }
            }
            return;
        }
        // SAFETY: `bit_width` is in `1..=31`, `packed.len() >= 32 * bit_width`, and `out` has 256 `u32`s.
        unsafe {
            dispatch_avx2_unpack::<SORTED>(initial, packed, out, bit_width);
        }
    }

    /// # Safety
    /// Caller must ensure `sse2` is supported on the CPU (baseline on `x86_64`) and `packed.len() >= 32 * (bit_width as usize)` with `bit_width <= 32`.
    #[target_feature(enable = "sse2")]
    #[allow(unused_assignments)] // `prev1` is unused on the final iteration and when `SORTED == false`
    pub unsafe fn compress_sse2_inner<const SORTED: bool>(
        initial: u32,
        values: &[u32; 256],
        packed: &mut [u8],
        bit_width: u8,
    ) {
        if bit_width == 0 {
            return;
        }
        if bit_width == 32 {
            let mut prev1 = _mm_set1_epi32(initial as i32);
            let src_ptr = values.as_ptr();
            let dst_ptr = packed.as_mut_ptr();
            for g in 0..32usize {
                // SAFETY: `g < 32`, `values` has 256 `u32`s and `packed` has `>= 1024` bytes.
                unsafe {
                    let raw0 = _mm_loadu_si128(src_ptr.add(g * 8).cast::<__m128i>());
                    let raw1 = _mm_loadu_si128(src_ptr.add(g * 8 + 4).cast::<__m128i>());
                    let (o0, o1) = if SORTED {
                        let s0 =
                            _mm_or_si128(_mm_slli_si128::<4>(raw0), _mm_srli_si128::<12>(prev1));
                        let s1 =
                            _mm_or_si128(_mm_slli_si128::<4>(raw1), _mm_srli_si128::<12>(raw0));
                        prev1 = raw1;
                        (_mm_sub_epi32(raw0, s0), _mm_sub_epi32(raw1, s1))
                    } else {
                        (raw0, raw1)
                    };
                    _mm_storeu_si128(dst_ptr.add(g * 32).cast::<__m128i>(), o0);
                    _mm_storeu_si128(dst_ptr.add(g * 32 + 16).cast::<__m128i>(), o1);
                }
            }
            return;
        }
        // SAFETY: `bit_width` is in `1..=31`, `values` has 256 `u32`s, and `packed.len() >= 32 * bit_width`.
        unsafe {
            dispatch_sse2_pack::<SORTED>(initial, values, packed, bit_width);
        }
    }

    /// # Safety
    /// Caller must ensure `sse2` is supported on the CPU (baseline on `x86_64`) and `packed.len() >= 32 * (bit_width as usize)` with `bit_width <= 32`.
    #[target_feature(enable = "sse2")]
    #[allow(unused_assignments)] // `carry` is unused on the final iteration and when `SORTED == false`
    pub unsafe fn decompress_sse2_inner<const SORTED: bool>(
        initial: u32,
        packed: &[u8],
        out: &mut [u32; 256],
        bit_width: u8,
    ) {
        if bit_width == 0 {
            out.fill(if SORTED { initial } else { 0 });
            return;
        }
        if bit_width == 32 {
            let mut carry = _mm_set1_epi32(initial as i32);
            let src_ptr = packed.as_ptr();
            let dst_ptr = out.as_mut_ptr();
            for g in 0..32usize {
                // SAFETY: `g < 32`, `packed` has `>= 1024` bytes and `out` has 256 `u32`s.
                unsafe {
                    let v0 = _mm_loadu_si128(src_ptr.add(g * 32).cast::<__m128i>());
                    let v1 = _mm_loadu_si128(src_ptr.add(g * 32 + 16).cast::<__m128i>());
                    let (o0, o1) = if SORTED {
                        let a0 = _mm_add_epi32(v0, _mm_slli_si128::<4>(v0));
                        let a1 = _mm_add_epi32(a0, _mm_slli_si128::<8>(a0));
                        let a_tot = _mm_shuffle_epi32::<0xFF>(a1);
                        let b0 = _mm_add_epi32(v1, _mm_slli_si128::<4>(v1));
                        let b1 = _mm_add_epi32(b0, _mm_slli_si128::<8>(b0));
                        let b_tot = _mm_shuffle_epi32::<0xFF>(b1);
                        let tot = _mm_add_epi32(a_tot, b_tot);
                        let r0 = _mm_add_epi32(a1, carry);
                        let c0 = _mm_add_epi32(carry, a_tot);
                        let r1 = _mm_add_epi32(b1, c0);
                        carry = _mm_add_epi32(carry, tot);
                        (r0, r1)
                    } else {
                        (v0, v1)
                    };
                    _mm_storeu_si128(dst_ptr.add(g * 8).cast::<__m128i>(), o0);
                    _mm_storeu_si128(dst_ptr.add(g * 8 + 4).cast::<__m128i>(), o1);
                }
            }
            return;
        }
        // SAFETY: `bit_width` is in `1..=31`, `packed.len() >= 32 * bit_width`, and `out` has 256 `u32`s.
        unsafe {
            dispatch_sse2_unpack::<SORTED>(initial, packed, out, bit_width);
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` is supported on the CPU, every `w` in `widths` satisfies `w <= 32`,
    /// `widths.len() == out_blocks.len()`, and `packed.len() >= sum(w * 32)`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn decompress_blocks_avx2<const SORTED: bool>(
        mut prev: u32,
        widths: &[u8],
        packed: &[u8],
        out_blocks: &mut [[u32; 256]],
    ) -> (usize, u32) {
        let mut rest = packed;
        let mut consumed = 0usize;
        for (&w, dst_arr) in widths.iter().zip(out_blocks.iter_mut()) {
            let byte_len = (w as usize) * 32;
            let Some((block_bytes, next)) = rest.split_at_checked(byte_len) else {
                break;
            };
            rest = next;
            consumed += byte_len;
            // SAFETY: `avx2` is enabled on this function, `w <= 32`, and `block_bytes.len() == 32 * w`.
            unsafe { decompress_avx2_inner::<SORTED>(prev, block_bytes, dst_arr, w) };
            if SORTED {
                prev = dst_arr[255];
            }
        }
        (consumed, prev)
    }

    /// # Safety
    /// Caller must ensure `sse2` is supported on the CPU, every `w` in `widths` satisfies `w <= 32`,
    /// `widths.len() == out_blocks.len()`, and `packed.len() >= sum(w * 32)`.
    #[target_feature(enable = "sse2")]
    pub unsafe fn decompress_blocks_sse2<const SORTED: bool>(
        mut prev: u32,
        widths: &[u8],
        packed: &[u8],
        out_blocks: &mut [[u32; 256]],
    ) -> (usize, u32) {
        let mut rest = packed;
        let mut consumed = 0usize;
        for (&w, dst_arr) in widths.iter().zip(out_blocks.iter_mut()) {
            let byte_len = (w as usize) * 32;
            let Some((block_bytes, next)) = rest.split_at_checked(byte_len) else {
                break;
            };
            rest = next;
            consumed += byte_len;
            // SAFETY: `sse2` is enabled on this function, `w <= 32`, and `block_bytes.len() == 32 * w`.
            unsafe { decompress_sse2_inner::<SORTED>(prev, block_bytes, dst_arr, w) };
            if SORTED {
                prev = dst_arr[255];
            }
        }
        (consumed, prev)
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
/// # Safety
/// Caller must ensure `packed.len() >= 32 * (bit_width as usize)` and `bit_width <= 32`.
unsafe fn compress_sse2(values: &[u32; 256], packed: &mut [u8], bit_width: u8) {
    // SAFETY: caller upholds bounds and SSE2 is baseline on `x86_64`.
    unsafe { x86_kernels::compress_sse2_inner::<false>(0, values, packed, bit_width) }
}
#[cfg(all(test, target_arch = "x86_64"))]
/// # Safety
/// Caller must ensure `packed.len() >= 32 * (bit_width as usize)` and `bit_width <= 32`.
unsafe fn compress_sorted_sse2(
    initial: u32,
    values: &[u32; 256],
    packed: &mut [u8],
    bit_width: u8,
) {
    // SAFETY: caller upholds bounds and SSE2 is baseline on `x86_64`.
    unsafe { x86_kernels::compress_sse2_inner::<true>(initial, values, packed, bit_width) }
}
#[cfg(all(test, target_arch = "x86_64"))]
/// # Safety
/// Caller must ensure `packed.len() >= 32 * (bit_width as usize)` and `bit_width <= 32`.
unsafe fn decompress_sse2(packed: &[u8], out: &mut [u32; 256], bit_width: u8) {
    // SAFETY: caller upholds bounds and SSE2 is baseline on `x86_64`.
    unsafe { x86_kernels::decompress_sse2_inner::<false>(0, packed, out, bit_width) }
}
#[cfg(all(test, target_arch = "x86_64"))]
/// # Safety
/// Caller must ensure `packed.len() >= 32 * (bit_width as usize)` and `bit_width <= 32`.
unsafe fn decompress_sorted_sse2(initial: u32, packed: &[u8], out: &mut [u32; 256], bit_width: u8) {
    // SAFETY: caller upholds bounds and SSE2 is baseline on `x86_64`.
    unsafe { x86_kernels::decompress_sse2_inner::<true>(initial, packed, out, bit_width) }
}
#[cfg(all(test, target_arch = "x86_64"))]
/// # Safety
/// Caller must ensure `avx2` is supported, `packed.len() >= 32 * (bit_width as usize)`, and `bit_width <= 32`.
unsafe fn compress_avx2(values: &[u32; 256], packed: &mut [u8], bit_width: u8) {
    // SAFETY: caller upholds `avx2` feature and bounds.
    unsafe { x86_kernels::compress_avx2_inner::<false>(0, values, packed, bit_width) }
}
#[cfg(all(test, target_arch = "x86_64"))]
/// # Safety
/// Caller must ensure `avx2` is supported, `packed.len() >= 32 * (bit_width as usize)`, and `bit_width <= 32`.
unsafe fn compress_sorted_avx2(
    initial: u32,
    values: &[u32; 256],
    packed: &mut [u8],
    bit_width: u8,
) {
    // SAFETY: caller upholds `avx2` feature and bounds.
    unsafe { x86_kernels::compress_avx2_inner::<true>(initial, values, packed, bit_width) }
}
#[cfg(all(test, target_arch = "x86_64"))]
/// # Safety
/// Caller must ensure `avx2` is supported, `packed.len() >= 32 * (bit_width as usize)`, and `bit_width <= 32`.
unsafe fn decompress_avx2(packed: &[u8], out: &mut [u32; 256], bit_width: u8) {
    // SAFETY: caller upholds `avx2` feature and bounds.
    unsafe { x86_kernels::decompress_avx2_inner::<false>(0, packed, out, bit_width) }
}
#[cfg(all(test, target_arch = "x86_64"))]
/// # Safety
/// Caller must ensure `avx2` is supported, `packed.len() >= 32 * (bit_width as usize)`, and `bit_width <= 32`.
unsafe fn decompress_sorted_avx2(initial: u32, packed: &[u8], out: &mut [u32; 256], bit_width: u8) {
    // SAFETY: caller upholds `avx2` feature and bounds.
    unsafe { x86_kernels::decompress_avx2_inner::<true>(initial, packed, out, bit_width) }
}

impl SimdBitPack256 {
    /// Number of integers per fixed block (`256`).
    pub const BLOCK_LEN: usize = BLOCK_LEN;

    /// Minimum bit width (`0..=32`) required to represent every value in `values`.
    #[inline]
    pub fn num_bits(values: &[u32; 256]) -> u8 {
        let mut acc = 0u32;
        for &v in values {
            acc |= v;
        }
        (32 - acc.leading_zeros()) as u8
    }

    /// Minimum bit width (`0..=32`) required to represent consecutive `wrapping_sub` deltas from `initial`.
    #[inline]
    pub fn num_bits_sorted(initial: u32, values: &[u32; 256]) -> u8 {
        let mut prev = initial;
        let mut acc = 0u32;
        for &v in values {
            acc |= v.wrapping_sub(prev);
            prev = v;
        }
        (32 - acc.leading_zeros()) as u8
    }

    /// Pack 256 raw `u32` values (each masked to low `bit_width` bits) into `packed`, returning bytes written (`32 * bit_width`).
    #[inline]
    pub fn compress(values: &[u32; 256], packed: &mut [u8], bit_width: u8) -> Result<usize> {
        let expected = check_block_args(packed.len(), bit_width)?;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` detected above and `check_block_args` verified `packed.len() >= 32 * bit_width` and `bit_width <= 32`.
                unsafe { x86_kernels::compress_avx2_inner::<false>(0, values, packed, bit_width) };
                return Ok(expected);
            }
            // SAFETY: SSE2 is mandatory on `x86_64` and `check_block_args` verified bounds.
            unsafe { x86_kernels::compress_sse2_inner::<false>(0, values, packed, bit_width) };
            Ok(expected)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            compress_scalar(values, packed, bit_width);
            Ok(expected)
        }
    }

    /// Pack 256 consecutive `wrapping_sub` deltas from `initial` (masked to low `bit_width` bits) into `packed`.
    #[inline]
    pub fn compress_sorted(
        initial: u32,
        values: &[u32; 256],
        packed: &mut [u8],
        bit_width: u8,
    ) -> Result<usize> {
        let expected = check_block_args(packed.len(), bit_width)?;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` detected above and `check_block_args` verified bounds.
                unsafe {
                    x86_kernels::compress_avx2_inner::<true>(initial, values, packed, bit_width)
                };
                return Ok(expected);
            }
            // SAFETY: SSE2 is mandatory on `x86_64` and `check_block_args` verified bounds.
            unsafe { x86_kernels::compress_sse2_inner::<true>(initial, values, packed, bit_width) };
            Ok(expected)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            compress_sorted_scalar(initial, values, packed, bit_width);
            Ok(expected)
        }
    }

    /// Unpack 256 raw `u32` values from `packed` into `out`, returning bytes consumed (`32 * bit_width`).
    #[inline]
    pub fn decompress(packed: &[u8], out: &mut [u32; 256], bit_width: u8) -> Result<usize> {
        let expected = check_block_args(packed.len(), bit_width)?;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` detected above and `check_block_args` verified bounds.
                unsafe { x86_kernels::decompress_avx2_inner::<false>(0, packed, out, bit_width) };
                return Ok(expected);
            }
            // SAFETY: SSE2 is mandatory on `x86_64` and `check_block_args` verified bounds.
            unsafe { x86_kernels::decompress_sse2_inner::<false>(0, packed, out, bit_width) };
            Ok(expected)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            decompress_scalar(packed, out, bit_width);
            Ok(expected)
        }
    }

    /// Unpack 256 deltas and apply fused `wrapping_add` prefix sum starting from `initial`.
    #[inline]
    pub fn decompress_sorted(
        initial: u32,
        packed: &[u8],
        out: &mut [u32; 256],
        bit_width: u8,
    ) -> Result<usize> {
        let expected = check_block_args(packed.len(), bit_width)?;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` detected above and `check_block_args` verified bounds.
                unsafe {
                    x86_kernels::decompress_avx2_inner::<true>(initial, packed, out, bit_width)
                };
                return Ok(expected);
            }
            // SAFETY: SSE2 is mandatory on `x86_64` and `check_block_args` verified bounds.
            unsafe { x86_kernels::decompress_sse2_inner::<true>(initial, packed, out, bit_width) };
            Ok(expected)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            decompress_sorted_scalar(initial, packed, out, bit_width);
            Ok(expected)
        }
    }
}

impl BitPackedStream {
    fn validate(&self) -> Result<()> {
        let expected_blocks = self.count.div_ceil(BLOCK_LEN);
        if self.widths.len() != expected_blocks {
            return Err(ZiporaError::invalid_data(format!(
                "BitPackedStream widths.len() ({}) != expected blocks ({expected_blocks}) for count {}",
                self.widths.len(),
                self.count
            )));
        }
        // Since `widths.len() == count.div_ceil(256)` and `w <= 255`, `sum_w` cannot overflow `usize`.
        let mut max_w = 0u8;
        let mut sum_w = 0usize;
        for &w in &self.widths {
            max_w = max_w.max(w);
            sum_w += w as usize;
        }
        if max_w > 32 {
            return Err(ZiporaError::invalid_data(format!(
                "BitPackedStream contains invalid bit width {max_w} (> 32)"
            )));
        }
        let expected_bytes = sum_w.checked_mul(32).ok_or_else(|| {
            ZiporaError::invalid_data("BitPackedStream byte length overflow".to_string())
        })?;
        if self.data.len() != expected_bytes {
            return Err(ZiporaError::invalid_data(format!(
                "BitPackedStream data.len() ({}) != expected payload bytes ({expected_bytes})",
                self.data.len()
            )));
        }
        Ok(())
    }

    /// Delta-encode a slice of `u32` values into `BP256` blocks.
    pub fn encode_deltas(values: &[u32]) -> Self {
        let count = values.len();
        let num_blocks = count.div_ceil(BLOCK_LEN);
        let mut widths = Vec::with_capacity(num_blocks);
        let mut out_bytes = Vec::with_capacity(num_blocks * 256);
        let mut prev = 0u32;
        let (full_chunks, tail) = values.as_chunks::<BLOCK_LEN>();
        for block in full_chunks {
            let w = SimdBitPack256::num_bits_sorted(prev, block);
            widths.push(w);
            let old_len = out_bytes.len();
            out_bytes.resize(old_len + (w as usize) * 32, 0);
            if let Some(dst) = out_bytes.get_mut(old_len..) {
                let _ = SimdBitPack256::compress_sorted(prev, block, dst, w);
            }
            prev = block[BLOCK_LEN - 1];
        }
        if !tail.is_empty() {
            let last_val = tail.last().copied().unwrap_or(prev);
            let mut padded = [last_val; BLOCK_LEN];
            if let Some(prefix) = padded.get_mut(..tail.len()) {
                prefix.copy_from_slice(tail);
            }
            let w = SimdBitPack256::num_bits_sorted(prev, &padded);
            widths.push(w);
            let old_len = out_bytes.len();
            out_bytes.resize(old_len + (w as usize) * 32, 0);
            if let Some(dst) = out_bytes.get_mut(old_len..) {
                let _ = SimdBitPack256::compress_sorted(prev, &padded, dst, w);
            }
        }
        Self {
            widths,
            data: out_bytes,
            count,
        }
    }

    /// Encode raw `u32` values (no delta pass) into `BP256` blocks.
    pub fn encode_raw(values: &[u32]) -> Self {
        let count = values.len();
        let num_blocks = count.div_ceil(BLOCK_LEN);
        let mut widths = Vec::with_capacity(num_blocks);
        let mut out_bytes = Vec::with_capacity(num_blocks * 256);
        let (full_chunks, tail) = values.as_chunks::<BLOCK_LEN>();
        for block in full_chunks {
            let w = SimdBitPack256::num_bits(block);
            widths.push(w);
            let old_len = out_bytes.len();
            out_bytes.resize(old_len + (w as usize) * 32, 0);
            if let Some(dst) = out_bytes.get_mut(old_len..) {
                let _ = SimdBitPack256::compress(block, dst, w);
            }
        }
        if !tail.is_empty() {
            let mut padded = [0u32; BLOCK_LEN];
            if let Some(prefix) = padded.get_mut(..tail.len()) {
                prefix.copy_from_slice(tail);
            }
            let w = SimdBitPack256::num_bits(&padded);
            widths.push(w);
            let old_len = out_bytes.len();
            out_bytes.resize(old_len + (w as usize) * 32, 0);
            if let Some(dst) = out_bytes.get_mut(old_len..) {
                let _ = SimdBitPack256::compress(&padded, dst, w);
            }
        }
        Self {
            widths,
            data: out_bytes,
            count,
        }
    }

    fn decode_blocks_validated<const SORTED: bool>(&self, out: &mut [u32]) -> Result<usize> {
        let out_len = out.len();
        let out_prefix = out.get_mut(..self.count).ok_or_else(|| {
            ZiporaError::invalid_data(format!(
                "BitPackedStream decode buffer too small: need {}, got {out_len}",
                self.count
            ))
        })?;
        let (full_out, tail_out) = out_prefix.as_chunks_mut::<BLOCK_LEN>();
        let (full_widths, tail_widths) =
            self.widths
                .split_at_checked(full_out.len())
                .ok_or_else(|| {
                    ZiporaError::invalid_data("BitPackedStream widths mismatch".to_string())
                })?;

        let (offset, prev) = {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: `avx2` detected above; `validate()` ensured every `w <= 32` and `self.data.len() == sum(w * 32)`.
                    unsafe {
                        x86_kernels::decompress_blocks_avx2::<SORTED>(
                            0,
                            full_widths,
                            &self.data,
                            full_out,
                        )
                    }
                } else {
                    // SAFETY: SSE2 is mandatory on `x86_64`; `validate()` ensured every `w <= 32` and payload length matches.
                    unsafe {
                        x86_kernels::decompress_blocks_sse2::<SORTED>(
                            0,
                            full_widths,
                            &self.data,
                            full_out,
                        )
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut rest = self.data.as_slice();
                let mut consumed = 0usize;
                let mut prev = 0u32;
                for (&w, dst_arr) in full_widths.iter().zip(full_out.iter_mut()) {
                    let byte_len = (w as usize) * 32;
                    let Some((block_bytes, next)) = rest.split_at_checked(byte_len) else {
                        break;
                    };
                    rest = next;
                    consumed += byte_len;
                    if SORTED {
                        decompress_sorted_scalar(prev, block_bytes, dst_arr, w);
                        prev = dst_arr[BLOCK_LEN - 1];
                    } else {
                        decompress_scalar(block_bytes, dst_arr, w);
                    }
                }
                (consumed, prev)
            }
        };

        if let Some(&w) = tail_widths.first() {
            let byte_len = (w as usize) * 32;
            let end = offset.checked_add(byte_len).ok_or_else(|| {
                ZiporaError::invalid_data("BitPackedStream offset overflow".to_string())
            })?;
            let block_bytes = self.data.get(offset..end).ok_or_else(|| {
                ZiporaError::invalid_data("BitPackedStream truncated payload".to_string())
            })?;
            let mut tmp = [0u32; BLOCK_LEN];
            if SORTED {
                SimdBitPack256::decompress_sorted(prev, block_bytes, &mut tmp, w)?;
            } else {
                SimdBitPack256::decompress(block_bytes, &mut tmp, w)?;
            }
            if let Some(src_tail) = tmp.get(..tail_out.len()) {
                tail_out.copy_from_slice(src_tail);
            }
        }
        Ok(self.count)
    }

    /// Validate and unpack stored values (no prefix sum) into caller-supplied `out[..self.count]`.
    pub fn decode_into(&self, out: &mut [u32]) -> Result<usize> {
        self.validate()?;
        self.decode_blocks_validated::<false>(out)
    }

    /// Validate and decode delta-encoded values with prefix sum into caller-supplied `out[..self.count]`.
    pub fn decode_deltas_into(&self, out: &mut [u32]) -> Result<usize> {
        self.validate()?;
        self.decode_blocks_validated::<true>(out)
    }

    /// Validate and decode raw values (no prefix sum).
    pub fn decode_raw(&self) -> Result<Vec<u32>> {
        self.validate()?;
        let mut out = Vec::new();
        out.try_reserve_exact(self.count).map_err(|_| {
            ZiporaError::invalid_data(format!(
                "BitPackedStream output allocation of {} u32s failed",
                self.count
            ))
        })?;
        out.resize(self.count, 0);
        self.decode_blocks_validated::<false>(&mut out)?;
        Ok(out)
    }

    /// Validate and decode delta-encoded values (reconstructing prefix sums).
    pub fn decode_deltas(&self) -> Result<Vec<u32>> {
        self.validate()?;
        let mut out = Vec::new();
        out.try_reserve_exact(self.count).map_err(|_| {
            ZiporaError::invalid_data(format!(
                "BitPackedStream output allocation of {} u32s failed",
                self.count
            ))
        })?;
        out.resize(self.count, 0);
        self.decode_blocks_validated::<true>(&mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask_for(w: u8) -> u32 {
        match w {
            0 => 0,
            32 => u32::MAX,
            _ => (1u32 << w) - 1,
        }
    }

    #[test]
    fn test_all_33_widths_differential_across_all_tiers_and_narrow_masking() {
        for w in 0u8..=32 {
            let mask = mask_for(w);
            // Values deliberately include high bits above `w` to verify deterministic masking.
            let mut vals = [0u32; 256];
            for (i, slot) in vals.iter_mut().enumerate() {
                *slot = (i as u32)
                    .wrapping_mul(0x9E37_79B9)
                    .wrapping_add(0xDEAD_BEEF);
            }
            let expected_raw: [u32; 256] = std::array::from_fn(|i| vals[i] & mask);
            let expected_bytes = (w as usize) * 32;

            let mut buf_pub = vec![0xAAu8; expected_bytes];
            assert_eq!(
                SimdBitPack256::compress(&vals, &mut buf_pub, w).unwrap(),
                expected_bytes
            );
            let mut out_pub = [0x55u32; 256];
            assert_eq!(
                SimdBitPack256::decompress(&buf_pub, &mut out_pub, w).unwrap(),
                expected_bytes
            );
            assert_eq!(out_pub, expected_raw, "public raw width {w}");

            // Direct scalar tier
            let mut buf_scalar = vec![0xBBu8; expected_bytes];
            compress_scalar(&vals, &mut buf_scalar, w);
            assert_eq!(buf_scalar, buf_pub, "scalar vs public bytes width {w}");
            let mut out_scalar = [0x5555_5555u32; 256];
            decompress_scalar(&buf_scalar, &mut out_scalar, w);
            assert_eq!(out_scalar, expected_raw, "scalar decode width {w}");

            // Sorted/delta round-trip with wraparound initial
            let initial = u32::MAX - 7;
            let mut sorted_vals = [0u32; 256];
            let mut acc = initial;
            for (i, slot) in sorted_vals.iter_mut().enumerate() {
                let d = ((i as u32).wrapping_mul(0x045D_9F3B) ^ 0xA5A5_5A5A) & mask;
                acc = acc.wrapping_add(d);
                *slot = acc;
            }
            assert!(SimdBitPack256::num_bits_sorted(initial, &sorted_vals) <= w);
            let mut sbuf_scalar = vec![0u8; expected_bytes];
            compress_sorted_scalar(initial, &sorted_vals, &mut sbuf_scalar, w);
            let mut sout_scalar = [0x5555_5555u32; 256];
            decompress_sorted_scalar(initial, &sbuf_scalar, &mut sout_scalar, w);
            assert_eq!(sout_scalar, sorted_vals, "scalar sorted width {w}");

            // Sorted narrow-width masking: pass raw `vals` whose deltas exceed `w` bits.
            let mut expected_masked_deltas = [0u32; 256];
            let mut prev = initial;
            for (i, slot) in expected_masked_deltas.iter_mut().enumerate() {
                *slot = vals[i].wrapping_sub(prev) & mask;
                prev = vals[i];
            }
            let mut sbuf_narrow_scalar = vec![0u8; expected_bytes];
            compress_sorted_scalar(initial, &vals, &mut sbuf_narrow_scalar, w);
            let mut sout_narrow_raw = [0x5555_5555u32; 256];
            decompress_scalar(&sbuf_narrow_scalar, &mut sout_narrow_raw, w);
            assert_eq!(
                sout_narrow_raw, expected_masked_deltas,
                "scalar sorted narrow masking width {w}"
            );

            // Direct SSE2 & AVX2 differential checks under x86_64 (executed under Miri too!)
            #[cfg(target_arch = "x86_64")]
            {
                let mut buf_sse2 = vec![0xCCu8; expected_bytes];
                let mut out_sse2 = [0u32; 256];
                let mut sbuf_sse2 = vec![0u8; expected_bytes];
                let mut sout_sse2 = [0u32; 256];
                let mut sbuf_narrow_sse2 = vec![0u8; expected_bytes];
                // SAFETY: buffers are sized to `32 * w` bytes and SSE2 is baseline on `x86_64`.
                unsafe {
                    compress_sse2(&vals, &mut buf_sse2, w);
                    decompress_sse2(&buf_sse2, &mut out_sse2, w);
                    compress_sorted_sse2(initial, &sorted_vals, &mut sbuf_sse2, w);
                    decompress_sorted_sse2(initial, &sbuf_sse2, &mut sout_sse2, w);
                    compress_sorted_sse2(initial, &vals, &mut sbuf_narrow_sse2, w);
                }
                assert_eq!(buf_sse2, buf_scalar, "sse2 vs scalar raw bytes width {w}");
                assert_eq!(out_sse2, expected_raw, "sse2 raw decode width {w}");
                assert_eq!(
                    sbuf_sse2, sbuf_scalar,
                    "sse2 vs scalar sorted bytes width {w}"
                );
                assert_eq!(sout_sse2, sorted_vals, "sse2 sorted decode width {w}");
                assert_eq!(
                    sbuf_narrow_sse2, sbuf_narrow_scalar,
                    "sse2 vs scalar sorted narrow masking bytes width {w}"
                );

                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut buf_avx2 = vec![0xDDu8; expected_bytes];
                    let mut out_avx2 = [0u32; 256];
                    let mut sbuf_avx2 = vec![0u8; expected_bytes];
                    let mut sout_avx2 = [0u32; 256];
                    let mut sbuf_narrow_avx2 = vec![0u8; expected_bytes];
                    // SAFETY: `avx2` was checked above and buffers are sized to `32 * w` bytes.
                    unsafe {
                        compress_avx2(&vals, &mut buf_avx2, w);
                        decompress_avx2(&buf_avx2, &mut out_avx2, w);
                        compress_sorted_avx2(initial, &sorted_vals, &mut sbuf_avx2, w);
                        decompress_sorted_avx2(initial, &sbuf_avx2, &mut sout_avx2, w);
                        compress_sorted_avx2(initial, &vals, &mut sbuf_narrow_avx2, w);
                    }
                    assert_eq!(buf_avx2, buf_scalar, "avx2 vs scalar raw bytes width {w}");
                    assert_eq!(out_avx2, expected_raw, "avx2 raw decode width {w}");
                    assert_eq!(
                        sbuf_avx2, sbuf_scalar,
                        "avx2 vs scalar sorted bytes width {w}"
                    );
                    assert_eq!(sout_avx2, sorted_vals, "avx2 sorted decode width {w}");
                    assert_eq!(
                        sbuf_narrow_avx2, sbuf_narrow_scalar,
                        "avx2 vs scalar sorted narrow masking bytes width {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_wraparound_width_32_and_block_error_validation() {
        let mut vals = [0u32; 256];
        vals[0] = u32::MAX;
        vals[1] = 0;
        vals[2] = 5;
        vals[3] = u32::MAX - 3;
        for i in 4..256 {
            vals[i] = vals[i - 1].wrapping_add((i as u32).wrapping_mul(17_000_003));
        }
        assert_eq!(SimdBitPack256::num_bits_sorted(123, &vals), 32);
        let mut buf = vec![0u8; 1024];
        SimdBitPack256::compress_sorted(123, &vals, &mut buf, 32).unwrap();
        let mut out = [0u32; 256];
        SimdBitPack256::decompress_sorted(123, &buf, &mut out, 32).unwrap();
        assert_eq!(out, vals);

        // Invalid bit_width & undersized buffers
        assert!(SimdBitPack256::compress(&vals, &mut buf, 33).is_err());
        assert!(SimdBitPack256::decompress(&buf, &mut out, 33).is_err());
        assert!(SimdBitPack256::compress(&vals, &mut buf[..1023], 32).is_err());
        assert!(SimdBitPack256::decompress(&buf[..31], &mut out, 1).is_err());
    }

    #[test]
    fn test_bitpacked_stream_roundtrip_partial_tail_and_validation() {
        for n in [0usize, 1, 10, 255, 256, 257, 700] {
            let mut sorted = Vec::with_capacity(n);
            let mut acc = 100u32;
            for i in 0..n {
                acc = acc.wrapping_add(((i * 31) % 240 + 1) as u32);
                sorted.push(acc);
            }
            let enc = BitPackedStream::encode_deltas(&sorted);
            assert_eq!(enc.decode_deltas().unwrap(), sorted);
            let mut dst = vec![0u32; n];
            assert_eq!(enc.decode_deltas_into(&mut dst).unwrap(), n);
            assert_eq!(dst, sorted);

            let raw = BitPackedStream::encode_raw(&sorted);
            assert_eq!(raw.decode_raw().unwrap(), sorted);
            let mut dst_raw = vec![0u32; n];
            assert_eq!(raw.decode_into(&mut dst_raw).unwrap(), n);
            assert_eq!(dst_raw, sorted);
        }

        // Documented tail limit: 10 ints at width 20 -> 640 bytes
        let short_w20: Vec<u32> = (0..10).map(|i| (1u32 << 19) + i).collect();
        let enc_short = BitPackedStream::encode_raw(&short_w20);
        assert_eq!(enc_short.widths, vec![20]);
        assert_eq!(enc_short.data.len(), 640);
        assert_eq!(enc_short.decode_raw().unwrap(), short_w20);

        // Malformed public fields must return Err, never panic
        let bad_widths_len = BitPackedStream {
            widths: vec![],
            data: vec![],
            count: 10,
        };
        assert!(bad_widths_len.decode_raw().is_err());
        let bad_width_val = BitPackedStream {
            widths: vec![33],
            data: vec![0; 33 * 32],
            count: 10,
        };
        assert!(bad_width_val.decode_deltas().is_err());
        let bad_data_len = BitPackedStream {
            widths: vec![8],
            data: vec![0; 255],
            count: 10,
        };
        assert!(bad_data_len.decode_raw().is_err());
        let oversized_widths_len = BitPackedStream {
            widths: vec![8, 0],
            data: vec![0; 256],
            count: 10,
        };
        assert!(oversized_widths_len.decode_raw().is_err());
        assert!(oversized_widths_len.decode_deltas().is_err());
        let oversized_data_len = BitPackedStream {
            widths: vec![8],
            data: vec![0; 257],
            count: 10,
        };
        assert!(oversized_data_len.decode_raw().is_err());
        assert!(oversized_data_len.decode_deltas().is_err());
        let full_bad_width = BitPackedStream {
            widths: vec![33],
            data: vec![0; 33 * 32],
            count: 256,
        };
        let full_short_data = BitPackedStream {
            widths: vec![8],
            data: vec![0; 255],
            count: 256,
        };
        let mut buf256 = vec![0u32; 256];
        for s in [&full_bad_width, &full_short_data] {
            assert!(s.decode_raw().is_err());
            assert!(s.decode_deltas().is_err());
            assert!(s.decode_into(&mut buf256).is_err());
            assert!(s.decode_deltas_into(&mut buf256).is_err());
        }
        let ok = BitPackedStream::encode_raw(&short_w20);
        let mut too_small = vec![0u32; 9];
        assert!(ok.decode_into(&mut too_small).is_err());
    }

    #[test]
    fn test_mixed_width_multiblock_streams_and_direct_block_loops() {
        // 4 full blocks:
        //   Block 0: w = 0 (all zeros)
        //   Block 1: w = 32 (wraparound across block boundary)
        //   Block 2: w = 0 for deltas (constant continuation from block 1's last value)
        //   Block 3: w = 13 (deltas spanning 13 bits)
        let mut base = Vec::with_capacity(4 * BLOCK_LEN);
        base.extend(std::iter::repeat_n(0u32, BLOCK_LEN));

        let mut acc = u32::MAX - 5;
        for i in 0..BLOCK_LEN {
            let step = if i == 0 {
                acc
            } else {
                0x8000_0000u32.wrapping_add((i as u32).wrapping_mul(17_000_003))
            };
            acc = if i == 0 { acc } else { acc.wrapping_add(step) };
            base.push(acc);
        }
        let anchor = *base.last().unwrap();
        base.extend(std::iter::repeat_n(anchor, BLOCK_LEN));

        let mut acc3 = anchor;
        for i in 0..BLOCK_LEN {
            let d = if i == 0 {
                1u32 << 12
            } else {
                ((i as u32).wrapping_mul(131) + 7) & ((1u32 << 13) - 1)
            };
            acc3 = acc3.wrapping_add(d);
            base.push(acc3);
        }
        let b3_last = acc3;

        // Exact 4-block round-trip
        let enc_base_deltas = BitPackedStream::encode_deltas(&base);
        assert_eq!(enc_base_deltas.widths, vec![0, 32, 0, 13]);
        assert_eq!(enc_base_deltas.decode_deltas().unwrap(), base);
        let mut dst_base = vec![0u32; base.len()];
        assert_eq!(
            enc_base_deltas.decode_deltas_into(&mut dst_base).unwrap(),
            base.len()
        );
        assert_eq!(dst_base, base);

        let enc_base_raw = BitPackedStream::encode_raw(&base);
        assert_eq!(enc_base_raw.widths[0], 0);
        assert_eq!(enc_base_raw.widths[1], 32);
        assert_eq!(enc_base_raw.decode_raw().unwrap(), base);
        let mut dst_base_raw = vec![0u32; base.len()];
        assert_eq!(
            enc_base_raw.decode_into(&mut dst_base_raw).unwrap(),
            base.len()
        );
        assert_eq!(dst_base_raw, base);

        // Partial tail with delta w = 0 (constant continuation)
        let mut with_tail_w0 = base.clone();
        with_tail_w0.extend(std::iter::repeat_n(b3_last, 19));
        let enc_t0 = BitPackedStream::encode_deltas(&with_tail_w0);
        assert_eq!(enc_t0.widths, vec![0, 32, 0, 13, 0]);
        assert_eq!(enc_t0.decode_deltas().unwrap(), with_tail_w0);
        let mut dst_t0 = vec![0u32; with_tail_w0.len()];
        assert_eq!(
            enc_t0.decode_deltas_into(&mut dst_t0).unwrap(),
            with_tail_w0.len()
        );
        assert_eq!(dst_t0, with_tail_w0);

        // Partial tail with raw w = 0 (all-zero tail)
        let mut raw_tail_w0 = base.clone();
        raw_tail_w0.extend(std::iter::repeat_n(0u32, 19));
        let enc_rt0 = BitPackedStream::encode_raw(&raw_tail_w0);
        assert_eq!(enc_rt0.widths.last().copied(), Some(0));
        assert_eq!(enc_rt0.decode_raw().unwrap(), raw_tail_w0);
        let mut dst_rt0 = vec![0u32; raw_tail_w0.len()];
        assert_eq!(
            enc_rt0.decode_into(&mut dst_rt0).unwrap(),
            raw_tail_w0.len()
        );
        assert_eq!(dst_rt0, raw_tail_w0);

        // Partial tail with w = 17 (both deltas and raw)
        let mut with_tail_w17 = base.clone();
        let mut acc_t17 = b3_last;
        for i in 0..37usize {
            let d = if i == 0 {
                1u32 << 16
            } else {
                ((i as u32).wrapping_mul(1009) + 3) & ((1u32 << 17) - 1)
            };
            acc_t17 = acc_t17.wrapping_add(d);
            with_tail_w17.push(acc_t17);
        }
        let enc_t17 = BitPackedStream::encode_deltas(&with_tail_w17);
        assert_eq!(enc_t17.widths, vec![0, 32, 0, 13, 17]);
        assert_eq!(enc_t17.decode_deltas().unwrap(), with_tail_w17);
        let mut dst_t17 = vec![0u32; with_tail_w17.len()];
        assert_eq!(
            enc_t17.decode_deltas_into(&mut dst_t17).unwrap(),
            with_tail_w17.len()
        );
        assert_eq!(dst_t17, with_tail_w17);

        let mut raw_only_t17 = base.clone();
        for i in 0..37usize {
            raw_only_t17.push((1u32 << 16) + i as u32);
        }
        let enc_raw_t17 = BitPackedStream::encode_raw(&raw_only_t17);
        assert_eq!(enc_raw_t17.widths.last().copied(), Some(17));
        assert_eq!(enc_raw_t17.decode_raw().unwrap(), raw_only_t17);
        let mut dst_raw_t17 = vec![0u32; raw_only_t17.len()];
        assert_eq!(
            enc_raw_t17.decode_into(&mut dst_raw_t17).unwrap(),
            raw_only_t17.len()
        );
        assert_eq!(dst_raw_t17, raw_only_t17);

        // Direct SSE2 & AVX2 multi-block loop checks under x86_64 (executed under Miri too!)
        #[cfg(target_arch = "x86_64")]
        {
            let expected_blocks: Vec<[u32; BLOCK_LEN]> = base.as_chunks::<BLOCK_LEN>().0.to_vec();

            let mut out_sse2_raw = vec![[0xAAu32; BLOCK_LEN]; 4];
            let mut out_sse2_deltas = vec![[0xBBu32; BLOCK_LEN]; 4];
            // SAFETY: SSE2 is baseline on `x86_64`; widths are valid (`<= 32`) and payload lengths match.
            let (consumed_sse2_raw, prev_sse2_raw) = unsafe {
                x86_kernels::decompress_blocks_sse2::<false>(
                    0,
                    &enc_base_raw.widths,
                    &enc_base_raw.data,
                    &mut out_sse2_raw,
                )
            };
            // SAFETY: SSE2 is baseline on `x86_64`; widths are valid (`<= 32`) and payload lengths match.
            let (consumed_sse2_deltas, prev_sse2_deltas) = unsafe {
                x86_kernels::decompress_blocks_sse2::<true>(
                    0,
                    &enc_base_deltas.widths,
                    &enc_base_deltas.data,
                    &mut out_sse2_deltas,
                )
            };
            assert_eq!(consumed_sse2_raw, enc_base_raw.data.len());
            assert_eq!(prev_sse2_raw, 0);
            assert_eq!(out_sse2_raw, expected_blocks);
            assert_eq!(consumed_sse2_deltas, enc_base_deltas.data.len());
            assert_eq!(prev_sse2_deltas, b3_last);
            assert_eq!(out_sse2_deltas, expected_blocks);

            if std::arch::is_x86_feature_detected!("avx2") {
                let mut out_avx2_raw = vec![[0xCCu32; BLOCK_LEN]; 4];
                let mut out_avx2_deltas = vec![[0xDDu32; BLOCK_LEN]; 4];
                // SAFETY: `avx2` was checked above; widths are valid (`<= 32`) and payload lengths match.
                let (consumed_avx2_raw, prev_avx2_raw) = unsafe {
                    x86_kernels::decompress_blocks_avx2::<false>(
                        0,
                        &enc_base_raw.widths,
                        &enc_base_raw.data,
                        &mut out_avx2_raw,
                    )
                };
                // SAFETY: `avx2` was checked above; widths are valid (`<= 32`) and payload lengths match.
                let (consumed_avx2_deltas, prev_avx2_deltas) = unsafe {
                    x86_kernels::decompress_blocks_avx2::<true>(
                        0,
                        &enc_base_deltas.widths,
                        &enc_base_deltas.data,
                        &mut out_avx2_deltas,
                    )
                };
                assert_eq!(consumed_avx2_raw, enc_base_raw.data.len());
                assert_eq!(prev_avx2_raw, 0);
                assert_eq!(out_avx2_raw, expected_blocks);
                assert_eq!(consumed_avx2_deltas, enc_base_deltas.data.len());
                assert_eq!(prev_avx2_deltas, b3_last);
                assert_eq!(out_avx2_deltas, expected_blocks);
            }
        }
    }
}
