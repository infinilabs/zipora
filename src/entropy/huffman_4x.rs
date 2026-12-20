//! 4-stream canonical Huffman block codec (`ZH4X` v1, 11-bit L1D decode LUTs: `4 KiB` 1-symbol `dtable` + `8 KiB` 2-symbol X2 `dtable2`, 100% safe Rust).
//!
//! Both compression and default decompression cap single-block size at
//! `HUFFMAN4X_DEFAULT_MAX_OUTPUT` (`64 MiB`, matching `fse.rs`'s symmetric cap model while
//! bounding single-block allocations tighter than `FseConfig`'s `1 GiB` default at
//! `src/entropy/fse.rs:270`).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::error::{Result, ZiporaError};

/// `ZH4X` wire magic.
pub const HUFFMAN4X_MAGIC: [u8; 4] = *b"ZH4X";
/// `ZH4X` format version (`1`).
pub const HUFFMAN4X_VERSION: u8 = 1;
/// Maximum canonical Huffman code length (`11` bits => `4 KiB` `dtable` + `8 KiB` X2 `dtable2`).
pub const HUFFMAN4X_MAX_BITS: u8 = 11;
/// Default maximum block size (`64 MiB`) enforced on compress and default decompress.
pub const HUFFMAN4X_DEFAULT_MAX_OUTPUT: usize = 64 * 1024 * 1024;

const TABLE_SIZE: usize = 1 << HUFFMAN4X_MAX_BITS;

/// Reusable heap-allocated scratch workspace for `Huffman4x` coding (zero per-block heap
/// allocation once `streams` and the caller's `out` buffer reach steady-state capacity).
pub struct Huffman4xWorkspace {
    freqs: Box<[u32; 256]>,
    freqs_stripe: Box<[[u32; 256]; 4]>,
    /// Packed canonical encode table: low 16 bits = code, high 16 bits = code length (`0..=11`).
    enc_table: Box<[u32; 256]>,
    dtable: Box<[u16; TABLE_SIZE]>,
    /// 2-symbol X2 decode table: bits 0..16 = `[sym0, sym1]`, 16..24 = `nb_syms` (1|2), 24..32 = `nb_bits`.
    dtable2: Box<[u32; TABLE_SIZE]>,
    streams: [Vec<u8>; 4],
    present_buf: Vec<(u32, u8)>,
    heap_buf: BinaryHeap<Reverse<(u64, u16)>>,
}

impl Default for Huffman4xWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl Huffman4xWorkspace {
    /// Allocate a fresh heap-boxed workspace (small stack frame).
    pub fn new() -> Self {
        Self {
            freqs: boxed_array(0u32),
            freqs_stripe: boxed_array([0u32; 256]),
            enc_table: boxed_array(0u32),
            dtable: boxed_array(0u16),
            dtable2: boxed_array(0u32),
            streams: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            present_buf: Vec::with_capacity(256),
            heap_buf: BinaryHeap::with_capacity(256),
        }
    }

    /// Compress `plain` into `out` (clears `out` first), returning compressed byte length.
    /// Rejects inputs larger than `HUFFMAN4X_DEFAULT_MAX_OUTPUT` (`64 MiB`).
    pub fn compress_into(&mut self, plain: &[u8], out: &mut Vec<u8>) -> Result<usize> {
        if plain.len() > HUFFMAN4X_DEFAULT_MAX_OUTPUT {
            return Err(ZiporaError::invalid_data(format!(
                "ZH4X input length ({}) exceeds max block size ({HUFFMAN4X_DEFAULT_MAX_OUTPUT})",
                plain.len()
            )));
        }
        let orig_len_u32 = plain.len() as u32;
        out.clear();
        if plain.is_empty() {
            out.extend_from_slice(&HUFFMAN4X_MAGIC);
            out.push(HUFFMAN4X_VERSION);
            out.push(0); // mode 0: empty
            out.extend_from_slice(&0u32.to_le_bytes());
            return Ok(out.len());
        }

        // 4-way striped histogram avoids store-to-load forwarding stalls on repeated bytes.
        let [f0, f1, f2, f3] = &mut *self.freqs_stripe;
        f0.fill(0);
        f1.fill(0);
        f2.fill(0);
        f3.fill(0);
        let (chunks, rem) = plain.as_chunks::<4>();
        for &[b0, b1, b2, b3] in chunks {
            f0[b0 as usize] += 1;
            f1[b1 as usize] += 1;
            f2[b2 as usize] += 1;
            f3[b3 as usize] += 1;
        }
        for &b in rem {
            f0[b as usize] += 1;
        }

        let mut distinct = 0usize;
        let mut last_sym = 0u8;
        for sym in 0..256usize {
            let c = f0[sym] + f1[sym] + f2[sym] + f3[sym];
            self.freqs[sym] = c;
            if c > 0 {
                distinct += 1;
                last_sym = sym as u8;
            }
        }
        if distinct == 1 {
            out.extend_from_slice(&HUFFMAN4X_MAGIC);
            out.push(HUFFMAN4X_VERSION);
            out.push(1); // mode 1: RLE
            out.extend_from_slice(&orig_len_u32.to_le_bytes());
            out.push(last_sym);
            return Ok(out.len());
        }
        if plain.len() < 4 {
            out.extend_from_slice(&HUFFMAN4X_MAGIC);
            out.push(HUFFMAN4X_VERSION);
            out.push(2); // mode 2: raw
            out.extend_from_slice(&orig_len_u32.to_le_bytes());
            out.extend_from_slice(plain);
            return Ok(out.len());
        }

        let mut code_lens = [0u16; 256];
        let max_bits = limit_code_lengths(
            &self.freqs,
            &mut code_lens,
            &mut self.heap_buf,
            &mut self.present_buf,
        );
        assign_canonical_table(&code_lens, max_bits, &mut self.enc_table);
        let max_symbol = last_sym;
        let packed_lens_bytes = (max_symbol as usize + 1).div_ceil(2);

        let q = plain.len() / 4;
        let s0_seg = plain.get(..q).unwrap_or(&[]);
        let s1_seg = plain.get(q..2 * q).unwrap_or(&[]);
        let s2_seg = plain.get(2 * q..3 * q).unwrap_or(&[]);
        let s3_seg = plain.get(3 * q..).unwrap_or(&[]);

        let needed = (s3_seg.len() * 11).div_ceil(8) + 24;
        let [st0, st1, st2, st3] = &mut self.streams;
        if st0.len() < needed {
            st0.resize(needed, 0);
        }
        if st1.len() < needed {
            st1.resize(needed, 0);
        }
        if st2.len() < needed {
            st2.resize(needed, 0);
        }
        if st3.len() < needed {
            st3.resize(needed, 0);
        }

        let len0 = encode_stream_backward_into_slice(s0_seg, &self.enc_table, st0);
        let len1 = encode_stream_backward_into_slice(s1_seg, &self.enc_table, st1);
        let len2 = encode_stream_backward_into_slice(s2_seg, &self.enc_table, st2);
        let len3 = encode_stream_backward_into_slice(s3_seg, &self.enc_table, st3);

        let mode3_len = 10 + 2 + packed_lens_bytes + 12 + len0 + len1 + len2 + len3;
        let raw_len = 10 + plain.len();
        if mode3_len >= raw_len {
            out.extend_from_slice(&HUFFMAN4X_MAGIC);
            out.push(HUFFMAN4X_VERSION);
            out.push(2); // mode 2: raw passthrough
            out.extend_from_slice(&orig_len_u32.to_le_bytes());
            out.extend_from_slice(plain);
            return Ok(out.len());
        }

        out.reserve(mode3_len);
        out.extend_from_slice(&HUFFMAN4X_MAGIC);
        out.push(HUFFMAN4X_VERSION);
        out.push(3); // mode 3: 4-stream Huffman
        out.extend_from_slice(&orig_len_u32.to_le_bytes());
        out.push(max_bits);
        out.push(max_symbol);
        let mut sym = 0usize;
        while sym <= max_symbol as usize {
            let lo = (code_lens[sym] & 0x0F) as u8;
            let hi = if sym < max_symbol as usize {
                (code_lens[sym + 1] & 0x0F) as u8
            } else {
                0
            };
            out.push(lo | (hi << 4));
            sym += 2;
        }
        out.extend_from_slice(&(len0 as u32).to_le_bytes());
        out.extend_from_slice(&(len1 as u32).to_le_bytes());
        out.extend_from_slice(&(len2 as u32).to_le_bytes());
        out.extend_from_slice(st0.get(..len0).unwrap_or(&[]));
        out.extend_from_slice(st1.get(..len1).unwrap_or(&[]));
        out.extend_from_slice(st2.get(..len2).unwrap_or(&[]));
        out.extend_from_slice(st3.get(..len3).unwrap_or(&[]));
        Ok(out.len())
    }

    /// Decompress a `ZH4X` v1 `frame` into `out` (clears `out` first), bounded by `max_output_len`.
    pub fn decompress_into(
        &mut self,
        frame: &[u8],
        out: &mut Vec<u8>,
        max_output_len: usize,
    ) -> Result<usize> {
        out.clear();
        let Some((hdr_arr, rest)) = frame.split_first_chunk::<10>() else {
            return Err(ZiporaError::invalid_data(
                "ZH4X truncated header".to_string(),
            ));
        };
        if hdr_arr.get(..4) != Some(&HUFFMAN4X_MAGIC[..]) {
            return Err(ZiporaError::invalid_data("ZH4X bad magic".to_string()));
        }
        if hdr_arr.get(4) != Some(&HUFFMAN4X_VERSION) {
            return Err(ZiporaError::invalid_data(
                "ZH4X unsupported version".to_string(),
            ));
        }
        let flags = hdr_arr.get(5).copied().unwrap_or(0xFF);
        if (flags & !0b11) != 0 {
            return Err(ZiporaError::invalid_data(
                "ZH4X reserved flag bits set".to_string(),
            ));
        }
        let orig_len_bytes: [u8; 4] = hdr_arr
            .get(6..10)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| ZiporaError::invalid_data("ZH4X header len error".to_string()))?;
        let orig_len = u32::from_le_bytes(orig_len_bytes) as usize;
        if orig_len > max_output_len {
            return Err(ZiporaError::invalid_data(format!(
                "ZH4X original_len ({orig_len}) exceeds limit ({max_output_len})"
            )));
        }

        match flags & 0b11 {
            0 => {
                if orig_len != 0 || !rest.is_empty() {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X invalid mode-0 frame".to_string(),
                    ));
                }
                Ok(0)
            }
            1 => {
                if orig_len == 0 || rest.len() != 1 {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X invalid mode-1 RLE frame".to_string(),
                    ));
                }
                let sym = rest.first().copied().unwrap_or(0);
                out.try_reserve_exact(orig_len)
                    .map_err(|_| ZiporaError::OutOfMemory { size: orig_len })?;
                out.resize(orig_len, sym);
                Ok(orig_len)
            }
            2 => {
                if rest.len() != orig_len {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X invalid mode-2 raw length".to_string(),
                    ));
                }
                out.try_reserve_exact(orig_len)
                    .map_err(|_| ZiporaError::OutOfMemory { size: orig_len })?;
                out.extend_from_slice(rest);
                Ok(orig_len)
            }
            3 => {
                if orig_len < 4 {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X mode-3 requires original_len >= 4".to_string(),
                    ));
                }
                let Some((meta2, after_meta)) = rest.split_first_chunk::<2>() else {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X truncated mode-3 metadata".to_string(),
                    ));
                };
                let max_bits = meta2.first().copied().unwrap_or(0);
                let max_symbol = meta2.get(1).copied().unwrap_or(0);
                let packed_lens_bytes = (max_symbol as usize + 1).div_ceil(2);
                let Some(lens_bytes) = after_meta.get(..packed_lens_bytes) else {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X truncated code lengths".to_string(),
                    ));
                };
                let after_lens = after_meta.get(packed_lens_bytes..).unwrap_or(&[]);

                let mut code_lens = [0u16; 256];
                for (i, &b) in lens_bytes.iter().enumerate() {
                    let s0 = i * 2;
                    code_lens[s0] = (b & 0x0F) as u16;
                    let hi = b >> 4;
                    if s0 < max_symbol as usize {
                        code_lens[s0 + 1] = hi as u16;
                    } else if hi != 0 {
                        return Err(ZiporaError::invalid_data(
                            "ZH4X non-zero padding nibble".to_string(),
                        ));
                    }
                }
                build_decode_table(
                    &code_lens,
                    max_bits,
                    &mut self.enc_table,
                    &mut self.dtable,
                    &mut self.dtable2,
                )?;

                let Some((slens_raw, streams_all)) = after_lens.split_first_chunk::<12>() else {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X truncated stream lengths".to_string(),
                    ));
                };
                let read_u32 = |off: usize| -> Result<usize> {
                    let b4: [u8; 4] = slens_raw
                        .get(off..off + 4)
                        .and_then(|s| s.try_into().ok())
                        .ok_or_else(|| {
                            ZiporaError::invalid_data("ZH4X stream len error".to_string())
                        })?;
                    Ok(u32::from_le_bytes(b4) as usize)
                };
                let l0 = read_u32(0)?;
                let l1 = read_u32(4)?;
                let l2 = read_u32(8)?;
                let sum012 = l0
                    .checked_add(l1)
                    .and_then(|v| v.checked_add(l2))
                    .ok_or_else(|| {
                        ZiporaError::invalid_data("ZH4X stream length overflow".to_string())
                    })?;
                if l0 == 0 || l1 == 0 || l2 == 0 || sum012 >= streams_all.len() {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X invalid stream lengths".to_string(),
                    ));
                }
                if streams_all.len() > (usize::MAX - 64) / 8 {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X stream length exceeds bit index range".to_string(),
                    ));
                }
                let s0 = streams_all
                    .get(..l0)
                    .ok_or_else(|| ZiporaError::invalid_data("ZH4X s0".to_string()))?;
                let s1 = streams_all
                    .get(l0..l0 + l1)
                    .ok_or_else(|| ZiporaError::invalid_data("ZH4X s1".to_string()))?;
                let s2 = streams_all
                    .get(l0 + l1..sum012)
                    .ok_or_else(|| ZiporaError::invalid_data("ZH4X s2".to_string()))?;
                let s3 = streams_all
                    .get(sum012..)
                    .ok_or_else(|| ZiporaError::invalid_data("ZH4X s3".to_string()))?;

                let total0 = init_stream_bits(s0)?;
                let total1 = init_stream_bits(s1)?;
                let total2 = init_stream_bits(s2)?;
                let total3 = init_stream_bits(s3)?;
                let total_stream_bits = total0 + total1 + total2 + total3;
                if orig_len > total_stream_bits {
                    return Err(ZiporaError::invalid_data(format!(
                        "ZH4X original_len ({orig_len}) exceeds total_stream_bits ({total_stream_bits})"
                    )));
                }
                let q = orig_len / 4;
                let q3 = orig_len - 3 * q;
                if total0 < q || total1 < q || total2 < q || total3 < q3 {
                    return Err(ZiporaError::invalid_data(
                        "ZH4X stream bit length smaller than quarter symbol count".to_string(),
                    ));
                }

                // Allocate only after all structural & pre-allocation checks pass.
                out.try_reserve_exact(orig_len)
                    .map_err(|_| ZiporaError::OutOfMemory { size: orig_len })?;
                out.resize(orig_len, 0);
                let dt = &*self.dtable;
                let dt2 = &*self.dtable2;
                let decode_res: Result<()> = (|| {
                    let (p0, rest1) = out.split_at_mut(q);
                    let (p1, rest2) = rest1.split_at_mut(q);
                    let (p2, p3) = rest2.split_at_mut(q);

                    let start_bit0 = 0usize;
                    let start_bit1 = l0 * 8;
                    let start_bit2 = (l0 + l1) * 8;
                    let start_bit3 = sum012 * 8;
                    let mut be = [
                        start_bit0 + total0,
                        start_bit1 + total1,
                        start_bit2 + total2,
                        start_bit3 + total3,
                    ];
                    let min_be = [
                        start_bit0 + 64,
                        start_bit1 + 64,
                        start_bit2 + 64,
                        start_bit3 + 64,
                    ];
                    let mut out_pos = [0usize; 4];
                    decode_4x2_fast_loop(
                        streams_all,
                        dt2,
                        [p0, p1, p2, p3],
                        &mut out_pos,
                        &mut be,
                        min_be,
                    );

                    for (stream, total, mut rem_bits, seg) in [
                        (
                            s0,
                            total0,
                            be[0] - start_bit0,
                            p0.get_mut(out_pos[0]..).unwrap_or(&mut []),
                        ),
                        (
                            s1,
                            total1,
                            be[1] - start_bit1,
                            p1.get_mut(out_pos[1]..).unwrap_or(&mut []),
                        ),
                        (
                            s2,
                            total2,
                            be[2] - start_bit2,
                            p2.get_mut(out_pos[2]..).unwrap_or(&mut []),
                        ),
                        (
                            s3,
                            total3,
                            be[3] - start_bit3,
                            p3.get_mut(out_pos[3]..).unwrap_or(&mut []),
                        ),
                    ] {
                        let mut container = refill_from_rem_bits(stream, rem_bits);
                        let mut in_buf = rem_bits.min(57);
                        for slot in seg.iter_mut() {
                            if in_buf < 11 && rem_bits > in_buf {
                                container = refill_from_rem_bits(stream, rem_bits);
                                in_buf = rem_bits.min(57);
                            }
                            let entry = dt[(container >> 53) as usize];
                            let nb = (entry >> 8) as usize;
                            if nb > rem_bits {
                                return Err(ZiporaError::invalid_data(
                                    "ZH4X stream over-read".to_string(),
                                ));
                            }
                            container <<= nb;
                            rem_bits -= nb;
                            in_buf -= nb;
                            *slot = entry as u8;
                        }
                        if rem_bits != 0 {
                            return Err(ZiporaError::invalid_data(format!(
                                "ZH4X stream bit count mismatch: read {}, expected {total}",
                                total - rem_bits
                            )));
                        }
                    }
                    Ok(())
                })();
                if let Err(err) = decode_res {
                    out.clear();
                    return Err(err);
                }
                Ok(orig_len)
            }
            _ => unreachable!("masked to 2 bits"),
        }
    }
}

fn init_stream_bits(stream: &[u8]) -> Result<usize> {
    let Some(&last_byte) = stream.last() else {
        return Err(ZiporaError::invalid_data(
            "ZH4X empty bitstream".to_string(),
        ));
    };
    if last_byte == 0 {
        return Err(ZiporaError::invalid_data(
            "ZH4X missing sentinel bit".to_string(),
        ));
    }
    let pad = last_byte.leading_zeros() as usize + 1;
    Ok(stream.len() * 8 - pad)
}

#[inline(never)]
fn decode_4x2_fast_loop(
    streams_all: &[u8],
    dt2: &[u32; TABLE_SIZE],
    planes: [&mut [u8]; 4],
    out_pos: &mut [usize; 4],
    be: &mut [usize; 4],
    min_be: [usize; 4],
) {
    let [p0, p1, p2, p3] = planes;
    let [mut be0, mut be1, mut be2, mut be3] = *be;
    let [min0, min1, min2, min3] = min_be;
    let [mut o0, mut o1, mut o2, mut o3] = *out_pos;
    if p0.len() < 8 || p1.len() < 8 || p2.len() < 8 || p3.len() < 8 {
        return;
    }
    let lim0 = p0.len() - 8;
    let lim1 = p1.len() - 8;
    let lim2 = p2.len() - 8;
    let lim3 = p3.len() - 8;

    while o0 <= lim0
        && o1 <= lim1
        && o2 <= lim2
        && o3 <= lim3
        && be0 >= min0
        && be1 >= min1
        && be2 >= min2
        && be3 >= min3
    {
        let mut c0 = refill_fast_at(streams_all, be0);
        let mut c1 = refill_fast_at(streams_all, be1);
        let mut c2 = refill_fast_at(streams_all, be2);
        let mut c3 = refill_fast_at(streams_all, be3);

        for step in 0..4usize {
            let e0 = dt2[(c0 >> 53) as usize];
            let n0 = e0 >> 24;
            if step < 3 {
                c0 <<= n0;
            }
            be0 -= n0 as usize;
            if let Some(w2) = p0.get_mut(o0..o0 + 2) {
                w2.copy_from_slice(&(e0 as u16).to_le_bytes());
            }
            o0 += ((e0 >> 16) & 3) as usize;

            let e1 = dt2[(c1 >> 53) as usize];
            let n1 = e1 >> 24;
            if step < 3 {
                c1 <<= n1;
            }
            be1 -= n1 as usize;
            if let Some(w2) = p1.get_mut(o1..o1 + 2) {
                w2.copy_from_slice(&(e1 as u16).to_le_bytes());
            }
            o1 += ((e1 >> 16) & 3) as usize;

            let e2 = dt2[(c2 >> 53) as usize];
            let n2 = e2 >> 24;
            if step < 3 {
                c2 <<= n2;
            }
            be2 -= n2 as usize;
            if let Some(w2) = p2.get_mut(o2..o2 + 2) {
                w2.copy_from_slice(&(e2 as u16).to_le_bytes());
            }
            o2 += ((e2 >> 16) & 3) as usize;

            let e3 = dt2[(c3 >> 53) as usize];
            let n3 = e3 >> 24;
            if step < 3 {
                c3 <<= n3;
            }
            be3 -= n3 as usize;
            if let Some(w2) = p3.get_mut(o3..o3 + 2) {
                w2.copy_from_slice(&(e3 as u16).to_le_bytes());
            }
            o3 += ((e3 >> 16) & 3) as usize;
        }
    }
    *out_pos = [o0, o1, o2, o3];
    *be = [be0, be1, be2, be3];
}

#[inline(always)]
fn refill_fast_at(streams_all: &[u8], bit_end: usize) -> u64 {
    let byte_lo = bit_end.wrapping_sub(57) >> 3;
    let shift = (bit_end.wrapping_neg() & 7) as u32;
    if let Some(w8) = streams_all.get(byte_lo..byte_lo + 8)
        && let Ok(arr) = <[u8; 8]>::try_from(w8)
    {
        u64::from_le_bytes(arr) << shift
    } else {
        0
    }
}

#[inline]
fn refill_from_rem_bits(stream: &[u8], rem_bits: usize) -> u64 {
    if rem_bits == 0 {
        return 0;
    }
    let byte_hi = (rem_bits + 7) >> 3;
    let shift = (rem_bits.wrapping_neg() & 7) as u32;
    if byte_hi >= 8 {
        if let Some(w8) = stream.get(byte_hi - 8..byte_hi)
            && let Ok(arr) = <[u8; 8]>::try_from(w8)
        {
            return u64::from_le_bytes(arr) << shift;
        }
        0
    } else {
        let mut arr = [0u8; 8];
        if let (Some(src_rem), Some(dst_hi)) = (stream.get(..byte_hi), arr.get_mut(8 - byte_hi..8))
        {
            dst_hi.copy_from_slice(src_rem);
        }
        u64::from_le_bytes(arr) << shift
    }
}

fn compute_unbounded_lengths(
    freqs: &[u32; 256],
    heap: &mut BinaryHeap<Reverse<(u64, u16)>>,
) -> [u16; 256] {
    let mut raw_lens = [0u16; 256];
    heap.clear();
    let mut parent = [u16::MAX; 512];
    let mut count = 0usize;
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            heap.push(Reverse((f as u64, sym as u16)));
            count += 1;
        }
    }
    if count <= 1 {
        if let Some(Reverse((_, sym))) = heap.pop() {
            raw_lens[sym as usize] = 1;
        }
        return raw_lens;
    }
    let mut next_node = 256u16;
    while heap.len() > 1 {
        let Some(Reverse((w1, n1))) = heap.pop() else {
            break;
        };
        let Some(Reverse((w2, n2))) = heap.pop() else {
            break;
        };
        parent[n1 as usize] = next_node;
        parent[n2 as usize] = next_node;
        heap.push(Reverse((w1.saturating_add(w2), next_node)));
        next_node += 1;
    }
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            let mut depth = 0u16;
            let mut cur = sym as u16;
            while let Some(&p) = parent.get(cur as usize) {
                if p == u16::MAX {
                    break;
                }
                depth = depth.saturating_add(1);
                cur = p;
            }
            raw_lens[sym] = depth.max(1);
        }
    }
    raw_lens
}

#[cfg(test)]
fn unbounded_huffman_max_depth(freqs: &[u32; 256]) -> u16 {
    let mut heap = BinaryHeap::with_capacity(256);
    compute_unbounded_lengths(freqs, &mut heap)
        .into_iter()
        .max()
        .unwrap_or(0)
}

fn limit_code_lengths(
    freqs: &[u32; 256],
    lens: &mut [u16; 256],
    heap: &mut BinaryHeap<Reverse<(u64, u16)>>,
    present: &mut Vec<(u32, u8)>,
) -> u8 {
    let raw = compute_unbounded_lengths(freqs, heap);
    let mut kraft: u32 = 0;
    present.clear();
    for (sym, &rlen) in raw.iter().enumerate() {
        let clamped = rlen.min(HUFFMAN4X_MAX_BITS as u16);
        lens[sym] = clamped;
        if clamped > 0 {
            kraft += 1u32 << (HUFFMAN4X_MAX_BITS as u16 - clamped);
            present.push((freqs[sym], sym as u8));
        }
    }
    // Sort present symbols by (freq ascending, sym ascending) for deterministic Kraft adjustment.
    present.sort_unstable();
    let target: u32 = 1u32 << HUFFMAN4X_MAX_BITS;
    // Phase 1: bring kraft <= target by lengthening lowest-frequency symbols with len < 11.
    while kraft > target {
        let mut changed = false;
        for &(_, sym) in present.iter() {
            let l = &mut lens[sym as usize];
            if *l < HUFFMAN4X_MAX_BITS as u16 {
                *l += 1;
                kraft -= 1u32 << (HUFFMAN4X_MAX_BITS as u16 - *l);
                changed = true;
                if kraft <= target {
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Phase 2: restore exact kraft == target by shortening highest-frequency symbols that fit.
    while kraft < target {
        let gap = target - kraft;
        let mut changed = false;
        for &(_, sym) in present.iter().rev() {
            let l = &mut lens[sym as usize];
            if *l > 1 {
                let add = 1u32 << (HUFFMAN4X_MAX_BITS as u16 - *l);
                if add <= gap {
                    *l -= 1;
                    kraft += add;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
    debug_assert_eq!(kraft, target);
    lens.iter().copied().max().unwrap_or(1) as u8
}

fn assign_canonical_table(lens: &[u16; 256], max_bits: u8, enc_table: &mut [u32; 256]) {
    let mut bl_count = [0u16; 16];
    for &l in lens {
        if l > 0 && (l as usize) < bl_count.len() {
            bl_count[l as usize] += 1;
        }
    }
    let mut next_code = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..=(max_bits as usize) {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    enc_table.fill(0);
    for (sym, &l) in lens.iter().enumerate() {
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] = c + 1;
            enc_table[sym] = (c as u32) | ((l as u32) << 16);
        }
    }
}

fn build_decode_table(
    lens: &[u16; 256],
    max_bits: u8,
    enc_table: &mut [u32; 256],
    dtable: &mut [u16; TABLE_SIZE],
    dtable2: &mut [u32; TABLE_SIZE],
) -> Result<()> {
    if max_bits == 0 || max_bits > HUFFMAN4X_MAX_BITS {
        return Err(ZiporaError::invalid_data(format!(
            "ZH4X invalid max_bits {max_bits}"
        )));
    }
    let mut kraft = 0u32;
    let mut present = 0usize;
    for &l in lens {
        if l > max_bits as u16 {
            return Err(ZiporaError::invalid_data(format!(
                "ZH4X code length {l} exceeds max_bits {max_bits}"
            )));
        }
        if l > 0 {
            present += 1;
            kraft += 1u32 << (max_bits as u16 - l);
        }
    }
    if present < 2 || kraft != (1u32 << max_bits) {
        return Err(ZiporaError::invalid_data(format!(
            "ZH4X invalid Kraft sum {kraft} for max_bits {max_bits} ({present} symbols)"
        )));
    }
    assign_canonical_table(lens, max_bits, enc_table);
    for (sym, &l) in lens.iter().enumerate() {
        if l > 0 {
            let code = (enc_table[sym] & 0xFFFF) as usize;
            let entry = (sym as u16) | (l << 8);
            let shift = (HUFFMAN4X_MAX_BITS as u16 - l) as usize;
            let base = code << shift;
            let fill = 1usize << shift;
            if let Some(slot_slice) = dtable.get_mut(base..base + fill) {
                slot_slice.fill(entry);
            }
        }
    }
    // Build 2-symbol X2 LUT (8 KiB, L1D-resident) directly from 1-symbol LUT.
    for idx in 0..TABLE_SIZE {
        let e1 = dtable[idx];
        let s1 = (e1 & 0xFF) as u32;
        let l1 = (e1 >> 8) as u32;
        let rem = (HUFFMAN4X_MAX_BITS as u32) - l1;
        let next_idx = (idx << l1) & (TABLE_SIZE - 1);
        let e2 = dtable[next_idx];
        let l2 = (e2 >> 8) as u32;
        dtable2[idx] = if l2 <= rem {
            let s2 = (e2 & 0xFF) as u32;
            s1 | (s2 << 8) | (2u32 << 16) | ((l1 + l2) << 24)
        } else {
            s1 | (1u32 << 16) | (l1 << 24)
        };
    }
    Ok(())
}

/// Encode `segment` backward into pre-sized `dst` (`dst.len() >= (segment.len()*11).div_ceil(8) + 24`),
/// returning the exact number of bytes written.
#[inline]
fn encode_stream_backward_into_slice(
    segment: &[u8],
    enc_table: &[u32; 256],
    dst: &mut [u8],
) -> usize {
    let mut bit_buf: u64 = 0;
    let mut bit_count: u32 = 0;
    let mut pos: usize = 0;

    let (quads, rem) = segment.as_chunks::<4>();
    for &b in rem.iter().rev() {
        let entry = enc_table[b as usize];
        bit_buf |= ((entry & 0xFFFF) as u64) << bit_count;
        bit_count += entry >> 16;
        let n = (bit_count >> 3) as usize;
        if let Some(w8) = dst.get_mut(pos..pos + 8) {
            w8.copy_from_slice(&bit_buf.to_le_bytes());
        }
        pos += n;
        bit_buf >>= n * 8;
        bit_count &= 7;
    }

    for &[b0, b1, b2, b3] in quads.iter().rev() {
        let e3 = enc_table[b3 as usize];
        let e2 = enc_table[b2 as usize];
        let e1 = enc_table[b1 as usize];
        let e0 = enc_table[b0 as usize];

        let c3 = (e3 & 0xFFFF) as u64;
        let l3 = e3 >> 16;
        let c2 = (e2 & 0xFFFF) as u64;
        let l2 = e2 >> 16;
        let c1 = (e1 & 0xFFFF) as u64;
        let l1 = e1 >> 16;
        let c0 = (e0 & 0xFFFF) as u64;
        let l0 = e0 >> 16;

        let p32 = c3 | (c2 << l3);
        let l32 = l3 + l2;
        let p10 = c1 | (c0 << l1);
        let l10 = l1 + l0;
        let quad_bits = p32 | (p10 << l32);
        let quad_len = l32 + l10;

        bit_buf |= quad_bits << bit_count;
        bit_count += quad_len;

        let n = (bit_count >> 3) as usize;
        if let Some(w8) = dst.get_mut(pos..pos + 8) {
            w8.copy_from_slice(&bit_buf.to_le_bytes());
        }
        pos += n;
        bit_buf >>= n * 8;
        bit_count &= 7;
    }

    bit_buf |= 1u64 << bit_count;
    bit_count += 1;
    let final_n = (bit_count as usize).div_ceil(8);
    if let Some(w8) = dst.get_mut(pos..pos + 8) {
        w8.copy_from_slice(&bit_buf.to_le_bytes());
    }
    pos + final_n
}

#[cfg(test)]
fn encode_stream_backward(segment: &[u8], enc_table: &[u32; 256], out: &mut Vec<u8>) {
    let needed = (segment.len() * 11).div_ceil(8) + 24;
    out.resize(needed, 0);
    let written = encode_stream_backward_into_slice(segment, enc_table, out);
    out.truncate(written);
}

fn boxed_array<T: Copy, const N: usize>(init: T) -> Box<[T; N]> {
    match vec![init; N].into_boxed_slice().try_into() {
        Ok(b) => b,
        Err(_) => unreachable!("vec length equals N"),
    }
}

/// One-shot `ZH4X` v1 compression (capped at `HUFFMAN4X_DEFAULT_MAX_OUTPUT`).
pub fn huffman4x_compress(plain: &[u8]) -> Result<Vec<u8>> {
    if plain.len() > HUFFMAN4X_DEFAULT_MAX_OUTPUT {
        return Err(ZiporaError::invalid_data(format!(
            "ZH4X input length ({}) exceeds max block size ({HUFFMAN4X_DEFAULT_MAX_OUTPUT})",
            plain.len()
        )));
    }
    let mut ws = Huffman4xWorkspace::new();
    let mut out = Vec::with_capacity(plain.len().saturating_add(64));
    ws.compress_into(plain, &mut out)?;
    Ok(out)
}

/// One-shot `ZH4X` v1 decompression with default `64 MiB` output cap.
pub fn huffman4x_decompress(frame: &[u8]) -> Result<Vec<u8>> {
    huffman4x_decompress_with_limit(frame, HUFFMAN4X_DEFAULT_MAX_OUTPUT)
}

/// One-shot `ZH4X` v1 decompression with explicit `max_output_len` cap.
pub fn huffman4x_decompress_with_limit(frame: &[u8], max_output_len: usize) -> Result<Vec<u8>> {
    let mut ws = Huffman4xWorkspace::new();
    let mut out = Vec::new();
    ws.decompress_into(frame, &mut out, max_output_len)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_huffman4x_modes_and_quarter_splits() {
        // Empty (mode 0)
        let c0 = huffman4x_compress(&[]).unwrap();
        assert_eq!(c0.len(), 10);
        assert_eq!(c0[5], 0);
        assert_eq!(huffman4x_decompress(&c0).unwrap(), b"");

        // RLE (mode 1)
        let rle_in = vec![0x5Au8; 10_000];
        let c1 = huffman4x_compress(&rle_in).unwrap();
        assert_eq!(c1.len(), 11);
        assert_eq!(c1[5], 1);
        assert_eq!(huffman4x_decompress(&c1).unwrap(), rle_in);

        // Short / incompressible -> raw passthrough (mode 2; n=1 hits mode 1 RLE)
        for n in [1usize, 2, 3, 4, 5, 7, 16] {
            let raw_in: Vec<u8> = (0..n).map(|i| (i * 37 + 13) as u8).collect();
            let c2 = huffman4x_compress(&raw_in).unwrap();
            assert_eq!(c2[5], if n == 1 { 1 } else { 2 }, "mode for n={n}");
            assert_eq!(c2.len(), if n == 1 { 11 } else { 10 + n });
            assert_eq!(huffman4x_decompress(&c2).unwrap(), raw_in);
        }

        // Mode 3 across all quarter-split remainders (len % 4 in 0..4)
        for rem in 0..4usize {
            let len = 4096 + rem;
            let mut plain = Vec::with_capacity(len);
            for i in 0..len {
                let sym = if i % 2 == 0 {
                    b'e'
                } else if i % 5 == 0 {
                    b't'
                } else {
                    b'a' + (i % 7) as u8
                };
                plain.push(sym);
            }
            let enc = huffman4x_compress(&plain).unwrap();
            assert_eq!(enc[5], 3, "expected mode 3 for len {len}");
            assert_eq!(huffman4x_decompress(&enc).unwrap(), plain);
        }
    }

    #[test]
    fn test_huffman4x_length_limiter_fibonacci_and_zipf_exceed_11() {
        // 1. Fibonacci weights: 16 symbols with fib counts => unconstrained depth = 15 > 11
        let mut fib_data = Vec::new();
        let mut a = 1usize;
        let mut b = 1usize;
        for sym in 0u8..16 {
            for _ in 0..a {
                fib_data.push(sym);
            }
            let next = a + b;
            a = b;
            b = next;
        }
        let mut fib_freqs = [0u32; 256];
        for &byte in &fib_data {
            fib_freqs[byte as usize] += 1;
        }
        assert!(
            unbounded_huffman_max_depth(&fib_freqs) > 11,
            "Fibonacci fixture must force unconstrained depth > 11"
        );
        let assert_header_kraft_exact = |frame: &[u8]| {
            let max_bits = frame[10];
            let max_sym = frame[11] as usize;
            let packed_bytes = (max_sym + 1).div_ceil(2);
            let mut kraft = 0u32;
            for i in 0..packed_bytes {
                let b = frame[12 + i];
                let lo = (b & 0x0F) as u16;
                if lo > 0 {
                    kraft += 1u32 << (max_bits as u16 - lo);
                }
                if i * 2 < max_sym {
                    let hi = (b >> 4) as u16;
                    if hi > 0 {
                        kraft += 1u32 << (max_bits as u16 - hi);
                    }
                }
            }
            assert_eq!(
                kraft,
                1u32 << max_bits,
                "Kraft sum must equal 1 << {max_bits}"
            );
        };

        let enc_fib = huffman4x_compress(&fib_data).unwrap();
        assert_eq!(enc_fib[5], 3);
        assert!(enc_fib[10] <= 11);
        assert_header_kraft_exact(&enc_fib);
        assert_eq!(huffman4x_decompress(&enc_fib).unwrap(), fib_data);

        // 2. 256-symbol Zipf (s = 1.5) => unconstrained depth > 11, Kraft sum == 2048
        let mut zipf_data = Vec::new();
        let mut zipf_freqs = [0u32; 256];
        for r in 1usize..=256 {
            let count = ((100_000.0 / (r as f64).powf(1.5)).round() as usize).max(1);
            zipf_freqs[r - 1] = count as u32;
            for _ in 0..count {
                zipf_data.push((r - 1) as u8);
            }
        }
        assert!(
            unbounded_huffman_max_depth(&zipf_freqs) > 11,
            "256-symbol Zipf s=1.5 fixture must force unconstrained depth > 11"
        );
        let enc_zipf = huffman4x_compress(&zipf_data).unwrap();
        assert_eq!(enc_zipf[5], 3);
        assert_eq!(enc_zipf[10], 11);
        assert_header_kraft_exact(&enc_zipf);
        assert_eq!(huffman4x_decompress(&enc_zipf).unwrap(), zipf_data);
    }

    #[test]
    fn test_huffman4x_mode3_short_lengths_4_to_8() {
        // Synthetic valid mode-3 frames for orig_len in 4..=8 (2 symbols: 0 -> code 0/1b, 1 -> code 1/1b).
        let mut enc_table = [0u32; 256];
        enc_table[0] = 1u32 << 16;
        enc_table[1] = 1u32 | (1u32 << 16);
        for n in 4usize..=8 {
            let plain: Vec<u8> = (0..n).map(|i| (i & 1) as u8).collect();
            let q = n / 4;
            let mut st = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            encode_stream_backward(&plain[..q], &enc_table, &mut st[0]);
            encode_stream_backward(&plain[q..2 * q], &enc_table, &mut st[1]);
            encode_stream_backward(&plain[2 * q..3 * q], &enc_table, &mut st[2]);
            encode_stream_backward(&plain[3 * q..], &enc_table, &mut st[3]);
            let mut frame = Vec::new();
            frame.extend_from_slice(&HUFFMAN4X_MAGIC);
            frame.push(HUFFMAN4X_VERSION);
            frame.push(3); // mode 3
            frame.extend_from_slice(&(n as u32).to_le_bytes());
            frame.push(1); // max_bits = 1
            frame.push(1); // max_symbol = 1
            frame.push(0x11); // sym 0 len=1, sym 1 len=1
            for s in &st[..3] {
                frame.extend_from_slice(&(s.len() as u32).to_le_bytes());
            }
            for s in &st {
                frame.extend_from_slice(s);
            }
            assert_eq!(
                huffman4x_decompress(&frame).unwrap(),
                plain,
                "mode-3 decode failed for n={n}"
            );
        }
    }

    #[test]
    fn test_huffman4x_malformed_frames_and_prealloc_cap() {
        assert!(huffman4x_decompress(&[]).is_err());
        let mut bad_magic = huffman4x_compress(&[]).unwrap();
        bad_magic[0] ^= 0xFF;
        assert!(
            huffman4x_decompress(&bad_magic)
                .unwrap_err()
                .to_string()
                .contains("bad magic")
        );

        // Unsupported version
        let mut bad_ver = huffman4x_compress(&[]).unwrap();
        bad_ver[4] = 2;
        assert!(
            huffman4x_decompress(&bad_ver)
                .unwrap_err()
                .to_string()
                .contains("unsupported version")
        );

        // Reserved flags bit set
        let mut bad_flags = huffman4x_compress(&[]).unwrap();
        bad_flags[5] = 0x04;
        assert!(
            huffman4x_decompress(&bad_flags)
                .unwrap_err()
                .to_string()
                .contains("reserved flag")
        );

        // Trailing bytes on modes 0, 1, 2
        let mut trail0 = huffman4x_compress(&[]).unwrap();
        trail0.push(0);
        assert!(
            huffman4x_decompress(&trail0)
                .unwrap_err()
                .to_string()
                .contains("mode-0")
        );
        let mut trail1 = huffman4x_compress(&[0x55u8; 64]).unwrap();
        trail1.push(0);
        assert!(
            huffman4x_decompress(&trail1)
                .unwrap_err()
                .to_string()
                .contains("mode-1")
        );
        let mut trail2 = huffman4x_compress(&[1u8, 2, 3]).unwrap();
        trail2.push(0);
        assert!(
            huffman4x_decompress(&trail2)
                .unwrap_err()
                .to_string()
                .contains("mode-2")
        );

        // Output limit exceeded
        let sample = vec![b'a'; 1024];
        let enc = huffman4x_compress(&sample).unwrap();
        assert!(huffman4x_decompress_with_limit(&enc, 512).is_err());

        // Symmetric compress cap: cap + 1 bytes rejected before output allocation
        let oversized = vec![0u8; HUFFMAN4X_DEFAULT_MAX_OUTPUT + 1];
        let mut ws = Huffman4xWorkspace::new();
        let mut out_over = Vec::new();
        let err_over = ws.compress_into(&oversized, &mut out_over).unwrap_err();
        assert!(err_over.to_string().contains("exceeds max block size"));
        assert_eq!(out_over.capacity(), 0);
        assert!(huffman4x_compress(&oversized).is_err());

        // Mode-3 decoder rejection branches & forged pre-allocation rejection
        let mut valid_in = Vec::with_capacity(2048);
        for i in 0..2048 {
            valid_in.push(if i % 3 == 0 { 0u8 } else { 2u8 }); // max_symbol = 2 (even => high nibble padding exists)
        }
        let valid_enc = huffman4x_compress(&valid_in).unwrap();
        assert_eq!(valid_enc[5], 3);
        let max_sym = valid_enc[11] as usize;
        assert_eq!(max_sym, 2);
        let packed_lens = (max_sym + 1).div_ceil(2); // 2 bytes

        // Forged huge original_len rejected BEFORE allocation
        let mut forged = valid_enc.clone();
        forged[6..10].copy_from_slice(&(60_000_000u32).to_le_bytes());
        let mut out_forged = Vec::new();
        let err_forged = ws
            .decompress_into(&forged, &mut out_forged, HUFFMAN4X_DEFAULT_MAX_OUTPUT)
            .unwrap_err();
        assert!(
            err_forged.to_string().contains("exceeds total_stream_bits"),
            "unexpected error: {err_forged}"
        );
        assert_eq!(
            out_forged.capacity(),
            0,
            "must reject before allocating output"
        );

        // Mode-3 orig_len < 4
        let mut bad_m3_len = valid_enc.clone();
        bad_m3_len[6..10].copy_from_slice(&3u32.to_le_bytes());
        assert!(
            huffman4x_decompress(&bad_m3_len)
                .unwrap_err()
                .to_string()
                .contains("original_len >= 4")
        );

        // max_bits == 0 and max_bits == 12
        for bad_mb in [0u8, 12u8] {
            let mut f = valid_enc.clone();
            f[10] = bad_mb;
            assert!(
                huffman4x_decompress(&f)
                    .unwrap_err()
                    .to_string()
                    .contains("invalid max_bits")
            );
        }

        // Non-zero unused high padding nibble (max_symbol == 2 => byte 13 high nibble must be 0)
        let mut bad_pad = valid_enc.clone();
        bad_pad[12 + packed_lens - 1] |= 0x10;
        assert!(
            huffman4x_decompress(&bad_pad)
                .unwrap_err()
                .to_string()
                .contains("non-zero padding nibble")
        );

        // Bad Kraft sum (three 1-bit codes => Kraft sum 3 != 2; exercises Kraft clause, not present < 2)
        let mut bad_kraft = valid_enc.clone();
        bad_kraft[12] = 0x11;
        let err_kraft = huffman4x_decompress(&bad_kraft).unwrap_err().to_string();
        assert!(
            err_kraft.contains("invalid Kraft sum") && err_kraft.contains("(3 symbols)"),
            "unexpected error: {err_kraft}"
        );

        // l0 == 0
        let slens_off = 12 + packed_lens;
        let mut bad_l0 = valid_enc.clone();
        bad_l0[slens_off..slens_off + 4].copy_from_slice(&0u32.to_le_bytes());
        assert!(
            huffman4x_decompress(&bad_l0)
                .unwrap_err()
                .to_string()
                .contains("invalid stream lengths")
        );

        // Stream bit-count mismatch (prepend 0x00 to s0 and bump l0 by 1 => +8 unread trailing bits)
        let mut bad_bits = valid_enc.clone();
        let l0 = u32::from_le_bytes(bad_bits[slens_off..slens_off + 4].try_into().unwrap());
        bad_bits[slens_off..slens_off + 4].copy_from_slice(&(l0 + 1).to_le_bytes());
        bad_bits.insert(slens_off + 12, 0x00);
        assert!(
            huffman4x_decompress(&bad_bits)
                .unwrap_err()
                .to_string()
                .contains("bit count mismatch")
        );

        // Truncate at every prefix
        for cut in 0..valid_enc.len() {
            assert!(huffman4x_decompress(&valid_enc[..cut]).is_err());
        }
    }

    #[test]
    fn test_huffman4x_fast_loop_threshold_x2_fallback_skewed_prealloc_and_err_clear() {
        // 1. Mode 3 around decode_4x2_fast_loop threshold (orig_len in 28..=44):
        //    8-bit uniform 256-symbol code => q=7 (56 bits, <8 bytes) skips fast loop,
        //    q=8..=11 (64..=88 bits, >=8 bytes) enters decode_4x2_fast_loop AND triggers
        //    dtable2 single-symbol fallback (l1 + l2 = 16 > 11).
        let lens8 = [8u16; 256];
        let mut enc8 = [0u32; 256];
        assign_canonical_table(&lens8, 8, &mut enc8);
        let mut ws = Huffman4xWorkspace::new();
        for n in 28usize..=44 {
            let plain: Vec<u8> = (0..n).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
            let q = n / 4;
            let mut st = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            encode_stream_backward(&plain[..q], &enc8, &mut st[0]);
            encode_stream_backward(&plain[q..2 * q], &enc8, &mut st[1]);
            encode_stream_backward(&plain[2 * q..3 * q], &enc8, &mut st[2]);
            encode_stream_backward(&plain[3 * q..], &enc8, &mut st[3]);
            let mut frame = Vec::new();
            frame.extend_from_slice(&HUFFMAN4X_MAGIC);
            frame.push(HUFFMAN4X_VERSION);
            frame.push(3);
            frame.extend_from_slice(&(n as u32).to_le_bytes());
            frame.push(8); // max_bits
            frame.push(255); // max_symbol
            frame.extend_from_slice(&[0x88u8; 128]); // all 256 symbols len = 8
            for s in &st[..3] {
                frame.extend_from_slice(&(s.len() as u32).to_le_bytes());
            }
            for s in &st {
                frame.extend_from_slice(s);
            }
            let mut out = Vec::new();
            ws.decompress_into(&frame, &mut out, HUFFMAN4X_DEFAULT_MAX_OUTPUT)
                .unwrap();
            assert_eq!(out, plain, "threshold mode-3 decode failed for n={n}");
            assert!(
                ws.dtable2.iter().all(|&e| ((e >> 16) & 3) == 1),
                "8-bit uniform code must exercise dtable2 nb_syms=1 fallback"
            );
        }

        // 2. Skewed mixed code exercising BOTH nb_syms=2 (l1+l2 <= 11) and nb_syms=1 (l1+l2 > 11)
        //    inside decode_4x2_fast_loop on a 4096-byte block.
        let mut mixed = Vec::with_capacity(4096);
        for i in 0..4096usize {
            let sym = if i % 2 == 0 {
                0u8
            } else if i % 4 == 1 {
                1u8
            } else {
                2 + (i % 250) as u8
            };
            mixed.push(sym);
        }
        let enc_mixed = huffman4x_compress(&mixed).unwrap();
        assert_eq!(enc_mixed[5], 3);
        let mut out_mixed = Vec::new();
        ws.decompress_into(&enc_mixed, &mut out_mixed, HUFFMAN4X_DEFAULT_MAX_OUTPUT)
            .unwrap();
        assert_eq!(out_mixed, mixed);
        assert!(
            ws.dtable2.iter().any(|&e| ((e >> 16) & 3) == 1)
                && ws.dtable2.iter().any(|&e| ((e >> 16) & 3) == 2),
            "skewed block must exercise both nb_syms=1 and nb_syms=2 dtable2 entries"
        );

        // 3. Per-stream skewed pre-alloc rejection (total_stream_bits >= orig_len, but s0 has < q bits)
        //    must reject BEFORE allocating output (`out.capacity() == 0`).
        let mut skewed_frame = Vec::new();
        skewed_frame.extend_from_slice(&HUFFMAN4X_MAGIC);
        skewed_frame.push(HUFFMAN4X_VERSION);
        skewed_frame.push(3);
        skewed_frame.extend_from_slice(&40u32.to_le_bytes()); // q = 10, q3 = 10
        skewed_frame.push(1); // max_bits = 1
        skewed_frame.push(1); // max_symbol = 1
        skewed_frame.push(0x11); // sym 0 len=1, sym 1 len=1
        skewed_frame.extend_from_slice(&1u32.to_le_bytes()); // l0 = 1 (7 bits < 10)
        skewed_frame.extend_from_slice(&1u32.to_le_bytes()); // l1 = 1 (7 bits < 10)
        skewed_frame.extend_from_slice(&1u32.to_le_bytes()); // l2 = 1 (7 bits < 10)
        skewed_frame.push(0x80); // s0: 7 bits
        skewed_frame.push(0x80); // s1: 7 bits
        skewed_frame.push(0x80); // s2: 7 bits
        skewed_frame.extend_from_slice(&[0u8; 9]);
        skewed_frame.push(0x80); // s3: 79 bits => total = 100 >= 40
        let mut out_skewed = Vec::new();
        let err_skewed = ws
            .decompress_into(&skewed_frame, &mut out_skewed, HUFFMAN4X_DEFAULT_MAX_OUTPUT)
            .unwrap_err();
        assert!(
            err_skewed
                .to_string()
                .contains("smaller than quarter symbol count"),
            "unexpected error: {err_skewed}"
        );
        assert_eq!(
            out_skewed.capacity(),
            0,
            "per-stream skewed frame must be rejected before allocation"
        );

        // 4. Mid-decode Err (both bit-count mismatch and over-read) must clear caller's `out`.
        let multi: Vec<u8> = (0..2048).map(|i| (i % 4) as u8).collect(); // 2 bits/sym => 1024 bits/stream
        let valid_multi = huffman4x_compress(&multi).unwrap();
        assert_eq!(valid_multi[5], 3);
        let packed_lens = (valid_multi[11] as usize + 1).div_ceil(2);
        let slens_off = 12 + packed_lens;
        let l0 = u32::from_le_bytes(valid_multi[slens_off..slens_off + 4].try_into().unwrap());

        // 4a. Bit-count mismatch leaves out.is_empty()
        let mut mismatch = valid_multi.clone();
        mismatch[slens_off..slens_off + 4].copy_from_slice(&(l0 + 1).to_le_bytes());
        mismatch.insert(slens_off + 12, 0x00);
        let mut out_dirty = vec![0xAAu8; 32];
        let err_mm = ws
            .decompress_into(&mismatch, &mut out_dirty, HUFFMAN4X_DEFAULT_MAX_OUTPUT)
            .unwrap_err();
        assert!(err_mm.to_string().contains("bit count mismatch"));
        assert!(
            out_dirty.is_empty(),
            "out must be cleared on bit-count mismatch"
        );

        // 4b. Stream over-read (drop 16 bytes = 128 bits from s0; still >= 512 bits >= q) leaves out.is_empty()
        let mut overread = valid_multi.clone();
        overread[slens_off..slens_off + 4].copy_from_slice(&(l0 - 16).to_le_bytes());
        overread.drain(slens_off + 12..slens_off + 28);
        let mut out_dirty2 = vec![0xBBu8; 32];
        let err_or = ws
            .decompress_into(&overread, &mut out_dirty2, HUFFMAN4X_DEFAULT_MAX_OUTPUT)
            .unwrap_err();
        assert!(err_or.to_string().contains("over-read"));
        assert!(
            out_dirty2.is_empty(),
            "out must be cleared on stream over-read"
        );
    }

    #[test]
    fn test_huffman4x_workspace_reuse_matches_one_shot() {
        let wide: Vec<u8> = (0..4096usize)
            .map(|i| {
                if i.is_multiple_of(2) {
                    0
                } else if i % 4 == 1 {
                    1
                } else {
                    2 + (i % 250) as u8
                }
            })
            .collect();
        let narrow: Vec<u8> = (0..2048usize)
            .map(|i| if i.is_multiple_of(3) { 0 } else { 2 })
            .collect();
        let mut ws = Huffman4xWorkspace::new();
        let (mut enc, mut dec) = (Vec::new(), Vec::new());
        for input in [&wide, &narrow, &wide] {
            ws.compress_into(input, &mut enc).unwrap();
            assert_eq!(enc[5], 3);
            assert_eq!(
                enc,
                huffman4x_compress(input).unwrap(),
                "reused workspace must emit the one-shot frame"
            );
            ws.decompress_into(&enc, &mut dec, HUFFMAN4X_DEFAULT_MAX_OUTPUT)
                .unwrap();
            assert_eq!(&dec, input);
        }
    }
}
