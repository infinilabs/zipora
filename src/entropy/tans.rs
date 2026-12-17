//! 4-state table-driven tANS block codec (`ZTNS` v1, `table_log = 11`, pure safe Rust).
//!
//! Does not require `feature = "zstd"`. Ascending-slot `DTable` construction guarantees that
//! every `0`-bit transition strictly decreases the slot index (`new_state < s`), proving at most
//! `2047` consecutive `0`-bit steps per state and enabling a tight pre-allocation OOM check.
//! Both compression and default decompression cap single-block size at `TANS_DEFAULT_MAX_OUTPUT`
//! (`64 MiB`).

use crate::error::{Result, ZiporaError};

/// `ZTNS` wire magic.
pub const TANS_MAGIC: [u8; 4] = *b"ZTNS";
/// `ZTNS` format version (`1`).
pub const TANS_VERSION: u8 = 1;
/// Fixed table log (`11` => `2048`-entry table).
pub const TANS_TABLE_LOG: u32 = 11;
/// Fixed table size (`2048` entries).
pub const TANS_TABLE_SIZE: usize = 1 << TANS_TABLE_LOG;
/// Default maximum block size (`64 MiB`) enforced on compress and default decompress.
pub const TANS_DEFAULT_MAX_OUTPUT: usize = 64 * 1024 * 1024;

const TANS_STEP: usize = 1283; // coprime to 2048 (~5/8 * 2048 + 3)
const TANS_MASK: usize = TANS_TABLE_SIZE - 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DEntry {
    new_state_base: u16,
    symbol: u8,
    nb_bits: u8,
}

#[derive(Clone, Copy, Default)]
struct CSymbol {
    delta_nb_bits: u32,
    delta_find_state: i32,
}

/// Reusable heap-allocated scratch workspace for `Tans` coding (zero per-block heap allocation
/// once `bitstream` and the caller's `out` buffer reach steady-state capacity, and all
/// 2048-entry tables live on the heap to avoid multi-KiB stack frames).
pub struct TansWorkspace {
    freqs: Box<[u32; 256]>,
    freqs_stripe: Box<[[u32; 256]; 4]>,
    norm: Box<[u16; 256]>,
    ctable_sym: Box<[CSymbol; 256]>,
    /// Stores `(slot + TANS_TABLE_SIZE) as u16` so encoding needs no `+ 2048` add per symbol.
    state_table: Box<[u16; TANS_TABLE_SIZE]>,
    table_sym: Box<[u8; TANS_TABLE_SIZE]>,
    cumul: Box<[u16; 256]>,
    dtable: Box<[DEntry; TANS_TABLE_SIZE]>,
    bitstream: Vec<u8>,
    present_syms: Vec<usize>,
    present_counts: Vec<u16>,
}

impl Default for TansWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

fn boxed_array<T: Copy, const N: usize>(init: T) -> Box<[T; N]> {
    match vec![init; N].into_boxed_slice().try_into() {
        Ok(b) => b,
        Err(_) => unreachable!("vec length equals N"),
    }
}

impl TansWorkspace {
    /// Allocate a fresh heap-boxed workspace (small stack frame).
    pub fn new() -> Self {
        Self {
            freqs: boxed_array(0u32),
            freqs_stripe: boxed_array([0u32; 256]),
            norm: boxed_array(0u16),
            ctable_sym: boxed_array(CSymbol::default()),
            state_table: boxed_array(0u16),
            table_sym: boxed_array(0u8),
            cumul: boxed_array(0u16),
            dtable: boxed_array(DEntry::default()),
            bitstream: Vec::new(),
            present_syms: Vec::with_capacity(256),
            present_counts: Vec::with_capacity(256),
        }
    }

    /// Compress `plain` into `out` (clears `out` first), returning compressed byte length.
    /// Rejects inputs larger than `TANS_DEFAULT_MAX_OUTPUT` (`64 MiB`).
    pub fn compress_into(&mut self, plain: &[u8], out: &mut Vec<u8>) -> Result<usize> {
        if plain.len() > TANS_DEFAULT_MAX_OUTPUT {
            return Err(ZiporaError::invalid_data(format!(
                "ZTNS input length ({}) exceeds max block size ({TANS_DEFAULT_MAX_OUTPUT})",
                plain.len()
            )));
        }
        let orig_len_u32 = plain.len() as u32;
        out.clear();
        if plain.is_empty() {
            out.extend_from_slice(&TANS_MAGIC);
            out.push(TANS_VERSION);
            out.push(0); // mode 0: empty
            out.extend_from_slice(&0u32.to_le_bytes());
            return Ok(out.len());
        }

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
            out.extend_from_slice(&TANS_MAGIC);
            out.push(TANS_VERSION);
            out.push(1); // mode 1: RLE
            out.extend_from_slice(&orig_len_u32.to_le_bytes());
            out.push(last_sym);
            return Ok(out.len());
        }
        if plain.len() < 4 {
            out.extend_from_slice(&TANS_MAGIC);
            out.push(TANS_VERSION);
            out.push(2); // mode 2: raw
            out.extend_from_slice(&orig_len_u32.to_le_bytes());
            out.extend_from_slice(plain);
            return Ok(out.len());
        }

        normalize_counts(
            &self.freqs,
            plain.len(),
            &mut self.norm,
            &mut self.present_syms,
        );
        build_enc_tables(
            &self.norm,
            &mut self.table_sym,
            &mut self.ctable_sym,
            &mut self.state_table,
            &mut self.cumul,
        );

        let n = plain.len();
        let mut states = [0u32; 4];
        // Initialize each lane's final-symbol state (stored as slot + TANS_TABLE_SIZE).
        for i in (n - 4)..n {
            let sym = plain.get(i).copied().unwrap_or(0) as usize;
            states[i & 3] = self.state_table[(self.cumul[sym] as usize) & TANS_MASK] as u32;
        }

        let needed_bs = (n * 11).div_ceil(8) + 24;
        if self.bitstream.len() < needed_bs {
            self.bitstream.resize(needed_bs, 0);
        }

        let bs_len = {
            let ctable = &*self.ctable_sym;
            let state_table = &*self.state_table;
            let dst = self.bitstream.as_mut_slice();
            let mut bit_buf: u64 = 0;
            let mut bit_count: u32 = 0;
            let mut pos: usize = 0;

            let mut idx = n - 4;
            // Align down to a multiple of 4 so the hot loop always steps lanes 3, 2, 1, 0 together.
            while !idx.is_multiple_of(4) {
                idx -= 1;
                let sym = plain.get(idx).copied().unwrap_or(0);
                let lane = idx & 3;
                let cs = ctable[sym as usize];
                let y = states[lane];
                let nb = ((y + cs.delta_nb_bits) >> 16) & 15;
                let bits = (y & ((1u32 << nb) - 1)) as u64;
                bit_buf |= bits << bit_count;
                bit_count += nb;
                let st_idx = (cs.delta_find_state + (y >> nb) as i32) as usize;
                states[lane] = state_table[st_idx & TANS_MASK] as u32;

                let nbytes = (bit_count >> 3) as usize;
                if let Some(w8) = dst.get_mut(pos..pos + 8) {
                    w8.copy_from_slice(&bit_buf.to_le_bytes());
                }
                pos += nbytes;
                bit_buf >>= nbytes * 8;
                bit_count &= 7;
            }

            let (quads, _) = plain.get(..idx).unwrap_or(&[]).as_chunks::<4>();
            let mut bit_state = (pos, bit_buf, bit_count);
            encode_tans_quads(quads, ctable, state_table, dst, &mut states, &mut bit_state);
            (pos, bit_buf, bit_count) = bit_state;

            bit_buf |= 1u64 << bit_count;
            bit_count += 1;
            let final_n = (bit_count as usize).div_ceil(8);
            if let Some(w8) = dst.get_mut(pos..pos + 8) {
                w8.copy_from_slice(&bit_buf.to_le_bytes());
            }
            pos + final_n
        };

        let packed_counts_bytes = (distinct * 12).div_ceil(8);
        let mode3_len = 10 + 32 + packed_counts_bytes + 8 + bs_len;
        let raw_len = 10 + n;
        if mode3_len >= raw_len {
            out.extend_from_slice(&TANS_MAGIC);
            out.push(TANS_VERSION);
            out.push(2); // mode 2: raw passthrough
            out.extend_from_slice(&orig_len_u32.to_le_bytes());
            out.extend_from_slice(plain);
            return Ok(out.len());
        }

        out.reserve(mode3_len);
        out.extend_from_slice(&TANS_MAGIC);
        out.push(TANS_VERSION);
        out.push(3); // mode 3: 4-state tANS
        out.extend_from_slice(&orig_len_u32.to_le_bytes());
        let mut bitmap = [0u8; 32];
        self.present_counts.clear();
        for (sym, &c) in self.norm.iter().enumerate() {
            if c > 0 {
                if let Some(byte) = bitmap.get_mut(sym >> 3) {
                    *byte |= 1u8 << (sym & 7);
                }
                self.present_counts.push(c);
            }
        }
        out.extend_from_slice(&bitmap);
        let (pairs, rem) = self.present_counts.as_chunks::<2>();
        for &[a, b] in pairs {
            out.push((a & 0xFF) as u8);
            out.push((((a >> 8) & 0x0F) as u8) | (((b & 0x0F) as u8) << 4));
            out.push((b >> 4) as u8);
        }
        if let Some(&a) = rem.first() {
            out.push((a & 0xFF) as u8);
            out.push(((a >> 8) & 0x0F) as u8);
        }
        for st in states {
            let slot = (st - TANS_TABLE_SIZE as u32) as u16;
            out.extend_from_slice(&slot.to_le_bytes());
        }
        out.extend_from_slice(self.bitstream.get(..bs_len).unwrap_or(&[]));
        Ok(out.len())
    }

    /// Decompress a `ZTNS` v1 `frame` into `out` (clears `out` first), bounded by `max_output_len`.
    pub fn decompress_into(
        &mut self,
        frame: &[u8],
        out: &mut Vec<u8>,
        max_output_len: usize,
    ) -> Result<usize> {
        out.clear();
        let Some((hdr_arr, rest)) = frame.split_first_chunk::<10>() else {
            return Err(ZiporaError::invalid_data(
                "ZTNS truncated header".to_string(),
            ));
        };
        if hdr_arr.get(..4) != Some(&TANS_MAGIC[..]) {
            return Err(ZiporaError::invalid_data("ZTNS bad magic".to_string()));
        }
        if hdr_arr.get(4) != Some(&TANS_VERSION) {
            return Err(ZiporaError::invalid_data(
                "ZTNS unsupported version".to_string(),
            ));
        }
        let flags = hdr_arr.get(5).copied().unwrap_or(0xFF);
        if (flags & !0b11) != 0 {
            return Err(ZiporaError::invalid_data(
                "ZTNS reserved flag bits set".to_string(),
            ));
        }
        let orig_len_bytes: [u8; 4] = hdr_arr
            .get(6..10)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| ZiporaError::invalid_data("ZTNS header len error".to_string()))?;
        let orig_len = u32::from_le_bytes(orig_len_bytes) as usize;
        if orig_len > max_output_len {
            return Err(ZiporaError::invalid_data(format!(
                "ZTNS original_len ({orig_len}) exceeds limit ({max_output_len})"
            )));
        }

        match flags & 0b11 {
            0 => {
                if orig_len != 0 || !rest.is_empty() {
                    return Err(ZiporaError::invalid_data(
                        "ZTNS invalid mode-0 frame".to_string(),
                    ));
                }
                Ok(0)
            }
            1 => {
                if orig_len == 0 || rest.len() != 1 {
                    return Err(ZiporaError::invalid_data(
                        "ZTNS invalid mode-1 RLE frame".to_string(),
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
                        "ZTNS invalid mode-2 raw length".to_string(),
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
                        "ZTNS mode-3 requires original_len >= 4".to_string(),
                    ));
                }
                let Some((bitmap, after_bm)) = rest.split_first_chunk::<32>() else {
                    return Err(ZiporaError::invalid_data(
                        "ZTNS truncated presence bitmap".to_string(),
                    ));
                };
                self.present_syms.clear();
                for (byte_idx, &b) in bitmap.iter().enumerate() {
                    if b != 0 {
                        for bit in 0..8usize {
                            if ((b >> bit) & 1) != 0 {
                                self.present_syms.push(byte_idx * 8 + bit);
                            }
                        }
                    }
                }
                if self.present_syms.len() < 2 {
                    return Err(ZiporaError::invalid_data(
                        "ZTNS mode-3 requires >= 2 present symbols".to_string(),
                    ));
                }
                let packed_bytes = (self.present_syms.len() * 12).div_ceil(8);
                let Some(cnt_bytes) = after_bm.get(..packed_bytes) else {
                    return Err(ZiporaError::invalid_data(
                        "ZTNS truncated 12-bit counts".to_string(),
                    ));
                };
                let after_cnt = after_bm.get(packed_bytes..).unwrap_or(&[]);

                self.norm.fill(0);
                let mut sum: u32 = 0;
                let mut max_freq: u16 = 0;
                let mut c_pos = 0usize;
                let mut p_idx = 0usize;
                while p_idx + 1 < self.present_syms.len() {
                    let b0 = cnt_bytes.get(c_pos).copied().unwrap_or(0) as u16;
                    let b1 = cnt_bytes.get(c_pos + 1).copied().unwrap_or(0) as u16;
                    let b2 = cnt_bytes.get(c_pos + 2).copied().unwrap_or(0) as u16;
                    c_pos += 3;
                    let a = b0 | ((b1 & 0x0F) << 8);
                    let b = (b1 >> 4) | (b2 << 4);
                    for (sym, val) in [
                        (self.present_syms[p_idx], a),
                        (self.present_syms[p_idx + 1], b),
                    ] {
                        if val == 0 || val >= TANS_TABLE_SIZE as u16 {
                            return Err(ZiporaError::invalid_data(
                                "ZTNS normalized count out of range".to_string(),
                            ));
                        }
                        self.norm[sym] = val;
                        sum += val as u32;
                        max_freq = max_freq.max(val);
                    }
                    p_idx += 2;
                }
                if p_idx < self.present_syms.len() {
                    let b0 = cnt_bytes.get(c_pos).copied().unwrap_or(0) as u16;
                    let b1 = cnt_bytes.get(c_pos + 1).copied().unwrap_or(0) as u16;
                    if (b1 >> 4) != 0 {
                        return Err(ZiporaError::invalid_data(
                            "ZTNS non-zero count padding nibble".to_string(),
                        ));
                    }
                    let a = b0 | ((b1 & 0x0F) << 8);
                    if a == 0 || a >= TANS_TABLE_SIZE as u16 {
                        return Err(ZiporaError::invalid_data(
                            "ZTNS normalized count out of range".to_string(),
                        ));
                    }
                    self.norm[self.present_syms[p_idx]] = a;
                    sum += a as u32;
                    max_freq = max_freq.max(a);
                }
                if sum != TANS_TABLE_SIZE as u32 {
                    return Err(ZiporaError::invalid_data(format!(
                        "ZTNS normalized count sum {sum} != {TANS_TABLE_SIZE}"
                    )));
                }

                let Some((init_raw, bitstream)) = after_cnt.split_first_chunk::<8>() else {
                    return Err(ZiporaError::invalid_data(
                        "ZTNS truncated initial states".to_string(),
                    ));
                };
                let mut states = [0usize; 4];
                for lane in 0..4usize {
                    let b2: [u8; 2] = init_raw
                        .get(lane * 2..lane * 2 + 2)
                        .and_then(|s| s.try_into().ok())
                        .ok_or_else(|| ZiporaError::invalid_data("ZTNS state parse".to_string()))?;
                    let st = u16::from_le_bytes(b2) as usize;
                    if st >= TANS_TABLE_SIZE {
                        return Err(ZiporaError::invalid_data(format!(
                            "ZTNS initial state {st} >= {TANS_TABLE_SIZE}"
                        )));
                    }
                    states[lane] = st;
                }

                if bitstream.len() > usize::MAX / 8 {
                    return Err(ZiporaError::invalid_data(
                        "ZTNS bitstream exceeds bit index range".to_string(),
                    ));
                }
                let total_bits = init_stream_bits(bitstream)?;
                // Pre-allocation OOM / CPU bomb check (Makefile:511-516):
                let max_possible = if max_freq <= 1024 {
                    total_bits.saturating_add(4)
                } else {
                    total_bits.saturating_add(4).saturating_mul(TANS_TABLE_SIZE)
                };
                if orig_len > max_possible {
                    return Err(ZiporaError::invalid_data(format!(
                        "ZTNS original_len ({orig_len}) exceeds max decodable symbols ({max_possible}) for {total_bits} bitstream bits"
                    )));
                }

                build_dec_tables(&self.norm, &mut self.table_sym, &mut self.dtable);

                // Allocate only after all header, state, and pre-allocation checks pass.
                out.try_reserve_exact(orig_len)
                    .map_err(|_| ZiporaError::OutOfMemory { size: orig_len })?;
                out.resize(orig_len, 0);
                let dt = &*self.dtable;
                let trans_len = orig_len - 4;
                let mut tail_states = states;
                let mut rem_bits = total_bits;
                let quads_done = decode_tans_fast_loop(
                    bitstream,
                    dt,
                    out.get_mut(..trans_len).unwrap_or(&mut []),
                    &mut tail_states,
                    &mut rem_bits,
                );
                let mut idx = quads_done * 4;
                let mut container = refill_from_rem_bits(bitstream, rem_bits);
                let mut in_buf = rem_bits.min(57);
                while idx < trans_len {
                    if in_buf < 11 && rem_bits > in_buf {
                        container = refill_from_rem_bits(bitstream, rem_bits);
                        in_buf = rem_bits.min(57);
                    }
                    let lane = idx & 3;
                    let e = dt[tail_states[lane] & TANS_MASK];
                    if let Some(slot) = out.get_mut(idx) {
                        *slot = e.symbol;
                    }
                    let nb = e.nb_bits as usize;
                    if nb > rem_bits {
                        out.clear();
                        return Err(ZiporaError::invalid_data(
                            "ZTNS bitstream over-read".to_string(),
                        ));
                    }
                    let val = ((container >> 1) >> (63 - nb as u32)) as usize;
                    container <<= nb;
                    rem_bits -= nb;
                    in_buf -= nb;
                    tail_states[lane] = e.new_state_base as usize + val;
                    idx += 1;
                }
                // Final 4 symbols emit directly from each lane's terminal state with 0 bits read.
                while idx < orig_len {
                    let lane = idx & 3;
                    if let Some(slot) = out.get_mut(idx) {
                        *slot = dt[tail_states[lane] & TANS_MASK].symbol;
                    }
                    idx += 1;
                }
                if rem_bits != 0 {
                    out.clear();
                    return Err(ZiporaError::invalid_data(format!(
                        "ZTNS bit count mismatch: read {}, expected {total_bits}",
                        total_bits - rem_bits
                    )));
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
            "ZTNS empty bitstream".to_string(),
        ));
    };
    if last_byte == 0 {
        return Err(ZiporaError::invalid_data(
            "ZTNS missing sentinel bit".to_string(),
        ));
    }
    let pad = last_byte.leading_zeros() as usize + 1;
    Ok(stream.len() * 8 - pad)
}

#[inline(never)]
fn encode_tans_quads(
    quads: &[[u8; 4]],
    ctable: &[CSymbol; 256],
    state_table: &[u16; TANS_TABLE_SIZE],
    dst: &mut [u8],
    states: &mut [u32; 4],
    bit_state: &mut (usize, u64, u32),
) {
    let [mut s0, mut s1, mut s2, mut s3] = *states;
    let (mut pos, mut bit_buf, mut bit_count) = *bit_state;
    for &[b0, b1, b2, b3] in quads.iter().rev() {
        let cs3 = ctable[b3 as usize];
        let cs2 = ctable[b2 as usize];
        let nb3 = ((s3 + cs3.delta_nb_bits) >> 16) & 15;
        let nb2 = ((s2 + cs2.delta_nb_bits) >> 16) & 15;
        let bits3 = (s3 & ((1u32 << nb3) - 1)) as u64;
        let bits2 = (s2 & ((1u32 << nb2) - 1)) as u64;
        s3 = state_table[((cs3.delta_find_state + (s3 >> nb3) as i32) as usize) & TANS_MASK] as u32;
        s2 = state_table[((cs2.delta_find_state + (s2 >> nb2) as i32) as usize) & TANS_MASK] as u32;
        let p32 = bits3 | (bits2 << nb3);
        let l32 = nb3 + nb2;

        let cs1 = ctable[b1 as usize];
        let cs0 = ctable[b0 as usize];
        let nb1 = ((s1 + cs1.delta_nb_bits) >> 16) & 15;
        let nb0 = ((s0 + cs0.delta_nb_bits) >> 16) & 15;
        let bits1 = (s1 & ((1u32 << nb1) - 1)) as u64;
        let bits0 = (s0 & ((1u32 << nb0) - 1)) as u64;
        s1 = state_table[((cs1.delta_find_state + (s1 >> nb1) as i32) as usize) & TANS_MASK] as u32;
        s0 = state_table[((cs0.delta_find_state + (s0 >> nb0) as i32) as usize) & TANS_MASK] as u32;
        let p10 = bits1 | (bits0 << nb1);
        let l10 = nb1 + nb0;

        let quad_bits = p32 | (p10 << l32);
        let quad_len = l32 + l10;
        bit_buf |= quad_bits << bit_count;
        bit_count += quad_len;

        let nbytes = (bit_count >> 3) as usize;
        if let Some(w8) = dst.get_mut(pos..pos + 8) {
            w8.copy_from_slice(&bit_buf.to_le_bytes());
        }
        pos += nbytes;
        bit_buf >>= nbytes * 8;
        bit_count &= 7;
    }
    *states = [s0, s1, s2, s3];
    *bit_state = (pos, bit_buf, bit_count);
}

#[inline]
fn decode_tans_fast_loop(
    bitstream: &[u8],
    dt: &[DEntry; TANS_TABLE_SIZE],
    out_trans: &mut [u8],
    states: &mut [usize; 4],
    rem_bits: &mut usize,
) -> usize {
    let [mut s0, mut s1, mut s2, mut s3] = *states;
    let mut rem = *rem_bits;
    let (quads, _) = out_trans.as_chunks_mut::<4>();
    let mut quads_done = 0usize;
    for o4 in quads.iter_mut() {
        if rem < 64 {
            break;
        }
        let mut container = refill_fast_at(bitstream, rem);
        let e0 = dt[s0 & TANS_MASK];
        let e1 = dt[s1 & TANS_MASK];
        let e2 = dt[s2 & TANS_MASK];
        let e3 = dt[s3 & TANS_MASK];
        *o4 = [e0.symbol, e1.symbol, e2.symbol, e3.symbol];

        let n0 = e0.nb_bits as u32;
        let v0 = ((container >> 1) >> (63 - n0)) as usize;
        container <<= n0;
        let n1 = e1.nb_bits as u32;
        let v1 = ((container >> 1) >> (63 - n1)) as usize;
        container <<= n1;
        let n2 = e2.nb_bits as u32;
        let v2 = ((container >> 1) >> (63 - n2)) as usize;
        container <<= n2;
        let n3 = e3.nb_bits as u32;
        let v3 = ((container >> 1) >> (63 - n3)) as usize;

        s0 = e0.new_state_base as usize + v0;
        s1 = e1.new_state_base as usize + v1;
        s2 = e2.new_state_base as usize + v2;
        s3 = e3.new_state_base as usize + v3;
        rem -= (n0 + n1 + n2 + n3) as usize;
        quads_done += 1;
    }
    *states = [s0, s1, s2, s3];
    *rem_bits = rem;
    quads_done
}

#[inline(always)]
fn refill_fast_at(stream: &[u8], bit_end: usize) -> u64 {
    let byte_lo = bit_end.wrapping_sub(57) >> 3;
    let shift = (bit_end.wrapping_neg() & 7) as u32;
    if let Some(w8) = stream.get(byte_lo..byte_lo + 8)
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

fn normalize_counts(
    freqs: &[u32; 256],
    total: usize,
    norm: &mut [u16; 256],
    present: &mut Vec<usize>,
) {
    norm.fill(0);
    let mut sum: i32 = 0;
    present.clear();
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            let scaled = (((f as u64) * (TANS_TABLE_SIZE as u64) + (total as u64 / 2))
                / (total as u64))
                .clamp(1, (TANS_TABLE_SIZE - 1) as u64) as u16;
            norm[sym] = scaled;
            sum += scaled as i32;
            present.push(sym);
        }
    }
    let target = TANS_TABLE_SIZE as i32;
    let first_sym = present.first().copied().unwrap_or(0);
    while sum < target {
        // Give +1 to the present symbol (< 2047) with highest freq / norm ratio.
        let mut best_sym = first_sym;
        let mut best_num = 0u64;
        let mut best_den = 1u64;
        for &sym in present.iter() {
            let n = norm[sym] as u64;
            if n < (TANS_TABLE_SIZE - 1) as u64 {
                let f = freqs[sym] as u64;
                if f.saturating_mul(best_den) > best_num.saturating_mul(n) || best_num == 0 {
                    best_sym = sym;
                    best_num = f;
                    best_den = n;
                }
            }
        }
        norm[best_sym] += 1;
        sum += 1;
    }
    while sum > target {
        // Subtract 1 from the present symbol (> 1) with lowest freq / (norm - 1) ratio.
        let mut best_sym = first_sym;
        let mut best_num = u64::MAX;
        let mut best_den = 1u64;
        let mut found = false;
        for &sym in present.iter() {
            let n = norm[sym] as u64;
            if n > 1 {
                let f = freqs[sym] as u64;
                let den = n - 1;
                if !found || f.saturating_mul(best_den) < best_num.saturating_mul(den) {
                    best_sym = sym;
                    best_num = f;
                    best_den = den;
                    found = true;
                }
            }
        }
        norm[best_sym] -= 1;
        sum -= 1;
    }
    debug_assert_eq!(sum, target);
}

fn build_enc_tables(
    norm: &[u16; 256],
    table_sym: &mut [u8; TANS_TABLE_SIZE],
    ctable_sym: &mut [CSymbol; 256],
    state_table: &mut [u16; TANS_TABLE_SIZE],
    cumul: &mut [u16; 256],
) {
    let mut pos = 0usize;
    let mut c_acc = 0u16;
    for (sym, &cnt) in norm.iter().enumerate() {
        cumul[sym] = c_acc;
        c_acc = c_acc.wrapping_add(cnt);
        for _ in 0..cnt {
            if let Some(slot) = table_sym.get_mut(pos) {
                *slot = sym as u8;
            }
            pos = (pos + TANS_STEP) & TANS_MASK;
        }
    }

    let mut sym_pos = *cumul;
    for (s, &sym_u8) in table_sym.iter().enumerate() {
        let sym = sym_u8 as usize;
        let st_idx = sym_pos[sym] as usize;
        sym_pos[sym] = (st_idx + 1) as u16;
        state_table[st_idx & TANS_MASK] = (s + TANS_TABLE_SIZE) as u16;
    }

    for (sym, &cnt) in norm.iter().enumerate() {
        if cnt > 0 {
            let nb_bits_out_max = TANS_TABLE_LOG - (15 - cnt.leading_zeros());
            let threshold = (cnt as u32) << nb_bits_out_max;
            ctable_sym[sym] = CSymbol {
                delta_nb_bits: (nb_bits_out_max << 16) - threshold,
                delta_find_state: (cumul[sym] as i32) - (cnt as i32),
            };
        }
    }
}

fn build_dec_tables(
    norm: &[u16; 256],
    table_sym: &mut [u8; TANS_TABLE_SIZE],
    dtable: &mut [DEntry; TANS_TABLE_SIZE],
) {
    let mut pos = 0usize;
    for (sym, &cnt) in norm.iter().enumerate() {
        for _ in 0..cnt {
            if let Some(slot) = table_sym.get_mut(pos) {
                *slot = sym as u8;
            }
            pos = (pos + TANS_STEP) & TANS_MASK;
        }
    }

    let mut sym_next = *norm;
    // Ascending slot order s = 0..2048 guarantees every 0-bit transition satisfies new_state_base < s.
    for (s, &sym_u8) in table_sym.iter().enumerate() {
        let sym = sym_u8 as usize;
        let next_state = sym_next[sym];
        sym_next[sym] = next_state + 1;
        let high_bit = 15 - next_state.leading_zeros();
        let nb_bits = TANS_TABLE_LOG - high_bit;
        let new_state_base = ((next_state as u32) << nb_bits) - (TANS_TABLE_SIZE as u32);
        dtable[s] = DEntry {
            new_state_base: new_state_base as u16,
            symbol: sym_u8,
            nb_bits: nb_bits as u8,
        };
    }
}

/// One-shot `ZTNS` v1 compression (capped at `TANS_DEFAULT_MAX_OUTPUT`).
pub fn tans_compress(plain: &[u8]) -> Result<Vec<u8>> {
    if plain.len() > TANS_DEFAULT_MAX_OUTPUT {
        return Err(ZiporaError::invalid_data(format!(
            "ZTNS input length ({}) exceeds max block size ({TANS_DEFAULT_MAX_OUTPUT})",
            plain.len()
        )));
    }
    let mut ws = TansWorkspace::new();
    let mut out = Vec::with_capacity(plain.len().saturating_add(128));
    ws.compress_into(plain, &mut out)?;
    Ok(out)
}

/// One-shot `ZTNS` v1 decompression with default `64 MiB` output cap.
pub fn tans_decompress(frame: &[u8]) -> Result<Vec<u8>> {
    tans_decompress_with_limit(frame, TANS_DEFAULT_MAX_OUTPUT)
}

/// One-shot `ZTNS` v1 decompression with explicit `max_output_len` cap.
pub fn tans_decompress_with_limit(frame: &[u8], max_output_len: usize) -> Result<Vec<u8>> {
    let mut ws = TansWorkspace::new();
    let mut out = Vec::new();
    ws.decompress_into(frame, &mut out, max_output_len)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tans_modes_and_length_remainders() {
        // Mode 0: empty
        let c0 = tans_compress(&[]).unwrap();
        assert_eq!(c0.len(), 10);
        assert_eq!(c0[5], 0);
        assert_eq!(tans_decompress(&c0).unwrap(), b"");

        // Mode 1: RLE
        let rle = vec![0xC3u8; 8192];
        let c1 = tans_compress(&rle).unwrap();
        assert_eq!(c1.len(), 11);
        assert_eq!(c1[5], 1);
        assert_eq!(tans_decompress(&c1).unwrap(), rle);

        // Short inputs (1..=8 bytes; n=1 hits mode 1 RLE, n>=2 hits mode 2 raw fallback)
        for n in 1usize..=8 {
            let v: Vec<u8> = (0..n).map(|i| (i * 19 + 3) as u8).collect();
            let c = tans_compress(&v).unwrap();
            assert_eq!(c[5], if n == 1 { 1 } else { 2 }, "mode for n={n}");
            assert_eq!(c.len(), if n == 1 { 11 } else { 10 + n });
            assert_eq!(tans_decompress(&c).unwrap(), v);
        }

        // Mode 3 across all length % 4 remainders (0, 1, 2, 3)
        for rem in 0..4usize {
            let len = 4096 + rem;
            let plain: Vec<u8> = (0..len)
                .map(|i| {
                    if i % 2 == 0 {
                        b'e'
                    } else if i % 5 == 0 {
                        b't'
                    } else {
                        b'a' + (i % 6) as u8
                    }
                })
                .collect();
            let enc = tans_compress(&plain).unwrap();
            assert_eq!(enc[5], 3, "expected mode 3 for len {len}");
            assert_eq!(tans_decompress(&enc).unwrap(), plain);
        }
    }

    #[test]
    fn test_tans_dominant_symbol_zero_bit_transitions_and_256_alphabet() {
        // 1. >90% dominant symbol => norm[0] > 1024 => exercises 0-bit transitions!
        let mut dom = vec![0u8; 20_000];
        for i in (0..dom.len()).step_by(23) {
            dom[i] = 1;
        }
        let enc_dom = tans_compress(&dom).unwrap();
        assert_eq!(enc_dom[5], 3);
        assert!(enc_dom.len() < dom.len() / 2);
        assert_eq!(tans_decompress(&enc_dom).unwrap(), dom);

        // 2. All 256 symbols present with skewed low-frequency tail
        let mut all256 = Vec::with_capacity(30_000);
        for s in 0u8..=255 {
            let cnt = if s < 4 {
                4000
            } else if s < 16 {
                500
            } else {
                1 + (s as usize % 5)
            };
            for _ in 0..cnt {
                all256.push(s);
            }
        }
        let enc_256 = tans_compress(&all256).unwrap();
        assert_eq!(enc_256[5], 3);
        assert_eq!(tans_decompress(&enc_256).unwrap(), all256);
    }

    #[test]
    fn test_tans_forged_oom_bomb_rejected_before_allocation_and_malformed_frames() {
        // Build a ~50-byte forged frame claiming 64 MiB output with norm = [2047, 1] and 1-byte bitstream:
        // (stream_bits + 4) * 2048 <= 11 * 2048 = 22_528 < 64 MiB => MUST return Err instantly without OOM.
        let mut bomb = Vec::new();
        bomb.extend_from_slice(&TANS_MAGIC);
        bomb.push(TANS_VERSION);
        bomb.push(3); // mode 3
        bomb.extend_from_slice(&(64 * 1024 * 1024u32).to_le_bytes()); // 64 MiB!
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0b0000_0011; // symbols 0 and 1 present
        bomb.extend_from_slice(&bitmap);
        // Pack 2 × 12-bit counts: a = 2047 (0x7FF), b = 1 (0x001)
        bomb.push(0xFF);
        bomb.push(0x07 | (0x01 << 4));
        bomb.push(0x00);
        // initial_states: [0, 0, 0, 0]
        bomb.extend_from_slice(&[0u8; 8]);
        // 1-byte bitstream with sentinel bit 7 => 7 bits
        bomb.push(0x80);
        assert!(bomb.len() <= 55);
        let mut ws = TansWorkspace::new();
        let mut out_bomb = Vec::new();
        let err_bomb = ws
            .decompress_into(&bomb, &mut out_bomb, TANS_DEFAULT_MAX_OUTPUT)
            .unwrap_err();
        assert!(
            err_bomb
                .to_string()
                .contains("exceeds max decodable symbols"),
            "unexpected error: {err_bomb}"
        );
        assert_eq!(
            out_bomb.capacity(),
            0,
            "must reject bomb before allocating output"
        );

        // Same bomb with max_freq <= 1024 (norm = [1024, 1024]) claiming 100 bytes from 7 bits (max = 11)
        let mut bomb2 = bomb.clone();
        bomb2[6..10].copy_from_slice(&100u32.to_le_bytes());
        // a = 1024 (0x400), b = 1024 (0x400)
        bomb2[42] = 0x00;
        bomb2[43] = 0x04;
        bomb2[44] = 0x40;
        let mut out_bomb2 = Vec::new();
        let err_bomb2 = ws
            .decompress_into(&bomb2, &mut out_bomb2, TANS_DEFAULT_MAX_OUTPUT)
            .unwrap_err();
        assert!(
            err_bomb2
                .to_string()
                .contains("exceeds max decodable symbols"),
            "unexpected error: {err_bomb2}"
        );
        assert_eq!(
            out_bomb2.capacity(),
            0,
            "must reject bomb2 before allocating output"
        );

        // Symmetric compress cap: cap + 1 bytes rejected before output allocation
        let oversized = vec![0u8; TANS_DEFAULT_MAX_OUTPUT + 1];
        let mut out_over = Vec::new();
        let err_over = ws.compress_into(&oversized, &mut out_over).unwrap_err();
        assert!(err_over.to_string().contains("exceeds max block size"));
        assert_eq!(out_over.capacity(), 0);
        assert!(tans_compress(&oversized).is_err());

        // Valid 2-symbol frame for state-check and header-truncation tests
        let plain: Vec<u8> = (0..1024)
            .map(|i| if i % 3 == 0 { b'x' } else { b'y' })
            .collect();
        let valid = tans_compress(&plain).unwrap();
        assert_eq!(valid[5], 3);
        let state_off = 10 + 32 + 3; // 2 distinct symbols => (2*12).div_ceil(8) == 3 packed count bytes

        // Bad initial_state >= 2048 on an otherwise valid frame
        let mut bad_state = valid.clone();
        bad_state[state_off..state_off + 2].copy_from_slice(&2048u16.to_le_bytes());
        let err_st = tans_decompress(&bad_state).unwrap_err();
        assert!(
            err_st.to_string().contains("initial state"),
            "expected initial state error, got: {err_st}"
        );

        // Header, mode, count, sentinel and limit validation checks
        let check = |frame: Vec<u8>, needle: &str| {
            let msg = tans_decompress(&frame).unwrap_err().to_string();
            assert!(msg.contains(needle), "expected `{needle}`, got: {msg}");
        };
        let mut f = valid.clone();
        f[0] ^= 0xFF;
        check(f, "bad magic");
        let mut f = valid.clone();
        f[4] = 2;
        check(f, "unsupported version");
        let mut f = valid.clone();
        f[5] |= 0x04;
        check(f, "reserved flag bits");
        let mut f = valid.clone();
        f[6..10].copy_from_slice(&3u32.to_le_bytes());
        check(f, "original_len >= 4");
        let mut f = valid.clone();
        f[25] &= !0x02;
        check(f, ">= 2 present symbols");
        let mut f = valid.clone();
        f[42] = 0;
        f[43] &= 0xF0;
        check(f, "count out of range");
        let mut f = valid.clone();
        f[42] ^= 0x01;
        check(f, "normalized count sum");
        let mut f = valid.clone();
        *f.last_mut().unwrap() = 0;
        check(f, "missing sentinel bit");
        let mut f = tans_compress(&[]).unwrap();
        f.push(0);
        check(f, "invalid mode-0 frame");
        let mut f = tans_compress(&[7u8; 100]).unwrap();
        f.push(0);
        check(f, "invalid mode-1 RLE frame");
        let mut f = tans_compress(&[1, 2, 3]).unwrap();
        f.push(0);
        check(f, "invalid mode-2 raw length");
        assert!(
            tans_decompress_with_limit(&valid, plain.len() - 1)
                .unwrap_err()
                .to_string()
                .contains("exceeds limit")
        );

        // Strict rejection on every header cut and empty bitstream; interior bitstream cuts must not panic
        let bitstream_start = state_off + 8;
        for cut in 0..bitstream_start {
            assert!(
                tans_decompress(&valid[..cut]).is_err(),
                "header cut {cut} must fail"
            );
        }
        assert!(
            tans_decompress(&valid[..bitstream_start])
                .unwrap_err()
                .to_string()
                .contains("empty bitstream")
        );
        for cut in (bitstream_start + 1)..valid.len() {
            let _ = tans_decompress(&valid[..cut]); // must not panic
        }
    }

    #[test]
    fn test_tans_boundary_short_mode3_zero_bit_odd_pad_and_err_clear() {
        let mut ws = TansWorkspace::new();

        // 1. Synthetic valid mode-3 frames for orig_len in 4..=12 (bypasses raw passthrough).
        for n in 4usize..=12 {
            let plain: Vec<u8> = (0..n).map(|i| (i % 3) as u8).collect();
            let mut freqs = [0u32; 256];
            for &b in &plain {
                freqs[b as usize] += 1;
            }
            let mut norm = [0u16; 256];
            let mut present = Vec::new();
            normalize_counts(&freqs, n, &mut norm, &mut present);
            let mut table_sym = [0u8; TANS_TABLE_SIZE];
            let mut ctable = [CSymbol::default(); 256];
            let mut state_table = [0u16; TANS_TABLE_SIZE];
            let mut cumul = [0u16; 256];
            build_enc_tables(
                &norm,
                &mut table_sym,
                &mut ctable,
                &mut state_table,
                &mut cumul,
            );

            let mut states = [0u32; 4];
            for i in (n - 4)..n {
                states[i & 3] = state_table[cumul[plain[i] as usize] as usize] as u32;
            }
            let mut bs = vec![0u8; n * 2 + 24];
            let mut bit_buf: u64 = 0;
            let mut bit_count: u32 = 0;
            let mut pos: usize = 0;
            let mut idx = n - 4;
            while idx > 0 {
                idx -= 1;
                let lane = idx & 3;
                let cs = ctable[plain[idx] as usize];
                let y = states[lane];
                let nb = ((y + cs.delta_nb_bits) >> 16) & 15;
                bit_buf |= ((y & ((1u32 << nb) - 1)) as u64) << bit_count;
                bit_count += nb;
                states[lane] = state_table
                    [((cs.delta_find_state + (y >> nb) as i32) as usize) & TANS_MASK]
                    as u32;
                let nbytes = (bit_count >> 3) as usize;
                bs[pos..pos + 8].copy_from_slice(&bit_buf.to_le_bytes());
                pos += nbytes;
                bit_buf >>= nbytes * 8;
                bit_count &= 7;
            }
            bit_buf |= 1u64 << bit_count;
            bit_count += 1;
            let final_n = (bit_count as usize).div_ceil(8);
            bs[pos..pos + 8].copy_from_slice(&bit_buf.to_le_bytes());
            bs.truncate(pos + final_n);

            let mut frame = Vec::new();
            frame.extend_from_slice(&TANS_MAGIC);
            frame.push(TANS_VERSION);
            frame.push(3);
            frame.extend_from_slice(&(n as u32).to_le_bytes());
            let mut bitmap = [0u8; 32];
            let mut counts = Vec::new();
            for (sym, &c) in norm.iter().enumerate() {
                if c > 0 {
                    bitmap[sym >> 3] |= 1u8 << (sym & 7);
                    counts.push(c);
                }
            }
            frame.extend_from_slice(&bitmap);
            let (pairs, rem) = counts.as_chunks::<2>();
            for &[a, b] in pairs {
                frame.push((a & 0xFF) as u8);
                frame.push((((a >> 8) & 0x0F) as u8) | (((b & 0x0F) as u8) << 4));
                frame.push((b >> 4) as u8);
            }
            if let Some(&a) = rem.first() {
                frame.push((a & 0xFF) as u8);
                frame.push(((a >> 8) & 0x0F) as u8);
            }
            for st in states {
                let slot = (st - TANS_TABLE_SIZE as u32) as u16;
                frame.extend_from_slice(&slot.to_le_bytes());
            }
            frame.extend_from_slice(&bs);
            assert_eq!(
                tans_decompress(&frame).unwrap(),
                plain,
                "synthetic mode-3 decode failed for n={n}"
            );
        }

        // 2. Pure 0-bit transition frame (total_bits == 0, bitstream = [0x01]):
        //    norm = [2047, 1], pick 4 initial states whose DTable entries all have symbol=0, nb_bits=0.
        let mut norm_dom = [0u16; 256];
        norm_dom[0] = 2047;
        norm_dom[1] = 1;
        let mut ts = [0u8; TANS_TABLE_SIZE];
        let mut dt = [DEntry::default(); TANS_TABLE_SIZE];
        build_dec_tables(&norm_dom, &mut ts, &mut dt);
        let zero_bit_slots: Vec<u16> = (0..TANS_TABLE_SIZE)
            .filter(|&s| {
                dt[s].symbol == 0
                    && dt[s].nb_bits == 0
                    && dt[dt[s].new_state_base as usize].symbol == 0
            })
            .take(4)
            .map(|s| s as u16)
            .collect();
        assert_eq!(zero_bit_slots.len(), 4);
        for orig_len in [4u32, 8u32] {
            let mut zframe = Vec::new();
            zframe.extend_from_slice(&TANS_MAGIC);
            zframe.push(TANS_VERSION);
            zframe.push(3);
            zframe.extend_from_slice(&orig_len.to_le_bytes());
            let mut bm = [0u8; 32];
            bm[0] = 0b0000_0011; // symbols 0 and 1
            zframe.extend_from_slice(&bm);
            // a = 2047 (0x7FF), b = 1 (0x001)
            zframe.push(0xFF);
            zframe.push(0x07 | (0x01 << 4));
            zframe.push(0x00);
            for &st in &zero_bit_slots {
                zframe.extend_from_slice(&st.to_le_bytes());
            }
            zframe.push(0x01); // sentinel at bit 0 => total_bits == 0
            assert_eq!(
                tans_decompress(&zframe).unwrap(),
                vec![0u8; orig_len as usize],
                "pure 0-bit frame failed for orig_len={orig_len}"
            );
        }

        // 3. Odd-symbol count non-zero padding nibble rejection (3 present symbols => 5 count bytes).
        let odd_plain: Vec<u8> = (0..1024).map(|i| (i % 3) as u8).collect();
        let odd_valid = tans_compress(&odd_plain).unwrap();
        assert_eq!(odd_valid[5], 3);
        let mut bad_odd_pad = odd_valid.clone();
        bad_odd_pad[10 + 32 + 4] |= 0x10;
        let err_pad = tans_decompress(&bad_odd_pad).unwrap_err();
        assert!(
            err_pad
                .to_string()
                .contains("non-zero count padding nibble"),
            "expected odd count padding nibble error, got: {err_pad}"
        );

        // 4. Mid-decode Err (both bit-count mismatch and over-read) must clear caller's `out`.
        let quad_plain: Vec<u8> = (0..1024).map(|i| (i % 4) as u8).collect(); // 4 symbols => 6 count bytes
        let quad_valid = tans_compress(&quad_plain).unwrap();
        assert_eq!(quad_valid[5], 3);
        let bs_start = 10 + 32 + 6 + 8;

        // 4a. Bit-count mismatch (prepend 0x00 to bitstream) leaves out.is_empty()
        let mut mm_frame = quad_valid.clone();
        mm_frame.insert(bs_start, 0x00);
        let mut out_dirty = vec![0xAAu8; 32];
        let err_mm = ws
            .decompress_into(&mm_frame, &mut out_dirty, TANS_DEFAULT_MAX_OUTPUT)
            .unwrap_err();
        assert!(err_mm.to_string().contains("bit count mismatch"));
        assert!(
            out_dirty.is_empty(),
            "out must be cleared on bit-count mismatch"
        );

        // 4b. Over-read (remove 32 bytes from bitstream front; ~1792 bits >= 1024 passes pre-alloc,
        //     then exhausts bitstream mid-decode) leaves out.is_empty()
        let mut or_frame = quad_valid.clone();
        or_frame.drain(bs_start..bs_start + 32);
        let mut out_dirty2 = vec![0xBBu8; 32];
        let err_or = ws
            .decompress_into(&or_frame, &mut out_dirty2, TANS_DEFAULT_MAX_OUTPUT)
            .unwrap_err();
        assert!(err_or.to_string().contains("over-read"));
        assert!(
            out_dirty2.is_empty(),
            "out must be cleared on bitstream over-read"
        );
    }

    #[test]
    fn test_tans_workspace_reuse_matches_one_shot() {
        let mut wide = Vec::with_capacity(30_000);
        for s in 0u8..=255 {
            let cnt = if s < 4 {
                4000
            } else if s < 16 {
                500
            } else {
                1 + (s as usize % 5)
            };
            wide.extend(std::iter::repeat_n(s, cnt));
        }
        let mut narrow = vec![0u8; 20_000];
        for i in (0..narrow.len()).step_by(23) {
            narrow[i] = 1;
        }
        let mut ws = TansWorkspace::new();
        let (mut enc, mut dec) = (Vec::new(), Vec::new());
        for input in [&wide, &narrow, &wide] {
            ws.compress_into(input, &mut enc).unwrap();
            assert_eq!(enc[5], 3);
            assert_eq!(
                enc,
                tans_compress(input).unwrap(),
                "reused workspace must emit the one-shot frame"
            );
            ws.decompress_into(&enc, &mut dec, TANS_DEFAULT_MAX_OUTPUT)
                .unwrap();
            assert_eq!(&dec, input);
        }
    }
}
