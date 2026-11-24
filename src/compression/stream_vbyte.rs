//! Stream VByte — variable-byte integer encoding with SIMD decoding.
//!
//! Encodes sorted u32 sequences using delta + variable-byte coding.
//! Control bytes are separated from data bytes, following the Stream VByte
//! layout (Lemire et al.). Both encoding and decoding use SSSE3 shuffle-table
//! fast paths (one `pshufb` packs or expands a full 4-value group; 256-entry
//! precomputed mask tables) with scalar fallbacks for stream tails and non-x86
//! targets.
//!
//! # Format
//!
//! For each group of 4 integers:
//! - 1 control byte: 2 bits per integer (0=1byte, 1=2bytes, 2=3bytes, 3=4bytes)
//! - Data bytes: packed sequentially
//!
//! # Examples
//!
//! ```rust
//! use zipora::compression::stream_vbyte::StreamVByte;
//!
//! let values = vec![1, 5, 100, 300, 1000, 70000];
//! let encoded = StreamVByte::encode_deltas(&values);
//!
//! let decoded = StreamVByte::decode_deltas(&encoded, values.len());
//! assert_eq!(decoded, values);
//! ```

/// Stream VByte encoder/decoder.
pub struct StreamVByte;

/// 64-byte-aligned wrapper for 256-entry 16-byte `pshufb` shuffle tables so
/// no 16-byte entry ever straddles a 16-byte or 64-byte L1D cache-line boundary (`S49-R6`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedShuffleTable([[u8; 16]; 256]);

#[cfg(target_arch = "x86_64")]
impl std::ops::Deref for AlignedShuffleTable {
    type Target = [[u8; 16]; 256];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// 64-byte-aligned wrapper for 256-entry byte lookup tables (`S49-R6`).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedByteTable([u8; 256]);

#[cfg(target_arch = "x86_64")]
impl std::ops::Deref for AlignedByteTable {
    type Target = [u8; 256];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Per-control-byte pshufb masks: expand a group's 1-4 byte packed values
/// into four 32-bit lanes. 0xFF (high bit set) zero-fills the lane's
/// unused bytes.
#[cfg(target_arch = "x86_64")]
static SHUFFLE_TABLE: AlignedShuffleTable = AlignedShuffleTable(build_shuffle_table());

/// Per-control-byte total data bytes consumed by a full group (4..=16).
#[cfg(target_arch = "x86_64")]
static LENGTH_TABLE: AlignedByteTable = AlignedByteTable(build_length_table());

/// Per-control-byte pshufb masks for encoding: pack four 32-bit lanes `[v0, v1, v2, v3]`
/// into `LENGTH_TABLE[ctrl]` contiguous bytes (`0xFF` zero-fills trailing unused bytes).
#[cfg(target_arch = "x86_64")]
static ENCODE_SHUFFLE_TABLE: AlignedShuffleTable =
    AlignedShuffleTable(build_encode_shuffle_table());

/// Maps an 8-bit non-zero byte mask (for 2 `u32` lanes = 8 bytes) to the low 4 control bits
/// `code0 | (code1 << 2)`. Combining two lookups gives the full 8-bit control byte for 4 lanes.
#[cfg(target_arch = "x86_64")]
static MASK_TO_CTRL_PAIR: AlignedByteTable = AlignedByteTable(build_mask_to_ctrl_pair());

#[cfg(target_arch = "x86_64")]
const fn build_shuffle_table() -> [[u8; 16]; 256] {
    let mut table = [[0u8; 16]; 256];
    let mut ctrl = 0usize;
    while ctrl < 256 {
        let mut offset = 0u8;
        let mut k = 0;
        while k < 4 {
            let len = ((ctrl >> (k * 2)) & 0x03) + 1;
            let mut j = 0;
            while j < 4 {
                table[ctrl][k * 4 + j] = if j < len { offset + j as u8 } else { 0xFF }; // D10.1: in-bounds
                j += 1;
            }
            offset += len as u8;
            k += 1;
        }
        ctrl += 1;
    }
    table
}

#[cfg(target_arch = "x86_64")]
const fn build_length_table() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut ctrl = 0usize;
    while ctrl < 256 {
        let mut total = 0u8;
        let mut k = 0;
        while k < 4 {
            total += (((ctrl >> (k * 2)) & 0x03) + 1) as u8;
            k += 1;
        }
        table[ctrl] = total; // D10.1: in-bounds
        ctrl += 1;
    }
    table
}

#[cfg(target_arch = "x86_64")]
const fn build_encode_shuffle_table() -> [[u8; 16]; 256] {
    let mut enc_tbl = [[0xFF_u8; 16]; 256];
    let mut ctrl = 0usize;
    while ctrl < 256 {
        let mut out_pos = 0usize;
        let mut k = 0usize;
        while k < 4 {
            let len = ((ctrl >> (k * 2)) & 0x03) + 1;
            let mut j = 0usize;
            while j < len {
                enc_tbl[ctrl][out_pos] = (k * 4 + j) as u8;
                out_pos += 1;
                j += 1;
            }
            k += 1;
        }
        ctrl += 1;
    }
    enc_tbl
}

#[cfg(target_arch = "x86_64")]
const fn build_mask_to_ctrl_pair() -> [u8; 256] {
    const NIB_CODE: [u8; 16] = [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let mut pair_lut = [0_u8; 256];
    let mut m = 0usize;
    while m < 256 {
        let c0 = NIB_CODE[m & 0x0F];
        let c1 = NIB_CODE[m >> 4];
        pair_lut[m] = c0 | (c1 << 2);
        m += 1;
    }
    pair_lut
}

/// Encoded stream: control bytes followed by data bytes.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EncodedStream {
    /// Control bytes (2 bits per value, packed 4 per byte)
    pub controls: Vec<u8>,
    /// Data bytes (variable-length encoded values)
    pub data: Vec<u8>,
    /// Number of encoded values
    pub count: usize,
}

impl StreamVByte {
    /// Encode a sorted u32 slice using delta + stream vbyte.
    /// Delta-encodes first (`val[i] - val[i-1]`), then vbyte-encodes the deltas.
    pub fn encode_deltas(values: &[u32]) -> EncodedStream {
        if values.is_empty() {
            return EncodedStream {
                controls: Vec::new(),
                data: Vec::new(),
                count: 0,
            };
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("ssse3") {
                // SAFETY: SSSE3 runtime feature detection succeeded above.
                return unsafe { Self::encode_deltas_ssse3(values) };
            }
        }

        Self::encode_deltas_scalar(values)
    }

    fn encode_deltas_scalar(values: &[u32]) -> EncodedStream {
        let n = values.len();
        let num_groups = n.div_ceil(4);
        let mut controls = Vec::with_capacity(num_groups);
        let mut data = Vec::with_capacity(n * 2);

        let mut prev = 0u32;
        let mut i = 0;
        while i + 4 <= n {
            let mut ctrl = 0u8;
            for k in 0..4 {
                let cur = values[i + k];
                let v = cur.wrapping_sub(prev);
                prev = cur;
                let len = Self::byte_length(v);
                ctrl |= ((len - 1) as u8) << (k * 2);
                Self::write_value(&mut data, v, len);
            }
            controls.push(ctrl);
            i += 4;
        }

        if i < n {
            let mut ctrl = 0u8;
            for k in 0..(n - i) {
                let cur = values[i + k];
                let v = cur.wrapping_sub(prev);
                prev = cur;
                let len = Self::byte_length(v);
                ctrl |= ((len - 1) as u8) << (k * 2);
                Self::write_value(&mut data, v, len);
            }
            controls.push(ctrl);
        }

        EncodedStream {
            controls,
            data,
            count: n,
        }
    }

    /// SSSE3 fused delta + StreamVByte quad encoder.
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 is available on the current CPU.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn encode_deltas_ssse3(values: &[u32]) -> EncodedStream {
        use std::arch::x86_64::*;

        let n = values.len();
        let num_groups = n.div_ceil(4);
        let max_data_bytes = n.saturating_mul(4).saturating_add(16);
        let mut controls = Vec::with_capacity(num_groups);
        let mut data = Vec::with_capacity(max_data_bytes);

        let val_ptr = values.as_ptr();
        let ctrl_ptr: *mut u8 = controls.as_mut_ptr();
        let data_ptr: *mut u8 = data.as_mut_ptr();
        let zero = _mm_setzero_si128();
        let mut prev_vec = zero;
        let mut i = 0usize;
        let mut ctrl_idx = 0usize;
        let mut data_pos = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` guarantees 4 `u32`s (16 bytes) are readable from `val_ptr.add(i)`.
            let cur_vec = unsafe { _mm_loadu_si128(val_ptr.add(i) as *const __m128i) };
            let shifted = _mm_alignr_epi8(cur_vec, prev_vec, 12);
            let deltas = _mm_sub_epi32(cur_vec, shifted);
            prev_vec = cur_vec;

            let eq_zero = _mm_cmpeq_epi8(deltas, zero);
            let nz_mask = (!_mm_movemask_epi8(eq_zero)) as usize & 0xFFFF;
            let ctrl = (MASK_TO_CTRL_PAIR[nz_mask & 0xFF] | (MASK_TO_CTRL_PAIR[nz_mask >> 8] << 4))
                as usize;

            // SAFETY: `ctrl < 256` is in-bounds for `ENCODE_SHUFFLE_TABLE`.
            let shuf =
                unsafe { _mm_loadu_si128(ENCODE_SHUFFLE_TABLE[ctrl].as_ptr() as *const __m128i) };
            let packed = _mm_shuffle_epi8(deltas, shuf);

            // SAFETY: `data` was reserved with `n * 4 + 16` bytes so `data_pos + 16 <= max_data_bytes`,
            // and `ctrl_idx < num_groups <= controls.capacity()`.
            unsafe {
                _mm_storeu_si128(data_ptr.add(data_pos) as *mut __m128i, packed);
                *ctrl_ptr.add(ctrl_idx) = ctrl as u8;
            }
            data_pos += LENGTH_TABLE[ctrl] as usize;
            ctrl_idx += 1;
            i += 4;
        }

        // SAFETY: `ctrl_idx` control bytes and `data_pos` data bytes have been initialized.
        unsafe {
            controls.set_len(ctrl_idx);
            data.set_len(data_pos);
        }

        if i < n {
            let mut prev = if i > 0 { values[i - 1] } else { 0 };
            let mut ctrl = 0u8;
            for k in 0..(n - i) {
                let cur = values[i + k];
                let v = cur.wrapping_sub(prev);
                prev = cur;
                let len = Self::byte_length(v);
                ctrl |= ((len - 1) as u8) << (k * 2);
                Self::write_value(&mut data, v, len);
            }
            controls.push(ctrl);
        }

        let target_cap = n.saturating_mul(2).saturating_add(16);
        if data.capacity() > target_cap && data.len() <= target_cap {
            data.shrink_to(target_cap);
        }

        EncodedStream {
            controls,
            data,
            count: n,
        }
    }

    /// Encode raw u32 values (no delta encoding).
    pub fn encode_raw(values: &[u32]) -> EncodedStream {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("ssse3") {
                // SAFETY: SSSE3 runtime feature detection succeeded above.
                return unsafe { Self::encode_raw_ssse3(values) };
            }
        }

        Self::encode_raw_scalar(values)
    }

    fn encode_raw_scalar(values: &[u32]) -> EncodedStream {
        let n = values.len();
        let num_groups = n.div_ceil(4);

        let mut controls = Vec::with_capacity(num_groups);
        let mut data = Vec::with_capacity(n * 2); // Estimate

        let mut i = 0;
        while i + 4 <= n {
            let mut ctrl = 0u8;
            for k in 0..4 {
                let v = values[i + k];
                let len = Self::byte_length(v);
                ctrl |= ((len - 1) as u8) << (k * 2);
                Self::write_value(&mut data, v, len);
            }
            controls.push(ctrl);
            i += 4;
        }

        // Handle remaining values (< 4)
        if i < n {
            let mut ctrl = 0u8;
            for k in 0..(n - i) {
                let v = values[i + k];
                let len = Self::byte_length(v);
                ctrl |= ((len - 1) as u8) << (k * 2);
                Self::write_value(&mut data, v, len);
            }
            controls.push(ctrl);
        }

        EncodedStream {
            controls,
            data,
            count: n,
        }
    }

    /// SSSE3 raw StreamVByte quad encoder.
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 is available on the current CPU.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn encode_raw_ssse3(values: &[u32]) -> EncodedStream {
        use std::arch::x86_64::*;

        let n = values.len();
        let num_groups = n.div_ceil(4);
        let max_data_bytes = n.saturating_mul(4).saturating_add(16);
        let mut controls = Vec::with_capacity(num_groups);
        let mut data = Vec::with_capacity(max_data_bytes);

        let val_ptr = values.as_ptr();
        let ctrl_ptr: *mut u8 = controls.as_mut_ptr();
        let data_ptr: *mut u8 = data.as_mut_ptr();
        let zero = _mm_setzero_si128();
        let mut i = 0usize;
        let mut ctrl_idx = 0usize;
        let mut data_pos = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` guarantees 4 `u32`s are readable from `val_ptr.add(i)`.
            let cur_vec = unsafe { _mm_loadu_si128(val_ptr.add(i) as *const __m128i) };
            let eq_zero = _mm_cmpeq_epi8(cur_vec, zero);
            let nz_mask = (!_mm_movemask_epi8(eq_zero)) as usize & 0xFFFF;
            let ctrl = (MASK_TO_CTRL_PAIR[nz_mask & 0xFF] | (MASK_TO_CTRL_PAIR[nz_mask >> 8] << 4))
                as usize;

            // SAFETY: `ctrl < 256` is in-bounds for `ENCODE_SHUFFLE_TABLE`.
            let shuf =
                unsafe { _mm_loadu_si128(ENCODE_SHUFFLE_TABLE[ctrl].as_ptr() as *const __m128i) };
            let packed = _mm_shuffle_epi8(cur_vec, shuf);

            // SAFETY: `data` was reserved with `n * 4 + 16` bytes so `data_pos + 16 <= max_data_bytes`.
            unsafe {
                _mm_storeu_si128(data_ptr.add(data_pos) as *mut __m128i, packed);
                *ctrl_ptr.add(ctrl_idx) = ctrl as u8;
            }
            data_pos += LENGTH_TABLE[ctrl] as usize;
            ctrl_idx += 1;
            i += 4;
        }

        // SAFETY: `ctrl_idx` control bytes and `data_pos` data bytes have been initialized.
        unsafe {
            controls.set_len(ctrl_idx);
            data.set_len(data_pos);
        }

        if i < n {
            let mut ctrl = 0u8;
            for k in 0..(n - i) {
                let v = values[i + k];
                let len = Self::byte_length(v);
                ctrl |= ((len - 1) as u8) << (k * 2);
                Self::write_value(&mut data, v, len);
            }
            controls.push(ctrl);
        }

        let target_cap = n.saturating_mul(2).saturating_add(16);
        if data.capacity() > target_cap && data.len() <= target_cap {
            data.shrink_to(target_cap);
        }

        EncodedStream {
            controls,
            data,
            count: n,
        }
    }

    /// Decode delta-encoded stream back to sorted u32 values.
    ///
    /// Returns the decoded values. If the input stream is truncated or malformed,
    /// only the successfully decoded prefix is returned (partial decode), and the
    /// returned `Vec` will contain fewer than `count` values without panicking.
    /// Callers requiring complete stream integrity should verify `result.len() == count`.
    pub fn decode_deltas(stream: &EncodedStream, count: usize) -> Vec<u32> {
        #[cfg(target_arch = "x86_64")]
        {
            let max_possible = stream.controls.len().saturating_mul(4);
            let alloc_count = count.min(max_possible);
            if std::arch::is_x86_feature_detected!("ssse3") && alloc_count >= 4 {
                let mut values = Vec::with_capacity(alloc_count);
                // SAFETY: SSSE3 is available and `values` has capacity `alloc_count`.
                let (data_pos, mut out_idx, mut ctrl_idx, mut acc) = unsafe {
                    Self::decode_groups_deltas_ssse3(
                        &stream.controls,
                        &stream.data,
                        alloc_count,
                        values.as_mut_ptr(),
                    )
                };
                // SAFETY: `out_idx <= alloc_count == values.capacity()` elements were initialized.
                unsafe {
                    values.set_len(out_idx);
                }
                let mut dpos = data_pos;
                while ctrl_idx < stream.controls.len() && out_idx < alloc_count {
                    let ctrl = stream.controls[ctrl_idx];
                    let group_size = (alloc_count - out_idx).min(4);
                    for k in 0..group_size {
                        let len = ((ctrl >> (k * 2)) & 0x03) as usize + 1;
                        if dpos + len > stream.data.len() {
                            return values;
                        }
                        acc = acc.wrapping_add(Self::read_value(&stream.data, dpos, len));
                        values.push(acc);
                        dpos += len;
                        out_idx += 1;
                    }
                    ctrl_idx += 1;
                }
                return values;
            }
        }
        // Prefix sum in place on the buffer decode_raw already allocated;
        // a second Vec would be an extra allocation plus an O(n) copy.
        let mut values = Self::decode_raw(stream, count);
        let mut acc = 0u32;
        for v in &mut values {
            acc = acc.wrapping_add(*v);
            *v = acc;
        }
        values
    }

    /// SSSE3 fused quad decode + prefix-sum for `StreamVByte::decode_deltas`.
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 is available and `out_ptr` has capacity for `limit` `u32`s.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn decode_groups_deltas_ssse3(
        controls: &[u8],
        data: &[u8],
        limit: usize,
        out_ptr: *mut u32,
    ) -> (usize, usize, usize, u32) {
        use std::arch::x86_64::*;

        let mut data_pos = 0usize;
        let mut out_idx = 0usize;
        let mut ctrl_idx = 0usize;
        let mut carry = _mm_setzero_si128();

        while ctrl_idx < controls.len() && out_idx + 4 <= limit && data_pos + 16 <= data.len() {
            let ctrl = controls[ctrl_idx] as usize;
            // SAFETY: `data_pos + 16 <= data.len()` checked by the loop condition.
            let input = unsafe { _mm_loadu_si128(data.as_ptr().add(data_pos) as *const __m128i) };
            // SAFETY: `ctrl < 256` is in-bounds for `SHUFFLE_TABLE`.
            let mask = unsafe { _mm_loadu_si128(SHUFFLE_TABLE[ctrl].as_ptr() as *const __m128i) };
            let expanded = _mm_shuffle_epi8(input, mask);
            let s1 = _mm_add_epi32(expanded, _mm_slli_si128(expanded, 4));
            let s2 = _mm_add_epi32(s1, _mm_slli_si128(s1, 8));
            let sum = _mm_add_epi32(s2, carry);
            carry = _mm_shuffle_epi32(sum, 0xFF);
            // SAFETY: `out_idx + 4 <= limit` checked by the loop condition.
            unsafe {
                _mm_storeu_si128(out_ptr.add(out_idx) as *mut __m128i, sum);
            }
            data_pos += LENGTH_TABLE[ctrl] as usize;
            out_idx += 4;
            ctrl_idx += 1;
        }

        let acc = _mm_cvtsi128_si32(carry) as u32;
        (data_pos, out_idx, ctrl_idx, acc)
    }

    /// Decode raw values from stream.
    ///
    /// Returns the decoded values. If the input stream is truncated, corrupted, or
    /// specifies fewer elements than `count`, decoding terminates safely at the corruption
    /// boundary and returns only the successfully decoded prefix (`result.len() < count`).
    /// Allocations are bounded by `count.min(stream.controls.len() * 4)` to prevent
    /// memory exhaustion on hostile or untrusted stream headers with arbitrarily large `count`.
    pub fn decode_raw(stream: &EncodedStream, count: usize) -> Vec<u32> {
        let max_possible = stream.controls.len().saturating_mul(4);
        let alloc_count = count.min(max_possible);
        let mut values = vec![0u32; alloc_count];
        let decoded = Self::decode_into(stream, alloc_count, &mut values);
        values.truncate(decoded);
        values
    }

    /// Decode directly into a pre-allocated buffer.
    /// Returns the number of values successfully decoded. If the stream is truncated
    /// or malformed, fewer than `count` values may be returned without panicking.
    pub fn decode_into(stream: &EncodedStream, count: usize, output: &mut [u32]) -> usize {
        DECODE_INTO_IMPL(stream, count, output)
    }

    /// Scalar decode continuing from a mid-stream position: tail groups
    /// within 16 bytes of the data end, partial final group, and the full
    /// decode on non-SSSE3 targets (start position 0/0/0).
    fn decode_scalar_from(
        stream: &EncodedStream,
        count: usize,
        output: &mut [u32],
        mut data_pos: usize,
        mut out_idx: usize,
        mut ctrl_idx: usize,
    ) -> usize {
        while ctrl_idx < stream.controls.len() && out_idx < count {
            let ctrl = stream.controls[ctrl_idx];
            let group_size = (count - out_idx).min(4);

            for k in 0..group_size {
                let len = ((ctrl >> (k * 2)) & 0x03) as usize + 1;
                if data_pos + len > stream.data.len() {
                    return out_idx;
                }
                output[out_idx] = Self::read_value(&stream.data, data_pos, len);
                data_pos += len;
                out_idx += 1;
            }
            ctrl_idx += 1;
        }

        out_idx
    }

    fn decode_into_scalar(stream: &EncodedStream, count: usize, output: &mut [u32]) -> usize {
        Self::decode_scalar_from(stream, count, output, 0, 0, 0)
    }

    /// SSSE3 bulk path: one pshufb expands a whole 4-value group, then the
    /// shared scalar loop finishes the tail.
    #[cfg(target_arch = "x86_64")]
    fn decode_into_ssse3(stream: &EncodedStream, count: usize, output: &mut [u32]) -> usize {
        let simd_limit = count.min(output.len());
        // SAFETY: SSSE3 verified by resolve_decode_into before this pointer
        // is ever published; all loads and stores are bounds-guarded inside.
        let (data_pos, out_idx, ctrl_idx) = unsafe {
            Self::decode_groups_ssse3(&stream.controls, &stream.data, simd_limit, output)
        };
        Self::decode_scalar_from(stream, count, output, data_pos, out_idx, ctrl_idx)
    }

    /// Decode full groups with SSSE3 shuffle-table expansion (Lemire et al.).
    ///
    /// Runs while a full 16-byte load from the data stream and a full
    /// 4-lane store to the output stay in bounds; the caller's scalar loop
    /// finishes the rest. Returns (data_pos, out_idx, ctrl_idx).
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 is available and `limit <= output.len()`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn decode_groups_ssse3(
        controls: &[u8],
        data: &[u8],
        limit: usize,
        output: &mut [u32],
    ) -> (usize, usize, usize) {
        use std::arch::x86_64::*;

        let max_groups = controls.len().min(limit >> 2);
        let data_len = data.len();
        let ctrl_ptr = controls.as_ptr();
        let data_ptr = data.as_ptr();
        let out_ptr = output.as_mut_ptr();
        let shuf_ptr = SHUFFLE_TABLE.as_ptr();
        let len_ptr = LENGTH_TABLE.as_ptr();

        let mut data_pos = 0usize;
        let mut ctrl_idx = 0usize;

        while ctrl_idx + 4 <= max_groups && data_pos + 64 <= data_len {
            // SAFETY: `ctrl_idx + 4 <= max_groups <= controls.len()`, `(ctrl_idx + 4) * 4 <= limit <= output.len()`,
            // and each group advances `data_pos` by `<= 16` (`4 * 16 == 64 <= data_len`).
            unsafe {
                let c0 = *ctrl_ptr.add(ctrl_idx) as usize;
                let v0 = _mm_shuffle_epi8(
                    _mm_loadu_si128(data_ptr.add(data_pos) as *const __m128i),
                    _mm_loadu_si128((*shuf_ptr.add(c0)).as_ptr() as *const __m128i),
                );
                _mm_storeu_si128(out_ptr.add(ctrl_idx << 2) as *mut __m128i, v0);
                data_pos += *len_ptr.add(c0) as usize;

                let c1 = *ctrl_ptr.add(ctrl_idx + 1) as usize;
                let v1 = _mm_shuffle_epi8(
                    _mm_loadu_si128(data_ptr.add(data_pos) as *const __m128i),
                    _mm_loadu_si128((*shuf_ptr.add(c1)).as_ptr() as *const __m128i),
                );
                _mm_storeu_si128(out_ptr.add((ctrl_idx + 1) << 2) as *mut __m128i, v1);
                data_pos += *len_ptr.add(c1) as usize;

                let c2 = *ctrl_ptr.add(ctrl_idx + 2) as usize;
                let v2 = _mm_shuffle_epi8(
                    _mm_loadu_si128(data_ptr.add(data_pos) as *const __m128i),
                    _mm_loadu_si128((*shuf_ptr.add(c2)).as_ptr() as *const __m128i),
                );
                _mm_storeu_si128(out_ptr.add((ctrl_idx + 2) << 2) as *mut __m128i, v2);
                data_pos += *len_ptr.add(c2) as usize;

                let c3 = *ctrl_ptr.add(ctrl_idx + 3) as usize;
                let v3 = _mm_shuffle_epi8(
                    _mm_loadu_si128(data_ptr.add(data_pos) as *const __m128i),
                    _mm_loadu_si128((*shuf_ptr.add(c3)).as_ptr() as *const __m128i),
                );
                _mm_storeu_si128(out_ptr.add((ctrl_idx + 3) << 2) as *mut __m128i, v3);
                data_pos += *len_ptr.add(c3) as usize;
            }
            ctrl_idx += 4;
        }

        while ctrl_idx < max_groups && data_pos + 16 <= data_len {
            // SAFETY: `ctrl_idx < max_groups <= controls.len()`, `(ctrl_idx + 1) * 4 <= limit <= output.len()`,
            // and `data_pos + 16 <= data_len`.
            unsafe {
                let ctrl = *ctrl_ptr.add(ctrl_idx) as usize;
                let input = _mm_loadu_si128(data_ptr.add(data_pos) as *const __m128i);
                let mask = _mm_loadu_si128((*shuf_ptr.add(ctrl)).as_ptr() as *const __m128i);
                let expanded = _mm_shuffle_epi8(input, mask);
                _mm_storeu_si128(out_ptr.add(ctrl_idx << 2) as *mut __m128i, expanded);
                data_pos += *len_ptr.add(ctrl) as usize;
            }
            ctrl_idx += 1;
        }

        (data_pos, ctrl_idx << 2, ctrl_idx)
    }

    /// Compression ratio: encoded size / raw size.
    pub fn compression_ratio(stream: &EncodedStream) -> f64 {
        let raw_size = stream.count * 4; // 4 bytes per u32
        let encoded_size = stream.controls.len() + stream.data.len();
        if raw_size == 0 {
            return 1.0;
        }
        encoded_size as f64 / raw_size as f64
    }

    // --- Internal helpers ---

    /// Number of bytes needed to encode a u32 value (branchless via `leading_zeros`).
    #[inline(always)]
    fn byte_length(v: u32) -> usize {
        (((31 - (v | 1).leading_zeros()) >> 3) + 1) as usize
    }

    /// Write a value using `len` bytes (little-endian).
    #[inline]
    fn write_value(data: &mut Vec<u8>, v: u32, len: usize) {
        let bytes = v.to_le_bytes();
        data.extend_from_slice(&bytes[..len]); // D10.1: in-bounds (len in 1..=4 from byte_length)
    }

    /// Read a value of `len` bytes from data at position (little-endian).
    #[inline]
    fn read_value(data: &[u8], pos: usize, len: usize) -> u32 {
        let mut bytes = [0u8; 4];
        bytes[..len].copy_from_slice(&data[pos..pos + len]); // D10.1: in-bounds (caller checks pos + len <= data.len() and len in 1..=4)
        u32::from_le_bytes(bytes)
    }
}

crate::ifunc_dispatch!(
    static DECODE_INTO_IMPL: fn(&EncodedStream, usize, &mut [u32]) -> usize = resolve_decode_into;
);

/// Picks the decode variant for this machine. Runs once; the chosen safe
/// entry is cached in `DECODE_INTO_IMPL`.
fn resolve_decode_into() -> fn(&EncodedStream, usize, &mut [u32]) -> usize {
    if cfg!(miri) {
        return StreamVByte::decode_into_scalar; // Miri cannot execute SSSE3 intrinsics
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            return StreamVByte::decode_into_ssse3;
        }
    }
    StreamVByte::decode_into_scalar
}

/// Group Varint encoder/decoder — encodes 4 integers with shared length byte.
pub struct GroupVarint;

impl GroupVarint {
    /// Encode sorted values with delta + group varint.
    pub fn encode_deltas(values: &[u32]) -> Vec<u8> {
        if values.is_empty() {
            return Vec::new();
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("ssse3") {
                // SAFETY: SSSE3 runtime feature detection succeeded above.
                return unsafe { Self::encode_deltas_ssse3(values) };
            }
        }

        let mut deltas = Vec::with_capacity(values.len());
        deltas.push(values[0]);
        for w in values.windows(2) {
            deltas.push(w[1].wrapping_sub(w[0]));
        }

        Self::encode_raw(&deltas)
    }

    /// SSSE3 fused delta + GroupVarint encoder.
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 is available on the current CPU.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn encode_deltas_ssse3(values: &[u32]) -> Vec<u8> {
        use std::arch::x86_64::*;

        let n = values.len();
        let max_bytes = ((n / 4) + 1).saturating_mul(17).saturating_add(16);
        let mut output = Vec::with_capacity(max_bytes);
        let val_ptr = values.as_ptr();
        let out_ptr: *mut u8 = output.as_mut_ptr();
        let zero = _mm_setzero_si128();
        let mut prev_vec = zero;
        let mut i = 0usize;
        let mut out_pos = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` guarantees 4 `u32`s are readable from `val_ptr.add(i)`.
            let cur_vec = unsafe { _mm_loadu_si128(val_ptr.add(i) as *const __m128i) };
            let shifted = _mm_alignr_epi8(cur_vec, prev_vec, 12);
            let deltas = _mm_sub_epi32(cur_vec, shifted);
            prev_vec = cur_vec;

            let eq_zero = _mm_cmpeq_epi8(deltas, zero);
            let nz_mask = (!_mm_movemask_epi8(eq_zero)) as usize & 0xFFFF;
            let ctrl = (MASK_TO_CTRL_PAIR[nz_mask & 0xFF] | (MASK_TO_CTRL_PAIR[nz_mask >> 8] << 4))
                as usize;

            // SAFETY: `ctrl < 256` is in-bounds for `ENCODE_SHUFFLE_TABLE`.
            let shuf =
                unsafe { _mm_loadu_si128(ENCODE_SHUFFLE_TABLE[ctrl].as_ptr() as *const __m128i) };
            let packed = _mm_shuffle_epi8(deltas, shuf);

            // SAFETY: `output` was reserved above with `max_bytes >= (n / 4 + 1) * 17 + 16`,
            // so `out_pos + 17 <= max_bytes`.
            unsafe {
                *out_ptr.add(out_pos) = ctrl as u8;
                _mm_storeu_si128(out_ptr.add(out_pos + 1) as *mut __m128i, packed);
            }
            out_pos += 1 + LENGTH_TABLE[ctrl] as usize;
            i += 4;
        }

        // SAFETY: `out_pos` bytes of `output` have been initialized.
        unsafe {
            output.set_len(out_pos);
        }

        if let Some(tail) = values.get(i..) {
            let mut prev = if i > 0 { values[i - 1] } else { 0 };
            for &cur in tail {
                let d = cur.wrapping_sub(prev);
                prev = cur;
                output.extend_from_slice(&d.to_le_bytes());
            }
        }

        if !n.is_multiple_of(4) {
            output.push((n % 4) as u8);
        } else {
            output.push(0);
        }

        output
    }

    /// Encode raw u32 values.
    pub fn encode_raw(values: &[u32]) -> Vec<u8> {
        let mut output = Vec::with_capacity(values.len() * 3);
        let n = values.len();
        let mut i = 0;

        while let Some(&[v0, v1, v2, v3]) = values.get(i..).and_then(|s| s.first_chunk::<4>()) {
            let l0 = StreamVByte::byte_length(v0);
            let l1 = StreamVByte::byte_length(v1);
            let l2 = StreamVByte::byte_length(v2);
            let l3 = StreamVByte::byte_length(v3);

            // Control byte
            let ctrl = ((l0 - 1) | ((l1 - 1) << 2) | ((l2 - 1) << 4) | ((l3 - 1) << 6)) as u8;
            output.push(ctrl);

            // Data
            for (val, len) in [(v0, l0), (v1, l1), (v2, l2), (v3, l3)] {
                let bytes = val.to_le_bytes();
                output.extend_from_slice(&bytes[..len]); // D10.1: in-bounds (len in 1..=4 from byte_length)
            }

            i += 4;
        }

        // Remaining values (stored as raw u32)
        if let Some(tail) = values.get(i..) {
            for &val in tail {
                output.extend_from_slice(&val.to_le_bytes());
            }
        }

        // Store count of remaining values in last byte if not multiple of 4
        if !n.is_multiple_of(4) {
            output.push((n % 4) as u8);
        } else {
            output.push(0); // No remainder
        }

        output
    }

    /// Decode group varint with delta reconstruction.
    pub fn decode_deltas(data: &[u8], count: usize) -> Vec<u32> {
        #[cfg(target_arch = "x86_64")]
        {
            let alloc_cap = count.min(data.len());
            if std::arch::is_x86_feature_detected!("ssse3") && alloc_cap == count && count >= 4 {
                let mut values = Vec::with_capacity(count);
                let (mut pos, decoded, mut acc) = if std::arch::is_x86_feature_detected!("popcnt")
                {
                    // SAFETY: SSSE3 and POPCNT are available and `values` has capacity `count`.
                    unsafe {
                        Self::decode_groups_deltas_ssse3_popcnt(data, count, values.as_mut_ptr())
                    }
                } else {
                    // SAFETY: SSSE3 is available and `values` has capacity `count`.
                    unsafe { Self::decode_groups_deltas_ssse3(data, count, values.as_mut_ptr()) }
                };
                // SAFETY: `decoded <= count == values.capacity()` elements were initialized.
                unsafe {
                    values.set_len(decoded);
                }
                let mut remaining = count - decoded;
                while remaining >= 4 {
                    let Some(&ctrl) = data.get(pos) else {
                        break;
                    };
                    pos += 1;
                    for k in 0..4 {
                        let len = ((ctrl >> (k * 2)) & 0x03) as usize + 1;
                        let Some(src) = data.get(pos..pos + len) else {
                            break;
                        };
                        let mut bytes = [0u8; 4];
                        if let Some(dst) = bytes.get_mut(..len) {
                            dst.copy_from_slice(src);
                        }
                        acc = acc.wrapping_add(u32::from_le_bytes(bytes));
                        values.push(acc);
                        pos += len;
                    }
                    remaining -= 4;
                }
                while remaining > 0 {
                    let Some(&bytes) = data.get(pos..).and_then(|s| s.first_chunk::<4>()) else {
                        break;
                    };
                    acc = acc.wrapping_add(u32::from_le_bytes(bytes));
                    values.push(acc);
                    pos += 4;
                    remaining -= 1;
                }
                values.truncate(count);
                return values;
            }
        }
        let mut values = Self::decode_raw(data, count);
        let mut acc = 0u32;
        for v in &mut values {
            acc = acc.wrapping_add(*v);
            *v = acc;
        }
        values
    }

    /// Decode raw values.
    pub fn decode_raw(data: &[u8], count: usize) -> Vec<u32> {
        // `count` is caller/header-supplied. Every value occupies at least one
        // data byte on top of its group's control byte, so the input length is
        // a hard upper bound on how many values can be present.
        let alloc_cap = count.min(data.len());
        let mut values = Vec::with_capacity(alloc_cap);
        let mut pos = 0usize;
        let mut remaining = count;

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("ssse3") && alloc_cap == count && count >= 4 {
                let (new_pos, decoded) = if std::arch::is_x86_feature_detected!("popcnt") {
                    // SAFETY: SSSE3 and POPCNT are available and `values` has capacity `count`.
                    unsafe { Self::decode_groups_ssse3_popcnt(data, count, values.as_mut_ptr()) }
                } else {
                    // SAFETY: SSSE3 is available and `values` has capacity `count`.
                    unsafe { Self::decode_groups_ssse3(data, count, values.as_mut_ptr()) }
                };
                // SAFETY: `decoded <= count == values.capacity()` elements were initialized.
                unsafe {
                    values.set_len(decoded);
                }
                pos = new_pos;
                remaining = count - decoded;
            }
        }

        while remaining >= 4 {
            let Some(&ctrl) = data.get(pos) else {
                break;
            };
            pos += 1;

            for k in 0..4 {
                let len = ((ctrl >> (k * 2)) & 0x03) as usize + 1;
                let Some(src) = data.get(pos..pos + len) else {
                    break;
                };
                let mut bytes = [0u8; 4];
                if let Some(dst) = bytes.get_mut(..len) {
                    dst.copy_from_slice(src);
                }
                values.push(u32::from_le_bytes(bytes));
                pos += len;
            }

            remaining -= 4;
        }

        // Decode remaining raw u32s
        while remaining > 0 {
            let Some(&bytes) = data.get(pos..).and_then(|s| s.first_chunk::<4>()) else {
                break;
            };
            values.push(u32::from_le_bytes(bytes));
            pos += 4;
            remaining -= 1;
        }

        values.truncate(count);
        values
    }

    /// SSSE3 GroupVarint quad decoder using `SHUFFLE_TABLE` and `LENGTH_TABLE`
    /// (fallback for x86_64 CPUs with SSSE3 but without hardware POPCNT).
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 is available and `out_ptr` has capacity for at least `limit` `u32`s.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn decode_groups_ssse3(data: &[u8], limit: usize, out_ptr: *mut u32) -> (usize, usize) {
        use std::arch::x86_64::*;

        let data_ptr = data.as_ptr();
        let data_len = data.len();
        let mut pos = 0usize;
        let mut out_idx = 0usize;

        while out_idx + 4 <= limit && pos + 17 <= data_len {
            // SAFETY: `pos + 17 <= data_len` guarantees 1 control byte at `pos` and 16 readable
            // payload bytes starting at `pos + 1`.
            let ctrl = unsafe { *data_ptr.add(pos) as usize };
            // SAFETY: `pos + 1 + 16 <= data_len` checked by loop guard.
            let chunk = unsafe { _mm_loadu_si128(data_ptr.add(pos + 1) as *const __m128i) };
            // SAFETY: `ctrl < 256` is in-bounds for `SHUFFLE_TABLE`.
            let mask = unsafe { _mm_loadu_si128(SHUFFLE_TABLE[ctrl].as_ptr() as *const __m128i) };
            let expanded = _mm_shuffle_epi8(chunk, mask);
            // SAFETY: `out_idx + 4 <= limit` guarantees 4 `u32`s fit at `out_ptr.add(out_idx)`.
            unsafe {
                _mm_storeu_si128(out_ptr.add(out_idx) as *mut __m128i, expanded);
            }
            pos += 1 + LENGTH_TABLE[ctrl] as usize;
            out_idx += 4;
        }

        (pos, out_idx)
    }

    /// SSSE3 + POPCNT GroupVarint quad decoder: computes group byte advance via
    /// `5 + popcnt(ctrl) + popcnt(ctrl & 0xAA)` instead of an L1 `LENGTH_TABLE` load
    /// on the loop-carried `pos` dependency chain.
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 and POPCNT are available and `out_ptr` has capacity for
    /// at least `limit` `u32`s.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3,popcnt")]
    unsafe fn decode_groups_ssse3_popcnt(
        data: &[u8],
        limit: usize,
        out_ptr: *mut u32,
    ) -> (usize, usize) {
        use std::arch::x86_64::*;

        let data_ptr = data.as_ptr();
        let data_len = data.len();
        let mut pos = 0usize;
        let mut out_idx = 0usize;

        while out_idx + 4 <= limit && pos + 17 <= data_len {
            // SAFETY: `pos + 17 <= data_len` guarantees 1 control byte at `pos` and 16 readable
            // payload bytes starting at `pos + 1`.
            let ctrl = unsafe { *data_ptr.add(pos) as usize };
            // SAFETY: `pos + 1 + 16 <= data_len` checked by loop guard.
            let chunk = unsafe { _mm_loadu_si128(data_ptr.add(pos + 1) as *const __m128i) };
            // SAFETY: `ctrl < 256` is in-bounds for `SHUFFLE_TABLE`.
            let mask = unsafe { _mm_loadu_si128(SHUFFLE_TABLE[ctrl].as_ptr() as *const __m128i) };
            let expanded = _mm_shuffle_epi8(chunk, mask);
            // SAFETY: `out_idx + 4 <= limit` guarantees 4 `u32`s fit at `out_ptr.add(out_idx)`.
            unsafe {
                _mm_storeu_si128(out_ptr.add(out_idx) as *mut __m128i, expanded);
            }
            pos += 5 + ctrl.count_ones() as usize + (ctrl & 0xAA).count_ones() as usize;
            out_idx += 4;
        }

        (pos, out_idx)
    }

    /// SSSE3 GroupVarint quad decoder with fused prefix-sum reconstruction
    /// (fallback for x86_64 CPUs with SSSE3 but without hardware POPCNT).
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 is available and `out_ptr` has capacity for at least `limit` `u32`s.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn decode_groups_deltas_ssse3(
        data: &[u8],
        limit: usize,
        out_ptr: *mut u32,
    ) -> (usize, usize, u32) {
        use std::arch::x86_64::*;

        let data_ptr = data.as_ptr();
        let data_len = data.len();
        let mut pos = 0usize;
        let mut out_idx = 0usize;
        let mut carry = _mm_setzero_si128();

        while out_idx + 4 <= limit && pos + 17 <= data_len {
            // SAFETY: `pos + 17 <= data_len` guarantees 1 control byte at `pos` and 16 readable
            // payload bytes starting at `pos + 1`.
            let ctrl = unsafe { *data_ptr.add(pos) as usize };
            // SAFETY: `pos + 1 + 16 <= data_len` checked by loop guard.
            let chunk = unsafe { _mm_loadu_si128(data_ptr.add(pos + 1) as *const __m128i) };
            // SAFETY: `ctrl < 256` is in-bounds for `SHUFFLE_TABLE`.
            let mask = unsafe { _mm_loadu_si128(SHUFFLE_TABLE[ctrl].as_ptr() as *const __m128i) };
            let expanded = _mm_shuffle_epi8(chunk, mask);
            let s1 = _mm_add_epi32(expanded, _mm_slli_si128(expanded, 4));
            let s2 = _mm_add_epi32(s1, _mm_slli_si128(s1, 8));
            let sum = _mm_add_epi32(s2, carry);
            carry = _mm_shuffle_epi32(sum, 0xFF);
            // SAFETY: `out_idx + 4 <= limit` guarantees 4 `u32`s fit at `out_ptr.add(out_idx)`.
            unsafe {
                _mm_storeu_si128(out_ptr.add(out_idx) as *mut __m128i, sum);
            }
            pos += 1 + LENGTH_TABLE[ctrl] as usize;
            out_idx += 4;
        }

        let acc = _mm_cvtsi128_si32(carry) as u32;
        (pos, out_idx, acc)
    }

    /// SSSE3 + POPCNT GroupVarint quad decoder with fused prefix-sum reconstruction:
    /// computes group byte advance via `5 + popcnt(ctrl) + popcnt(ctrl & 0xAA)` instead of
    /// an L1 `LENGTH_TABLE` load on the loop-carried `pos` dependency chain.
    ///
    /// # Safety
    ///
    /// Caller must ensure SSSE3 and POPCNT are available and `out_ptr` has capacity for
    /// at least `limit` `u32`s.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3,popcnt")]
    unsafe fn decode_groups_deltas_ssse3_popcnt(
        data: &[u8],
        limit: usize,
        out_ptr: *mut u32,
    ) -> (usize, usize, u32) {
        use std::arch::x86_64::*;

        let data_ptr = data.as_ptr();
        let data_len = data.len();
        let mut pos = 0usize;
        let mut out_idx = 0usize;
        let mut carry = _mm_setzero_si128();

        while out_idx + 4 <= limit && pos + 17 <= data_len {
            // SAFETY: `pos + 17 <= data_len` guarantees 1 control byte at `pos` and 16 readable
            // payload bytes starting at `pos + 1`.
            let ctrl = unsafe { *data_ptr.add(pos) as usize };
            // SAFETY: `pos + 1 + 16 <= data_len` checked by loop guard.
            let chunk = unsafe { _mm_loadu_si128(data_ptr.add(pos + 1) as *const __m128i) };
            // SAFETY: `ctrl < 256` is in-bounds for `SHUFFLE_TABLE`.
            let mask = unsafe { _mm_loadu_si128(SHUFFLE_TABLE[ctrl].as_ptr() as *const __m128i) };
            let expanded = _mm_shuffle_epi8(chunk, mask);
            let s1 = _mm_add_epi32(expanded, _mm_slli_si128(expanded, 4));
            let s2 = _mm_add_epi32(s1, _mm_slli_si128(s1, 8));
            let sum = _mm_add_epi32(s2, carry);
            carry = _mm_shuffle_epi32(sum, 0xFF);
            // SAFETY: `out_idx + 4 <= limit` guarantees 4 `u32`s fit at `out_ptr.add(out_idx)`.
            unsafe {
                _mm_storeu_si128(out_ptr.add(out_idx) as *mut __m128i, sum);
            }
            pos += 5 + ctrl.count_ones() as usize + (ctrl & 0xAA).count_ones() as usize;
            out_idx += 4;
        }

        let acc = _mm_cvtsi128_si32(carry) as u32;
        (pos, out_idx, acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- StreamVByte tests ---

    #[test]
    fn test_stream_vbyte_empty() {
        let encoded = StreamVByte::encode_deltas(&[]);
        assert_eq!(encoded.count, 0);
        let decoded = StreamVByte::decode_deltas(&encoded, 0);
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_stream_vbyte_single() {
        let values = vec![42];
        let encoded = StreamVByte::encode_deltas(&values);
        let decoded = StreamVByte::decode_deltas(&encoded, values.len());
        assert_eq!(decoded, values);
    }

    #[test]
    fn test_stream_vbyte_small_values() {
        let values = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let encoded = StreamVByte::encode_deltas(&values);
        let decoded = StreamVByte::decode_deltas(&encoded, values.len());
        assert_eq!(decoded, values);

        // Small deltas should compress well
        let ratio = StreamVByte::compression_ratio(&encoded);
        assert!(
            ratio < 0.5,
            "ratio should be < 0.5 for small values, got {}",
            ratio
        );
    }

    #[test]
    fn test_stream_vbyte_large_values() {
        let values = vec![1000, 2000, 100000, 200000, u32::MAX - 1, u32::MAX];
        let encoded = StreamVByte::encode_deltas(&values);
        let decoded = StreamVByte::decode_deltas(&encoded, values.len());
        assert_eq!(decoded, values);
    }

    #[test]
    fn test_stream_vbyte_posting_list() {
        // Simulate a posting list: 1000 doc IDs in universe of 1M
        let values: Vec<u32> = (0..1000).map(|i| i * 1000 + i % 17).collect();
        let encoded = StreamVByte::encode_deltas(&values);
        let decoded = StreamVByte::decode_deltas(&encoded, values.len());
        assert_eq!(decoded, values);

        let ratio = StreamVByte::compression_ratio(&encoded);
        eprintln!(
            "StreamVByte: 1000 posting IDs, ratio={:.2}, {} bytes",
            ratio,
            encoded.controls.len() + encoded.data.len()
        );
        assert!(
            ratio < 0.75,
            "Should compress posting list well, got {}",
            ratio
        );
    }

    #[test]
    fn test_stream_vbyte_decode_into() {
        let values = vec![10, 20, 30, 40, 50];
        let encoded = StreamVByte::encode_deltas(&values);
        let mut output = vec![0u32; 5];

        // Decode deltas manually
        let deltas = StreamVByte::decode_raw(&encoded, 5);
        let mut acc = 0u32;
        for (i, d) in deltas.iter().enumerate() {
            acc += d;
            output[i] = acc;
        }

        assert_eq!(output, values);
    }

    #[test]
    fn test_stream_vbyte_not_multiple_of_4() {
        for n in 1..=15 {
            let values: Vec<u32> = (0..n).map(|i| i * 10 + 1).collect();
            let encoded = StreamVByte::encode_deltas(&values);
            let decoded = StreamVByte::decode_deltas(&encoded, values.len());
            assert_eq!(decoded, values, "Failed for n={}", n);
        }
    }

    #[test]
    fn test_stream_vbyte_raw_roundtrip() {
        let values = vec![
            0,
            1,
            127,
            128,
            255,
            256,
            65535,
            65536,
            16777215,
            16777216,
            u32::MAX,
        ];
        let encoded = StreamVByte::encode_raw(&values);
        let decoded = StreamVByte::decode_raw(&encoded, values.len());
        assert_eq!(decoded, values);
    }

    /// Every control byte (all 256 length combinations of a 4-value group)
    /// must round-trip — this exercises each shuffle-table entry of the
    /// SIMD decode path and the scalar fallback identically.
    #[test]
    fn test_stream_vbyte_all_control_combinations() {
        let mut values = Vec::with_capacity(256 * 4);
        for ctrl in 0..256u32 {
            for k in 0..4 {
                let len = ((ctrl >> (k * 2)) & 3) + 1;
                let base: u32 = match len {
                    1 => 0x21,
                    2 => 0x1234,
                    3 => 0x123456,
                    _ => 0x12345678,
                };
                values.push(base | (ctrl & 0x7F));
            }
        }
        // Also cover non-multiple-of-4 tails near the end of the data.
        for tail in 0..4 {
            let vals = &values[..values.len() - tail];
            let encoded = StreamVByte::encode_raw(vals);
            let decoded = StreamVByte::decode_raw(&encoded, vals.len());
            assert_eq!(decoded, vals, "tail={}", tail);
        }
    }

    /// decode_into / decode_raw must match a naive per-byte reference
    /// decoder on a large mixed-length input (covers the SIMD bulk loop,
    /// the <16-bytes-remaining boundary, and the scalar tail).
    #[test]
    fn test_stream_vbyte_matches_naive_reference() {
        let values: Vec<u32> = (0..10_001u32)
            .map(|i| i.wrapping_mul(2654435761) >> (i % 29))
            .collect();
        let encoded = StreamVByte::encode_raw(&values);

        // Naive reference decode
        let mut reference = Vec::with_capacity(values.len());
        let mut pos = 0usize;
        'outer: for &ctrl in &encoded.controls {
            for k in 0..4 {
                if reference.len() == values.len() {
                    break 'outer;
                }
                let len = ((ctrl >> (k * 2)) & 0x03) as usize + 1;
                let mut bytes = [0u8; 4];
                bytes[..len].copy_from_slice(&encoded.data[pos..pos + len]);
                reference.push(u32::from_le_bytes(bytes));
                pos += len;
            }
        }

        assert_eq!(reference, values);
        assert_eq!(StreamVByte::decode_raw(&encoded, values.len()), values);
        let mut output = vec![0u32; values.len()];
        StreamVByte::decode_into(&encoded, values.len(), &mut output);
        assert_eq!(output, values);
    }

    // --- GroupVarint tests ---

    #[test]
    fn test_group_varint_basic() {
        let values = vec![1, 5, 100, 300, 1000, 70000, 100000, 200000];
        let encoded = GroupVarint::encode_deltas(&values);
        let decoded = GroupVarint::decode_deltas(&encoded, values.len());
        assert_eq!(decoded, values);
    }

    #[test]
    fn test_group_varint_small() {
        let values = vec![1, 2, 3];
        let encoded = GroupVarint::encode_deltas(&values);
        let decoded = GroupVarint::decode_deltas(&encoded, values.len());
        assert_eq!(decoded, values);
    }

    // --- Performance tests ---

    #[test]
    #[cfg_attr(miri, ignore)] // 100 × 100K-value decodes — hours under Miri
    fn test_stream_vbyte_performance() {
        let values: Vec<u32> = (0..100000).map(|i| i * 10).collect();

        let start = std::time::Instant::now();
        let encoded = StreamVByte::encode_deltas(&values);
        let _encode_time = start.elapsed();

        let start = std::time::Instant::now();
        let mut _total = 0usize;
        for _ in 0..100 {
            let decoded = StreamVByte::decode_deltas(&encoded, values.len());
            _total += decoded.len();
        }
        let _decode_time = start.elapsed();

        #[cfg(not(debug_assertions))]
        {
            let ratio = StreamVByte::compression_ratio(&encoded);
            let decode_per_call = _decode_time / 100;
            eprintln!(
                "StreamVByte 100K values: encode={:?}, decode={:?}/call, ratio={:.2}",
                _encode_time, decode_per_call, ratio
            );
        }
    }

    // --- Const-LUT reference-model tests ---
    //
    // The shuffle/length tables are built by const fns; these tests check
    // them against an independent first-principles model of the format
    // (2-bit lane lengths, little-endian packing) rather than reusing the
    // table-construction logic.

    /// Independent re-derivation of a group's lane lengths from a ctrl byte.
    fn ref_lane_lens(ctrl: u8) -> [usize; 4] {
        let mut lens = [0usize; 4];
        for (k, len) in lens.iter_mut().enumerate() {
            *len = ((ctrl as usize >> (k * 2)) & 0x03) + 1;
        }
        lens
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_tables_match_reference_model_exhaustive() {
        // Synthetic packed data: byte i has value i, so lane extraction is
        // recognizable byte-for-byte.
        let data: Vec<u8> = (0u8..16).collect();

        for ctrl in 0u16..256 {
            let ctrl = ctrl as u8;
            let lens = ref_lane_lens(ctrl);

            // LENGTH_TABLE == sum of lane lengths.
            let expected_total: usize = lens.iter().sum();
            assert_eq!(
                LENGTH_TABLE[ctrl as usize] as usize, expected_total,
                "LENGTH_TABLE mismatch for ctrl={ctrl:#04x}"
            );

            // Scalar emulation of the pshufb mask must reproduce exactly the
            // lanes a scalar little-endian decode of the same bytes yields.
            let mask = &SHUFFLE_TABLE[ctrl as usize];
            let mut offset = 0usize;
            for (k, &len) in lens.iter().enumerate() {
                let mut lane_bytes = [0u8; 4];
                for (j, out) in lane_bytes.iter_mut().enumerate() {
                    let m = mask[k * 4 + j];
                    // pshufb semantics: high bit set => lane byte is zero.
                    *out = if m & 0x80 != 0 { 0 } else { data[m as usize] };
                }
                let via_table = u32::from_le_bytes(lane_bytes);
                let via_scalar = StreamVByte::read_value(&data, offset, len);
                assert_eq!(
                    via_table, via_scalar,
                    "lane {k} mismatch for ctrl={ctrl:#04x}"
                );
                offset += len;
            }
        }
    }

    #[test]
    fn test_decode_simd_matches_scalar_all_ctrl_bytes() {
        // 5 groups per ctrl value: enough for the SSSE3 bulk loop to run and
        // for the scalar tail (last group is within 16 bytes of data end).
        const GROUPS: usize = 5;

        for ctrl in 0u16..256 {
            let ctrl = ctrl as u8;
            let lens = ref_lane_lens(ctrl);
            let group_bytes: usize = lens.iter().sum();

            for payload in 0u32..3 {
                // Deterministic xorshift payload, distinct per (ctrl, payload).
                let mut state = (u32::from(ctrl) << 8) ^ (payload + 0x9E37_79B9);
                let mut data = Vec::with_capacity(GROUPS * group_bytes);
                for _ in 0..GROUPS * group_bytes {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    data.push(state as u8);
                }

                let count = GROUPS * 4;
                let stream = EncodedStream {
                    controls: vec![ctrl; GROUPS],
                    data,
                    count,
                };

                let mut out_scalar = vec![0u32; count];
                let n_scalar = StreamVByte::decode_into_scalar(&stream, count, &mut out_scalar);

                let mut out_dispatch = vec![0u32; count];
                let n_dispatch = StreamVByte::decode_into(&stream, count, &mut out_dispatch);

                assert_eq!(n_scalar, n_dispatch, "count mismatch for ctrl={ctrl:#04x}");
                assert_eq!(
                    out_scalar, out_dispatch,
                    "dispatch mismatch for ctrl={ctrl:#04x} payload={payload}"
                );

                // On x86_64 hardware with SSSE3, force the SIMD variant so
                // this test provably exercises it (never under Miri: dispatch
                // is scalar-only there and the intrinsics can't execute).
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("ssse3") {
                        let mut out_simd = vec![0u32; count];
                        let n_simd = StreamVByte::decode_into_ssse3(&stream, count, &mut out_simd);
                        assert_eq!(n_scalar, n_simd, "SIMD count mismatch ctrl={ctrl:#04x}");
                        assert_eq!(
                            out_scalar, out_simd,
                            "SIMD mismatch for ctrl={ctrl:#04x} payload={payload}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_stream_vbyte_truncated_stream_safety() {
        // Construct a stream where control bytes say there are 4 values of 4 bytes each (16 bytes data),
        // but stream.data only has 5 bytes (truncated).
        let stream = EncodedStream {
            controls: vec![0xFF],      // four 4-byte integers
            data: vec![1, 2, 3, 4, 5], // only 5 bytes instead of 16
            count: 4,
        };

        // decode_raw should safely return without panicking, decoding only the 1st 4-byte integer that fits
        let decoded = StreamVByte::decode_raw(&stream, stream.count);
        assert_eq!(decoded.len(), 1); // Only 1st 4-byte integer fits in 5 bytes
        assert_eq!(decoded[0], u32::from_le_bytes([1, 2, 3, 4]));

        // Completely empty data with non-empty controls
        let empty_data_stream = EncodedStream {
            controls: vec![0x00],
            data: vec![],
            count: 4,
        };
        let decoded_empty = StreamVByte::decode_raw(&empty_data_stream, empty_data_stream.count);
        assert_eq!(decoded_empty.len(), 0);
    }

    #[test]
    fn test_stream_vbyte_unbounded_count_dos_protection() {
        // Untrusted stream with arbitrarily large count (e.g. 1 << 40 or usize::MAX)
        // should NOT attempt a huge allocation and must bound allocation to controls.len() * 4.
        let stream = EncodedStream {
            controls: vec![0x00], // 1 control byte -> max 4 values
            data: vec![10, 20, 30, 40],
            count: usize::MAX,
        };

        let decoded = StreamVByte::decode_raw(&stream, stream.count);
        assert_eq!(decoded, vec![10, 20, 30, 40]);
    }

    #[test]
    fn test_stream_vbyte_simd_to_scalar_handoff_truncated_stream_safety() {
        // 10 groups of 1-byte values = 40 values, requiring 40 data bytes.
        // SSSE3 bulk loop runs while data_pos + 16 <= data.len().
        // If data has only 26 bytes:
        // - Group 0 (pos 0..4, +16=20 <= 26): decoded by SSSE3 (4 values)
        // - Group 1 (pos 4..8, +16=24 <= 26): decoded by SSSE3 (4 values)
        // - Group 2 (pos 8..12, +16=24 <= 26): decoded by SSSE3 (4 values)
        // - Group 3 (pos 12..16, +16=28 > 26): SSSE3 loop stops and hands off to scalar loop
        // - Scalar loop decodes Group 3 (pos 12..16), Group 4 (pos 16..20), Group 5 (pos 20..24),
        //   and 2 values of Group 6 (pos 24..25, 25..26), then stops cleanly.
        let mut full_data = Vec::with_capacity(40);
        for i in 0..40u8 {
            full_data.push(i + 1);
        }

        let truncated_data = full_data[..26].to_vec();
        let stream = EncodedStream {
            controls: vec![0x00; 10], // 10 groups of 1-byte integers
            data: truncated_data,
            count: 40,
        };

        let mut out_scalar = vec![0u32; 40];
        let n_scalar = StreamVByte::decode_into_scalar(&stream, 40, &mut out_scalar);
        assert_eq!(n_scalar, 26);
        for (i, &val) in out_scalar[..26].iter().enumerate() {
            assert_eq!(val, (i + 1) as u32);
        }

        let decoded = StreamVByte::decode_raw(&stream, 40);
        assert_eq!(decoded.len(), 26);
        assert_eq!(decoded, out_scalar[..26]);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("ssse3") {
                let mut out_simd = vec![0u32; 40];
                let n_simd = StreamVByte::decode_into_ssse3(&stream, 40, &mut out_simd);
                assert_eq!(n_simd, 26, "SIMD handoff count mismatch");
                assert_eq!(
                    out_simd[..26],
                    out_scalar[..26],
                    "SIMD handoff output mismatch"
                );
            }
        }
    }

    /// `count` comes from an untrusted header. Each decoded value needs at least
    /// one data byte, so the reservation must be bounded by the input length,
    /// not by whatever the caller claims.
    #[test]
    fn test_group_varint_decode_raw_bounds_reservation_by_input() {
        let empty = GroupVarint::decode_raw(&[], 1 << 26);
        assert!(empty.is_empty());
        assert!(
            empty.capacity() <= 4,
            "reserved {} slots for an empty input",
            empty.capacity()
        );

        let data = [0u8; 9]; // one control byte + 8 single-byte values at most
        let v = GroupVarint::decode_raw(&data, 1 << 26);
        assert!(
            v.capacity() <= data.len() * 4,
            "reserved {} slots for {} input bytes",
            v.capacity(),
            data.len()
        );
    }

    #[test]
    fn test_s47_r11_group_varint_decreasing_and_stream_vbyte_capacity() {
        // Decreasing inputs must not panic in debug mode (both SIMD and scalar paths use wrapping_sub).
        let dec = [100u32, 80, 50, 10, 5, 1, 0];
        let gv_enc = GroupVarint::encode_deltas(&dec);
        assert_eq!(GroupVarint::decode_deltas(&gv_enc, dec.len()), dec);

        let svb_enc = StreamVByte::encode_deltas(&dec);
        assert_eq!(StreamVByte::decode_deltas(&svb_enc, dec.len()), dec);

        // Small-delta streams must start with 2*n+16 capacity instead of 4*n+16.
        let n = if cfg!(miri) { 256 } else { 10_000 };
        let sorted: Vec<u32> = (0..n as u32).map(|i| i * 3).collect();
        let svb = StreamVByte::encode_deltas(&sorted);
        assert!(
            svb.data.capacity() <= n * 2 + 32,
            "excess capacity {} for n={n}",
            svb.data.capacity()
        );
        assert_eq!(StreamVByte::decode_deltas(&svb, n), sorted);
    }

    #[test]
    fn test_s49_r6_shuffle_table_is_64_byte_cacheline_aligned() {
        #[cfg(target_arch = "x86_64")]
        {
            let addr = (&SHUFFLE_TABLE as *const AlignedShuffleTable) as usize;
            assert_eq!(
                addr % 64,
                0,
                "SHUFFLE_TABLE at {:#x} must be 64-byte cache-line aligned",
                addr
            );
        }
        for n in 0..=48 {
            let input: Vec<u32> = (0..n as u32)
                .map(|i| match i % 4 {
                    0 => i,
                    1 => 300 + i * 7,
                    2 => 70_000 + i * 13,
                    _ => 20_000_000 + i * 29,
                })
                .collect();
            let enc = StreamVByte::encode_raw(&input);
            let mut out = vec![0u32; n];
            let dec_n = StreamVByte::decode_into(&enc, n, &mut out);
            assert_eq!(dec_n, n);
            assert_eq!(out, input);
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_v2_group_varint_len_formula_matches_table() {
        for ctrl in 0u8..=255 {
            let formula = 5 + ctrl.count_ones() as usize + (ctrl & 0xAA).count_ones() as usize;
            assert_eq!(
                formula,
                1 + LENGTH_TABLE[ctrl as usize] as usize,
                "ctrl={ctrl:#04x}"
            );
        }

        // Verify SSSE3+POPCNT and SSSE3-only kernels produce identical `(pos, decoded, acc)`
        // and output elements across all 256 control bytes plus tail lengths.
        if std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            let mut raw_values = Vec::with_capacity(256 * 4 + 3);
            for ctrl in 0u16..256 {
                for k in 0..4 {
                    let len = ((ctrl >> (k * 2)) & 0x03) + 1;
                    let v = match len {
                        1 => (ctrl as u32 & 0x7F) + 1,
                        2 => 0x0200 + ctrl as u32,
                        3 => 0x0002_0000 + ctrl as u32 * 13,
                        _ => 0x0200_0000 + ctrl as u32 * 29,
                    };
                    raw_values.push(v);
                }
            }
            raw_values.extend_from_slice(&[7, 500, 90_000]);

            let enc_raw = GroupVarint::encode_raw(&raw_values);
            let mut out_tbl = vec![0u32; raw_values.len()];
            let mut out_pop = vec![0u32; raw_values.len()];
            // SAFETY: SSSE3 and POPCNT checked above; output buffers have capacity `raw_values.len()`.
            let r_tbl = unsafe {
                GroupVarint::decode_groups_ssse3(&enc_raw, raw_values.len(), out_tbl.as_mut_ptr())
            };
            // SAFETY: SSSE3 and POPCNT checked above; output buffers have capacity `raw_values.len()`.
            let r_pop = unsafe {
                GroupVarint::decode_groups_ssse3_popcnt(
                    &enc_raw,
                    raw_values.len(),
                    out_pop.as_mut_ptr(),
                )
            };
            assert_eq!(r_tbl, r_pop);
            assert_eq!(out_tbl, out_pop);
            assert_eq!(GroupVarint::decode_raw(&enc_raw, raw_values.len()), raw_values);

            let mut sorted = Vec::with_capacity(raw_values.len());
            let mut acc = 0u32;
            for &d in &raw_values {
                acc = acc.wrapping_add(d);
                sorted.push(acc);
            }
            let enc_deltas = GroupVarint::encode_deltas(&sorted);
            let mut d_tbl = vec![0u32; sorted.len()];
            let mut d_pop = vec![0u32; sorted.len()];
            // SAFETY: SSSE3 and POPCNT checked above; output buffers have capacity `sorted.len()`.
            let dr_tbl = unsafe {
                GroupVarint::decode_groups_deltas_ssse3(
                    &enc_deltas,
                    sorted.len(),
                    d_tbl.as_mut_ptr(),
                )
            };
            // SAFETY: SSSE3 and POPCNT checked above; output buffers have capacity `sorted.len()`.
            let dr_pop = unsafe {
                GroupVarint::decode_groups_deltas_ssse3_popcnt(
                    &enc_deltas,
                    sorted.len(),
                    d_pop.as_mut_ptr(),
                )
            };
            assert_eq!(dr_tbl, dr_pop);
            assert_eq!(d_tbl, d_pop);
            assert_eq!(GroupVarint::decode_deltas(&enc_deltas, sorted.len()), sorted);
        }
    }
}
