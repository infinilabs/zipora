use super::tree::{HuffmanNode, HuffmanTree};
use crate::error::{Result, ZiporaError};
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};

/// Bit stream reader for Huffman decoding
#[derive(Debug)]
pub(crate) struct BitStreamReader<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) current: u64,
    pub(crate) bit_count: usize,
    pub(crate) byte_pos: usize,
}

impl<'a> BitStreamReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let mut reader = Self {
            data,
            current: 0,
            bit_count: 0,
            byte_pos: 0,
        };
        reader.refill();
        reader
    }

    /// Refill the bit buffer
    #[inline]
    pub(crate) fn refill(&mut self) {
        while self.bit_count <= 56 {
            if let Some(&byte) = self.data.get(self.byte_pos) {
                self.current |= (byte as u64) << self.bit_count;
                self.bit_count += 8;
                self.byte_pos += 1;
            } else {
                break;
            }
        }
    }

    /// Peek at the next `count` bits without consuming them
    #[inline]
    pub(crate) fn peek(&self, count: usize) -> u64 {
        debug_assert!(count <= 64);
        self.current & ((1u64 << count) - 1)
    }

    /// Consume `count` bits
    #[inline]
    pub(crate) fn consume(&mut self, count: usize) {
        debug_assert!(count <= self.bit_count);
        self.current >>= count;
        self.bit_count -= count;
    }

    /// Read `count` bits
    #[inline]
    #[cfg(test)]
    pub(crate) fn read(&mut self, count: usize) -> u64 {
        if count > self.bit_count {
            self.refill();
        }
        let result = self.peek(count);
        self.consume(count);
        result
    }

    /// Check if there are more bits available
    #[inline]
    #[cfg(test)]
    pub(crate) fn has_bits(&self) -> bool {
        self.bit_count > 0 || self.byte_pos < self.data.len()
    }

    /// Get remaining bits
    #[inline]
    #[cfg(test)]
    pub(crate) fn remaining_bits(&self) -> usize {
        self.bit_count + (self.data.len() - self.byte_pos) * 8
    }
}

const FAST_LUT_BITS: u8 = 11;
const FAST_LUT_SIZE: usize = 1 << FAST_LUT_BITS;
const FAST_LUT_MASK: u64 = (FAST_LUT_SIZE as u64) - 1;

/// Flat lookup entry for single-cycle Huffman decoding of codes up to `FAST_LUT_BITS`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct FastDecEntry {
    pub(crate) symbol: u8,
    pub(crate) bit_len: u8,
}

pub(crate) fn fill_lut_dfs<const N: usize>(
    node: &HuffmanNode,
    code_bits: usize,
    depth: u8,
    lut_bits: u8,
    table: &mut [FastDecEntry; N],
) {
    match node {
        HuffmanNode::Leaf {
            symbol, frequency, ..
        } => {
            if *frequency == 0 {
                return;
            }
            let bit_len = depth.max(1);
            let step = 1usize << (depth as usize);
            let mut idx = code_bits;
            while idx < N {
                table[idx] = FastDecEntry {
                    symbol: *symbol,
                    bit_len,
                };
                idx += step;
            }
        }
        HuffmanNode::Internal { left, right, .. } => {
            if depth < lut_bits {
                fill_lut_dfs(left, code_bits, depth + 1, lut_bits, table);
                fill_lut_dfs(
                    right,
                    code_bits | (1usize << (depth as usize)),
                    depth + 1,
                    lut_bits,
                    table,
                );
            }
        }
    }
}

/// Returns `true` if the tree contains any assigned leaf at depth `<= max_depth`.
fn has_short_code(node: &HuffmanNode, depth: u8, max_depth: u8) -> bool {
    match node {
        HuffmanNode::Leaf { frequency, .. } => *frequency > 0 && depth.max(1) <= max_depth,
        HuffmanNode::Internal { left, right, .. } => {
            if depth >= max_depth {
                return false;
            }
            has_short_code(left, depth + 1, max_depth)
                || has_short_code(right, depth + 1, max_depth)
        }
    }
}

/// Two-symbol flat lookup entry for Order-0 Huffman decoding.
///
/// `total_bits` is placed at byte offset 0 so x86_64 `shrx` can consume the loaded
/// word's low byte without an extra shift on the bit-buffer critical path.
///
/// Decodes two symbols in one LUT hit whenever their combined code length is
/// `<= FAST_LUT_BITS` (`count == 2`), one symbol when only the first code fits
/// (`count == 1`), or signals a tree-walk fallback (`count == 0`, `total_bits == 0`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
struct FastDecEntry2 {
    total_bits: u8,
    count: u8,
    sym0: u8,
    sym1: u8,
}

/// Minimum `output_length` at which a single (one-shot) `decode` call lazily builds
/// `fast_lut2` (~4.5 us build cost). Shorter one-shot calls stay on the 4 KiB
/// 1-symbol `fast_lut` 5-way branchless loop instead of paying a build cost they
/// cannot earn back in one block.
const FAST_LUT2_ONCE_MIN_OUTPUT: usize = 8192;

/// Cumulative bytes already decoded (in medium calls) before a reused `HuffmanDecoder`
/// promotes to `fast_lut2`. Reused decoders pay the build cost once and earn it back
/// across subsequent calls.
const FAST_LUT2_REUSE_MIN_BYTES: usize = 4096;

/// Minimum `output_length` of a call that participates in reuse tracking / promotion.
/// Tiny repeated decodes (e.g. 64 B) avoid both atomic tracking and `fast_lut2` build.
const FAST_LUT2_REUSE_MIN_CALL_OUTPUT: usize = 512;

fn build_fast_lut2(
    single: &[FastDecEntry; FAST_LUT_SIZE],
) -> Option<Box<[FastDecEntry2; FAST_LUT_SIZE]>> {
    let mut vec = vec![FastDecEntry2::default(); FAST_LUT_SIZE];
    let mut pair_hits = 0usize;
    for (idx, dst) in vec.iter_mut().enumerate() {
        let e0 = single[idx];
        if e0.bit_len == 0 {
            continue;
        }
        let e1 = single[idx >> (e0.bit_len as usize)];
        let combined = e0.bit_len + e1.bit_len;
        if e1.bit_len > 0 && combined <= FAST_LUT_BITS {
            *dst = FastDecEntry2 {
                total_bits: combined,
                count: 2,
                sym0: e0.symbol,
                sym1: e1.symbol,
            };
            pair_hits += 1;
        } else {
            *dst = FastDecEntry2 {
                total_bits: e0.bit_len,
                count: 1,
                sym0: e0.symbol,
                sym1: 0,
            };
        }
    }
    // Only use the 8 KiB 2-symbol table when enough entries decode two symbols
    // to beat the smaller 4 KiB 1-symbol table (uniform / near-uniform distributions
    // have few or zero pairs and are faster on `fast_lut`).
    if pair_hits < FAST_LUT_SIZE / 8 {
        return None;
    }
    vec.into_boxed_slice().try_into().ok()
}

/// Huffman decoder
#[derive(Debug)]
pub struct HuffmanDecoder {
    tree: HuffmanTree,
    fast_lut: Box<[FastDecEntry; FAST_LUT_SIZE]>,
    /// True when at least one code has length `<= FAST_LUT_BITS / 2`, so two symbols
    /// can fit inside a single `FAST_LUT_BITS` lookup.
    can_pair: bool,
    /// Lazily materialized 2-symbol decode LUT (decode-side only, `OnceLock` keeps `Send + Sync`).
    fast_lut2: OnceLock<Option<Box<[FastDecEntry2; FAST_LUT_SIZE]>>>,
    /// Cumulative bytes decoded in medium calls before `fast_lut2` is built.
    /// Never touched once `fast_lut2` is initialized, so steady-state decode does zero RMWs.
    decoded_bytes: AtomicUsize,
}

impl HuffmanDecoder {
    /// Create decoder from tree
    pub fn new(tree: HuffmanTree) -> Self {
        let mut fast_lut: Box<[FastDecEntry; FAST_LUT_SIZE]> =
            vec![FastDecEntry::default(); FAST_LUT_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| Box::new([FastDecEntry::default(); FAST_LUT_SIZE]));
        let can_pair = if let Some(root) = tree.root() {
            fill_lut_dfs(root, 0, 0, FAST_LUT_BITS, &mut fast_lut);
            has_short_code(root, 0, FAST_LUT_BITS / 2)
        } else {
            false
        };
        Self {
            tree,
            fast_lut,
            can_pair,
            fast_lut2: OnceLock::new(),
            decoded_bytes: AtomicUsize::new(0),
        }
    }

    /// Cold helper for single-symbol Huffman trees (validates every bit against the leaf code).
    #[cold]
    #[inline(never)]
    fn decode_single_symbol(
        &self,
        symbol: u8,
        encoded_data: &[u8],
        output_length: usize,
    ) -> Result<Vec<u8>> {
        let code = self
            .tree
            .get_code(symbol)
            .ok_or_else(|| ZiporaError::invalid_data("Missing leaf code"))?;
        if code.is_empty() {
            return Err(ZiporaError::invalid_data(
                "Empty code for single-symbol Huffman tree",
            ));
        }
        if code.len() == 1 {
            let expected_byte = if code[0] { 0xFFu8 } else { 0x00u8 };
            let full_bytes = output_length >> 3;
            let rem_bits = output_length & 7;
            let required_bytes = full_bytes + usize::from(rem_bits > 0);
            let Some(prefix) = encoded_data.get(..full_bytes) else {
                return Err(ZiporaError::invalid_data(format!(
                    "Decoded length < expected {}",
                    output_length
                )));
            };
            if prefix.iter().any(|&b| b != expected_byte) {
                return Err(ZiporaError::invalid_data(
                    "Invalid bit for single-symbol Huffman tree",
                ));
            }
            if rem_bits > 0 {
                let Some(&last_byte) = encoded_data.get(full_bytes) else {
                    return Err(ZiporaError::invalid_data(format!(
                        "Decoded length < expected {}",
                        output_length
                    )));
                };
                let mask = (1u8 << rem_bits) - 1;
                if (last_byte & mask) != (expected_byte & mask) {
                    return Err(ZiporaError::invalid_data(
                        "Invalid bit for single-symbol Huffman tree",
                    ));
                }
            }
            debug_assert!(encoded_data.len() >= required_bytes);
            return Ok(vec![symbol; output_length]);
        }

        let mut bit_buf: u64 = 0;
        let mut bits_in_buf: u32 = 0;
        let mut byte_idx: usize = 0;
        for _ in 0..output_length {
            for &expected_bit in code {
                if bits_in_buf == 0 {
                    if let Some(&b) = encoded_data.get(byte_idx) {
                        bit_buf = b as u64;
                        bits_in_buf = 8;
                        byte_idx += 1;
                    } else {
                        return Err(ZiporaError::invalid_data(format!(
                            "Decoded length < expected {}",
                            output_length
                        )));
                    }
                }
                let bit = (bit_buf & 1) != 0;
                bit_buf >>= 1;
                bits_in_buf -= 1;
                if bit != expected_bit {
                    return Err(ZiporaError::invalid_data(
                        "Invalid bit for single-symbol Huffman tree",
                    ));
                }
            }
        }
        Ok(vec![symbol; output_length])
    }

    /// Cold tree-walk fallback for codes longer than `FAST_LUT_BITS` during the
    /// Variant-4 branchless fast loop (maintains exact `(byte_idx, bit_pos)`).
    #[cold]
    #[inline(never)]
    fn decode_long_symbol_v4(
        root: &HuffmanNode,
        encoded_data: &[u8],
        byte_idx: &mut usize,
        bit_pos: &mut usize,
    ) -> Result<Option<u8>> {
        let mut current_node = root;
        loop {
            match current_node {
                HuffmanNode::Leaf {
                    symbol, frequency, ..
                } => {
                    if *frequency == 0 {
                        return Err(ZiporaError::invalid_data(
                            "Unassigned Huffman codeword in stream",
                        ));
                    }
                    return Ok(Some(*symbol));
                }
                HuffmanNode::Internal { left, right, .. } => {
                    let Some(&b) = encoded_data.get(*byte_idx) else {
                        return Ok(None);
                    };
                    let bit = ((b >> *bit_pos) & 1) != 0;
                    let next_bit = *bit_pos + 1;
                    *byte_idx += next_bit >> 3;
                    *bit_pos = next_bit & 7;
                    current_node = if bit { right } else { left };
                }
            }
        }
    }

    /// Decode Huffman-encoded data
    pub fn decode(&self, encoded_data: &[u8], output_length: usize) -> Result<Vec<u8>> {
        if output_length == 0 {
            return Ok(Vec::new());
        }
        if encoded_data.is_empty() {
            return Err(ZiporaError::invalid_data(
                "Empty encoded data for non-zero output_length",
            ));
        }

        let root = match self.tree.root() {
            Some(root) => root,
            None => return Err(ZiporaError::invalid_data("Empty Huffman tree")),
        };

        let max_plausible = encoded_data.len().saturating_mul(64);
        if output_length > max_plausible {
            return Err(ZiporaError::invalid_data(format!(
                "Implausible output length {} for input length {}",
                output_length,
                encoded_data.len()
            )));
        }

        if let HuffmanNode::Leaf { symbol, .. } = root {
            return self.decode_single_symbol(*symbol, encoded_data, output_length);
        }

        let mut result = vec![0u8; output_length];
        let mut out_pos: usize = 0;
        let mut byte_idx: usize = 0;
        let mut bit_pos: usize = 0;

        let lut2_opt = if !self.can_pair {
            None
        } else if let Some(cached) = self.fast_lut2.get() {
            cached.as_deref()
        } else if output_length >= FAST_LUT2_ONCE_MIN_OUTPUT {
            self.fast_lut2
                .get_or_init(|| build_fast_lut2(&self.fast_lut))
                .as_deref()
        } else if output_length >= FAST_LUT2_REUSE_MIN_CALL_OUTPUT {
            if self.decoded_bytes.load(Ordering::Relaxed) >= FAST_LUT2_REUSE_MIN_BYTES {
                self.fast_lut2
                    .get_or_init(|| build_fast_lut2(&self.fast_lut))
                    .as_deref()
            } else {
                self.decoded_bytes
                    .fetch_add(output_length, Ordering::Relaxed);
                None
            }
        } else {
            None
        };

        if let Some(lut2) = lut2_opt {
            // Fast path: Variant-4 branchless 64-bit refill, 5 lookups (up to 10 symbols) per reload.
            // Each reload yields 64 - bit_pos >= 57 valid bits, and 5 * FAST_LUT_BITS (55) <= 57.
            while out_pos + 10 <= output_length {
                let Some(chunk) = encoded_data
                    .get(byte_idx..byte_idx + 8)
                    .and_then(|s| s.first_chunk::<8>())
                else {
                    break;
                };
                let mut bit_buf = u64::from_le_bytes(*chunk) >> bit_pos;
                let e0 = lut2[(bit_buf & FAST_LUT_MASK) as usize];
                bit_buf >>= e0.total_bits;
                let e1 = lut2[(bit_buf & FAST_LUT_MASK) as usize];
                bit_buf >>= e1.total_bits;
                let e2 = lut2[(bit_buf & FAST_LUT_MASK) as usize];
                bit_buf >>= e2.total_bits;
                let e3 = lut2[(bit_buf & FAST_LUT_MASK) as usize];
                bit_buf >>= e3.total_bits;
                let e4 = lut2[(bit_buf & FAST_LUT_MASK) as usize];

                if (e0.count != 0)
                    & (e1.count != 0)
                    & (e2.count != 0)
                    & (e3.count != 0)
                    & (e4.count != 0)
                {
                    let dst = &mut result[out_pos..out_pos + 10];
                    // Since every `e.count` is 1 or 2, `1 + ((e.count - 1) & 1)` proves to LLVM
                    // that `p4 <= 8` (`p4 + 1 <= 9 < 10`), eliminating all slice bounds checks.
                    let c0 = 1 + ((e0.count.wrapping_sub(1) & 1) as usize);
                    let c1 = 1 + ((e1.count.wrapping_sub(1) & 1) as usize);
                    let c2 = 1 + ((e2.count.wrapping_sub(1) & 1) as usize);
                    let c3 = 1 + ((e3.count.wrapping_sub(1) & 1) as usize);
                    let c4 = 1 + ((e4.count.wrapping_sub(1) & 1) as usize);
                    dst[0] = e0.sym0;
                    dst[1] = e0.sym1;
                    let p1 = c0;
                    dst[p1] = e1.sym0;
                    dst[p1 + 1] = e1.sym1;
                    let p2 = p1 + c1;
                    dst[p2] = e2.sym0;
                    dst[p2 + 1] = e2.sym1;
                    let p3 = p2 + c2;
                    dst[p3] = e3.sym0;
                    dst[p3 + 1] = e3.sym1;
                    let p4 = p3 + c3;
                    dst[p4] = e4.sym0;
                    dst[p4 + 1] = e4.sym1;
                    out_pos += p4 + c4;

                    let consumed = e0.total_bits as usize
                        + e1.total_bits as usize
                        + e2.total_bits as usize
                        + e3.total_bits as usize
                        + e4.total_bits as usize;
                    let next_bits = bit_pos + consumed;
                    byte_idx += next_bits >> 3;
                    bit_pos = next_bits & 7;
                } else if e0.count != 0 {
                    let c0 = 1 + ((e0.count.wrapping_sub(1) & 1) as usize);
                    result[out_pos] = e0.sym0;
                    if c0 == 2 {
                        result[out_pos + 1] = e0.sym1;
                    }
                    out_pos += c0;
                    let next_bits = bit_pos + e0.total_bits as usize;
                    byte_idx += next_bits >> 3;
                    bit_pos = next_bits & 7;
                } else {
                    match Self::decode_long_symbol_v4(
                        root,
                        encoded_data,
                        &mut byte_idx,
                        &mut bit_pos,
                    )? {
                        Some(sym) => {
                            result[out_pos] = sym;
                            out_pos += 1;
                        }
                        None => break,
                    }
                }
            }
        } else {
            // Single-symbol fast path: branchless 64-bit Variant-4 refill over 4 KiB `fast_lut`,
            // 5 symbols per reload (5 * 11 = 55 <= 57). Used for short one-shot messages and
            // uniform / near-uniform distributions where 2-symbol pairing rarely fires.
            let lut = &self.fast_lut;
            while out_pos + 5 <= output_length {
                let Some(chunk) = encoded_data
                    .get(byte_idx..byte_idx + 8)
                    .and_then(|s| s.first_chunk::<8>())
                else {
                    break;
                };
                let mut bit_buf = u64::from_le_bytes(*chunk) >> bit_pos;
                let e0 = lut[(bit_buf & FAST_LUT_MASK) as usize];
                bit_buf >>= e0.bit_len;
                let e1 = lut[(bit_buf & FAST_LUT_MASK) as usize];
                bit_buf >>= e1.bit_len;
                let e2 = lut[(bit_buf & FAST_LUT_MASK) as usize];
                bit_buf >>= e2.bit_len;
                let e3 = lut[(bit_buf & FAST_LUT_MASK) as usize];
                bit_buf >>= e3.bit_len;
                let e4 = lut[(bit_buf & FAST_LUT_MASK) as usize];

                if (e0.bit_len != 0)
                    & (e1.bit_len != 0)
                    & (e2.bit_len != 0)
                    & (e3.bit_len != 0)
                    & (e4.bit_len != 0)
                {
                    let dst = &mut result[out_pos..out_pos + 5];
                    dst[0] = e0.symbol;
                    dst[1] = e1.symbol;
                    dst[2] = e2.symbol;
                    dst[3] = e3.symbol;
                    dst[4] = e4.symbol;
                    out_pos += 5;
                    let consumed = e0.bit_len as usize
                        + e1.bit_len as usize
                        + e2.bit_len as usize
                        + e3.bit_len as usize
                        + e4.bit_len as usize;
                    let next_bits = bit_pos + consumed;
                    byte_idx += next_bits >> 3;
                    bit_pos = next_bits & 7;
                } else if e0.bit_len != 0 {
                    result[out_pos] = e0.symbol;
                    out_pos += 1;
                    let next_bits = bit_pos + e0.bit_len as usize;
                    byte_idx += next_bits >> 3;
                    bit_pos = next_bits & 7;
                } else {
                    match Self::decode_long_symbol_v4(
                        root,
                        encoded_data,
                        &mut byte_idx,
                        &mut bit_pos,
                    )? {
                        Some(sym) => {
                            result[out_pos] = sym;
                            out_pos += 1;
                        }
                        None => break,
                    }
                }
            }
        }

        // Convert exact `(byte_idx, bit_pos)` into bit-buffer state for the final tail.
        let mut bit_buf: u64 = 0;
        let mut bits_in_buf: u32 = 0;
        if bit_pos > 0
            && let Some(&b) = encoded_data.get(byte_idx)
        {
            bit_buf = (b as u64) >> bit_pos;
            bits_in_buf = (8 - bit_pos) as u32;
            byte_idx += 1;
        }

        while out_pos < output_length {
            if bits_in_buf <= 32 {
                if let Some(chunk) = encoded_data
                    .get(byte_idx..byte_idx + 4)
                    .and_then(|s| s.first_chunk::<4>())
                {
                    bit_buf |= (u32::from_le_bytes(*chunk) as u64) << bits_in_buf;
                    bits_in_buf += 32;
                    byte_idx += 4;
                } else {
                    while bits_in_buf <= 56 {
                        if let Some(&b) = encoded_data.get(byte_idx) {
                            bit_buf |= (b as u64) << bits_in_buf;
                            bits_in_buf += 8;
                            byte_idx += 1;
                        } else {
                            break;
                        }
                    }
                }
            }

            let entry = self.fast_lut[(bit_buf & FAST_LUT_MASK) as usize];
            let len = entry.bit_len as u32;
            if len > 0 && bits_in_buf >= len {
                result[out_pos] = entry.symbol;
                out_pos += 1;
                bit_buf >>= len;
                bits_in_buf -= len;
                continue;
            }

            // Fallback to tree walk for codes > FAST_LUT_BITS or end-of-stream partial byte
            let mut current_node = root;
            let mut found = false;
            loop {
                match current_node {
                    HuffmanNode::Leaf {
                        symbol, frequency, ..
                    } => {
                        if *frequency == 0 {
                            return Err(ZiporaError::invalid_data(
                                "Unassigned Huffman codeword in stream",
                            ));
                        }
                        result[out_pos] = *symbol;
                        out_pos += 1;
                        found = true;
                        break;
                    }
                    HuffmanNode::Internal { left, right, .. } => {
                        if bits_in_buf == 0 {
                            if let Some(&b) = encoded_data.get(byte_idx) {
                                bit_buf = b as u64;
                                bits_in_buf = 8;
                                byte_idx += 1;
                            } else {
                                break;
                            }
                        }
                        let bit = (bit_buf & 1) != 0;
                        bit_buf >>= 1;
                        bits_in_buf -= 1;
                        current_node = if bit { right } else { left };
                    }
                }
            }
            if !found {
                break;
            }
        }

        if out_pos != output_length {
            return Err(ZiporaError::invalid_data(format!(
                "Decoded length {} != expected {}",
                out_pos, output_length
            )));
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entropy::huffman::HuffmanEncoder;

    #[test]
    fn test_huffman_decoder_oversized_claim_rejection() {
        let encoder = HuffmanEncoder::new(b"hello world").unwrap();
        let encoded = encoder.encode(b"hello world").unwrap();
        let tree = encoder.tree().clone();
        let decoder = HuffmanDecoder::new(tree);

        // Claiming 1_000_000 output_length for an 11-byte input should be rejected by plausibility check
        let res = decoder.decode(&encoded, 1_000_000);
        assert!(res.is_err());
        assert!(
            res.unwrap_err()
                .to_string()
                .contains("Implausible output length")
        );
    }

    #[test]
    fn test_t35_huffman_decoder_send_sync_and_v4_edge_cases() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<HuffmanDecoder>();

        // 1. Skewed text exercising both 1-symbol (< 2048) and 2-symbol (>= 2048) Variant-4 loops,
        //    plus reusing the initialized `fast_lut2` on a subsequent short decode.
        let sample = b"the quick brown fox jumps over the lazy dog; zipora huffman o0! ";
        let encoder = HuffmanEncoder::new(sample).unwrap();
        let decoder = HuffmanDecoder::new(encoder.tree().clone());
        assert!(decoder.can_pair);

        let sizes: &[usize] = if cfg!(miri) {
            &[0, 1, 2, 5, 9, 10, 11, 64]
        } else {
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 63, 64, 65, 300, 1000, 2047, 2048,
                2049, 4096, 8192,
            ]
        };
        for &len in sizes {
            let input: Vec<u8> = sample.iter().copied().cycle().take(len).collect();
            let encoded = encoder.encode(&input).unwrap();
            let decoded = decoder.decode(&encoded, len).unwrap();
            assert_eq!(decoded, input, "skewed roundtrip len={len}");
        }
        // Re-decode a short input after `fast_lut2` is populated.
        if !cfg!(miri) {
            let short = &sample[..19];
            let enc_short = encoder.encode(short).unwrap();
            assert_eq!(decoder.decode(&enc_short, short.len()).unwrap(), short);
        }

        // 2. Uniform 256-symbol distribution (every code is 8 bits => `can_pair == false`).
        let uniform_train: Vec<u8> = (0u8..=255).collect();
        let u_enc = HuffmanEncoder::new(&uniform_train).unwrap();
        let u_dec = HuffmanDecoder::new(u_enc.tree().clone());
        assert!(!u_dec.can_pair);
        let u_len = if cfg!(miri) { 64 } else { 4096 };
        let u_in: Vec<u8> = (0..u_len).map(|i| (i & 0xFF) as u8).collect();
        let u_encoded = u_enc.encode(&u_in).unwrap();
        assert_eq!(u_dec.decode(&u_encoded, u_len).unwrap(), u_in);

        // 3. Long codes (> FAST_LUT_BITS = 11) via Fibonacci frequencies.
        let mut fib_freqs = [0u32; 256];
        let mut a = 1u32;
        let mut b = 1u32;
        for slot in fib_freqs.iter_mut().take(18) {
            *slot = a;
            let next = a.saturating_add(b);
            a = b;
            b = next;
        }
        let fib_tree = HuffmanTree::from_frequencies(&fib_freqs).unwrap();
        assert!(fib_tree.max_code_length() > FAST_LUT_BITS as usize);
        let fib_enc = HuffmanEncoder::from_tree(fib_tree.clone());
        let fib_dec = HuffmanDecoder::new(fib_tree);
        let fib_len = if cfg!(miri) { 64 } else { 3000 };
        let fib_in: Vec<u8> = (0..fib_len).map(|i| (i % 18) as u8).collect();
        let fib_encoded = fib_enc.encode(&fib_in).unwrap();
        assert_eq!(fib_dec.decode(&fib_encoded, fib_len).unwrap(), fib_in);

        // 4. Single-symbol fast validation (full bytes, partial trailing bits, corruption, truncation).
        let single_enc = HuffmanEncoder::new(&[0x5Au8; 32]).unwrap();
        let single_dec = HuffmanDecoder::new(single_enc.tree().clone());
        for &len in &[0usize, 1, 7, 8, 9, 15, 16, 17, 100] {
            let plain = vec![0x5Au8; len];
            let enc = single_enc.encode(&plain).unwrap();
            assert_eq!(single_dec.decode(&enc, len).unwrap(), plain);
            if len > 0 {
                // Corrupt a bit inside the valid region -> must error.
                let mut bad = enc.clone();
                bad[0] ^= 1;
                assert!(single_dec.decode(&bad, len).is_err());
                // Truncated stream -> must error.
                assert!(single_dec.decode(&enc[..enc.len() - 1], len).is_err());
            }
        }
        // Corrupt a trailing valid bit in the partial last byte (len = 9 -> bit 0 of byte 1).
        let mut bad_tail = single_enc.encode(&[0x5Au8; 9]).unwrap();
        bad_tail[1] ^= 1;
        assert!(single_dec.decode(&bad_tail, 9).is_err());

        // 5. Truncated multi-symbol streams must be rejected cleanly on both fast_lut and fast_lut2.
        let trunc_len = if cfg!(miri) { 64 } else { 2500 };
        let trunc_in: Vec<u8> = sample.iter().copied().cycle().take(trunc_len).collect();
        let trunc_enc = encoder.encode(&trunc_in).unwrap();
        for cut in [0, 1, 7, 8, trunc_enc.len() / 2, trunc_enc.len() - 1] {
            assert!(
                decoder.decode(&trunc_enc[..cut], trunc_len).is_err(),
                "truncated stream at {cut}/{} must fail",
                trunc_enc.len()
            );
        }
    }

    #[test]
    fn test_t35_r1_fast_lut2_oneshot_and_reuse_gating() {
        let sample = b"the quick brown fox jumps over the lazy dog; zipora huffman o0! ";
        let encoder = HuffmanEncoder::new(sample).unwrap();

        // One-shot medium decodes (< FAST_LUT2_ONCE_MIN_OUTPUT) must NOT build fast_lut2.
        for &n in &[512usize, 2048, 3000, 4096] {
            let input: Vec<u8> = sample.iter().copied().cycle().take(n).collect();
            let encoded = encoder.encode(&input).unwrap();
            let decoder = HuffmanDecoder::new(encoder.tree().clone());
            assert!(decoder.can_pair);
            assert_eq!(decoder.decode(&encoded, n).unwrap(), input);
            assert!(
                decoder.fast_lut2.get().is_none(),
                "one-shot decode of {n} B should skip fast_lut2 build"
            );
            assert_eq!(decoder.decoded_bytes.load(Ordering::Relaxed), n);
        }

        // One-shot large decode (>= FAST_LUT2_ONCE_MIN_OUTPUT) builds fast_lut2 immediately.
        if !cfg!(miri) {
            let large: Vec<u8> = sample
                .iter()
                .copied()
                .cycle()
                .take(FAST_LUT2_ONCE_MIN_OUTPUT)
                .collect();
            let enc_large = encoder.encode(&large).unwrap();
            let decoder = HuffmanDecoder::new(encoder.tree().clone());
            assert_eq!(
                decoder
                    .decode(&enc_large, FAST_LUT2_ONCE_MIN_OUTPUT)
                    .unwrap(),
                large
            );
            assert!(
                decoder.fast_lut2.get().is_some(),
                "one-shot decode >= FAST_LUT2_ONCE_MIN_OUTPUT must build fast_lut2"
            );
        }

        // Reused decoder on 2048 B blocks promotes to fast_lut2 once cumulative decoded
        // bytes reach FAST_LUT2_REUSE_MIN_BYTES (4096), and stops incrementing afterwards.
        let blk_len = 2048usize;
        let blk: Vec<u8> = sample.iter().copied().cycle().take(blk_len).collect();
        let enc_blk = encoder.encode(&blk).unwrap();
        let reused = HuffmanDecoder::new(encoder.tree().clone());
        assert_eq!(reused.decode(&enc_blk, blk_len).unwrap(), blk);
        assert!(reused.fast_lut2.get().is_none());
        assert_eq!(reused.decode(&enc_blk, blk_len).unwrap(), blk);
        assert!(reused.fast_lut2.get().is_none());
        assert_eq!(reused.decoded_bytes.load(Ordering::Relaxed), 4096);
        // Third call sees prev == 4096 >= FAST_LUT2_REUSE_MIN_BYTES and builds fast_lut2.
        assert_eq!(reused.decode(&enc_blk, blk_len).unwrap(), blk);
        assert!(reused.fast_lut2.get().is_some());
        // Fourth call takes cached branch without touching decoded_bytes.
        assert_eq!(reused.decode(&enc_blk, blk_len).unwrap(), blk);
        assert_eq!(reused.decoded_bytes.load(Ordering::Relaxed), 4096);

        // Tiny repeated decodes (< FAST_LUT2_REUSE_MIN_CALL_OUTPUT) never track or build.
        let tiny: Vec<u8> = sample.iter().copied().cycle().take(64).collect();
        let enc_tiny = encoder.encode(&tiny).unwrap();
        let tiny_dec = HuffmanDecoder::new(encoder.tree().clone());
        for _ in 0..10 {
            assert_eq!(tiny_dec.decode(&enc_tiny, 64).unwrap(), tiny);
        }
        assert!(tiny_dec.fast_lut2.get().is_none());
        assert_eq!(tiny_dec.decoded_bytes.load(Ordering::Relaxed), 0);
    }
}
