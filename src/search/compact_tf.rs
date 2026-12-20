//! Lossless 64-posting block-packed term frequency storage (`w ∈ {0, 1, 2, 3, 4, 5, 8, 16}`).

use crate::error::{Result, ZiporaError};

/// Fixed block size matching `BMW_BLOCK_SIZE` (64 postings per block).
pub(crate) const TF_BLOCK_SIZE: usize = 64;

/// Maximum byte offset representable in the 29-bit offset field (`512 MiB`).
const MAX_TF_DATA_OFFSET: usize = 1usize << 29;

/// Lossless 64-doc block-packed term frequency storage.
///
/// Each block stores `tf - 1` at the minimum bit width from `{0, 1, 2, 3, 4, 5, 8, 16}`
/// (3-bit width code `0..=7` packed with a 29-bit byte offset into one `u32` per block).
/// When every posting in a term has `tf == 1`, both `block_meta` and `data` are empty (`0` B).
/// When non-empty, `data` carries one trailing zero padding byte so 2-byte little-endian
/// reads on 3-bit and 5-bit elements never cross the end of `data`.
#[derive(Debug, Clone)]
pub(crate) struct CompactTfList {
    block_meta: Box<[u32]>,
    data: Box<[u8]>,
}

impl CompactTfList {
    #[inline]
    fn width_code(max_m1: u16) -> (u8, usize) {
        if max_m1 == 0 {
            (0, 0)
        } else if max_m1 <= 1 {
            (1, 1)
        } else if max_m1 <= 3 {
            (2, 2)
        } else if max_m1 <= 7 {
            (3, 3)
        } else if max_m1 <= 15 {
            (4, 4)
        } else if max_m1 <= 31 {
            (5, 5)
        } else if max_m1 <= 255 {
            (6, 8)
        } else {
            (7, 16)
        }
    }

    pub(crate) fn from_tfs(tfs: &[u16]) -> Result<Self> {
        if tfs.contains(&0) {
            return Err(ZiporaError::invalid_data("term frequency must be >= 1"));
        }
        if tfs.iter().all(|&t| t == 1) {
            return Ok(Self {
                block_meta: Box::new([]),
                data: Box::new([]),
            });
        }

        let num_blocks = tfs.len().div_ceil(TF_BLOCK_SIZE);
        let mut block_meta = Vec::with_capacity(num_blocks);
        let mut data = Vec::new();

        for chunk in tfs.chunks(TF_BLOCK_SIZE) {
            let max_m1 = chunk.iter().copied().max().unwrap_or(1) - 1;
            let (wc, w) = Self::width_code(max_m1);
            if data.len() >= MAX_TF_DATA_OFFSET {
                return Err(ZiporaError::invalid_data(
                    "CompactTfList payload offset exceeds 29-bit limit (512 MiB)",
                ));
            }
            let off = data.len() as u32;
            block_meta.push(((wc as u32) << 29) | off);
            if w == 0 {
                continue;
            }

            let n = chunk.len();
            let total_bytes = (n * w).div_ceil(8);
            let start = data.len();
            data.resize(start + total_bytes, 0);

            match wc {
                1 => {
                    for (i, &tf) in chunk.iter().enumerate() {
                        data[start + (i >> 3)] |= ((tf - 1) as u8 & 1) << (i & 7);
                    }
                }
                2 => {
                    for (i, &tf) in chunk.iter().enumerate() {
                        data[start + (i >> 2)] |= ((tf - 1) as u8 & 3) << ((i & 3) * 2);
                    }
                }
                3 | 5 => {
                    let mut bit_pos = 0usize;
                    for &tf in chunk {
                        let val = (tf - 1) as u32;
                        let bi = start + (bit_pos >> 3);
                        let bo = bit_pos & 7;
                        let shifted = val << bo;
                        data[bi] |= shifted as u8;
                        if bo + w > 8 {
                            data[bi + 1] |= (shifted >> 8) as u8;
                        }
                        bit_pos += w;
                    }
                }
                4 => {
                    for (i, &tf) in chunk.iter().enumerate() {
                        data[start + (i >> 1)] |= ((tf - 1) as u8 & 0xF) << ((i & 1) * 4);
                    }
                }
                6 => {
                    for (i, &tf) in chunk.iter().enumerate() {
                        data[start + i] = (tf - 1) as u8;
                    }
                }
                _ => {
                    for (i, &tf) in chunk.iter().enumerate() {
                        let b = (tf - 1).to_le_bytes();
                        data[start + i * 2] = b[0];
                        data[start + i * 2 + 1] = b[1];
                    }
                }
            }
        }

        // Trailing zero padding byte so 2-byte LE reads in 3-bit and 5-bit `get` /
        // `decode_block` never cross the end of `data`.
        data.push(0);

        Ok(Self {
            block_meta: block_meta.into_boxed_slice(),
            data: data.into_boxed_slice(),
        })
    }

    #[inline]
    pub(crate) fn mem_bytes(&self) -> usize {
        self.block_meta.len() * std::mem::size_of::<u32>() + self.data.len()
    }

    #[inline(always)]
    pub(crate) fn get(&self, idx: usize) -> u16 {
        if self.block_meta.is_empty() {
            return 1;
        }
        let blk = idx >> 6;
        let off = idx & 63;
        let desc = self.block_meta[blk];
        let wc = desc >> 29;
        let base = (desc & 0x1FFF_FFFF) as usize;
        let m1: u16 = match wc {
            0 => 0,
            1 => ((self.data[base + (off >> 3)] >> (off & 7)) & 1) as u16,
            2 => ((self.data[base + (off >> 2)] >> ((off & 3) * 2)) & 3) as u16,
            3 => {
                let bp = off * 3;
                let bi = base + (bp >> 3);
                let raw = u16::from_le_bytes([self.data[bi], self.data[bi + 1]]);
                (raw >> (bp & 7)) & 7
            }
            4 => ((self.data[base + (off >> 1)] >> ((off & 1) * 4)) & 0xF) as u16,
            5 => {
                let bp = off * 5;
                let bi = base + (bp >> 3);
                let raw = u16::from_le_bytes([self.data[bi], self.data[bi + 1]]);
                (raw >> (bp & 7)) & 0x1F
            }
            6 => self.data[base + off] as u16,
            _ => u16::from_le_bytes([self.data[base + off * 2], self.data[base + off * 2 + 1]]),
        };
        m1 + 1
    }

    #[inline(always)]
    pub(crate) fn decode_block(&self, blk: usize, count: usize, out: &mut [u16; TF_BLOCK_SIZE]) {
        if self.block_meta.is_empty() {
            out[..count].fill(1);
            return;
        }
        let desc = self.block_meta[blk];
        let wc = desc >> 29;
        let base = (desc & 0x1FFF_FFFF) as usize;
        match wc {
            0 => out[..count].fill(1),
            1 => {
                let bytes = &self.data[base..base + count.div_ceil(8)];
                let mut i = 0;
                for &b in bytes {
                    let lim = (count - i).min(8);
                    for bit in 0..lim {
                        out[i + bit] = (((b >> bit) & 1) as u16) + 1;
                    }
                    i += lim;
                }
            }
            2 => {
                let bytes = &self.data[base..base + count.div_ceil(4)];
                let mut i = 0;
                for &b in bytes {
                    let lim = (count - i).min(4);
                    for j in 0..lim {
                        out[i + j] = (((b >> (j * 2)) & 3) as u16) + 1;
                    }
                    i += lim;
                }
            }
            3 => {
                for (i, slot) in out[..count].iter_mut().enumerate() {
                    let bp = i * 3;
                    let bi = base + (bp >> 3);
                    let raw = u16::from_le_bytes([self.data[bi], self.data[bi + 1]]);
                    *slot = ((raw >> (bp & 7)) & 7) + 1;
                }
            }
            4 => {
                let bytes = &self.data[base..base + count.div_ceil(2)];
                let mut i = 0;
                for &b in bytes {
                    out[i] = ((b & 0xF) as u16) + 1;
                    if i + 1 < count {
                        out[i + 1] = ((b >> 4) as u16) + 1;
                    }
                    i += 2;
                }
            }
            5 => {
                let mut i = 0;
                let mut p = base;
                while i + 8 <= count {
                    let word = (self.data[p] as u64)
                        | ((self.data[p + 1] as u64) << 8)
                        | ((self.data[p + 2] as u64) << 16)
                        | ((self.data[p + 3] as u64) << 24)
                        | ((self.data[p + 4] as u64) << 32);
                    for j in 0..8 {
                        out[i + j] = (((word >> (j * 5)) & 0x1F) as u16) + 1;
                    }
                    i += 8;
                    p += 5;
                }
                for (off, slot) in out[i..count].iter_mut().enumerate() {
                    let bp = (i + off) * 5;
                    let bi = base + (bp >> 3);
                    let raw = u16::from_le_bytes([self.data[bi], self.data[bi + 1]]);
                    *slot = ((raw >> (bp & 7)) & 0x1F) + 1;
                }
            }
            6 => {
                for (slot, &b) in out[..count].iter_mut().zip(&self.data[base..base + count]) {
                    *slot = (b as u16) + 1;
                }
            }
            _ => {
                for (i, slot) in out[..count].iter_mut().enumerate() {
                    let p = base + i * 2;
                    *slot = u16::from_le_bytes([self.data[p], self.data[p + 1]]) + 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards `width_code` selection, per-width bit packing (`wc = 0..=7`), exact byte
    /// footprint per block, `get()`, and `decode_block()` (pre-filled with `0xAAAA` so a
    /// skipped write cannot pass vacuously). Fails if any width encoder/decoder is broken.
    #[test]
    fn test_compact_tf_all_eight_widths_roundtrip() {
        let cases: &[(u8, u16, usize)] = &[
            (0, 1, 0),
            (1, 2, 8),
            (2, 4, 16),
            (3, 8, 24),
            (4, 16, 32),
            (5, 32, 40),
            (6, 256, 64),
            (7, u16::MAX, 128),
        ];
        for &(expected_wc, max_tf, expected_blk0_bytes) in cases {
            let mut tfs = Vec::with_capacity(TF_BLOCK_SIZE + 1);
            for i in 0..TF_BLOCK_SIZE {
                let v = if i == TF_BLOCK_SIZE - 1 {
                    max_tf
                } else if max_tf == 1 {
                    1
                } else {
                    1 + ((i as u16 * 13) % max_tf)
                };
                tfs.push(v);
            }
            // Block 1 has tf = 2 so even wc == 0 exercises block-level width 0 rather than
            // the whole-list all-ones fast path.
            tfs.push(2);

            let list = CompactTfList::from_tfs(&tfs).unwrap();
            assert_eq!(list.block_meta.len(), 2);
            assert_eq!((list.block_meta[0] >> 29) as u8, expected_wc);
            let blk1_off = (list.block_meta[1] & 0x1FFF_FFFF) as usize;
            assert_eq!(blk1_off, expected_blk0_bytes);

            for (i, &want) in tfs.iter().enumerate() {
                assert_eq!(list.get(i), want, "get mismatch wc={expected_wc} i={i}");
            }
            let mut buf = [0xAAAAu16; TF_BLOCK_SIZE];
            list.decode_block(0, TF_BLOCK_SIZE, &mut buf);
            assert_eq!(&buf[..], &tfs[..TF_BLOCK_SIZE]);
            buf.fill(0xAAAA);
            list.decode_block(1, 1, &mut buf);
            assert_eq!(buf[0], 2);
            assert_eq!(buf[1], 0xAAAA);
        }
    }

    /// Guards chunking and partial tail-block packing across boundary lengths 63, 64, 65
    /// (plus 0, 1, 128, 129) for every non-zero width, including the 5-bit tail loop after
    /// the 8-element unrolled path. Fails if tail byte sizing or remainder unpacking breaks.
    #[test]
    fn test_compact_tf_lengths_63_64_65_and_boundaries() {
        for &max_tf in &[2u16, 4, 8, 16, 32, 256, u16::MAX] {
            for &len in &[0usize, 1, 63, 64, 65, 128, 129] {
                let tfs: Vec<u16> = (0..len)
                    .map(|i| {
                        if i + 1 == len {
                            max_tf
                        } else {
                            1 + ((i as u16 * 7) % max_tf)
                        }
                    })
                    .collect();
                let list = CompactTfList::from_tfs(&tfs).unwrap();
                for (i, &want) in tfs.iter().enumerate() {
                    assert_eq!(list.get(i), want, "len={len} max_tf={max_tf} i={i}");
                }
                let mut buf = [0xAAAAu16; TF_BLOCK_SIZE];
                for (blk, chunk) in tfs.chunks(TF_BLOCK_SIZE).enumerate() {
                    buf.fill(0xAAAA);
                    list.decode_block(blk, chunk.len(), &mut buf);
                    assert_eq!(&buf[..chunk.len()], chunk);
                }
            }
        }
    }

    /// Guards the whole-list all-ones fast path (`0` bytes allocated). Fails immediately
    /// if the all-ones early return is removed (`mem_bytes()` becomes `>= 17`).
    #[test]
    fn test_compact_tf_all_ones_uses_zero_bytes() {
        let ones = vec![1u16; 200];
        let list = CompactTfList::from_tfs(&ones).unwrap();
        assert_eq!(list.mem_bytes(), 0);
        assert!(list.block_meta.is_empty());
        assert!(list.data.is_empty());
        for i in 0..ones.len() {
            assert_eq!(list.get(i), 1);
        }
        let mut buf = [0xAAAAu16; TF_BLOCK_SIZE];
        list.decode_block(0, TF_BLOCK_SIZE, &mut buf);
        assert!(buf.iter().all(|&v| v == 1));
    }

    /// Guards the trailing zero padding byte required by 2-byte LE reads on the final
    /// element of 3-bit and 5-bit blocks. Fails (and panics on OOB) if `data.push(0)`
    /// is removed.
    #[test]
    fn test_compact_tf_last_element_3bit_and_5bit_reads_padding_byte() {
        for &(w, max_tf) in &[(3usize, 8u16), (5, 32)] {
            for &len in &[1usize, 3, 7, 8, 63, 64] {
                let mut tfs = vec![1u16; len];
                tfs[len - 1] = max_tf;
                let list = CompactTfList::from_tfs(&tfs).unwrap();
                let packed_bytes = (len * w).div_ceil(8);
                assert_eq!(list.data.len(), packed_bytes + 1);
                assert_eq!(list.data[packed_bytes], 0);
                let last_bi = ((len - 1) * w) >> 3;
                if len == 1 || len == 64 {
                    assert_eq!(last_bi + 1, packed_bytes);
                }
                assert_eq!(list.get(len - 1), max_tf);
                let mut buf = [0xAAAAu16; TF_BLOCK_SIZE];
                list.decode_block(0, len, &mut buf);
                assert_eq!(&buf[..len], &tfs[..]);
            }
        }
    }

    /// Guards rejection of `tf == 0` in `CompactTfList::from_tfs`. Fails if the zero
    /// check is removed (would underflow `0 - 1` or silently succeed).
    #[test]
    fn test_compact_tf_rejects_zero_tf() {
        let err = CompactTfList::from_tfs(&[1, 0, 2]).unwrap_err();
        assert!(err.to_string().contains(">= 1"), "unexpected error: {err}");
    }
}
