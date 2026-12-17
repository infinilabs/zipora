//! Compact 2048-bit-block rank/select structure (`< 4.0%` space overhead, 100% safe Rust).
//!
//! Layout:
//! - Raw bit storage in 64-byte-aligned `Block512([u64; 8])` chunks (zero split cache lines).
//! - 3-level hierarchy: `L1` `u64` superblock totals every `2^32` bits, `L2` 8-byte entries
//!   (`base: u32` relative to L1 + `sub: u32` packing 10+11+11-bit cumulative 512-bit counts = `3.125%`),
//!   and optional `u32` L2-block select1/select0 sample arrays (`0.78125%` combined at rate `4096`).

use crate::algorithms::bit_ops::select_in_word;
use crate::error::{Result, ZiporaError};
use crate::succinct::BitVector;
use crate::succinct::rank_select::RankSelectOps;

/// Default select sample interval (one `u32` L2 block index per `4096` ones/zeros = `0.78125%` total).
pub const DEFAULT_SAMPLE_RATE: usize = 4096;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct Block512([u64; 8]);

/// Packed 8-byte L2 entry: low 32 bits hold `base` (ones relative to L1), high 32 bits hold
/// `sub = s3 | (s2 << 11) | (s1 << 22)` (`s1 <= 512` in 10 bits, `s2 <= 1024` and `s3 <= 1536`
/// in 11 bits each) so `rank1` extracts the sub-block offset branchlessly with zero LUT loads.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
struct L2Entry(u64);

impl L2Entry {
    #[inline(always)]
    const fn new(base: u32, sub: u32) -> Self {
        Self((base as u64) | ((sub as u64) << 32))
    }

    #[inline(always)]
    const fn base(self) -> u32 {
        self.0 as u32
    }

    #[inline(always)]
    const fn sub(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

#[derive(Clone, Debug)]
struct RankSelect2048Core<const L1_SHIFT: u32> {
    blocks: Box<[Block512]>,
    l1: Box<[u64]>,
    l2: Box<[L2Entry]>,
    select1_samples: Box<[u32]>,
    select0_samples: Box<[u32]>,
    sample_rate: usize,
    sample_shift: u32,
    sample_is_pow2: bool,
    len_bits: usize,
    total_ones: usize,
    num_l2: usize,
}

impl<const L1_SHIFT: u32> RankSelect2048Core<L1_SHIFT> {
    fn with_options(
        bv: BitVector,
        speed_select0: bool,
        speed_select1: bool,
        sample_rate: usize,
    ) -> Result<Self> {
        const {
            assert!(matches!(L1_SHIFT, 12..=32));
        }
        if (speed_select0 || speed_select1) && sample_rate == 0 {
            return Err(ZiporaError::invalid_data(
                "RankSelect2048 sample_rate must be > 0 when select caches are enabled".to_string(),
            ));
        }
        let len_bits = bv.len();
        let num_l2 = len_bits.div_ceil(2048);
        if num_l2 > u32::MAX as usize {
            return Err(ZiporaError::invalid_data(format!(
                "RankSelect2048 supports at most {} L2 blocks, got {num_l2}",
                u32::MAX
            )));
        }

        let num_sb = num_l2 * 4;
        let mut blocks = vec![Block512([0u64; 8]); num_sb];
        let src_blocks = bv.blocks();
        let valid_words = len_bits.div_ceil(64).min(src_blocks.len());
        for (w_idx, &src_word) in src_blocks.iter().take(valid_words).enumerate() {
            let mut w = src_word;
            if w_idx + 1 == valid_words && !len_bits.is_multiple_of(64) {
                w &= (1u64 << (len_bits % 64)) - 1;
            }
            blocks[w_idx >> 3].0[w_idx & 7] = w;
        }

        let l2_per_l1 = 1usize << (L1_SHIFT - 11);
        let max_rel_base: u64 = (1u64 << L1_SHIFT) - 2048;
        let mut l1 = Vec::with_capacity(num_l2.div_ceil(l2_per_l1) + 1);
        let mut l2 = Vec::with_capacity(num_l2 + 1);
        let mut select1_samples = Vec::new();
        let mut select0_samples = Vec::new();
        let mut next_s1: u64 = 0;
        let mut next_s0: u64 = 0;

        let mut total_ones: u64 = 0;
        let mut l1_base: u64 = 0;

        for l2_idx in 0..num_l2 {
            if l2_idx.is_multiple_of(l2_per_l1) {
                l1.push(total_ones);
                l1_base = total_ones;
            }
            let rel_base = total_ones - l1_base;
            assert!(rel_base <= max_rel_base);

            let sb_base = l2_idx * 4;
            let c0: u32 = blocks[sb_base].0.iter().map(|w| w.count_ones()).sum();
            let c1: u32 = blocks[sb_base + 1].0.iter().map(|w| w.count_ones()).sum();
            let c2: u32 = blocks[sb_base + 2].0.iter().map(|w| w.count_ones()).sum();
            let c3: u32 = blocks[sb_base + 3].0.iter().map(|w| w.count_ones()).sum();
            let s1 = c0;
            let s2 = s1 + c1;
            let s3 = s2 + c2;
            let sub = s3 | (s2 << 11) | (s1 << 22);
            l2.push(L2Entry::new(rel_base as u32, sub));

            let new_total_ones = total_ones + (s3 + c3) as u64;
            if speed_select1 {
                while next_s1 < new_total_ones {
                    select1_samples.push(l2_idx as u32);
                    next_s1 += sample_rate as u64;
                }
            }
            if speed_select0 {
                let bits_so_far = ((l2_idx as u64 + 1) << 11).min(len_bits as u64);
                let new_total_zeros = bits_so_far - new_total_ones;
                while next_s0 < new_total_zeros {
                    select0_samples.push(l2_idx as u32);
                    next_s0 += sample_rate as u64;
                }
            }
            total_ones = new_total_ones;
        }

        // Trailing sentinels preserving l2_rank1(num_l2) == total_ones with base <= max_rel_base.
        if num_l2.is_multiple_of(l2_per_l1) {
            l1.push(total_ones);
            l2.push(L2Entry::new(0, 0));
        } else {
            let rel_base = total_ones - l1_base;
            assert!(rel_base <= max_rel_base);
            l2.push(L2Entry::new(rel_base as u32, 0));
            l1.push(total_ones);
        }

        if speed_select1 && total_ones > 0 {
            select1_samples.push(num_l2 as u32);
        }
        let total_zeros = (len_bits as u64) - total_ones;
        if speed_select0 && total_zeros > 0 {
            select0_samples.push(num_l2 as u32);
        }

        let effective_sr = sample_rate.max(1);
        let sample_is_pow2 = effective_sr.is_power_of_two();
        let sample_shift = effective_sr.trailing_zeros();

        Ok(Self {
            blocks: blocks.into_boxed_slice(),
            l1: l1.into_boxed_slice(),
            l2: l2.into_boxed_slice(),
            select1_samples: select1_samples.into_boxed_slice(),
            select0_samples: select0_samples.into_boxed_slice(),
            sample_rate: effective_sr,
            sample_shift,
            sample_is_pow2,
            len_bits,
            total_ones: total_ones as usize,
            num_l2,
        })
    }

    #[inline(always)]
    fn l2_rank1(&self, l2_idx: usize) -> u64 {
        self.l1[l2_idx >> (L1_SHIFT - 11)] + self.l2[l2_idx].base() as u64
    }

    #[inline(always)]
    fn l2_rank0(&self, l2_idx: usize) -> u64 {
        debug_assert!(l2_idx < self.num_l2);
        ((l2_idx as u64) << 11) - self.l2_rank1(l2_idx)
    }

    #[inline(always)]
    fn sample_bucket(&self, k: usize) -> usize {
        if self.sample_is_pow2 {
            k >> self.sample_shift
        } else {
            k / self.sample_rate
        }
    }

    #[inline(always)]
    fn rank1(&self, pos: usize) -> usize {
        if pos >= self.len_bits {
            return self.total_ones;
        }
        // Issue the Block512 DRAM load early, then load L2 in one 64-bit read.
        let sb_idx = pos >> 9;
        let word_in_sb = (pos >> 6) & 7;
        let words = &self.blocks[sb_idx].0;
        let mut rank = (words[word_in_sb] & ((1u64 << (pos & 63)) - 1)).count_ones() as usize;

        let l2_idx = pos >> 11;
        let raw = self.l2[l2_idx].0;
        let l1_idx = l2_idx >> (L1_SHIFT - 11);
        if l1_idx != 0 {
            rank += self.l1[l1_idx] as usize;
        }
        rank += (raw as u32) as usize;
        // Branchless zero-LUT sub-block extract: sb_in_l2 == 0 shifts all 32 sub bits out (>> 33 >> 32).
        rank += (((raw >> (11 * (!sb_idx & 3))) >> 32) & 0x7FF) as usize;

        // Split at 4 words so `word_in_sb >= 4` vectorizes `words[0..4]` into a single 256-bit
        // SIMD popcount (1 load + vector pipe) while `< 4` stays purely scalar (0..3 popcnts).
        if word_in_sb < 4 {
            if word_in_sb == 0 {
                return rank;
            }
            rank += words[0].count_ones() as usize;
            if word_in_sb == 1 {
                return rank;
            }
            rank += words[1].count_ones() as usize;
            if word_in_sb == 2 {
                return rank;
            }
            return rank + words[2].count_ones() as usize;
        }
        let low4 = words[0].count_ones()
            + words[1].count_ones()
            + words[2].count_ones()
            + words[3].count_ones();
        rank += low4 as usize;
        if word_in_sb == 4 {
            return rank;
        }
        rank += words[4].count_ones() as usize;
        if word_in_sb == 5 {
            return rank;
        }
        rank += words[5].count_ones() as usize;
        if word_in_sb == 6 {
            return rank;
        }
        rank + words[6].count_ones() as usize
    }

    #[inline]
    fn rank0(&self, pos: usize) -> usize {
        pos.min(self.len_bits) - self.rank1(pos)
    }

    #[inline]
    fn select1(&self, k: usize) -> Result<usize> {
        if k >= self.total_ones {
            return Err(ZiporaError::out_of_bounds(k, self.total_ones));
        }
        let target = k as u64;
        let (mut lo, mut hi) = if !self.select1_samples.is_empty() {
            let s_idx = self.sample_bucket(k);
            let lo = self.select1_samples[s_idx] as usize;
            let hi = (self.select1_samples[s_idx + 1] as usize + 1).min(self.num_l2);
            (lo, hi)
        } else {
            let l1_idx = self.l1.partition_point(|&c| c <= target).saturating_sub(1);
            let lo = l1_idx << (L1_SHIFT - 11);
            let hi = ((l1_idx + 1) << (L1_SHIFT - 11)).min(self.num_l2);
            (lo, hi)
        };

        let l1_lo = lo >> (L1_SHIFT - 11);
        let (lo, entry, mut rem) = if l1_lo == ((hi - 1) >> (L1_SHIFT - 11)) {
            let l1_base = self.l1[l1_lo];
            let rel_target = target - l1_base;
            let l2_slice = &self.l2[lo..hi];
            let off = if l2_slice.len() <= 8 {
                let mut i = 0usize;
                while i + 1 < l2_slice.len() && (l2_slice[i + 1].base() as u64) <= rel_target {
                    i += 1;
                }
                i
            } else {
                let mut a = 0usize;
                let mut b = l2_slice.len();
                while a + 1 < b {
                    let mid = a + ((b - a) >> 1);
                    if (l2_slice[mid].base() as u64) <= rel_target {
                        a = mid;
                    } else {
                        b = mid;
                    }
                }
                a
            };
            let entry = l2_slice[off];
            (lo + off, entry, (rel_target - entry.base() as u64) as usize)
        } else {
            if hi - lo <= 8 {
                while lo + 1 < hi && self.l2_rank1(lo + 1) <= target {
                    lo += 1;
                }
            } else {
                while lo + 1 < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if self.l2_rank1(mid) <= target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            let entry = self.l2[lo];
            let rank1_lo = self.l1[lo >> (L1_SHIFT - 11)] + entry.base() as u64;
            (lo, entry, (target - rank1_lo) as usize)
        };

        let sub = entry.sub();
        let s1 = (sub >> 22) as usize;
        let s2 = ((sub >> 11) & 0x7FF) as usize;
        let s3 = (sub & 0x7FF) as usize;
        let (mut sb_in_l2, mut sb_base) = (0usize, 0usize);
        if rem >= s1 {
            sb_in_l2 = 1;
            sb_base = s1;
        }
        if rem >= s2 {
            sb_in_l2 = 2;
            sb_base = s2;
        }
        if rem >= s3 {
            sb_in_l2 = 3;
            sb_base = s3;
        }
        rem -= sb_base;

        let words = &self.blocks[lo * 4 + sb_in_l2].0;
        for (w_idx, &w) in words.iter().enumerate() {
            let pc = w.count_ones() as usize;
            if rem < pc {
                let bit = select_in_word(w, rem);
                return Ok((lo << 11) + (sb_in_l2 << 9) + (w_idx << 6) + bit);
            }
            rem -= pc;
        }
        unreachable!("k < total_ones guarantees target 1-bit exists in L2 block")
    }

    #[inline]
    fn select0(&self, k: usize) -> Result<usize> {
        let total_zeros = self.len_bits - self.total_ones;
        if k >= total_zeros {
            return Err(ZiporaError::out_of_bounds(k, total_zeros));
        }
        let target = k as u64;
        let (mut lo, mut hi) = if !self.select0_samples.is_empty() {
            let s_idx = self.sample_bucket(k);
            let lo = self.select0_samples[s_idx] as usize;
            let hi = (self.select0_samples[s_idx + 1] as usize + 1).min(self.num_l2);
            (lo, hi)
        } else {
            // Binary search L1 on zeros: zeros_before(l1_idx) = (l1_idx << L1_SHIFT) - l1[l1_idx].
            let mut l1_lo = 0usize;
            let mut l1_hi = self.l1.len() - 1;
            while l1_lo + 1 < l1_hi {
                let mid = l1_lo + ((l1_hi - l1_lo) >> 1);
                let z = (((mid as u64) << L1_SHIFT).min(self.len_bits as u64)) - self.l1[mid];
                if z <= target {
                    l1_lo = mid;
                } else {
                    l1_hi = mid;
                }
            }
            let lo = l1_lo << (L1_SHIFT - 11);
            let hi = ((l1_lo + 1) << (L1_SHIFT - 11)).min(self.num_l2);
            (lo, hi)
        };

        let l1_lo = lo >> (L1_SHIFT - 11);
        let (lo, entry, mut rem) = if l1_lo == ((hi - 1) >> (L1_SHIFT - 11)) {
            let l1_base = self.l1[l1_lo];
            let base_bits_minus_l1 = ((lo as u64) << 11) - l1_base;
            let l2_slice = &self.l2[lo..hi];
            let off = if l2_slice.len() <= 8 {
                let mut i = 0usize;
                while i + 1 < l2_slice.len()
                    && (base_bits_minus_l1 + (((i + 1) as u64) << 11))
                        - (l2_slice[i + 1].base() as u64)
                        <= target
                {
                    i += 1;
                }
                i
            } else {
                let mut a = 0usize;
                let mut b = l2_slice.len();
                while a + 1 < b {
                    let mid = a + ((b - a) >> 1);
                    let z_mid =
                        (base_bits_minus_l1 + ((mid as u64) << 11)) - (l2_slice[mid].base() as u64);
                    if z_mid <= target {
                        a = mid;
                    } else {
                        b = mid;
                    }
                }
                a
            };
            let entry = l2_slice[off];
            let z_lo = (base_bits_minus_l1 + ((off as u64) << 11)) - (entry.base() as u64);
            (lo + off, entry, (target - z_lo) as usize)
        } else {
            if hi - lo <= 8 {
                while lo + 1 < hi && self.l2_rank0(lo + 1) <= target {
                    lo += 1;
                }
            } else {
                while lo + 1 < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if self.l2_rank0(mid) <= target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            let entry = self.l2[lo];
            let rank1_lo = self.l1[lo >> (L1_SHIFT - 11)] + entry.base() as u64;
            let rem = (target - (((lo as u64) << 11) - rank1_lo)) as usize;
            (lo, entry, rem)
        };

        let sub = entry.sub();
        let z1 = 512 - (sub >> 22) as usize;
        let z2 = 1024 - ((sub >> 11) & 0x7FF) as usize;
        let z3 = 1536 - (sub & 0x7FF) as usize;
        let (mut sb_in_l2, mut sb_base) = (0usize, 0usize);
        if rem >= z1 {
            sb_in_l2 = 1;
            sb_base = z1;
        }
        if rem >= z2 {
            sb_in_l2 = 2;
            sb_base = z2;
        }
        if rem >= z3 {
            sb_in_l2 = 3;
            sb_base = z3;
        }
        rem -= sb_base;

        let words = &self.blocks[lo * 4 + sb_in_l2].0;
        for (w_idx, &w) in words.iter().enumerate() {
            let inv = !w;
            let zc = inv.count_ones() as usize;
            if rem < zc {
                let bit = select_in_word(inv, rem);
                return Ok((lo << 11) + (sb_in_l2 << 9) + (w_idx << 6) + bit);
            }
            rem -= zc;
        }
        unreachable!("k < total_zeros guarantees target 0-bit exists in L2 block")
    }

    #[inline]
    fn get(&self, index: usize) -> Option<bool> {
        if index >= self.len_bits {
            return None;
        }
        let word = self.blocks[index >> 9].0[(index >> 6) & 7];
        Some(((word >> (index & 63)) & 1) != 0)
    }

    fn mem_size(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<Block512>()
            + self.l1.len() * std::mem::size_of::<u64>()
            + self.l2.len() * std::mem::size_of::<L2Entry>()
            + self.select1_samples.len() * std::mem::size_of::<u32>()
            + self.select0_samples.len() * std::mem::size_of::<u32>()
    }

    fn space_overhead_percent(&self) -> f64 {
        if self.len_bits == 0 {
            return 0.0;
        }
        let raw_bytes = self.len_bits.div_ceil(8) as f64;
        ((self.mem_size() as f64) - raw_bytes).max(0.0) / raw_bytes * 100.0
    }
}

/// Compact `< 4.0%`-overhead rank/select data structure with 2048-bit L2 blocks and 64B-aligned 512-bit sub-blocks.
#[derive(Clone, Debug)]
pub struct RankSelect2048(RankSelect2048Core<32>);

impl RankSelect2048 {
    /// Build with both `select0` and `select1` sample caches enabled (`sample_rate = 4096`).
    pub fn new(bv: BitVector) -> Result<Self> {
        Self::with_options(bv, true, true, DEFAULT_SAMPLE_RATE)
    }

    /// Build rank-only index (`~3.125%` overhead; `select1`/`select0` still work via binary search).
    pub fn new_rank_only(bv: BitVector) -> Result<Self> {
        Self::with_options(bv, false, false, DEFAULT_SAMPLE_RATE)
    }

    /// Build with explicit select-cache flags (`speed_select0`, `speed_select1`, matching `RankSelectSE256`) and `sample_rate`.
    pub fn with_options(
        bv: BitVector,
        speed_select0: bool,
        speed_select1: bool,
        sample_rate: usize,
    ) -> Result<Self> {
        Ok(Self(RankSelect2048Core::<32>::with_options(
            bv,
            speed_select0,
            speed_select1,
            sample_rate,
        )?))
    }

    /// Total heap memory footprint in bytes (aligned bit blocks + L1 + L2 + select sample arrays).
    pub fn mem_size(&self) -> usize {
        self.0.mem_size()
    }
}

impl RankSelectOps for RankSelect2048 {
    #[inline]
    fn rank1(&self, pos: usize) -> usize {
        self.0.rank1(pos)
    }

    #[inline]
    fn rank0(&self, pos: usize) -> usize {
        self.0.rank0(pos)
    }

    #[inline]
    fn select1(&self, k: usize) -> Result<usize> {
        self.0.select1(k)
    }

    #[inline]
    fn select0(&self, k: usize) -> Result<usize> {
        self.0.select0(k)
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len_bits
    }

    #[inline]
    fn count_ones(&self) -> usize {
        self.0.total_ones
    }

    #[inline]
    fn get(&self, index: usize) -> Option<bool> {
        self.0.get(index)
    }

    fn space_overhead_percent(&self) -> f64 {
        self.0.space_overhead_percent()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bv_from_fn(len: usize, f: impl Fn(usize) -> bool) -> BitVector {
        let mut bv = BitVector::with_capacity(len).unwrap();
        for i in 0..len {
            bv.push(f(i)).unwrap();
        }
        bv
    }

    fn verify_exhaustive(rs: &RankSelect2048, bits: &[bool]) {
        assert_eq!(rs.len(), bits.len());
        let mut ones = 0usize;
        let mut zeros = 0usize;
        for (i, &b) in bits.iter().enumerate() {
            assert_eq!(rs.get(i), Some(b), "get({i})");
            assert_eq!(rs.rank1(i), ones, "rank1({i})");
            assert_eq!(rs.rank0(i), zeros, "rank0({i})");
            if b {
                assert_eq!(rs.select1(ones).unwrap(), i, "select1({ones})");
                ones += 1;
            } else {
                assert_eq!(rs.select0(zeros).unwrap(), i, "select0({zeros})");
                zeros += 1;
            }
        }
        assert_eq!(rs.get(bits.len()), None);
        assert_eq!(rs.count_ones(), ones);
        assert_eq!(rs.count_zeros(), zeros);
        assert_eq!(rs.rank1(bits.len()), ones);
        assert_eq!(rs.rank1(bits.len() + 100), ones);
        assert_eq!(rs.rank0(bits.len()), zeros);
        assert_eq!(rs.rank0(bits.len() + 100), zeros);
        assert!(matches!(
            rs.select1(ones),
            Err(ZiporaError::OutOfBounds { index, size }) if index == ones && size == ones
        ));
        assert!(matches!(
            rs.select0(zeros),
            Err(ZiporaError::OutOfBounds { index, size }) if index == zeros && size == zeros
        ));
    }

    #[test]
    fn test_empty_and_single_bit() {
        let empty = RankSelect2048::new(BitVector::new()).unwrap();
        verify_exhaustive(&empty, &[]);
        assert_eq!(empty.space_overhead_percent(), 0.0);

        let one_0 = RankSelect2048::new(bv_from_fn(1, |_| false)).unwrap();
        verify_exhaustive(&one_0, &[false]);
        let one_1 = RankSelect2048::new(bv_from_fn(1, |_| true)).unwrap();
        verify_exhaustive(&one_1, &[true]);
    }

    #[test]
    fn test_block_and_subblock_boundaries() {
        for len in [63, 64, 65, 511, 512, 513, 2047, 2048, 2049, 4097, 10_000] {
            let bits: Vec<bool> = (0..len).map(|i| (i * 37 + 11) % 7 < 3).collect();
            let rs = RankSelect2048::new(bv_from_fn(len, |i| bits[i])).unwrap();
            verify_exhaustive(&rs, &bits);
        }
    }

    #[test]
    fn test_all_zeros_all_ones_sparse_dense_alternating() {
        let len = 8500;
        for bits in [
            vec![false; len],
            vec![true; len],
            (0..len).map(|i| i % 2 == 0).collect(),
            (0..len).map(|i| i % 500 == 17).collect(),
            (0..len).map(|i| i % 500 != 17).collect(),
        ] {
            let rs = RankSelect2048::new(bv_from_fn(len, |i| bits[i])).unwrap();
            verify_exhaustive(&rs, &bits);
            let ro = RankSelect2048::new_rank_only(bv_from_fn(len, |i| bits[i])).unwrap();
            verify_exhaustive(&ro, &bits);
        }
    }

    #[test]
    fn test_custom_and_invalid_sample_rates() {
        let bits: Vec<bool> = (0..6000).map(|i| i % 3 == 0).collect();
        for sr in [1, 7, 64, 300, 4096] {
            let rs =
                RankSelect2048::with_options(bv_from_fn(bits.len(), |i| bits[i]), true, true, sr)
                    .unwrap();
            verify_exhaustive(&rs, &bits);
        }
        // Mixed select-cache flags on a non-empty multi-block bitvector:
        for (s0, s1) in [(true, false), (false, true)] {
            let rs = RankSelect2048::with_options(bv_from_fn(bits.len(), |i| bits[i]), s0, s1, 64)
                .unwrap();
            assert_eq!(rs.0.select0_samples.is_empty(), !s0);
            assert_eq!(rs.0.select1_samples.is_empty(), !s1);
            verify_exhaustive(&rs, &bits);
        }
        assert!(matches!(
            RankSelect2048::with_options(BitVector::new(), true, false, 0),
            Err(ZiporaError::InvalidData { .. })
        ));
        assert!(matches!(
            RankSelect2048::with_options(BitVector::new(), false, true, 0),
            Err(ZiporaError::InvalidData { .. })
        ));
        // Rank-only tolerates sample_rate == 0 since neither select cache is built.
        assert!(RankSelect2048::with_options(BitVector::new(), false, false, 0).is_ok());
    }

    #[test]
    fn test_multi_l1_superblock_traversal_including_all_ones() {
        // L1_SHIFT = 12 => 4096 bits = 2 L2 blocks per L1 superblock.
        // Traverse 6+ L1 superblocks on both mixed and all-ones inputs (exact u32 rel_base bound check),
        // exercising BOTH sampled select and rank-only multi-L1 binary search fallback.
        for (len, all_ones) in [(16_384, true), (18_500, true), (25_000, false)] {
            let bits: Vec<bool> = (0..len)
                .map(|i| all_ones || ((i * 17 + 3) % 5 < 2))
                .collect();
            for (s0, s1, sr) in [(true, true, 512), (false, false, 0)] {
                let core = RankSelect2048Core::<12>::with_options(
                    bv_from_fn(len, |i| bits[i]),
                    s0,
                    s1,
                    sr,
                )
                .unwrap();
                assert!(core.l1.len() >= 5, "must span multiple L1 superblocks");
                let mut ones = 0usize;
                let mut zeros = 0usize;
                for (i, &b) in bits.iter().enumerate() {
                    assert_eq!(core.rank1(i), ones);
                    assert_eq!(core.rank0(i), zeros);
                    if b {
                        if ones.is_multiple_of(13) || i + 8 >= len || i % 4096 < 4 {
                            assert_eq!(core.select1(ones).unwrap(), i);
                        }
                        ones += 1;
                    } else {
                        if zeros.is_multiple_of(13) || i + 8 >= len || i % 4096 < 4 {
                            assert_eq!(core.select0(zeros).unwrap(), i);
                        }
                        zeros += 1;
                    }
                }
                assert_eq!(core.rank1(len), ones);
                assert_eq!(core.rank0(len), zeros);
            }
        }
    }

    #[test]
    fn test_rank_only_binary_search_wide_range() {
        // 25_000 bits => num_l2 = 13 > 8 inside a single L1 superblock, exercising the
        // single-L1 binary-search path (hi - lo > 8) for both select1 and select0.
        let len = 25_000;
        let bits: Vec<bool> = (0..len).map(|i| (i * 29 + 7) % 11 < 5).collect();
        let ro = RankSelect2048::new_rank_only(bv_from_fn(len, |i| bits[i])).unwrap();
        assert_eq!(ro.0.num_l2, 13);
        verify_exhaustive(&ro, &bits);
    }

    #[test]
    fn test_sampled_binary_search_across_empty_and_full_runs() {
        // Construct >= 10 consecutive all-zero L2 blocks and >= 10 consecutive all-one L2 blocks
        // between samples so sampled select1 and select0 both hit hi - lo > 8 inside single-L1.
        let mut bits = Vec::with_capacity(64_152);
        bits.extend((0..5_000).map(|i| i % 2 == 0));
        bits.extend(std::iter::repeat_n(false, 12 * 2048));
        bits.extend((0..5_000).map(|i| i % 2 == 0));
        bits.extend(std::iter::repeat_n(true, 12 * 2048));
        bits.extend((0..5_000).map(|i| i % 2 == 0));

        let rs = RankSelect2048::new(bv_from_fn(bits.len(), |i| bits[i])).unwrap();
        let max_s1_gap =
            rs.0.select1_samples
                .windows(2)
                .map(|w| (w[1] as usize + 1).min(rs.0.num_l2) - w[0] as usize)
                .max()
                .unwrap_or(0);
        let max_s0_gap =
            rs.0.select0_samples
                .windows(2)
                .map(|w| (w[1] as usize + 1).min(rs.0.num_l2) - w[0] as usize)
                .max()
                .unwrap_or(0);
        assert!(
            max_s1_gap > 8,
            "expected sampled select1 span > 8 L2 blocks, got {max_s1_gap}"
        );
        assert!(
            max_s0_gap > 8,
            "expected sampled select0 span > 8 L2 blocks, got {max_s0_gap}"
        );
        verify_exhaustive(&rs, &bits);
    }

    #[test]
    fn test_multi_l1_consecutive_empty_and_full_superblocks() {
        // L1_SHIFT = 12 => 4096 bits = 2 L2 blocks per L1 superblock.
        // Layout:
        // - L1 #0 (4096 bits): alternating (2048 ones, 2048 zeros)
        // - L1 #1..=#6 (6 consecutive all-zero L1 superblocks = 12 L2 blocks -> duplicate l1 entries)
        // - L1 #7 (4096 bits): alternating
        // - L1 #8..=#13 (6 consecutive all-one L1 superblocks = 12 L2 blocks -> duplicate zero counts)
        // - L1 #14 + tail (4096 + 333 bits): alternating
        let mut mixed = Vec::with_capacity(15 * 4096 + 333);
        mixed.extend((0..4096).map(|i| i % 2 == 0));
        mixed.extend(std::iter::repeat_n(false, 6 * 4096));
        mixed.extend((0..4096).map(|i| i % 2 == 0));
        mixed.extend(std::iter::repeat_n(true, 6 * 4096));
        mixed.extend((0..4096 + 333).map(|i| i % 2 == 0));

        // Also test an all-zeros bitvector whose length is an exact multiple of 1 << 12.
        let all_zero_exact = vec![false; 6 * 4096];

        for bits in [&mixed, &all_zero_exact] {
            let len = bits.len();
            for (s0, s1, sr) in [(true, true, 512), (false, false, 0)] {
                let core = RankSelect2048Core::<12>::with_options(
                    bv_from_fn(len, |i| bits[i]),
                    s0,
                    s1,
                    sr,
                )
                .unwrap();
                assert!(core.l1.len() >= 7);

                if std::ptr::eq(bits, &mixed) && s0 && s1 {
                    // Verify both cross-L1 linear (<= 8) and cross-L1 binary (> 8) intervals exist.
                    let mut saw_cross_l1_linear_s1 = false;
                    let mut saw_cross_l1_binary_s1 = false;
                    for w in core.select1_samples.windows(2) {
                        let lo = w[0] as usize;
                        let hi = (w[1] as usize + 1).min(core.num_l2);
                        if (lo >> 1) != ((hi - 1) >> 1) {
                            if hi - lo <= 8 {
                                saw_cross_l1_linear_s1 = true;
                            } else {
                                saw_cross_l1_binary_s1 = true;
                            }
                        }
                    }
                    let mut saw_cross_l1_linear_s0 = false;
                    let mut saw_cross_l1_binary_s0 = false;
                    for w in core.select0_samples.windows(2) {
                        let lo = w[0] as usize;
                        let hi = (w[1] as usize + 1).min(core.num_l2);
                        if (lo >> 1) != ((hi - 1) >> 1) {
                            if hi - lo <= 8 {
                                saw_cross_l1_linear_s0 = true;
                            } else {
                                saw_cross_l1_binary_s0 = true;
                            }
                        }
                    }
                    assert!(saw_cross_l1_linear_s1 && saw_cross_l1_binary_s1);
                    assert!(saw_cross_l1_linear_s0 && saw_cross_l1_binary_s0);
                }

                let mut ones = 0usize;
                let mut zeros = 0usize;
                for (i, &b) in bits.iter().enumerate() {
                    assert_eq!(core.rank1(i), ones);
                    assert_eq!(core.rank0(i), zeros);
                    if b {
                        if ones.is_multiple_of(17)
                            || i + 8 >= len
                            || i % 4096 < 4
                            || i % 4096 >= 4092
                        {
                            assert_eq!(core.select1(ones).unwrap(), i);
                        }
                        ones += 1;
                    } else {
                        if zeros.is_multiple_of(17)
                            || i + 8 >= len
                            || i % 4096 < 4
                            || i % 4096 >= 4092
                        {
                            assert_eq!(core.select0(zeros).unwrap(), i);
                        }
                        zeros += 1;
                    }
                }
                assert_eq!(core.rank1(len), ones);
                assert_eq!(core.rank0(len), zeros);
                assert!(matches!(
                    core.select1(ones),
                    Err(ZiporaError::OutOfBounds { index, size }) if index == ones && size == ones
                ));
                assert!(matches!(
                    core.select0(zeros),
                    Err(ZiporaError::OutOfBounds { index, size }) if index == zeros && size == zeros
                ));
            }
        }
    }
}
