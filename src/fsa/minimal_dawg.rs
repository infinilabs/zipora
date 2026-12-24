#![cfg_attr(not(test), deny(clippy::indexing_slicing))]

//! Compact last-byte-addressed acyclic DFA (`ZMDW` v1) built from sorted byte keys.
//!
//! [`MinimalDawg`] encodes a static sorted set of byte keys as a compact deterministic acyclic
//! finite automaton (DAWG / FST set) using online suffix-state minimization over a bounded 4-way
//! set-associative MRU state registry. The output is **minimal when the registry holds every
//! state, otherwise near-minimal**.
//!
//! # Wire Format (`ZMDW` v1)
//!
//! - 20-byte little-endian header: `magic = b"ZMDW"`, `version = 1`, `flags = 0`,
//!   `reserved = 0u16`, `num_keys: u64 LE`, `root_offset: u32 LE`.
//! - Flat last-byte-addressed payload where every state's tag sits at its highest byte offset
//!   and every transition target points strictly earlier (`target < state_start`), structurally
//!   guaranteeing acyclicity.
//! - [`MinimalDawg::from_bytes`] performs full 2-pass validation with strictly bounded temporary
//!   memory and never panics on untrusted input.
//!
//! # Examples
//!
//! ```rust
//! use zipora::fsa::MinimalDawg;
//!
//! # fn main() -> zipora::Result<()> {
//! let keys = [b"alpha".as_slice(), b"beta", b"gamma"];
//! let dawg = MinimalDawg::build_from_sorted(keys)?;
//! assert_eq!(dawg.len(), 3);
//! assert!(dawg.contains(b"beta"));
//! assert!(!dawg.contains(b"delta"));
//!
//! let reloaded = MinimalDawg::from_bytes(dawg.as_bytes())?;
//! assert_eq!(reloaded, dawg);
//! # Ok(())
//! # }
//! ```

use crate::error::{Result, ZiporaError};
use std::cmp::Ordering;

/// Four-byte magic prefix for persisted [`MinimalDawg`] (`ZMDW` v1) byte images.
pub const MINIMAL_DAWG_MAGIC: [u8; 4] = *b"ZMDW";

/// Wire format version for persisted [`MinimalDawg`] (`ZMDW` v1) byte images.
pub const MINIMAL_DAWG_VERSION: u8 = 1;

/// Fixed 20-byte header length of `ZMDW` v1.
const HEADER_LEN: usize = 20;

/// Sentinel value representing an empty slot in the 4-way set-associative state registry.
///
/// Its low 32 bits are `u32::MAX`, which can never equal any valid state address because the
/// payload is capped at `u32::MAX` bytes (every valid state address is `<= u32::MAX - 1`).
const EMPTY_ENTRY: u64 = u64::MAX;

/// Mask selecting the upper 32-bit hash tag packed into each `u64` registry entry.
const HASH_TAG_MASK: u64 = !0xFFFF_FFFFu64;

/// Default registry bit-width (`1 << 16 = 65,536` slots = `16,384` disjoint 4-way sets).
const DEFAULT_REG_BITS: u32 = 16;

/// Frozen 64-byte `OneTransToLeaf` (`0x80..=0xBF`) decode table.
///
/// Maps `tag - 0x80` to:
/// - `0..26`: `b'a'..=b'z'` (`0x80..=0x99`)
/// - `26..36`: `b'0'..=b'9'` (`0x9A..=0xA3`)
/// - `36..62`: `b'A'..=b'Z'` (`0xA4..=0xBD`)
/// - `62`: `b'/'` (`0xBE`)
/// - `63`: `b'_'` (`0xBF`)
const LEAF_DECODE_LUT: [u8; 64] =
    *b"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/_";

/// Inverse of [`LEAF_DECODE_LUT`]: 64 member bytes map to `0x80..=0xBF`, all other 192 bytes map
/// to sentinel `0u8`.
const LEAF_ENCODE_LUT: [u8; 256] = [
    // 0x00..=0x0F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x10..=0x1F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x20..=0x2F ('/' = 0x2F -> 0xBE)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xBE,
    // 0x30..=0x3F ('0'..='9' -> 0x9A..=0xA3)
    0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F, 0xA0, 0xA1, 0xA2, 0xA3, 0, 0, 0, 0, 0, 0,
    // 0x40..=0x4F ('A'..='O' -> 0xA4..=0xB2)
    0, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF, 0xB0, 0xB1, 0xB2,
    // 0x50..=0x5F ('P'..='Z' -> 0xB3..=0xBD, '_' = 0x5F -> 0xBF)
    0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xBB, 0xBC, 0xBD, 0, 0, 0, 0, 0xBF,
    // 0x60..=0x6F ('a'..='o' -> 0x80..=0x8E)
    0, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E,
    // 0x70..=0x7F ('p'..='z' -> 0x8F..=0x99)
    0x8F, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0, 0, 0, 0, 0,
    // 0x80..=0x8F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x90..=0x9F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0xA0..=0xAF
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0xB0..=0xBF
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0xC0..=0xCF
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0xD0..=0xDF
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0xE0..=0xEF
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0xF0..=0xFF
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BuilderStats {
    pub(crate) evictions: u64,
    pub(crate) set_collisions: u64,
}

#[cfg(test)]
impl BuilderStats {
    #[inline]
    fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn record_collision(&mut self) {
        self.set_collisions += 1;
    }

    #[inline]
    fn record_eviction(&mut self) {
        self.evictions += 1;
    }
}

#[cfg(not(test))]
#[derive(Debug)]
struct BuilderStats;

#[cfg(not(test))]
impl BuilderStats {
    #[inline]
    fn new() -> Self {
        Self
    }

    #[inline]
    fn record_collision(&mut self) {}

    #[inline]
    fn record_eviction(&mut self) {}
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg u32 offset overflow"))?;
    let slice = buf
        .get(off..end)
        .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg truncated u32"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| ZiporaError::invalid_data("MinimalDawg invalid u32 slice"))?;
    Ok(u32::from_le_bytes(arr))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg u64 offset overflow"))?;
    let slice = buf
        .get(off..end)
        .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg truncated u64"))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| ZiporaError::invalid_data("MinimalDawg invalid u64 slice"))?;
    Ok(u64::from_le_bytes(arr))
}

#[inline]
fn read_le_uint_opt(buf: &[u8], off: usize, w: usize) -> Option<usize> {
    match w {
        1 => buf.get(off).map(|&b| b as usize),
        2 => {
            let s = buf.get(off..off.checked_add(2)?)?;
            let arr: [u8; 2] = s.try_into().ok()?;
            Some(u16::from_le_bytes(arr) as usize)
        }
        3 => {
            let s = buf.get(off..off.checked_add(3)?)?;
            let [b0, b1, b2]: [u8; 3] = s.try_into().ok()?;
            Some(u32::from_le_bytes([b0, b1, b2, 0]) as usize)
        }
        4 => {
            let s = buf.get(off..off.checked_add(4)?)?;
            let arr: [u8; 4] = s.try_into().ok()?;
            Some(u32::from_le_bytes(arr) as usize)
        }
        _ => None,
    }
}

#[inline]
fn read_le_uint(buf: &[u8], off: usize, w: usize) -> Result<usize> {
    read_le_uint_opt(buf, off, w)
        .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg truncated delta"))
}

#[inline]
fn delta_width(max_delta: usize) -> Result<usize> {
    if max_delta <= u8::MAX as usize {
        Ok(1)
    } else if max_delta <= u16::MAX as usize {
        Ok(2)
    } else if max_delta <= 0xFF_FFFF {
        Ok(3)
    } else if max_delta <= u32::MAX as usize {
        Ok(4)
    } else {
        Err(ZiporaError::invalid_data(
            "MinimalDawg transition delta exceeds u32::MAX",
        ))
    }
}

#[inline]
fn write_le_uint(buf: &mut Vec<u8>, val: usize, w: usize) {
    let bytes = (val as u32).to_le_bytes();
    if let Some(slice) = bytes.get(..w) {
        buf.extend_from_slice(slice);
    }
}

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let mut i = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x != y {
            break;
        }
        i += 1;
    }
    i
}

#[inline]
fn is_final_tag(tag: u8) -> bool {
    tag == 0x00 || (tag >= 0xC0 && (tag & 1) != 0)
}

#[inline]
fn hash_node(is_final: bool, transitions: &[(u8, u32)]) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15u64
        ^ u64::from(is_final)
        ^ ((transitions.len() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    for &(label, target) in transitions {
        let word = (u64::from(target) << 8) | u64::from(label);
        h ^= word.wrapping_mul(0x94d0_49bb_1331_11eb);
        h = h.rotate_left(27).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Zero-allocation semantic equality check between a compiled state at `arena[slot]`
/// and an uncompiled node `(is_final, transitions)`, resolving relative deltas to absolute
/// target addresses.
#[inline]
fn state_matches_node(arena: &[u8], slot: u32, is_final: bool, transitions: &[(u8, u32)]) -> bool {
    let addr = slot as usize;
    let Some(&tag) = arena.get(addr) else {
        return false;
    };

    if transitions.len() == 1 {
        let Some(&(lbl, tgt)) = transitions.first() else {
            return false;
        };
        match tag {
            0x01..=0x5F => {
                !is_final && tag.wrapping_add(0x1F) == lbl && addr >= 1 && (addr - 1) as u32 == tgt
            }
            0x80..=0xBF => {
                !is_final
                    && tgt == 0
                    && LEAF_DECODE_LUT.get((tag - 0x80) as usize).copied() == Some(lbl)
            }
            0xC0..=0xCF => {
                if ((tag & 1) != 0) != is_final {
                    return false;
                }
                let Some(lbl_off) = addr.checked_sub(1) else {
                    return false;
                };
                if arena.get(lbl_off).copied() != Some(lbl) {
                    return false;
                }
                let w_code = (tag >> 1) & 0x07;
                match w_code {
                    0 => addr >= 2 && (addr - 2) as u32 == tgt,
                    5 => tgt == 0,
                    1..=4 => {
                        let w = w_code as usize;
                        let Some(start) = (addr + 1).checked_sub(w + 2) else {
                            return false;
                        };
                        let Some(delta) = read_le_uint_opt(arena, start, w) else {
                            return false;
                        };
                        start.checked_sub(delta).is_some_and(|t| t as u32 == tgt)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    } else {
        if !(0xD0..=0xDF).contains(&tag) {
            return false;
        }
        if ((tag & 1) != 0) != is_final {
            return false;
        }
        let Some(labels_end) = addr.checked_sub(1) else {
            return false;
        };
        let Some(&n_minus_2) = arena.get(labels_end) else {
            return false;
        };
        let n = n_minus_2 as usize + 2;
        if n != transitions.len() {
            return false;
        }
        let w = (((tag >> 1) & 0x03) as usize) + 1;
        let shared = (tag & 0x08) != 0;
        let num_deltas = if shared { 1 } else { n };
        let deltas_len = num_deltas * w;
        let Some(labels_start) = labels_end.checked_sub(n) else {
            return false;
        };
        let Some(start) = labels_start.checked_sub(deltas_len) else {
            return false;
        };
        let Some(labels) = arena.get(labels_start..labels_end) else {
            return false;
        };
        for (&sl, &(nl, _)) in labels.iter().zip(transitions.iter()) {
            if sl != nl {
                return false;
            }
        }
        if shared {
            let Some(delta) = read_le_uint_opt(arena, start, w) else {
                return false;
            };
            let Some(slot_tgt) = start.checked_sub(delta) else {
                return false;
            };
            let slot_tgt_u32 = slot_tgt as u32;
            transitions.iter().all(|&(_, nt)| nt == slot_tgt_u32)
        } else {
            for (i, &(_, nt)) in transitions.iter().enumerate() {
                let Some(delta) = read_le_uint_opt(arena, start + i * w, w) else {
                    return false;
                };
                if !start.checked_sub(delta).is_some_and(|t| t as u32 == nt) {
                    return false;
                }
            }
            true
        }
    }
}

/// Validates one state ending at `end - 1` during Pass 1 (right-to-left scan) and returns
/// its `start` offset (`0 <= start < end`).
fn parse_state_pass1(payload: &[u8], end: usize) -> Result<usize> {
    let addr = end
        .checked_sub(1)
        .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg empty state span"))?;
    let &tag = payload
        .get(addr)
        .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg state tag out of bounds"))?;
    match tag {
        0x00 => {
            if addr != 0 {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg 0x00 leaf state is only valid at payload offset 0",
                ));
            }
            Ok(0)
        }
        0x01..=0x5F => {
            if addr == 0 {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg OneTransNext is invalid at offset 0",
                ));
            }
            Ok(addr)
        }
        0x60..=0x7F => Err(ZiporaError::invalid_data(
            "MinimalDawg reserved opcode in 0x60..=0x7F",
        )),
        0x80..=0xBF => {
            if addr == 0 {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg OneTransToLeaf is invalid at offset 0",
                ));
            }
            Ok(addr)
        }
        0xC0..=0xCF => {
            let w_code = (tag >> 1) & 0x07;
            let w = match w_code {
                0 | 5 => 0usize,
                1..=4 => w_code as usize,
                _ => {
                    return Err(ZiporaError::invalid_data(
                        "MinimalDawg OneTransGeneral reserved width code",
                    ));
                }
            };
            let state_len = w + 2;
            let start = end.checked_sub(state_len).ok_or_else(|| {
                ZiporaError::invalid_data("MinimalDawg OneTransGeneral truncated")
            })?;
            if start == 0 {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg OneTransGeneral cannot start at offset 0",
                ));
            }
            if (1..=4).contains(&w_code) {
                let delta = read_le_uint(payload, start, w)?;
                if delta == 0 || delta > start {
                    return Err(ZiporaError::invalid_data(
                        "MinimalDawg OneTransGeneral delta out of range",
                    ));
                }
            }
            Ok(start)
        }
        0xD0..=0xDF => {
            let labels_end = addr.checked_sub(1).ok_or_else(|| {
                ZiporaError::invalid_data("MinimalDawg Multi truncated before n_minus_2")
            })?;
            let &n_minus_2 = payload.get(labels_end).ok_or_else(|| {
                ZiporaError::invalid_data("MinimalDawg Multi missing n_minus_2 byte")
            })?;
            if n_minus_2 == 255 {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg Multi n_minus_2 == 255 is forbidden",
                ));
            }
            let n = n_minus_2 as usize + 2;
            let w = (((tag >> 1) & 0x03) as usize) + 1;
            let shared = (tag & 0x08) != 0;
            let num_deltas = if shared { 1 } else { n };
            let deltas_len = num_deltas * w;
            let state_len = deltas_len + n + 2;
            let start = end
                .checked_sub(state_len)
                .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg Multi state truncated"))?;
            if start == 0 {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg Multi cannot start at offset 0",
                ));
            }
            let labels_start = start + deltas_len;
            let labels = payload
                .get(labels_start..labels_start + n)
                .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg Multi labels truncated"))?;
            let mut lbl_iter = labels.iter().copied();
            if let Some(mut prev) = lbl_iter.next() {
                for cur in lbl_iter {
                    if cur <= prev {
                        return Err(ZiporaError::invalid_data(
                            "MinimalDawg Multi labels are not strictly ascending",
                        ));
                    }
                    prev = cur;
                }
            }
            for i in 0..num_deltas {
                let delta = read_le_uint(payload, start + i * w, w)?;
                if delta == 0 || delta > start {
                    return Err(ZiporaError::invalid_data(
                        "MinimalDawg Multi delta out of range",
                    ));
                }
            }
            Ok(start)
        }
        0xE0..=0xFF => Err(ZiporaError::invalid_data(
            "MinimalDawg reserved opcode in 0xE0..=0xFF",
        )),
    }
}

/// Computes the exact key path count rooted at `addr` during Pass 2, resolving every transition
/// target through `lookup` (which enforces that every target is a valid state end `< start`).
fn state_path_count(
    payload: &[u8],
    addr: usize,
    mut lookup: impl FnMut(usize) -> Result<u64>,
) -> Result<u64> {
    let &tag = payload
        .get(addr)
        .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg Pass 2 tag out of bounds"))?;
    match tag {
        0x00 => Ok(1),
        0x01..=0x5F => {
            let target = addr
                .checked_sub(1)
                .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg OneTransNext underflow"))?;
            lookup(target)
        }
        0x80..=0xBF => lookup(0),
        0xC0..=0xCF => {
            let is_final = (tag & 1) != 0;
            let w_code = (tag >> 1) & 0x07;
            let target = match w_code {
                0 => addr.checked_sub(2).ok_or_else(|| {
                    ZiporaError::invalid_data("MinimalDawg OneTransGeneral w_code=0 underflow")
                })?,
                5 => 0,
                1..=4 => {
                    let w = w_code as usize;
                    let start = (addr + 1).checked_sub(w + 2).ok_or_else(|| {
                        ZiporaError::invalid_data("MinimalDawg OneTransGeneral start underflow")
                    })?;
                    let delta = read_le_uint(payload, start, w)?;
                    start.checked_sub(delta).ok_or_else(|| {
                        ZiporaError::invalid_data("MinimalDawg OneTransGeneral target underflow")
                    })?
                }
                _ => {
                    return Err(ZiporaError::invalid_data(
                        "MinimalDawg OneTransGeneral invalid width code",
                    ));
                }
            };
            let tc = lookup(target)?;
            u64::from(is_final)
                .checked_add(tc)
                .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg path count overflow"))
        }
        0xD0..=0xDF => {
            let is_final = (tag & 1) != 0;
            let w = (((tag >> 1) & 0x03) as usize) + 1;
            let shared = (tag & 0x08) != 0;
            let labels_end = addr
                .checked_sub(1)
                .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg Multi underflow"))?;
            let &n_minus_2 = payload
                .get(labels_end)
                .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg Multi missing n_minus_2"))?;
            let n = n_minus_2 as usize + 2;
            let num_deltas = if shared { 1 } else { n };
            let deltas_len = num_deltas * w;
            let start = (addr + 1)
                .checked_sub(deltas_len + n + 2)
                .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg Multi start underflow"))?;
            let mut count = u64::from(is_final);
            if shared {
                let delta = read_le_uint(payload, start, w)?;
                let target = start.checked_sub(delta).ok_or_else(|| {
                    ZiporaError::invalid_data("MinimalDawg Multi shared target underflow")
                })?;
                let tc = lookup(target)?;
                let contrib = tc
                    .checked_mul(n as u64)
                    .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg path count overflow"))?;
                count = count
                    .checked_add(contrib)
                    .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg path count overflow"))?;
            } else {
                for i in 0..n {
                    let delta = read_le_uint(payload, start + i * w, w)?;
                    let target = start.checked_sub(delta).ok_or_else(|| {
                        ZiporaError::invalid_data("MinimalDawg Multi target underflow")
                    })?;
                    let tc = lookup(target)?;
                    count = count.checked_add(tc).ok_or_else(|| {
                        ZiporaError::invalid_data("MinimalDawg path count overflow")
                    })?;
                }
            }
            Ok(count)
        }
        _ => Err(ZiporaError::invalid_data(
            "MinimalDawg Pass 2 unexpected tag",
        )),
    }
}

/// Fetches the `idx`-th transition `(label, target_addr)` in ascending label order from state `addr`.
#[inline]
fn nth_transition(payload: &[u8], addr: usize, idx: usize) -> Option<(u8, usize)> {
    let &tag = payload.get(addr)?;
    match tag {
        0x00 => None,
        0x01..=0x5F => {
            if idx != 0 {
                return None;
            }
            Some((tag.wrapping_add(0x1F), addr.checked_sub(1)?))
        }
        0x80..=0xBF => {
            if idx != 0 {
                return None;
            }
            let &label = LEAF_DECODE_LUT.get((tag - 0x80) as usize)?;
            Some((label, 0))
        }
        0xC0..=0xCF => {
            if idx != 0 {
                return None;
            }
            let &label = payload.get(addr.checked_sub(1)?)?;
            let w_code = (tag >> 1) & 0x07;
            let target = match w_code {
                0 => addr.checked_sub(2)?,
                5 => 0,
                1..=4 => {
                    let w = w_code as usize;
                    let start = (addr + 1).checked_sub(w + 2)?;
                    let delta = read_le_uint_opt(payload, start, w)?;
                    start.checked_sub(delta)?
                }
                _ => return None,
            };
            Some((label, target))
        }
        0xD0..=0xDF => {
            let labels_end = addr.checked_sub(1)?;
            let &n_minus_2 = payload.get(labels_end)?;
            let n = n_minus_2 as usize + 2;
            if idx >= n {
                return None;
            }
            let w = (((tag >> 1) & 0x03) as usize) + 1;
            let shared = (tag & 0x08) != 0;
            let num_deltas = if shared { 1 } else { n };
            let deltas_len = num_deltas * w;
            let labels_start = labels_end.checked_sub(n)?;
            let start = labels_start.checked_sub(deltas_len)?;
            let &label = payload.get(labels_start + idx)?;
            let delta_off = if shared { start } else { start + idx * w };
            let delta = read_le_uint_opt(payload, delta_off, w)?;
            let target = start.checked_sub(delta)?;
            Some((label, target))
        }
        _ => None,
    }
}

/// Compact, immutable, last-byte-addressed acyclic DFA (`ZMDW` v1) representing a sorted set of
/// byte keys.
///
/// Built online via [`MinimalDawgBuilder`] with a bounded 4-way set-associative MRU suffix-state
/// registry: the resulting automaton is **minimal when the registry holds every state, otherwise
/// near-minimal**.
///
/// # Examples
///
/// ```rust
/// use zipora::fsa::MinimalDawg;
///
/// # fn main() -> zipora::Result<()> {
/// let dawg = MinimalDawg::build_from_sorted(["ant", "ape", "bat"])?;
/// assert_eq!(dawg.len(), 3);
/// assert!(dawg.contains(b"ape"));
/// assert_eq!(dawg.keys_with_prefix(b"a"), vec![b"ant".to_vec(), b"ape".to_vec()]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinimalDawg {
    data: Box<[u8]>,
    num_keys: usize,
    num_states: usize,
    root_offset: u32,
}

impl MinimalDawg {
    /// Builds a [`MinimalDawg`] from an iterator of byte keys in non-decreasing lexicographical
    /// order, deduplicating adjacent equal keys.
    ///
    /// Uses the default registry size (`reg_bits = 16`, 65,536 slots). The output is minimal when
    /// the registry holds every state, otherwise near-minimal.
    pub fn build_from_sorted<I, K>(keys: I) -> Result<Self>
    where
        I: IntoIterator<Item = K>,
        K: AsRef<[u8]>,
    {
        let mut builder = MinimalDawgBuilder::new();
        for key in keys {
            builder.insert(key.as_ref())?;
        }
        builder.finish()
    }

    /// Validates and constructs a [`MinimalDawg`] from a persisted `ZMDW` v1 byte slice.
    ///
    /// Performs a 2-pass linear check over the payload (state-end partition, opcodes, ascending
    /// labels, acyclic transition targets, and checked `u64` path-count reconciliation against the
    /// header `num_keys`) and rejects any malformed input with [`ZiporaError::InvalidData`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_LEN {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg buffer shorter than 20-byte header",
            ));
        }
        if bytes.get(0..4) != Some(MINIMAL_DAWG_MAGIC.as_slice()) {
            return Err(ZiporaError::invalid_data("MinimalDawg invalid magic bytes"));
        }
        if bytes.get(4) != Some(&MINIMAL_DAWG_VERSION) {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg unsupported format version",
            ));
        }
        if bytes.get(5) != Some(&0u8) {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg non-zero header flags",
            ));
        }
        if bytes.get(6..8) != Some(&[0u8, 0u8][..]) {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg non-zero reserved header field",
            ));
        }
        let header_num_keys = read_u64_le(bytes, 8)?;
        let root_offset = read_u32_le(bytes, 16)?;
        let payload = bytes
            .get(HEADER_LEN..)
            .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg missing payload"))?;

        // Empty DAWG: (num_keys = 0, payload = [], root_offset = 0)
        if header_num_keys == 0 {
            if !payload.is_empty() || root_offset != 0 {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg empty DAWG must have empty payload and root_offset == 0",
                ));
            }
            return Ok(Self {
                data: bytes.into(),
                num_keys: 0,
                num_states: 0,
                root_offset: 0,
            });
        }

        // Non-empty DAWG: payload.len() >= 1, root_offset == payload.len() - 1, payload[0] == 0x00
        let num_keys = usize::try_from(header_num_keys)
            .map_err(|_| ZiporaError::invalid_data("MinimalDawg num_keys exceeds usize"))?;
        if payload.is_empty() {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg non-empty DAWG has empty payload",
            ));
        }
        if payload.len() > u32::MAX as usize {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg payload exceeds u32::MAX bytes",
            ));
        }
        if (root_offset as usize) != payload.len() - 1 {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg root_offset does not match payload.len() - 1",
            ));
        }
        if payload.first().copied() != Some(0x00) {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg non-empty payload must begin with 0x00 singleton leaf",
            ));
        }

        let num_states = if payload.len() <= 64 {
            // Small payload path (1 <= L <= 64): stack u64 mask, zero heap rank table,
            // exact requested array storage = 8 * S bytes.
            let mut valid_ends: u64 = 0;
            let mut num_states: usize = 0;
            let mut end = payload.len();
            while end > 0 {
                let addr = end - 1;
                valid_ends |= 1u64 << addr;
                num_states += 1;
                end = parse_state_pass1(payload, end)?;
            }

            let mut path_counts: Vec<u64> = Vec::new();
            path_counts
                .try_reserve_exact(num_states)
                .map_err(|_| ZiporaError::out_of_memory(num_states.saturating_mul(8)))?;

            let mut work = valid_ends;
            while work != 0 {
                let addr = work.trailing_zeros() as usize;
                work &= work - 1;
                let count = state_path_count(payload, addr, |target| {
                    if target >= payload.len() {
                        return Err(ZiporaError::invalid_data(
                            "MinimalDawg transition target out of bounds",
                        ));
                    }
                    let bit = 1u64 << target;
                    if (valid_ends & bit) == 0 {
                        return Err(ZiporaError::invalid_data(
                            "MinimalDawg transition target is not a valid state end",
                        ));
                    }
                    let idx = (valid_ends & (bit - 1)).count_ones() as usize;
                    path_counts.get(idx).copied().ok_or_else(|| {
                        ZiporaError::invalid_data("MinimalDawg target state index out of range")
                    })
                })?;
                path_counts.push(count);
            }

            if path_counts.len() != num_states
                || path_counts.last().copied() != Some(header_num_keys)
            {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg header num_keys does not match verified path count",
                ));
            }
            num_states
        } else {
            // General payload path (L > 64): exact requested array storage =
            // 8 * S + 12 * ceil(L / 64) bytes.
            let words = payload.len().div_ceil(64);
            let mut valid_ends: Vec<u64> = Vec::new();
            valid_ends
                .try_reserve_exact(words)
                .map_err(|_| ZiporaError::out_of_memory(words.saturating_mul(8)))?;
            valid_ends.resize(words, 0u64);

            let mut num_states: usize = 0;
            let mut end = payload.len();
            while end > 0 {
                let addr = end - 1;
                let word = valid_ends.get_mut(addr >> 6).ok_or_else(|| {
                    ZiporaError::invalid_data("MinimalDawg state end word out of bounds")
                })?;
                *word |= 1u64 << (addr & 63);
                num_states += 1;
                end = parse_state_pass1(payload, end)?;
            }

            let mut block_rank: Vec<u32> = Vec::new();
            block_rank
                .try_reserve_exact(words)
                .map_err(|_| ZiporaError::out_of_memory(words.saturating_mul(4)))?;
            let mut rank_acc: u32 = 0;
            for &w in &valid_ends {
                block_rank.push(rank_acc);
                rank_acc = rank_acc.checked_add(w.count_ones()).ok_or_else(|| {
                    ZiporaError::invalid_data("MinimalDawg state count exceeds u32::MAX")
                })?;
            }

            let mut path_counts: Vec<u64> = Vec::new();
            path_counts
                .try_reserve_exact(num_states)
                .map_err(|_| ZiporaError::out_of_memory(num_states.saturating_mul(8)))?;

            for (word_idx, &word_val) in valid_ends.iter().enumerate() {
                let mut work = word_val;
                let base = word_idx << 6;
                while work != 0 {
                    let bit = work.trailing_zeros() as usize;
                    work &= work - 1;
                    let addr = base + bit;
                    let count = state_path_count(payload, addr, |target| {
                        if target >= payload.len() {
                            return Err(ZiporaError::invalid_data(
                                "MinimalDawg transition target out of bounds",
                            ));
                        }
                        let t_word_idx = target >> 6;
                        let t_bit_idx = target & 63;
                        let t_word = valid_ends.get(t_word_idx).copied().ok_or_else(|| {
                            ZiporaError::invalid_data("MinimalDawg target word out of bounds")
                        })?;
                        let t_bit = 1u64 << t_bit_idx;
                        if (t_word & t_bit) == 0 {
                            return Err(ZiporaError::invalid_data(
                                "MinimalDawg transition target is not a valid state end",
                            ));
                        }
                        let prior = block_rank.get(t_word_idx).copied().ok_or_else(|| {
                            ZiporaError::invalid_data("MinimalDawg block rank out of bounds")
                        })? as usize;
                        let idx = prior + (t_word & (t_bit - 1)).count_ones() as usize;
                        path_counts.get(idx).copied().ok_or_else(|| {
                            ZiporaError::invalid_data("MinimalDawg target state index out of range")
                        })
                    })?;
                    path_counts.push(count);
                }
            }

            if path_counts.len() != num_states
                || path_counts.last().copied() != Some(header_num_keys)
            {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawg header num_keys does not match verified path count",
                ));
            }
            num_states
        };

        Ok(Self {
            data: bytes.into(),
            num_keys,
            num_states,
            root_offset,
        })
    }

    /// Returns the raw `ZMDW` v1 wire bytes (20-byte header followed by the state payload).
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Returns the number of distinct keys stored in the DAWG.
    #[inline]
    pub fn len(&self) -> usize {
        self.num_keys
    }

    /// Returns `true` if the DAWG contains zero keys.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_keys == 0
    }

    /// Returns the number of compiled states in the DAWG payload.
    #[inline]
    pub fn num_states(&self) -> usize {
        self.num_states
    }

    /// Returns the serialized byte size (`self.as_bytes().len()`).
    #[inline]
    pub fn mem_size(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn payload(&self) -> Option<&[u8]> {
        self.data.get(HEADER_LEN..)
    }

    /// Walks `prefix` from `root_offset` and returns the state address reached, or `None` if the
    /// DAWG is empty or any byte fails to match a transition.
    #[inline]
    fn find_state(&self, prefix: &[u8]) -> Option<usize> {
        if self.num_keys == 0 {
            return None;
        }
        let payload = self.payload()?;
        let mut addr = self.root_offset as usize;
        for &ch in prefix {
            let &tag = payload.get(addr)?;
            if tag == 0x00 {
                return None;
            } else if tag < 0x60 {
                // OneTransNext (0x01..=0x5F)
                if tag.wrapping_add(0x1F) != ch {
                    return None;
                }
                addr = addr.checked_sub(1)?;
            } else if tag < 0xC0 {
                // OneTransToLeaf (0x80..=0xBF)
                let &lbl = LEAF_DECODE_LUT.get(tag.checked_sub(0x80)? as usize)?;
                if lbl != ch {
                    return None;
                }
                addr = 0;
            } else if tag < 0xD0 {
                // OneTransGeneral (0xC0..=0xCF)
                let &lbl = payload.get(addr.checked_sub(1)?)?;
                if lbl != ch {
                    return None;
                }
                let w_code = (tag >> 1) & 0x07;
                addr = match w_code {
                    0 => addr.checked_sub(2)?,
                    5 => 0,
                    1 => {
                        let start = addr.checked_sub(2)?;
                        let &d = payload.get(start)?;
                        start.checked_sub(d as usize)?
                    }
                    2 => {
                        let start = addr.checked_sub(3)?;
                        let d = read_le_uint_opt(payload, start, 2)?;
                        start.checked_sub(d)?
                    }
                    3 => {
                        let start = addr.checked_sub(4)?;
                        let d = read_le_uint_opt(payload, start, 3)?;
                        start.checked_sub(d)?
                    }
                    4 => {
                        let start = addr.checked_sub(5)?;
                        let d = read_le_uint_opt(payload, start, 4)?;
                        start.checked_sub(d)?
                    }
                    _ => return None,
                };
            } else {
                // Multi (0xD0..=0xDF)
                let labels_end = addr.checked_sub(1)?;
                let &n_minus_2 = payload.get(labels_end)?;
                let n = n_minus_2 as usize + 2;
                let labels_start = labels_end.checked_sub(n)?;
                let labels = payload.get(labels_start..labels_end)?;
                let idx = if n <= 16 {
                    labels.iter().position(|&b| b == ch)?
                } else {
                    labels.binary_search(&ch).ok()?
                };
                let w = (((tag >> 1) & 0x03) as usize) + 1;
                let shared = (tag & 0x08) != 0;
                let num_deltas = if shared { 1 } else { n };
                let deltas_len = num_deltas * w;
                let start = labels_start.checked_sub(deltas_len)?;
                let delta_off = if shared { start } else { start + idx * w };
                let delta = read_le_uint_opt(payload, delta_off, w)?;
                addr = start.checked_sub(delta)?;
            }
        }
        Some(addr)
    }

    /// Returns `true` if `key` is a member of the DAWG.
    #[inline]
    pub fn contains(&self, key: &[u8]) -> bool {
        let Some(addr) = self.find_state(key) else {
            return false;
        };
        self.payload()
            .and_then(|p| p.get(addr))
            .is_some_and(|&tag| is_final_tag(tag))
    }

    /// Returns an iterator yielding all keys in strictly ascending lexicographical order.
    pub fn iter(&self) -> MinimalDawgIter<'_> {
        if self.num_keys == 0 {
            return MinimalDawgIter {
                payload: &[],
                stack: Vec::new(),
                buf: Vec::new(),
            };
        }
        let Some(payload) = self.payload() else {
            return MinimalDawgIter {
                payload: &[],
                stack: Vec::new(),
                buf: Vec::new(),
            };
        };
        MinimalDawgIter::from_state(payload, self.root_offset as usize, &[])
    }

    /// Returns all keys beginning with `prefix` in strictly ascending lexicographical order.
    pub fn keys_with_prefix(&self, prefix: &[u8]) -> Vec<Vec<u8>> {
        let Some(start_addr) = self.find_state(prefix) else {
            return Vec::new();
        };
        let Some(payload) = self.payload() else {
            return Vec::new();
        };
        let iter = MinimalDawgIter::from_state(payload, start_addr, prefix);
        let mut out = Vec::new();
        for key in iter {
            out.push(key);
        }
        out
    }
}

#[derive(Debug, Default)]
struct BuilderNode {
    is_final: bool,
    transitions: Vec<(u8, u32)>,
}

/// Online builder for [`MinimalDawg`] consuming keys in non-decreasing lexicographical order.
///
/// Suffix states are deduplicated through a bounded 4-way set-associative MRU registry (default
/// `reg_bits = 16`, i.e. 65,536 slots across 16,384 sets). Each packed `u64` slot stores a 32-bit
/// hash-tag prefilter alongside a 32-bit state address, using **512 KiB** of builder RAM at the
/// default `reg_bits = 16` (**128 MiB** at `reg_bits = 24`), separate from the serialized `ZMDW`
/// image size. The output is **minimal when the registry holds every state, otherwise
/// near-minimal**.
///
/// # Error Semantics
///
/// - Duplicate keys (`Ok(false)`) and out-of-order keys (`Err`) are non-mutating and recoverable.
/// - A mutating freeze or payload-capacity failure during [`insert`](Self::insert) poisons the
///   builder so all subsequent [`insert`](Self::insert) and [`finish`](Self::finish) calls return
///   `Err` rather than emitting an invalid image.
///
/// # Examples
///
/// ```rust
/// use zipora::fsa::MinimalDawgBuilder;
///
/// # fn main() -> zipora::Result<()> {
/// let mut builder = MinimalDawgBuilder::with_registry_bits(12)?;
/// assert!(builder.insert(b"apple")?);
/// assert!(!builder.insert(b"apple")?); // adjacent duplicate ignored
/// assert!(builder.insert(b"apricot")?);
/// let dawg = builder.finish()?;
/// assert_eq!(dawg.len(), 2);
/// assert!(dawg.contains(b"apricot"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct MinimalDawgBuilder {
    arena: Vec<u8>,
    root: BuilderNode,
    frontier: Vec<(u8, BuilderNode)>,
    free_vecs: Vec<Vec<(u8, u32)>>,
    has_prev: bool,
    prev_key: Vec<u8>,
    num_keys: u64,
    num_states: usize,
    max_payload_bytes: usize,
    poisoned: bool,
    registry: Vec<u64>,
    set_mask: u64,
    stats: BuilderStats,
}

impl Default for MinimalDawgBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MinimalDawgBuilder {
    /// Creates a new builder with the default registry size (`reg_bits = 16`, 65,536 slots,
    /// `512 KiB` builder registry RAM, separate from serialized `ZMDW` size).
    pub fn new() -> Self {
        let num_slots = 1usize << DEFAULT_REG_BITS;
        let set_mask = (1u64 << (DEFAULT_REG_BITS - 2)) - 1;
        let mut registry = Vec::with_capacity(num_slots);
        registry.resize(num_slots, EMPTY_ENTRY);
        Self {
            arena: Vec::new(),
            root: BuilderNode::default(),
            frontier: Vec::new(),
            free_vecs: Vec::new(),
            has_prev: false,
            prev_key: Vec::new(),
            num_keys: 0,
            num_states: 0,
            max_payload_bytes: u32::MAX as usize,
            poisoned: false,
            registry,
            set_mask,
            stats: BuilderStats::new(),
        }
    }

    /// Creates a new builder with a `1 << reg_bits`-slot 4-way set-associative registry (`8` bytes
    /// per slot: `512 KiB` default at `reg_bits = 16`, `128 MiB` at `reg_bits = 24`, separate from
    /// serialized `ZMDW` size).
    ///
    /// Valid `reg_bits` values are `10..=24`. Values outside this range return
    /// [`ZiporaError::InvalidData`].
    pub fn with_registry_bits(reg_bits: u32) -> Result<Self> {
        if !(10..=24).contains(&reg_bits) {
            return Err(ZiporaError::invalid_data(format!(
                "MinimalDawgBuilder reg_bits must be in 10..=24, got {reg_bits}"
            )));
        }
        let num_slots = 1usize << reg_bits;
        let set_mask = (1u64 << (reg_bits - 2)) - 1;
        let mut registry = Vec::new();
        registry
            .try_reserve_exact(num_slots)
            .map_err(|_| ZiporaError::out_of_memory(num_slots.saturating_mul(8)))?;
        registry.resize(num_slots, EMPTY_ENTRY);
        Ok(Self {
            arena: Vec::new(),
            root: BuilderNode::default(),
            frontier: Vec::new(),
            free_vecs: Vec::new(),
            has_prev: false,
            prev_key: Vec::new(),
            num_keys: 0,
            num_states: 0,
            max_payload_bytes: u32::MAX as usize,
            poisoned: false,
            registry,
            set_mask,
            stats: BuilderStats::new(),
        })
    }

    /// Inserts a key in non-decreasing lexicographical order.
    ///
    /// - Returns `Ok(true)` if `key` is strictly greater than the previous key (or is the first).
    /// - Returns `Ok(false)` without mutating state if `key` equals the previous key (recoverable).
    /// - Returns `Err(ZiporaError::InvalidData)` without mutating state if `key` is less than the
    ///   previous key or if the key count would overflow `u64::MAX` (recoverable).
    /// - If freezing suffix states fails (e.g., payload capacity exceeded), the builder is
    ///   permanently poisoned and all subsequent [`insert`](Self::insert) and
    ///   [`finish`](Self::finish) calls return `Err` rather than emitting an invalid image.
    pub fn insert(&mut self, key: &[u8]) -> Result<bool> {
        if self.poisoned {
            return Err(ZiporaError::invalid_data(
                "MinimalDawgBuilder is poisoned after a prior freeze error",
            ));
        }

        let (lcp, next_num_keys) = if self.has_prev {
            match key.cmp(&self.prev_key) {
                Ordering::Less => {
                    return Err(ZiporaError::invalid_data(
                        "MinimalDawgBuilder keys must be inserted in non-decreasing order",
                    ));
                }
                Ordering::Equal => return Ok(false),
                Ordering::Greater => {
                    let next_num_keys = self.num_keys.checked_add(1).ok_or_else(|| {
                        ZiporaError::invalid_data("MinimalDawgBuilder key count overflow")
                    })?;
                    let prefix = common_prefix_len(&self.prev_key, key);
                    self.freeze_down_to(prefix)?;
                    (prefix, next_num_keys)
                }
            }
        } else {
            let next_num_keys = self.num_keys.checked_add(1).ok_or_else(|| {
                ZiporaError::invalid_data("MinimalDawgBuilder key count overflow")
            })?;
            self.ensure_payload_cap(1)?;
            self.arena.push(0x00);
            self.num_states = 1;
            self.has_prev = true;
            (0, next_num_keys)
        };

        if let Some(tail) = key.get(lcp..) {
            for &ch in tail {
                let transitions = self.free_vecs.pop().unwrap_or_default();
                self.frontier.push((
                    ch,
                    BuilderNode {
                        is_final: false,
                        transitions,
                    },
                ));
            }
        }

        let active = match self.frontier.last_mut() {
            Some((_, node)) => node,
            None => &mut self.root,
        };
        active.is_final = true;

        self.prev_key.clear();
        self.prev_key.extend_from_slice(key);
        self.num_keys = next_num_keys;
        Ok(true)
    }

    fn freeze_down_to(&mut self, target_depth: usize) -> Result<()> {
        while self.frontier.len() > target_depth {
            if let Some((edge_ch, mut child)) = self.frontier.pop() {
                let child_addr = match self.compile_node(&child) {
                    Ok(addr) => addr,
                    Err(e) => {
                        self.poisoned = true;
                        return Err(e);
                    }
                };
                if let Some((_, parent)) = self.frontier.last_mut() {
                    parent.transitions.push((edge_ch, child_addr));
                } else {
                    self.root.transitions.push((edge_ch, child_addr));
                }
                child.transitions.clear();
                self.free_vecs.push(child.transitions);
            }
        }
        Ok(())
    }

    fn compile_node(&mut self, node: &BuilderNode) -> Result<u32> {
        if node.transitions.is_empty() {
            return Ok(0);
        }
        let hash = hash_node(node.is_final, &node.transitions);
        self.compile_node_with_hash(node, hash)
    }

    fn compile_node_with_hash(&mut self, node: &BuilderNode, hash: u64) -> Result<u32> {
        if node.transitions.is_empty() {
            return Ok(0);
        }

        let hash_hi = hash & HASH_TAG_MASK;
        let base = ((hash & self.set_mask) as usize) << 2;

        // Probe the 4-way set: filter by upper 32-bit hash tag first, then verify exact semantic
        // equality (resolving relative deltas) on tag match. Every occupied mismatch is counted.
        let mut hit_way: Option<(usize, u32)> = None;
        if let Some(set) = self.registry.get(base..base + 4) {
            for (way, &entry) in set.iter().enumerate() {
                if entry == EMPTY_ENTRY {
                    continue;
                }
                if (entry & HASH_TAG_MASK) != hash_hi {
                    self.stats.record_collision();
                    continue;
                }
                let slot = entry as u32;
                if state_matches_node(&self.arena, slot, node.is_final, &node.transitions) {
                    hit_way = Some((way, slot));
                    break;
                }
                self.stats.record_collision();
            }
        }

        if let Some((way, slot)) = hit_way {
            if way > 0
                && let Some(set) = self.registry.get_mut(base..base + 4)
                && let Some(prefix) = set.get_mut(..=way)
            {
                prefix.rotate_right(1);
            }
            return Ok(slot);
        }

        // Emit canonical state encoding.
        let start = self.arena.len();
        if start == 0 {
            return Err(ZiporaError::invalid_data(
                "MinimalDawgBuilder missing singleton leaf at offset 0",
            ));
        }

        if node.transitions.len() == 1 {
            let Some(&(label, target_u32)) = node.transitions.first() else {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawgBuilder missing unary transition",
                ));
            };
            let target = target_u32 as usize;
            let leaf_tag = LEAF_ENCODE_LUT.get(label as usize).copied().unwrap_or(0);

            if !node.is_final && target == 0 && leaf_tag != 0 {
                // OneTransToLeaf (1 B)
                self.ensure_payload_cap(1)?;
                self.arena.push(leaf_tag);
            } else if !node.is_final && target == start - 1 && (0x20..=0x7E).contains(&label) {
                // OneTransNext (1 B)
                self.ensure_payload_cap(1)?;
                self.arena.push(label - 0x1F);
            } else if target == 0 {
                // OneTransGeneral w_code = 5 (2 B; chosen ahead of w_code = 0 when start == 1)
                self.ensure_payload_cap(2)?;
                self.arena.push(label);
                self.arena.push(0xCA | u8::from(node.is_final));
            } else if target == start - 1 {
                // OneTransGeneral w_code = 0 (2 B)
                self.ensure_payload_cap(2)?;
                self.arena.push(label);
                self.arena.push(0xC0 | u8::from(node.is_final));
            } else {
                // OneTransGeneral w_code in 1..=4
                let delta = start.checked_sub(target).ok_or_else(|| {
                    ZiporaError::invalid_data("MinimalDawgBuilder invalid transition target")
                })?;
                let w = delta_width(delta)?;
                let state_len = w + 2;
                self.ensure_payload_cap(state_len)?;
                write_le_uint(&mut self.arena, delta, w);
                self.arena.push(label);
                self.arena
                    .push(0xC0 | ((w as u8) << 1) | u8::from(node.is_final));
            }
        } else {
            let n = node.transitions.len();
            if n > 256 {
                return Err(ZiporaError::invalid_data(
                    "MinimalDawgBuilder state exceeds 256 transitions",
                ));
            }
            let first_tgt =
                node.transitions.first().map(|&(_, t)| t).ok_or_else(|| {
                    ZiporaError::invalid_data("MinimalDawgBuilder empty Multi state")
                })?;
            let shared = node.transitions.iter().all(|&(_, t)| t == first_tgt);
            let mut max_delta = 0usize;
            for &(_, tgt_u32) in &node.transitions {
                let d = start.checked_sub(tgt_u32 as usize).ok_or_else(|| {
                    ZiporaError::invalid_data("MinimalDawgBuilder Multi target out of range")
                })?;
                if d == 0 {
                    return Err(ZiporaError::invalid_data(
                        "MinimalDawgBuilder Multi zero delta",
                    ));
                }
                if d > max_delta {
                    max_delta = d;
                }
            }
            let w = delta_width(max_delta)?;
            let num_deltas = if shared { 1 } else { n };
            let state_len = num_deltas * w + n + 2;
            self.ensure_payload_cap(state_len)?;

            if shared {
                let d = start - (first_tgt as usize);
                write_le_uint(&mut self.arena, d, w);
            } else {
                for &(_, tgt_u32) in &node.transitions {
                    let d = start - (tgt_u32 as usize);
                    write_le_uint(&mut self.arena, d, w);
                }
            }
            for &(lbl, _) in &node.transitions {
                self.arena.push(lbl);
            }
            self.arena.push((n - 2) as u8);
            let tag =
                0xD0 | (u8::from(shared) << 3) | (((w - 1) as u8) << 1) | u8::from(node.is_final);
            self.arena.push(tag);
        }

        let new_addr = (self.arena.len() - 1) as u32;
        let packed = hash_hi | u64::from(new_addr);
        self.num_states += 1;

        if let Some(set) = self.registry.get_mut(base..base + 4) {
            if set.get(3).copied().is_some_and(|e| e != EMPTY_ENTRY) {
                self.stats.record_eviction();
            }
            set.rotate_right(1);
            if let Some(first) = set.first_mut() {
                *first = packed;
            }
        }
        Ok(new_addr)
    }

    #[inline]
    fn ensure_payload_cap(&self, state_len: usize) -> Result<()> {
        if self
            .arena
            .len()
            .checked_add(state_len)
            .is_some_and(|end| end <= self.max_payload_bytes)
        {
            Ok(())
        } else {
            Err(ZiporaError::invalid_data(
                "MinimalDawg payload exceeds maximum payload capacity",
            ))
        }
    }

    /// Finalizes all remaining frontier states and the root into an immutable [`MinimalDawg`].
    ///
    /// Returns `Err` if the builder was previously poisoned by a mutating freeze/capacity failure
    /// during [`insert`](Self::insert) or if finalizing the remaining frontier exceeds capacity.
    pub fn finish(self) -> Result<MinimalDawg> {
        let (dawg, _) = self.finish_inner()?;
        Ok(dawg)
    }

    fn finish_inner(mut self) -> Result<(MinimalDawg, BuilderStats)> {
        if self.poisoned {
            return Err(ZiporaError::invalid_data(
                "MinimalDawgBuilder is poisoned after a prior freeze error",
            ));
        }

        if !self.has_prev {
            let mut data = Vec::with_capacity(HEADER_LEN);
            data.extend_from_slice(&MINIMAL_DAWG_MAGIC);
            data.push(MINIMAL_DAWG_VERSION);
            data.push(0);
            data.extend_from_slice(&0u16.to_le_bytes());
            data.extend_from_slice(&0u64.to_le_bytes());
            data.extend_from_slice(&0u32.to_le_bytes());
            return Ok((
                MinimalDawg {
                    data: data.into_boxed_slice(),
                    num_keys: 0,
                    num_states: 0,
                    root_offset: 0,
                },
                self.stats,
            ));
        }

        self.freeze_down_to(0)?;
        let root = std::mem::take(&mut self.root);
        let root_addr = self.compile_node(&root)?;

        let num_keys = usize::try_from(self.num_keys)
            .map_err(|_| ZiporaError::invalid_data("MinimalDawg num_keys exceeds usize"))?;
        if self.arena.len() > self.max_payload_bytes {
            return Err(ZiporaError::invalid_data(
                "MinimalDawg payload exceeds maximum payload capacity",
            ));
        }

        let total_len = HEADER_LEN
            .checked_add(self.arena.len())
            .ok_or_else(|| ZiporaError::invalid_data("MinimalDawg total byte size overflow"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(total_len)
            .map_err(|_| ZiporaError::out_of_memory(total_len))?;
        data.extend_from_slice(&MINIMAL_DAWG_MAGIC);
        data.push(MINIMAL_DAWG_VERSION);
        data.push(0); // flags
        data.extend_from_slice(&0u16.to_le_bytes()); // reserved
        data.extend_from_slice(&self.num_keys.to_le_bytes());
        data.extend_from_slice(&root_addr.to_le_bytes());
        data.extend_from_slice(&self.arena);

        Ok((
            MinimalDawg {
                data: data.into_boxed_slice(),
                num_keys,
                num_states: self.num_states,
                root_offset: root_addr,
            },
            self.stats,
        ))
    }
}

#[cfg(test)]
impl MinimalDawgBuilder {
    pub(crate) fn with_max_payload_bytes(reg_bits: u32, max_payload_bytes: usize) -> Result<Self> {
        if max_payload_bytes > u32::MAX as usize {
            return Err(ZiporaError::invalid_data(
                "MinimalDawgBuilder max_payload_bytes exceeds u32::MAX",
            ));
        }
        let mut builder = Self::with_registry_bits(reg_bits)?;
        builder.max_payload_bytes = max_payload_bytes;
        Ok(builder)
    }

    pub(crate) fn finish_with_stats(self) -> Result<(MinimalDawg, BuilderStats)> {
        self.finish_inner()
    }
}

#[derive(Debug, Clone, Copy)]
struct IterFrame {
    addr: usize,
    next_trans: usize,
    emitted_self: bool,
}

/// Iterative lexicographical key iterator over a [`MinimalDawg`].
#[derive(Debug)]
pub struct MinimalDawgIter<'a> {
    payload: &'a [u8],
    stack: Vec<IterFrame>,
    buf: Vec<u8>,
}

impl<'a> MinimalDawgIter<'a> {
    fn from_state(payload: &'a [u8], start_addr: usize, prefix: &[u8]) -> Self {
        Self {
            payload,
            stack: vec![IterFrame {
                addr: start_addr,
                next_trans: 0,
                emitted_self: false,
            }],
            buf: prefix.to_vec(),
        }
    }
}

impl Iterator for MinimalDawgIter<'_> {
    type Item = Vec<u8>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let frame = self.stack.last_mut()?;
            let addr = frame.addr;
            let &tag = self.payload.get(addr)?;
            if !frame.emitted_self {
                frame.emitted_self = true;
                if is_final_tag(tag) {
                    return Some(self.buf.clone());
                }
            }
            let trans_idx = frame.next_trans;
            if let Some((label, target)) = nth_transition(self.payload, addr, trans_idx) {
                frame.next_trans = trans_idx + 1;
                self.buf.push(label);
                self.stack.push(IterFrame {
                    addr: target,
                    next_trans: 0,
                    emitted_self: false,
                });
            } else {
                self.stack.pop();
                if !self.stack.is_empty() {
                    self.buf.pop();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_raw_image(num_keys: u64, root_offset: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
        out.extend_from_slice(&MINIMAL_DAWG_MAGIC);
        out.push(MINIMAL_DAWG_VERSION);
        out.push(0); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved
        out.extend_from_slice(&num_keys.to_le_bytes());
        out.extend_from_slice(&root_offset.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// Independent exact bottom-up DFA minimizer used as an oracle for exact minimality tests.
    fn exact_minimal_state_count(keys: &[Vec<u8>]) -> usize {
        if keys.is_empty() {
            return 0;
        }
        #[derive(Default)]
        struct TrieNode {
            is_final: bool,
            children: Vec<(u8, usize)>,
        }
        let mut nodes = vec![TrieNode::default()];
        for key in keys {
            let mut cur = 0usize;
            for &b in key {
                let next = match nodes[cur].children.binary_search_by_key(&b, |&(c, _)| c) {
                    Ok(pos) => nodes[cur].children[pos].1,
                    Err(pos) => {
                        let id = nodes.len();
                        nodes.push(TrieNode::default());
                        nodes[cur].children.insert(pos, (b, id));
                        id
                    }
                };
                cur = next;
            }
            nodes[cur].is_final = true;
        }

        // Post-order traversal (iterative) to assign canonical minimized state IDs.
        let mut order = Vec::with_capacity(nodes.len());
        let mut stack = vec![(0usize, false)];
        while let Some((u, expanded)) = stack.pop() {
            if expanded {
                order.push(u);
            } else {
                stack.push((u, true));
                for &(_, child) in nodes[u].children.iter().rev() {
                    stack.push((child, false));
                }
            }
        }

        let mut canonical_id = vec![0usize; nodes.len()];
        let mut table: HashMap<(bool, Vec<(u8, usize)>), usize> = HashMap::new();
        for u in order {
            let sig_children: Vec<(u8, usize)> = nodes[u]
                .children
                .iter()
                .map(|&(ch, child)| (ch, canonical_id[child]))
                .collect();
            let sig = (nodes[u].is_final, sig_children);
            let next_id = table.len();
            let id = *table.entry(sig).or_insert(next_id);
            canonical_id[u] = id;
        }
        table.len()
    }

    /// Collect all state-end tags from a validated `ZMDW` v1 payload by walking right-to-left.
    fn collect_state_end_tags(dawg: &MinimalDawg) -> Result<Vec<(usize, u8)>> {
        let payload = dawg
            .as_bytes()
            .get(HEADER_LEN..)
            .ok_or_else(|| ZiporaError::invalid_data("missing header"))?;
        let mut tags = Vec::new();
        let mut end = payload.len();
        while end > 0 {
            let addr = end - 1;
            let tag = payload[addr];
            tags.push((addr, tag));
            let state_len = match tag {
                0x00 | 0x01..=0x5F | 0x80..=0xBF => 1,
                0xC0..=0xCF => {
                    let w_code = (tag >> 1) & 0x07;
                    let w = match w_code {
                        0 | 5 => 0,
                        1..=4 => w_code as usize,
                        _ => return Err(ZiporaError::invalid_data("invalid w_code")),
                    };
                    w + 2
                }
                0xD0..=0xDF => {
                    let n = payload[addr - 1] as usize + 2;
                    let w = (((tag >> 1) & 0x03) as usize) + 1;
                    let shared = (tag & 0x08) != 0;
                    let num_deltas = if shared { 1 } else { n };
                    num_deltas * w + n + 2
                }
                _ => return Err(ZiporaError::invalid_data("invalid tag")),
            };
            end -= state_len;
        }
        Ok(tags)
    }

    #[test]
    fn test_minimal_dawg_empty_and_empty_key() -> Result<()> {
        // 1. Empty DAWG []
        let empty = MinimalDawg::build_from_sorted(Vec::<&[u8]>::new())?;
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.num_states(), 0);
        assert_eq!(empty.mem_size(), 20);
        assert_eq!(
            empty.as_bytes(),
            &[
                0x5a, 0x4d, 0x44, 0x57, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ]
        );
        assert!(!empty.contains(b""));
        assert!(!empty.contains(b"a"));
        assert_eq!(empty.iter().collect::<Vec<_>>(), Vec::<Vec<u8>>::new());
        assert!(empty.keys_with_prefix(b"").is_empty());
        assert!(matches!(
            MinimalDawg::from_bytes(empty.as_bytes()),
            Ok(ref parsed) if parsed == &empty
        ));

        // 2. Singleton empty key [b""]
        let single_empty = MinimalDawg::build_from_sorted([b"".as_slice()])?;
        assert_eq!(single_empty.len(), 1);
        assert!(!single_empty.is_empty());
        assert_eq!(single_empty.num_states(), 1);
        assert_eq!(single_empty.mem_size(), 21);
        assert_eq!(
            single_empty.as_bytes(),
            &[
                0x5a, 0x4d, 0x44, 0x57, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ]
        );
        assert!(single_empty.contains(b""));
        assert!(!single_empty.contains(b"a"));
        assert_eq!(
            single_empty.iter().collect::<Vec<_>>(),
            vec![Vec::<u8>::new()]
        );
        assert!(matches!(
            MinimalDawg::from_bytes(single_empty.as_bytes()),
            Ok(ref parsed) if parsed == &single_empty
        ));

        // 3. [b"", b"a", b"ab"]
        let small = MinimalDawg::build_from_sorted([b"".as_slice(), b"a", b"ab"])?;
        assert_eq!(small.len(), 3);
        assert!(small.contains(b""));
        assert!(small.contains(b"a"));
        assert!(small.contains(b"ab"));
        assert!(!small.contains(b"abc"));
        assert!(!small.contains(b"b"));
        assert_eq!(
            small.iter().collect::<Vec<_>>(),
            vec![Vec::new(), b"a".to_vec(), b"ab".to_vec()]
        );
        assert!(matches!(
            MinimalDawg::from_bytes(small.as_bytes()),
            Ok(ref parsed) if parsed == &small
        ));

        // 4. Verify has_prev == true && prev_key.is_empty() distinction
        let mut builder = MinimalDawgBuilder::new();
        assert!(builder.insert(b"")?);
        assert!(!builder.insert(b"")?);
        assert!(builder.insert(b"a")?);
        let built = builder.finish()?;
        assert_eq!(built.len(), 2);
        assert_eq!(
            built.iter().collect::<Vec<_>>(),
            vec![Vec::new(), b"a".to_vec()]
        );
        assert!(matches!(
            MinimalDawg::from_bytes(built.as_bytes()),
            Ok(ref parsed) if parsed == &built
        ));
        Ok(())
    }

    #[test]
    fn test_minimal_dawg_builder_duplicates_unsorted_and_registry_bits() -> Result<()> {
        let mut b = MinimalDawgBuilder::new();
        assert!(b.insert(b"beta")?);
        assert!(!b.insert(b"beta")?);
        assert!(b.insert(b"alpha").is_err());
        assert!(b.insert(b"").is_err());
        // Builder state must be uncorrupted after rejected out-of-order inserts
        assert!(b.insert(b"gamma")?);
        assert!(!b.insert(b"gamma")?);
        assert!(b.insert(b"beta").is_err());
        let dawg = b.finish()?;
        assert_eq!(dawg.len(), 2);
        assert_eq!(
            dawg.iter().collect::<Vec<_>>(),
            vec![b"beta".to_vec(), b"gamma".to_vec()]
        );

        for bad in [0u32, 9, 25, 32] {
            assert!(
                MinimalDawgBuilder::with_registry_bits(bad).is_err(),
                "reg_bits={bad} must be rejected"
            );
        }
        for good in [10u32, 16, 24] {
            let mut gb = MinimalDawgBuilder::with_registry_bits(good)?;
            assert!(gb.insert(b"a")?);
            assert!(gb.insert(b"b")?);
            let gd = gb.finish()?;
            assert_eq!(gd.len(), 2);
            assert!(gd.contains(b"a") && gd.contains(b"b"));
        }
        Ok(())
    }

    #[test]
    fn test_minimal_dawg_exact_minimality_vs_independent_minimizer() -> Result<()> {
        let prefixes = ["alpha", "beta", "gamma", "delta", "eps"];
        let mids = [
            "00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13",
            "14", "15", "16", "17", "18", "19",
        ];
        let suffixes = [
            "index.html",
            "data.json",
            "style.css",
            "app.js",
            "a",
            "ab",
            "abc",
            "tail/0",
            "tail/1",
            "tail/2",
            "tail/3",
            "tail/4",
            "tail/5",
            "tail/6",
            "tail/7",
        ];
        let mut keys: Vec<Vec<u8>> = Vec::with_capacity(1501);
        keys.push(Vec::new());
        for p in prefixes {
            for m in mids {
                for s in suffixes {
                    keys.push(format!("{p}/{m}/{s}").into_bytes());
                }
            }
        }
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), 1501);

        let mut builder = MinimalDawgBuilder::new();
        for k in &keys {
            assert!(builder.insert(k)?);
        }
        let (dawg, stats) = builder.finish_with_stats()?;
        assert_eq!(
            stats.evictions, 0,
            "1501 structured keys must fit in reg_bits=16 with zero evictions through final root flush"
        );

        let exact_states = exact_minimal_state_count(&keys);
        assert_eq!(
            dawg.num_states(),
            exact_states,
            "zero-eviction MinimalDawg must match exact DFA minimizer state count"
        );
        assert_eq!(dawg.len(), keys.len());
        for k in &keys {
            assert!(dawg.contains(k));
        }
        assert!(!dawg.contains(b"alpha/00/missing"));
        assert!(!dawg.contains(b"zeta/00/index.html"));
        assert_eq!(dawg.iter().collect::<Vec<_>>(), keys);
        assert!(matches!(
            MinimalDawg::from_bytes(dawg.as_bytes()),
            Ok(ref parsed) if parsed == &dawg
        ));
        Ok(())
    }

    #[test]
    fn test_minimal_dawg_bounded_registry_eviction_and_collision_correctness() -> Result<()> {
        let mut keys: Vec<Vec<u8>> = Vec::with_capacity(5_000);
        for i in 0u64..5_000 {
            let mut h = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h ^= h >> 30;
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h ^= h >> 27;
            let k = format!("k{:05}_{:016x}", i, h).into_bytes();
            keys.push(k);
        }
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), 5_000);

        let mut builder = MinimalDawgBuilder::with_registry_bits(10)?;
        for k in &keys {
            assert!(builder.insert(k)?);
        }
        let (dawg, stats) = builder.finish_with_stats()?;
        assert!(
            stats.evictions > 0,
            "expected registry evictions with reg_bits=10 on 5000 distinct-suffix keys"
        );
        assert!(
            stats.set_collisions > 0,
            "expected same-set unequal-transition collisions with reg_bits=10"
        );
        assert_eq!(dawg.len(), keys.len());
        for k in &keys {
            assert!(dawg.contains(k));
            let mut mutated = k.clone();
            if let Some(last) = mutated.last_mut() {
                *last ^= 0x01;
            }
            if keys.binary_search(&mutated).is_err() {
                assert!(!dawg.contains(&mutated));
            }
        }
        assert_eq!(dawg.iter().collect::<Vec<_>>(), keys);
        assert!(matches!(
            MinimalDawg::from_bytes(dawg.as_bytes()),
            Ok(ref parsed) if parsed == &dawg
        ));
        // Exact byte-for-byte parity with the pre-prefilter 4434e90 untagged 4-way registry
        let mut fnv128: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
        for &byte in dawg.as_bytes() {
            fnv128 ^= u128::from(byte);
            fnv128 = fnv128.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        }
        assert_eq!(dawg.as_bytes().len(), 105_744);
        assert_eq!(dawg.num_states(), 79_934);
        assert_eq!(stats.evictions, 78_909);
        assert_eq!(stats.set_collisions, 322_020);
        assert_eq!(fnv128, 0x25ab_9426_1ef9_3b56_dc96_bfd1_f601_fc09u128);
        Ok(())
    }

    #[test]
    fn test_minimal_dawg_builder_freeze_failure_is_terminal_and_key_count_prechecked() -> Result<()>
    {
        // 1. Mutating freeze failure under a 2-byte payload bound poisons the builder.
        let mut b = MinimalDawgBuilder::with_max_payload_bytes(10, 2)?;
        assert!(b.insert(b"aaa")?);
        assert!(b.insert(b"b").is_err());
        assert!(b.poisoned);
        assert!(b.insert(b"c").is_err());
        assert!(b.finish().is_err());

        // 2. Zero-byte payload bound rejects first insert without mutating arena/has_prev.
        let mut zero_cap = MinimalDawgBuilder::with_max_payload_bytes(10, 0)?;
        assert!(zero_cap.insert(b"a").is_err());
        assert!(!zero_cap.poisoned);
        assert!(!zero_cap.has_prev);
        assert!(zero_cap.arena.is_empty());
        let empty = zero_cap.finish()?;
        assert!(empty.is_empty());
        assert!(matches!(
            MinimalDawg::from_bytes(empty.as_bytes()),
            Ok(ref parsed) if parsed == &empty
        ));

        // 3. Out-of-order and duplicate inputs are non-mutating and recoverable.
        let mut rec = MinimalDawgBuilder::new();
        assert!(rec.insert(b"b")?);
        assert!(rec.insert(b"a").is_err());
        assert!(!rec.poisoned);
        assert!(!rec.insert(b"b")?);
        assert!(rec.insert(b"c")?);
        let dawg = rec.finish()?;
        assert_eq!(dawg.len(), 2);
        assert_eq!(
            dawg.iter().collect::<Vec<_>>(),
            vec![b"b".to_vec(), b"c".to_vec()]
        );
        assert!(matches!(
            MinimalDawg::from_bytes(dawg.as_bytes()),
            Ok(ref parsed) if parsed == &dawg
        ));

        // 4. Key-count overflow is checked before any mutation (both subsequent and first insert).
        let mut ovf = MinimalDawgBuilder::new();
        assert!(ovf.insert(b"a")?);
        ovf.num_keys = u64::MAX;
        assert!(ovf.insert(b"b").is_err());
        assert_eq!(ovf.prev_key, b"a");
        assert!(!ovf.poisoned);

        let mut ovf_first = MinimalDawgBuilder::new();
        ovf_first.num_keys = u64::MAX;
        assert!(ovf_first.insert(b"a").is_err());
        assert!(!ovf_first.has_prev);
        assert!(ovf_first.arena.is_empty());
        assert!(!ovf_first.poisoned);
        Ok(())
    }

    #[test]
    fn test_minimal_dawg_registry_tag_collision_hit_and_mru_eviction() -> Result<()> {
        // Part 1: Deterministic same-tag unequal-state rejection + true semantic hit.
        let mut b = MinimalDawgBuilder::with_registry_bits(10)?;
        b.arena.push(0x00);
        b.num_states = 1;

        let node_a = BuilderNode {
            is_final: false,
            transitions: vec![(b'a', 0)],
        };
        let node_b = BuilderNode {
            is_final: false,
            transitions: vec![(b'b', 0)],
        };
        let forced_hash = 0xDEAD_BEEF_0000_0005u64;
        let forced_tag = forced_hash & HASH_TAG_MASK;
        let set_base = ((forced_hash & b.set_mask) as usize) << 2;

        let addr_a = b.compile_node_with_hash(&node_a, forced_hash)?;
        assert_eq!(b.num_states, 2);
        assert_eq!(b.stats.set_collisions, 0);
        assert_eq!(b.stats.evictions, 0);

        // Compile unequal state B with the exact same hash (same set AND same 32-bit hash_hi).
        let addr_b = b.compile_node_with_hash(&node_b, forced_hash)?;
        assert_ne!(addr_b, addr_a);
        assert_eq!(b.num_states, 3);
        assert_eq!(b.stats.set_collisions, 1);
        assert_eq!(b.stats.evictions, 0);
        assert_eq!(
            b.registry[set_base..set_base + 4],
            [
                forced_tag | u64::from(addr_b),
                forced_tag | u64::from(addr_a),
                EMPTY_ENTRY,
                EMPTY_ENTRY,
            ]
        );

        // Recompile equal state A with the same hash: probes B (collision +1), hits A at way 1,
        // rotates packed A entry back to way 0 without emitting a new state.
        let addr_a2 = b.compile_node_with_hash(&node_a, forced_hash)?;
        assert_eq!(addr_a2, addr_a);
        assert_eq!(b.num_states, 3);
        assert_eq!(b.stats.set_collisions, 2);
        assert_eq!(b.stats.evictions, 0);
        assert_eq!(
            b.registry[set_base..set_base + 4],
            [
                forced_tag | u64::from(addr_a),
                forced_tag | u64::from(addr_b),
                EMPTY_ENTRY,
                EMPTY_ENTRY,
            ]
        );

        // Part 2: Exact same-set A, B, C, D, A, E MRU sequence from empty.
        let mut mru = MinimalDawgBuilder::with_registry_bits(10)?;
        mru.arena.push(0x00);
        mru.num_states = 1;

        let nodes: [BuilderNode; 5] = (*b"abcde").map(|ch| BuilderNode {
            is_final: false,
            transitions: vec![(ch, 0)],
        });
        let hashes: [u64; 5] = [1u64 << 32, 2u64 << 32, 3u64 << 32, 4u64 << 32, 5u64 << 32];

        let addr0 = mru.compile_node_with_hash(&nodes[0], hashes[0])?; // [A, -, -, -] (0)
        let _addr1 = mru.compile_node_with_hash(&nodes[1], hashes[1])?; // [B, A, -, -] (+1 = 1)
        let addr2 = mru.compile_node_with_hash(&nodes[2], hashes[2])?; // [C, B, A, -] (+2 = 3)
        let addr3 = mru.compile_node_with_hash(&nodes[3], hashes[3])?; // [D, C, B, A] (+3 = 6)
        let addr0_reuse = mru.compile_node_with_hash(&nodes[0], hashes[0])?; // [A, D, C, B] (+3 = 9)
        assert_eq!(addr0_reuse, addr0);
        let addr4 = mru.compile_node_with_hash(&nodes[4], hashes[4])?; // [E, A, D, C] (+4 = 13, evict B)

        assert_eq!(mru.stats.set_collisions, 13);
        assert_eq!(mru.stats.evictions, 1);
        assert_eq!(
            mru.registry[0..4],
            [
                (hashes[4] & HASH_TAG_MASK) | u64::from(addr4),
                (hashes[0] & HASH_TAG_MASK) | u64::from(addr0),
                (hashes[3] & HASH_TAG_MASK) | u64::from(addr3),
                (hashes[2] & HASH_TAG_MASK) | u64::from(addr2),
            ]
        );
        Ok(())
    }

    #[test]
    fn test_minimal_dawg_all_five_opcodes_and_leaf_lut() -> Result<()> {
        // 1. Exhaustive 64-member bijection + 192-non-member sentinel check (64 + 192 == 256)
        let mut members = [false; 256];
        for (idx, &byte_val) in LEAF_DECODE_LUT.iter().enumerate() {
            let expected_tag = 0x80u8 + (idx as u8);
            assert_eq!(
                LEAF_ENCODE_LUT[byte_val as usize], expected_tag,
                "bijection mismatch for idx={idx}, byte={byte_val:#x}"
            );
            assert!(
                !members[byte_val as usize],
                "duplicate byte in LEAF_DECODE_LUT"
            );
            members[byte_val as usize] = true;
        }
        let mut member_count = 0usize;
        let mut sentinel_count = 0usize;
        for b in 0usize..256 {
            if members[b] {
                member_count += 1;
                assert!((0x80..=0xBF).contains(&LEAF_ENCODE_LUT[b]));
            } else {
                sentinel_count += 1;
                assert_eq!(LEAF_ENCODE_LUT[b], 0u8);
            }
        }
        assert_eq!(member_count, 64);
        assert_eq!(sentinel_count, 192);
        assert_eq!(member_count + sentinel_count, 256);

        // 2. Builder fixture covering 0x00, OneTransToLeaf, OneTransNext, OneTransGeneral
        // (w_code 0, 1, 2, 3, 5; is_final false/true; non-ASCII 0x00/0x7F/0xFF),
        // and Multi (shared 0/1; is_final false/true; n in {2, 16, 17, 256}; w in {1, 2, 3}).
        let mut keys: Vec<Vec<u8>> = vec![
            Vec::new(),
            // OneTransToLeaf & OneTransNext & OneTransGeneral w_code=0,5 (final & non-final non-LUT)
            b"\x00".to_vec(),
            b"\x00\x01".to_vec(),
            b"\x01\xfe\xfd".to_vec(), // \xfd->0, then \xfe->start-1 => w_code=0, !is_final
            b"\x02\xfa".to_vec(),
            b"\x02\xfa\xfb\xfc".to_vec(), // \xfc->0, \xfb->start-1, is_final=true => w_code=0, is_final
            b"\x7f".to_vec(),
            b"\x7f\x00".to_vec(),
            b"\xff".to_vec(),
            b"\xff\xff".to_vec(),
        ];
        // Shared-target Multi with n=2, n=16, n=17, n=256 (final & non-final)
        for ch in 0u8..2 {
            keys.push(vec![b'A', ch]);
        }
        for ch in 0u8..16 {
            keys.push(vec![b'B', ch]);
        }
        keys.push(vec![b'C']); // is_final = true on Multi n=17
        for ch in 0u8..17 {
            keys.push(vec![b'C', ch]);
        }
        for ch in 0u8..=255 {
            keys.push(vec![b'D', ch]);
        }
        // Non-shared Multi with n=256 (distinct targets for each byte)
        for ch in 0u8..=255 {
            keys.push(vec![b'E', ch, ch]);
        }
        // Create an early shared non-leaf target `S_early` (`"xy"`), then push > 66 KiB of
        // distinct payload states so later references hit w_code=1, w_code=2, and w_code=3
        // for both OneTransGeneral and Multi!
        keys.push(b"F0xy".to_vec());
        // w=1 gap (~20 bytes):
        keys.push(b"F1pqr".to_vec());
        keys.push(b"F2xy".to_vec()); // unary w_code=1 (delta in 2..=255)
        // w=2 gap (~350 bytes):
        for i in 0u16..20 {
            let mut k = format!("G{:02}", i).into_bytes();
            k.extend((0u8..20).map(|j| b'a' + ((i as u8 + j) % 26)));
            keys.push(k);
        }
        keys.push(b"H0xy".to_vec()); // unary w_code=2
        keys.push(b"H1".to_vec());
        keys.push(b"H1a".to_vec());
        keys.push(b"H1xy".to_vec()); // Multi w=2
        // w=3 gap (> 66,000 bytes):
        for i in 0u32..400 {
            let mut k = format!("M{:03}_", i).into_bytes();
            let mut x = i.wrapping_mul(0x9e37_79b1).wrapping_add(1);
            for _ in 0..180 {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                k.push(b'a' + ((x >> 24) as u8 % 26));
            }
            keys.push(k);
        }
        // Unary w_code=3 (both !is_final and is_final) referencing early `"xy"` state (>65535 B back)
        keys.push(b"Z0xy".to_vec());
        keys.push(b"Z1".to_vec());
        keys.push(b"Z1xy".to_vec());
        // Multi w=3 (both shared and non-shared) referencing early `"xy"` state (>65535 B back)
        keys.push(b"Z2axy".to_vec());
        keys.push(b"Z2bxy".to_vec());
        keys.push(b"Z3axy".to_vec());
        keys.push(b"Z3bq".to_vec());

        keys.sort();
        keys.dedup();
        let dawg = MinimalDawg::build_from_sorted(&keys)?;
        assert_eq!(dawg.len(), keys.len());
        assert!(dawg.as_bytes().len() > 66_000);
        for k in &keys {
            assert!(dawg.contains(k));
        }
        assert_eq!(dawg.iter().collect::<Vec<_>>(), keys);
        assert!(matches!(
            MinimalDawg::from_bytes(dawg.as_bytes()),
            Ok(ref parsed) if parsed == &dawg
        ));

        // Verify all 5 opcode families and specific width codes actually appeared in the output
        let tags = collect_state_end_tags(&dawg)?;
        let mut has_leaf = false;
        let mut has_next = false;
        let mut has_to_leaf = false;
        let mut otg_wcodes = [false; 6];
        let mut otg_final = [false; 2];
        let mut multi_shared = [false; 2];
        let mut multi_final = [false; 2];
        let mut multi_w = [false; 5];
        for &(_, tag) in &tags {
            match tag {
                0x00 => has_leaf = true,
                0x01..=0x5F => has_next = true,
                0x80..=0xBF => has_to_leaf = true,
                0xC0..=0xCF => {
                    let wc = ((tag >> 1) & 0x07) as usize;
                    otg_wcodes[wc] = true;
                    otg_final[(tag & 1) as usize] = true;
                }
                0xD0..=0xDF => {
                    multi_shared[usize::from((tag & 0x08) != 0)] = true;
                    multi_final[(tag & 1) as usize] = true;
                    multi_w[(((tag >> 1) & 0x03) as usize) + 1] = true;
                }
                _ => return Err(ZiporaError::invalid_data("unexpected tag")),
            }
        }
        assert!(has_leaf && has_next && has_to_leaf);
        assert!(otg_wcodes[0], "OneTransGeneral w_code=0 not exercised");
        assert!(otg_wcodes[1], "OneTransGeneral w_code=1 not exercised");
        assert!(otg_wcodes[2], "OneTransGeneral w_code=2 not exercised");
        assert!(otg_wcodes[3], "OneTransGeneral w_code=3 not exercised");
        assert!(otg_wcodes[5], "OneTransGeneral w_code=5 not exercised");
        assert!(otg_final[0] && otg_final[1]);
        assert!(multi_shared[0] && multi_shared[1]);
        assert!(multi_final[0] && multi_final[1]);
        assert!(multi_w[1] && multi_w[2] && multi_w[3]);

        // 3. Hand-crafted valid w=4 OneTransGeneral + Multi (shared & non-shared) round-trip
        // State 0 @ 0: 0x00 (leaf)
        // State 1 @ 1..=6 (start=1, addr=6): OneTransGeneral w=4, is_final=true, label=b'a', delta=1 -> target=0
        //   tag = 0xC0 | (4 << 1) | 1 = 0xC9
        // State 2 @ 7..=14 (start=7, addr=14): Multi shared=true, w=4, is_final=false, n=2, labels=[b'x', b'y'], delta=1 -> target=6
        //   deltas=[1,0,0,0] (4B), labels=[b'x', b'y'] (2B), n_minus_2=0 (1B), tag = 0xD0 | 0x08 | (3<<1) | 0 = 0xDE
        // State 3 @ 15..=26 (start=15, addr=26): Multi shared=false, w=4, is_final=true, n=2, labels=[b'p', b'q'],
        //   deltas=[15 -> target 0, 1 -> target 14], n_minus_2=0, tag = 0xD0 | 0 | (3<<1) | 1 = 0xD7
        let mut p_w4 = Vec::new();
        p_w4.push(0x00); // addr 0
        p_w4.extend_from_slice(&1u32.to_le_bytes()); // start 1
        p_w4.push(b'a');
        p_w4.push(0xC9); // addr 6
        p_w4.extend_from_slice(&1u32.to_le_bytes()); // start 7 -> target 6
        p_w4.extend_from_slice(b"xy");
        p_w4.push(0); // n_minus_2 = 0
        p_w4.push(0xDE); // addr 14
        p_w4.extend_from_slice(&15u32.to_le_bytes()); // start 15 -> target 0
        p_w4.extend_from_slice(&1u32.to_le_bytes()); // start 15 -> target 14
        p_w4.extend_from_slice(b"pq");
        p_w4.push(0); // n_minus_2 = 0
        p_w4.push(0xD7); // addr 26
        // Keys from root (addr 26): "", "p", "qx", "qxa", "qy", "qya" => 6 keys
        let raw_w4 = make_raw_image(6, (p_w4.len() - 1) as u32, &p_w4);
        let parsed_w4 = MinimalDawg::from_bytes(&raw_w4)?;
        assert_eq!(parsed_w4.len(), 6);
        assert_eq!(parsed_w4.num_states(), 4);
        assert_eq!(
            parsed_w4.iter().collect::<Vec<_>>(),
            vec![
                b"".to_vec(),
                b"p".to_vec(),
                b"qx".to_vec(),
                b"qxa".to_vec(),
                b"qy".to_vec(),
                b"qya".to_vec(),
            ]
        );
        for expected in [b"".as_slice(), b"p", b"qx", b"qxa", b"qy", b"qya"] {
            assert!(parsed_w4.contains(expected));
        }
        assert!(!parsed_w4.contains(b"q"));
        Ok(())
    }

    #[test]
    fn test_minimal_dawg_payload_boundary_lengths_and_word_ranks() -> Result<()> {
        // Test exact payload lengths L in {0, 1, 2, 19, 20, 63, 64, 65, 128, 129}
        for &target_len in &[0usize, 1, 2, 19, 20, 63, 64, 65, 128, 129] {
            let dawg = if target_len == 0 {
                MinimalDawg::build_from_sorted(Vec::<&[u8]>::new())?
            } else if target_len == 1 {
                MinimalDawg::build_from_sorted([b"".as_slice()])?
            } else {
                // Single key of length (target_len - 1) made of 'a's:
                // payload = [0x00, 0x80 (a->0), 0x42 (a->1), 0x42 (a->2), ...] -> exact len = target_len!
                let key = vec![b'a'; target_len - 1];
                let d = MinimalDawg::build_from_sorted([key.as_slice()])?;
                assert_eq!(d.as_bytes().len() - HEADER_LEN, target_len);
                d
            };
            let parsed = MinimalDawg::from_bytes(dawg.as_bytes())?;
            assert_eq!(parsed, dawg);
            assert_eq!(parsed.as_bytes().len() - HEADER_LEN, target_len);
            if target_len == 0 {
                assert_eq!(parsed.len(), 0);
                assert!(parsed.iter().next().is_none());
            } else {
                let expected = vec![b'a'; target_len - 1];
                assert_eq!(parsed.len(), 1);
                assert!(parsed.contains(&expected));
                assert_eq!(parsed.iter().collect::<Vec<_>>(), vec![expected]);
            }
        }

        // Explicitly test transitions targeting exact word-boundary addresses 0, 63, 64, 65
        // inside payloads of lengths 128 and 129.
        for &total_len in &[128usize, 129] {
            // Chain of 1-byte states at offsets 0..=chain_end, then a Multi root at the end
            // transitioning directly to addresses 0, 63, 64, 65!
            // Multi state with n=4, w=1, shared=0 has length: 4*1 + 4 + 2 = 10 bytes.
            // So start = total_len - 10, chain has `start` bytes (addrs 0..start-1),
            // which includes 0, 63, 64, 65 since start >= 118.
            let start = total_len - 10;
            let mut payload = Vec::with_capacity(total_len);
            payload.push(0x00); // addr 0: accepts ""
            payload.push(0x80); // addr 1: 'a' -> 0 (accepts "a")
            for _ in 2..start {
                payload.push(b'a' - 0x1F); // addr k: 'a' -> k-1 (accepts "a"^k)
            }
            // Root Multi @ start..total_len (addr = total_len - 1):
            // labels = [b'0', b'1', b'2', b'3'] -> targets [0, 63, 64, 65]
            let targets = [0usize, 63, 64, 65];
            for &t in &targets {
                payload.push((start - t) as u8);
            }
            payload.extend_from_slice(b"0123");
            payload.push(2); // n_minus_2 = 4 - 2
            payload.push(0xD0); // shared=0, w=1, is_final=false
            assert_eq!(payload.len(), total_len);

            let raw = make_raw_image(4, (total_len - 1) as u32, &payload);
            let parsed = MinimalDawg::from_bytes(&raw)?;
            assert_eq!(parsed.len(), 4);
            let mut expected_keys = Vec::new();
            for (idx, &t) in targets.iter().enumerate() {
                let mut k = vec![b'0' + (idx as u8)];
                k.extend(std::iter::repeat_n(b'a', t));
                assert!(parsed.contains(&k));
                expected_keys.push(k);
            }
            assert_eq!(parsed.iter().collect::<Vec<_>>(), expected_keys);
        }

        // Nonuniform path counts across the word 0/1 boundary (offsets 63, 64, 65) so skipping
        // prior-word `block_rank` cannot accidentally total the advertised key count:
        // offset 0 = 0x00 (1), offsets 62..=63 = [b'x', 0xCB] (2), offset 64 = 'y'->63 (2),
        // offset 65 = 'z'->64 (2), root transitions '0'->0, '1'->63, '2'->64, '3'->65 => 7 keys.
        for &total_len in &[128usize, 129] {
            let start = total_len - 10;
            let mut payload = Vec::with_capacity(total_len);
            payload.push(0x00); // addr 0: accepts "" (count 1)
            payload.extend(std::iter::repeat_n(0x80, 61)); // addrs 1..=61 (count 1 each)
            payload.push(b'x'); // addr 62 (interior)
            payload.push(0xCB); // addr 63: is_final=true, 'x'->0 (count 2)
            payload.push(b'y' - 0x1F); // addr 64: 'y'->63 (count 2)
            payload.push(b'z' - 0x1F); // addr 65: 'z'->64 (count 2)
            payload.extend(std::iter::repeat_n(0x80, start - 66)); // addrs 66..start
            for &t in &[0usize, 63, 64, 65] {
                payload.push((start - t) as u8);
            }
            payload.extend_from_slice(b"0123");
            payload.push(2); // n_minus_2 = 4 - 2
            payload.push(0xD0); // shared=0, w=1, is_final=false
            assert_eq!(payload.len(), total_len);

            let raw = make_raw_image(7, (total_len - 1) as u32, &payload);
            let parsed = MinimalDawg::from_bytes(&raw)?;
            assert_eq!(parsed.len(), 7);
            let expected_keys = vec![
                b"0".to_vec(),
                b"1".to_vec(),
                b"1x".to_vec(),
                b"2y".to_vec(),
                b"2yx".to_vec(),
                b"3zy".to_vec(),
                b"3zyx".to_vec(),
            ];
            for k in &expected_keys {
                assert!(parsed.contains(k));
            }
            assert!(!parsed.contains(b"2"));
            assert!(!parsed.contains(b"3"));
            assert!(!parsed.contains(b"3z"));
            assert_eq!(parsed.iter().collect::<Vec<_>>(), expected_keys);
        }
        Ok(())
    }

    #[test]
    fn test_minimal_dawg_from_bytes_negative_matrix() -> Result<()> {
        // 1. < 20 B truncation
        let valid_empty = make_raw_image(0, 0, &[]);
        for len in 0..HEADER_LEN {
            assert!(MinimalDawg::from_bytes(&valid_empty[..len]).is_err());
        }

        // 2. Bad magic
        let mut bad = valid_empty.clone();
        bad[0] = b'X';
        assert!(MinimalDawg::from_bytes(&bad).is_err());

        // 3. Version 0 and 2
        for v in [0u8, 2u8] {
            let mut m = valid_empty.clone();
            m[4] = v;
            assert!(MinimalDawg::from_bytes(&m).is_err());
        }

        // 4. Non-zero flags
        let mut m = valid_empty.clone();
        m[5] = 1;
        assert!(MinimalDawg::from_bytes(&m).is_err());

        // 5. Non-zero reserved
        for idx in [6usize, 7] {
            let mut r = valid_empty.clone();
            r[idx] = 1;
            assert!(MinimalDawg::from_bytes(&r).is_err());
        }

        // 6. num_keys == 0 with root_offset != 0
        assert!(MinimalDawg::from_bytes(&make_raw_image(0, 1, &[])).is_err());

        // 7. num_keys == 0 with non-empty payload
        assert!(MinimalDawg::from_bytes(&make_raw_image(0, 0, &[0x00])).is_err());

        // 8. num_keys > 0 with empty payload
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 0, &[])).is_err());

        // 9. root_offset != payload.len() - 1
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 0, &[0x00, 0x80])).is_err());
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 2, &[0x00, 0x80])).is_err());

        // 10. payload byte 0 != 0x00
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 0, &[0x80])).is_err());
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 1, &[0x01, 0x80])).is_err());

        // 11. Second 0x00 state-end tag at addr > 0
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 1, &[0x00, 0x00])).is_err());

        // 12. Reserved 0x60..=0x7F
        for tag in 0x60u8..=0x7F {
            assert!(MinimalDawg::from_bytes(&make_raw_image(1, 1, &[0x00, tag])).is_err());
        }

        // 13. Reserved 0xE0..=0xFF
        for tag in 0xE0u8..=0xFF {
            assert!(MinimalDawg::from_bytes(&make_raw_image(1, 1, &[0x00, tag])).is_err());
        }

        // 14. OneTransGeneral w_code in {6, 7} (0xCC..=0xCF)
        for tag in 0xCCu8..=0xCF {
            assert!(MinimalDawg::from_bytes(&make_raw_image(1, 2, &[0x00, b'a', tag])).is_err());
        }

        // 15. OneTransNext and OneTransToLeaf at addr == 0
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 0, &[0x42])).is_err());
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 0, &[0x80])).is_err());

        // 16. OneTransGeneral and Multi with start == 0 (missing leaf 0x00)
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 1, &[b'a', 0xCA])).is_err());
        assert!(MinimalDawg::from_bytes(&make_raw_image(2, 4, &[1, b'a', b'b', 0, 0xD8])).is_err());

        // 17. Multi n_minus_2 == 255 (n = 257)
        let mut bad_n257 = vec![0x00];
        bad_n257.push(1); // shared delta
        bad_n257.extend(0u8..=255);
        bad_n257.push(0); // extra byte for 257th label
        bad_n257.push(255); // n_minus_2 == 255 (FORBIDDEN)
        bad_n257.push(0xD8);
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(257, (bad_n257.len() - 1) as u32, &bad_n257))
                .is_err()
        );

        // 18. Multi unsorted or duplicate labels
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(2, 5, &[0x00, 1, b'b', b'a', 0, 0xD8]))
                .is_err()
        );
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(2, 5, &[0x00, 1, b'a', b'a', 0, 0xD8]))
                .is_err()
        );

        // 19. delta == 0 (OneTransGeneral & Multi shared / non-shared)
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 3, &[0x00, 0, b'a', 0xC2])).is_err());
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(2, 5, &[0x00, 0, b'a', b'b', 0, 0xD8]))
                .is_err()
        );
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(2, 6, &[0x00, 1, 0, b'a', b'b', 0, 0xD0]))
                .is_err()
        );

        // 20. delta > start (OneTransGeneral & Multi shared / non-shared)
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 3, &[0x00, 2, b'a', 0xC2])).is_err());
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(2, 5, &[0x00, 2, b'a', b'b', 0, 0xD8]))
                .is_err()
        );
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(2, 6, &[0x00, 2, 1, b'a', b'b', 0, 0xD0]))
                .is_err()
        );

        // 21. Mid-state transition target (not in valid_ends) — both L <= 64 and L > 64 paths.
        // Advertise num_keys = 2 (matching state 1's count at addr 2) so removing the `valid_ends`
        // guard would falsely accept; pair each with a positive twin targeting valid state end 2.
        // State 0 @ 0: 0x00
        // State 1 @ 1..=2: [b'a', 0xCB] (addr 2, count 2; byte 1 is interior, NOT a state end)
        // State 2 @ 3..=5: OneTransGeneral w=1, delta=2 -> target = 3 - 2 = 1 (interior!)
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(2, 5, &[0x00, b'a', 0xCB, 2, b'b', 0xC2]))
                .is_err()
        );
        let mid_small_ok =
            MinimalDawg::from_bytes(&make_raw_image(2, 5, &[0x00, b'a', 0xCB, 1, b'b', 0xC2]))?;
        assert_eq!(mid_small_ok.len(), 2);
        assert_eq!(
            mid_small_ok.iter().collect::<Vec<_>>(),
            vec![b"b".to_vec(), b"ba".to_vec()]
        );
        // Same for L > 64 path (multi-word valid_ends + block_rank)
        let mut mid_large = vec![0x00, b'a', 0xCB]; // addr 2; byte 1 is interior
        mid_large.extend(std::iter::repeat_n(0x80, 70)); // valid 1-byte states at addrs 3..=72
        // State @ start=73, delta=72 -> target = 1 (interior byte of state 1!)
        mid_large.push(72);
        mid_large.push(b'z');
        mid_large.push(0xC2);
        assert!(
            MinimalDawg::from_bytes(&make_raw_image(2, (mid_large.len() - 1) as u32, &mid_large))
                .is_err()
        );
        let mut mid_large_ok_payload = vec![0x00, b'a', 0xCB];
        mid_large_ok_payload.extend(std::iter::repeat_n(0x80, 70));
        // Positive twin: delta=71 -> target = 73 - 71 = 2 (valid state end 2)
        mid_large_ok_payload.extend_from_slice(&[71, b'z', 0xC2]);
        let mid_large_ok = MinimalDawg::from_bytes(&make_raw_image(
            2,
            (mid_large_ok_payload.len() - 1) as u32,
            &mid_large_ok_payload,
        ))?;
        assert_eq!(mid_large_ok.len(), 2);
        assert_eq!(
            mid_large_ok.iter().collect::<Vec<_>>(),
            vec![b"z".to_vec(), b"za".to_vec()]
        );

        // 22. header.num_keys mismatch (+1 and -1)
        let good = MinimalDawg::build_from_sorted([b"a".as_slice(), b"b", b"c"])?;
        for delta in [-1i64, 1i64] {
            let mut tampered = good.as_bytes().to_vec();
            let wrong_keys = ((good.len() as i64) + delta) as u64;
            tampered[8..16].copy_from_slice(&wrong_keys.to_le_bytes());
            assert!(MinimalDawg::from_bytes(&tampered).is_err());
        }

        // 23. Discriminating u64 path-count overflow:
        // 64 binary shared_target=1, n=2 layers over 0x00 with ONLY the root final,
        // advertised header.num_keys = 1u64 (true count = 2^64 + 1, which wraps to 1 mod 2^64!).
        let mut overflow_payload = vec![0x00]; // addr 0, count = 1
        for layer in 1..=64 {
            // Previous state ended at `start - 1`, so delta = 1 reaches previous state!
            let tag = if layer == 64 { 0xD9 } else { 0xD8 }; // shared=1, w=1, root is_final=1
            overflow_payload.push(1); // delta = 1 -> previous state
            overflow_payload.push(b'0');
            overflow_payload.push(b'1');
            overflow_payload.push(0); // n_minus_2 = 0 (n = 2)
            overflow_payload.push(tag);
        }
        let overflow_img =
            make_raw_image(1, (overflow_payload.len() - 1) as u32, &overflow_payload);
        assert!(
            MinimalDawg::from_bytes(&overflow_img).is_err(),
            "2^64 + 1 path count wrapping to advertised num_keys=1 MUST be rejected"
        );

        // 24. Raw 1-byte truncation loop over valid multi-opcode image
        let multi_op = MinimalDawg::build_from_sorted([
            b"".as_slice(),
            b"ax",
            b"byz",
            b"c",
            b"c\x00",
            b"dm",
            b"dn",
        ])?;
        let raw = multi_op.as_bytes();
        for trunc in 0..raw.len() {
            assert!(
                MinimalDawg::from_bytes(&raw[..trunc]).is_err(),
                "raw truncation at len={trunc} must fail"
            );
        }

        // 25. Header-adjusted truncation tests on OneTransGeneral and Multi cuts
        // Valid OneTransGeneral w=2 state: [0x00, d0, d1, label, 0xC4] (payload len = 5)
        // Truncate payload to [0x00, label, 0xC4] (len = 3, root_offset = 2) -> needs state_len = 4 > 3!
        assert!(MinimalDawg::from_bytes(&make_raw_image(1, 2, &[0x00, b'a', 0xC4])).is_err());
        // Valid Multi state truncated mid-labels with adjusted root_offset:
        // [0x00, b'a', 0, 0xD8] -> claims n=2, w=1, shared=1 => state_len = 5 > 4!
        assert!(MinimalDawg::from_bytes(&make_raw_image(2, 3, &[0x00, b'a', 0, 0xD8])).is_err());
        // Multi truncated right before n_minus_2: [0x00, 0xD8] (len=2, root_offset=1) -> n_minus_2=0, state_len=5 > 2
        assert!(MinimalDawg::from_bytes(&make_raw_image(2, 1, &[0x00, 0xD8])).is_err());

        Ok(())
    }

    #[test]
    fn test_minimal_dawg_iter_and_keys_with_prefix() -> Result<()> {
        let keys: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"\x00".to_vec(),
            b"\x00\x00".to_vec(),
            b"\x00\xff".to_vec(),
            b"app".to_vec(),
            b"apple".to_vec(),
            b"application".to_vec(),
            b"apply".to_vec(),
            b"banana".to_vec(),
            b"\xff".to_vec(),
            b"\xff\x00".to_vec(),
        ];
        let dawg = MinimalDawg::build_from_sorted(&keys)?;
        assert_eq!(dawg.len(), keys.len());
        assert_eq!(dawg.iter().collect::<Vec<_>>(), keys);
        assert_eq!(dawg.keys_with_prefix(b""), keys);
        assert_eq!(
            dawg.keys_with_prefix(b"app"),
            vec![
                b"app".to_vec(),
                b"apple".to_vec(),
                b"application".to_vec(),
                b"apply".to_vec(),
            ]
        );
        assert_eq!(
            dawg.keys_with_prefix(b"\x00"),
            vec![b"\x00".to_vec(), b"\x00\x00".to_vec(), b"\x00\xff".to_vec()]
        );
        assert_eq!(
            dawg.keys_with_prefix(b"\xff"),
            vec![b"\xff".to_vec(), b"\xff\x00".to_vec()]
        );
        assert!(dawg.keys_with_prefix(b"missing").is_empty());
        assert!(dawg.keys_with_prefix(b"application_extra_long").is_empty());

        let empty = MinimalDawg::build_from_sorted(Vec::<&[u8]>::new())?;
        assert!(empty.iter().next().is_none());
        assert!(empty.keys_with_prefix(b"").is_empty());
        assert!(empty.keys_with_prefix(b"a").is_empty());
        Ok(())
    }
}
