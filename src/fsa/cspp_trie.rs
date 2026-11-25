//! Compressed Sparse Parallel Patricia (CSPP) Trie
//!
//! A high-performance, path-compressed radix trie designed for memory efficiency
//! and concurrent read/write access. Ported from the C++ `topling-zip` reference.

use bytemuck::{Pod, Zeroable};

pub const ALIGN_SIZE: usize = 4;
pub const NIL_STATE: u32 = u32::MAX;
pub const MAX_ZPATH: usize = 254;
pub const INITIAL_STATE: u32 = 0;

// Free list: max block size handled by fast bins (in slots).
// Blocks larger than this go to a simple large-block list.
const FREE_LIST_MAX_SLOTS: usize = 128;
// Sentinel for empty free list bucket
const FREE_LIST_NIL: u32 = u32::MAX;
// Flag bit in MetaInfo::flags indicating this final node has a 1-slot value offset into `CsppTrie::values`.
const HAS_VAL_SLOT: u8 = 0x40;

/// Fast inline equality check for trie zpaths (up to `MAX_ZPATH = 254` bytes).
///
/// Avoids calling libc `bcmp` (which clobbers caller-saved registers in
/// `CsppTrie::lookup`), using SIMD 32/64-byte loops on x86_64 for long zpaths
/// and overlapping word reads for short zpaths.
#[inline(always)]
fn bytes_eq_short(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    if len != b.len() {
        return false;
    }
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        // SAFETY: `a.len() == b.len() == len` checked above, so every unaligned
        // load below stays strictly within `0..len`; AVX2 and SSE2 are
        // guaranteed by `target_feature = "avx2"`.
        unsafe {
            if len >= 32 {
                let zero = _mm256_setzero_si256();
                let mut off = 0usize;
                while off + 64 < len {
                    let a0 = _mm256_loadu_si256(pa.add(off) as *const __m256i);
                    let b0 = _mm256_loadu_si256(pb.add(off) as *const __m256i);
                    let a1 = _mm256_loadu_si256(pa.add(off + 32) as *const __m256i);
                    let b1 = _mm256_loadu_si256(pb.add(off + 32) as *const __m256i);
                    let diff = _mm256_or_si256(_mm256_xor_si256(a0, b0), _mm256_xor_si256(a1, b1));
                    if _mm256_movemask_epi8(_mm256_cmpeq_epi8(diff, zero)) != -1 {
                        return false;
                    }
                    off += 64;
                }
                if off + 32 < len {
                    let a0 = _mm256_loadu_si256(pa.add(off) as *const __m256i);
                    let b0 = _mm256_loadu_si256(pb.add(off) as *const __m256i);
                    if _mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, b0)) != -1 {
                        return false;
                    }
                }
                let at = _mm256_loadu_si256(pa.add(len - 32) as *const __m256i);
                let bt = _mm256_loadu_si256(pb.add(len - 32) as *const __m256i);
                return _mm256_movemask_epi8(_mm256_cmpeq_epi8(at, bt)) == -1;
            }
            if len >= 16 {
                let a0 = _mm_loadu_si128(pa as *const __m128i);
                let b0 = _mm_loadu_si128(pb as *const __m128i);
                let a1 = _mm_loadu_si128(pa.add(len - 16) as *const __m128i);
                let b1 = _mm_loadu_si128(pb.add(len - 16) as *const __m128i);
                let diff = _mm_or_si128(_mm_xor_si128(a0, b0), _mm_xor_si128(a1, b1));
                return _mm_movemask_epi8(_mm_cmpeq_epi8(diff, _mm_setzero_si128())) == 0xFFFF;
            }
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    {
        use std::arch::x86_64::*;
        // SAFETY: `a.len() == b.len() == len` checked above, so every unaligned
        // load below stays strictly within `0..len`; SSE2 is baseline on x86_64
        // (and natively executed by Miri).
        unsafe {
            if len >= 32 {
                let zero = _mm_setzero_si128();
                let mut off = 0usize;
                while off + 64 < len {
                    let a0 = _mm_loadu_si128(pa.add(off) as *const __m128i);
                    let b0 = _mm_loadu_si128(pb.add(off) as *const __m128i);
                    let a1 = _mm_loadu_si128(pa.add(off + 16) as *const __m128i);
                    let b1 = _mm_loadu_si128(pb.add(off + 16) as *const __m128i);
                    let a2 = _mm_loadu_si128(pa.add(off + 32) as *const __m128i);
                    let b2 = _mm_loadu_si128(pb.add(off + 32) as *const __m128i);
                    let a3 = _mm_loadu_si128(pa.add(off + 48) as *const __m128i);
                    let b3 = _mm_loadu_si128(pb.add(off + 48) as *const __m128i);
                    let d01 = _mm_or_si128(_mm_xor_si128(a0, b0), _mm_xor_si128(a1, b1));
                    let d23 = _mm_or_si128(_mm_xor_si128(a2, b2), _mm_xor_si128(a3, b3));
                    let diff = _mm_or_si128(d01, d23);
                    if _mm_movemask_epi8(_mm_cmpeq_epi8(diff, zero)) != 0xFFFF {
                        return false;
                    }
                    off += 64;
                }
                if off + 32 < len {
                    let a0 = _mm_loadu_si128(pa.add(off) as *const __m128i);
                    let b0 = _mm_loadu_si128(pb.add(off) as *const __m128i);
                    let a1 = _mm_loadu_si128(pa.add(off + 16) as *const __m128i);
                    let b1 = _mm_loadu_si128(pb.add(off + 16) as *const __m128i);
                    let diff = _mm_or_si128(_mm_xor_si128(a0, b0), _mm_xor_si128(a1, b1));
                    if _mm_movemask_epi8(_mm_cmpeq_epi8(diff, zero)) != 0xFFFF {
                        return false;
                    }
                }
                let a0 = _mm_loadu_si128(pa.add(len - 32) as *const __m128i);
                let b0 = _mm_loadu_si128(pb.add(len - 32) as *const __m128i);
                let a1 = _mm_loadu_si128(pa.add(len - 16) as *const __m128i);
                let b1 = _mm_loadu_si128(pb.add(len - 16) as *const __m128i);
                let diff = _mm_or_si128(_mm_xor_si128(a0, b0), _mm_xor_si128(a1, b1));
                return _mm_movemask_epi8(_mm_cmpeq_epi8(diff, zero)) == 0xFFFF;
            }
            if len >= 16 {
                let a0 = _mm_loadu_si128(pa as *const __m128i);
                let b0 = _mm_loadu_si128(pb as *const __m128i);
                let a1 = _mm_loadu_si128(pa.add(len - 16) as *const __m128i);
                let b1 = _mm_loadu_si128(pb.add(len - 16) as *const __m128i);
                let diff = _mm_or_si128(_mm_xor_si128(a0, b0), _mm_xor_si128(a1, b1));
                return _mm_movemask_epi8(_mm_cmpeq_epi8(diff, _mm_setzero_si128())) == 0xFFFF;
            }
        }
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        if len > 16 {
            return a == b;
        }
    }

    // SAFETY: `a.len() == b.len() == len` checked above, so every unaligned read
    // below stays strictly within `0..len`.
    unsafe {
        if len >= 8 {
            let a0 = std::ptr::read_unaligned(pa as *const u64);
            let b0 = std::ptr::read_unaligned(pb as *const u64);
            let a1 = std::ptr::read_unaligned(pa.add(len - 8) as *const u64);
            let b1 = std::ptr::read_unaligned(pb.add(len - 8) as *const u64);
            return ((a0 ^ b0) | (a1 ^ b1)) == 0;
        }
        if len >= 4 {
            let a0 = std::ptr::read_unaligned(pa as *const u32);
            let b0 = std::ptr::read_unaligned(pb as *const u32);
            let a1 = std::ptr::read_unaligned(pa.add(len - 4) as *const u32);
            let b1 = std::ptr::read_unaligned(pb.add(len - 4) as *const u32);
            return ((a0 ^ b0) | (a1 ^ b1)) == 0;
        }
        if len >= 2 {
            let a0 = std::ptr::read_unaligned(pa as *const u16);
            let b0 = std::ptr::read_unaligned(pb as *const u16);
            let a1 = std::ptr::read_unaligned(pa.add(len - 2) as *const u16);
            let b1 = std::ptr::read_unaligned(pb.add(len - 2) as *const u16);
            return ((a0 ^ b0) | (a1 ^ b1)) == 0;
        }
        len == 0 || *pa == *pb
    }
}

pub const SKIP_SLOTS: [u32; 16] = [
    1,
    1,
    1, // 0, 1, 2
    2,
    2,
    2,
    2,  // 3, 4, 5, 6
    5,  // 7
    10, // 8
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX, // 9-14
    2,        // 15
];

#[repr(C, align(4))]
#[derive(Clone, Copy)]
pub union PatriciaNode {
    pub meta: MetaInfo,
    pub big: BigCount,
    pub child: u32,
    pub bytes: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetaInfo {
    pub flags: u8, // n_cnt_type:4 | b_is_final:1 | b_lazy_free:1 | b_has_val_slot:1 | b_lock:1
    pub n_zpath_len: u8,
    pub c_label: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BigCount {
    pub _unused: u16,
    pub n_children: u16,
}

// SAFETY: MetaInfo is #[repr(C)] with four u8 fields (4 bytes total, no padding), so all-zero is a valid value.
unsafe impl Zeroable for MetaInfo {}
// SAFETY: MetaInfo is #[repr(C)], Copy, and consists solely of u8 fields with no padding or invalid bit patterns.
unsafe impl Pod for MetaInfo {}

// SAFETY: BigCount is #[repr(C)] with two u16 fields (4 bytes total, no padding), so all-zero is a valid value.
unsafe impl Zeroable for BigCount {}
// SAFETY: BigCount is #[repr(C)], Copy, and consists solely of u16 fields with no padding or invalid bit patterns.
unsafe impl Pod for BigCount {}

impl PatriciaNode {
    #[inline(always)]
    pub fn empty() -> Self {
        PatriciaNode { child: NIL_STATE }
    }
}

/// Memory pool statistics, matching C++ Patricia::MemStat.
#[derive(Debug, Clone, Default)]
pub struct MemStat {
    pub fastbin: Vec<usize>,
    pub used_size: usize,
    pub capacity: usize,
    pub frag_size: usize,
    pub large_size: usize,
    pub large_cnt: usize,
    pub lazy_free_sum: usize,
    pub lazy_free_cnt: usize,
}

/// Item deferred for lazy reclamation (Phase C.2).
#[derive(Clone, Copy)]
struct LazyFreeItem {
    slot: u32,
    slots: u32,
}

#[derive(Clone, Copy)]
pub struct NodeView<'a> {
    nodes: &'a [PatriciaNode],
    curr: u32,
    meta: MetaInfo,
    well_formed: bool,
    val_step: u32,
}

impl<'a> NodeView<'a> {
    #[inline(always)]
    pub fn new(nodes: &'a [PatriciaNode], curr: u32) -> Self {
        Self::with_valsize(nodes, curr, 1)
    }

    #[inline(always)]
    pub(crate) fn with_valsize(nodes: &'a [PatriciaNode], curr: u32, val_step: u32) -> Self {
        let idx = curr as usize;
        let invalid = Self {
            nodes,
            curr: 0,
            meta: MetaInfo {
                flags: 0x29,
                n_zpath_len: 0xFF,
                c_label: [0, 0],
            },
            well_formed: false,
            val_step: 0,
        };
        if idx >= nodes.len() {
            return invalid;
        }
        // SAFETY: idx < nodes.len() checked above; MetaInfo is Pod.
        let meta = unsafe { nodes.get_unchecked(idx).meta };
        if (meta.flags & 0x20) != 0 || (meta.n_zpath_len as usize) > MAX_ZPATH {
            return invalid;
        }
        let cnt_type = meta.flags & 0x0F;
        let (skip, n_children) = match cnt_type {
            0..=2 => (1usize, cnt_type as usize),
            3..=6 => (2usize, cnt_type as usize),
            7 => {
                // SAFETY: idx < nodes.len(); BigCount is Pod.
                let n = unsafe { nodes.get_unchecked(idx).big }.n_children as usize;
                if !(7..=16).contains(&n) {
                    return invalid;
                }
                (5usize, n)
            }
            8 => {
                // SAFETY: idx < nodes.len(); BigCount is Pod.
                let n = unsafe { nodes.get_unchecked(idx).big }.n_children as usize;
                if !(17..=256).contains(&n) {
                    return invalid;
                }
                (10usize, n)
            }
            15 if idx == 0 => {
                // SAFETY: idx == 0 < nodes.len(); BigCount is Pod.
                let n = unsafe { nodes.get_unchecked(0).big }.n_children as usize;
                if n != 256 {
                    return invalid;
                }
                (2usize, 256usize)
            }
            _ => return invalid,
        };
        let zpath_slots = ((meta.n_zpath_len as usize) + 3) >> 2;
        let val_slots = usize::from((meta.flags & HAS_VAL_SLOT) != 0);
        if idx + skip + n_children + zpath_slots + val_slots > nodes.len() {
            return invalid;
        }
        Self {
            nodes,
            curr,
            meta,
            well_formed: true,
            val_step,
        }
    }

    #[inline(always)]
    fn new_trusted(nodes: &'a [PatriciaNode], curr: u32, val_step: u32) -> Self {
        // SAFETY: `CsppTrie::mempool` is `pub(crate)` and always initialized with a
        // 258+ slot root at slot 0; internal callers (`lookup`, `insert`, `find_child_slot`)
        // only pass `curr` starting from `INITIAL_STATE` (0) and following live child
        // transitions constructed by `CsppTrie`.
        let meta = unsafe { nodes.get_unchecked(curr as usize).meta };
        Self {
            nodes,
            curr,
            meta,
            well_formed: true,
            val_step,
        }
    }

    /// Returns true iff `curr` points to a structurally valid, non-freed node
    /// whose header, child table, and zpath all fit within `self.nodes`.
    #[inline(always)]
    pub fn is_well_formed(&self) -> bool {
        self.well_formed
    }

    #[inline(always)]
    pub fn meta(&self) -> MetaInfo {
        self.meta
    }

    #[inline(always)]
    pub fn big(&self) -> BigCount {
        if !self.well_formed {
            return BigCount {
                _unused: 0,
                n_children: 0,
            };
        }
        // SAFETY: self.well_formed guarantees self.curr < self.nodes.len(); BigCount is Pod.
        unsafe { self.nodes.get_unchecked(self.curr as usize).big }
    }

    #[inline(always)]
    pub fn child(&self, offset: usize) -> u32 {
        // §8.5: `offset` is caller-provided on a safe public API — use checked
        // indexing (panics on OOB) instead of get_unchecked. In-crate callers
        // keep offset bounded by the cnt_type layout, so the branch is
        // perfectly predicted on the lookup hot path.
        let node = &self.nodes[self.curr as usize + offset];
        // SAFETY: PatriciaNode union fields are all 4-byte Copy POD views of
        // the same word — every bit pattern is a valid u32.
        unsafe { node.child }
    }

    #[inline(always)]
    pub fn bytes(&self, offset: usize) -> [u8; 4] {
        // §8.5: checked indexing — see child().
        let node = &self.nodes[self.curr as usize + offset];
        // SAFETY: PatriciaNode union fields are all 4-byte Copy POD views of
        // the same word — every bit pattern is a valid [u8; 4].
        unsafe { node.bytes }
    }

    #[inline(always)]
    pub fn cnt_type(&self) -> u8 {
        self.meta.flags & 0x0F
    }

    #[inline(always)]
    pub fn is_final(&self) -> bool {
        (self.meta.flags & 0x10) != 0
    }

    #[inline(always)]
    pub fn zpath_len(&self) -> usize {
        if self.well_formed {
            self.meta.n_zpath_len as usize
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn n_children(&self) -> usize {
        if !self.well_formed {
            return 0;
        }
        let t = self.cnt_type();
        if t <= 6 {
            t as usize
        } else {
            // SAFETY: cnt_type 7/8/15 store n_children in bytes 2-3 of slot 0
            // via BigCount union (overlaps c_label in MetaInfo).
            // C++ reference: p->big.n_children reads from slot 0.
            self.big().n_children as usize
        }
    }

    #[inline(always)]
    pub fn skip_slots(&self) -> usize {
        if !self.well_formed {
            return 0;
        }
        SKIP_SLOTS[self.cnt_type() as usize] as usize
    }

    #[inline(always)]
    fn get_label(&self, idx: usize) -> u8 {
        if idx < 2 {
            self.meta.c_label[idx]
        } else {
            self.bytes(1)[idx - 2]
        }
    }

    #[inline(always)]
    pub fn state_move(&self, ch: u8) -> u32 {
        let cnt_type = self.cnt_type();
        match cnt_type {
            0 => NIL_STATE,
            1 => {
                if ch == self.meta().c_label[0] {
                    self.child(1)
                } else {
                    NIL_STATE
                }
            }
            2 => {
                let meta = self.meta();
                if ch == meta.c_label[1] {
                    self.child(2)
                } else if ch == meta.c_label[0] {
                    self.child(1)
                } else {
                    NIL_STATE
                }
            }
            3 => {
                let pad = self.bytes(1);
                if ch == pad[0] {
                    return self.child(4);
                }
                let meta = self.meta();
                if ch == meta.c_label[1] {
                    return self.child(3);
                }
                if ch == meta.c_label[0] {
                    return self.child(2);
                }
                NIL_STATE
            }
            4 => {
                let pad = self.bytes(1);
                if ch == pad[1] {
                    return self.child(5);
                }
                if ch == pad[0] {
                    return self.child(4);
                }
                let meta = self.meta();
                if ch == meta.c_label[1] {
                    return self.child(3);
                }
                if ch == meta.c_label[0] {
                    return self.child(2);
                }
                NIL_STATE
            }
            5 => {
                let pad = self.bytes(1);
                if ch == pad[2] {
                    return self.child(6);
                }
                if ch == pad[1] {
                    return self.child(5);
                }
                if ch == pad[0] {
                    return self.child(4);
                }
                let meta = self.meta();
                if ch == meta.c_label[1] {
                    return self.child(3);
                }
                if ch == meta.c_label[0] {
                    return self.child(2);
                }
                NIL_STATE
            }
            6 => {
                let pad = self.bytes(1);
                if ch == pad[3] {
                    return self.child(7);
                }
                if ch == pad[2] {
                    return self.child(6);
                }
                if ch == pad[1] {
                    return self.child(5);
                }
                if ch == pad[0] {
                    return self.child(4);
                }
                let meta = self.meta();
                if ch == meta.c_label[1] {
                    return self.child(3);
                }
                if ch == meta.c_label[0] {
                    return self.child(2);
                }
                NIL_STATE
            }
            7 => {
                let n_children = self.n_children();
                // SAFETY: cnt_type 7 labels live at slots 1..5 (16 initialized bytes),
                // and `well_formed` guarantees `curr + 5 <= self.nodes.len()`.
                let labels: &[u8; 16] = unsafe {
                    &*(self.nodes.as_ptr().add(self.curr as usize + 1) as *const [u8; 16])
                };
                match crate::fsa::fast_search::label_search16(labels, n_children, ch) {
                    Some(idx) => self.child(5 + idx),
                    None => NIL_STATE,
                }
            }
            8 => {
                let bitmap_slice = unsafe {
                    // SAFETY: cnt_type 8 bitmap at slots 2-9 (32 bytes), curr+2..curr+10 within mempool bounds
                    let ptr = self.nodes.as_ptr().add(self.curr as usize + 2) as *const u8;
                    std::slice::from_raw_parts(ptr, 32)
                };
                let byte_idx = (ch / 8) as usize;
                let bit_idx = ch % 8;
                if (bitmap_slice[byte_idx] & (1 << bit_idx)) != 0 {
                    // SAFETY: cnt_type 8 rank prefix at slot 1, curr+1 within mempool bounds
                    let data_ptr =
                        unsafe { self.nodes.as_ptr().add(self.curr as usize + 1) as *const u8 };
                    let i = (ch / 64) as usize;
                    // SAFETY: i < 4, data_ptr+4+i*8 points within rank array (4 u64s = 32 bytes)
                    let w =
                        unsafe { std::ptr::read_unaligned(data_ptr.add(4 + i * 8) as *const u64) };
                    // SAFETY: i < 4, data_ptr+i points to rank prefix byte
                    let b = unsafe { *data_ptr.add(i) } as usize;
                    let mask = (1u64 << (ch % 64)) - 1;
                    let idx = b + (w & mask).count_ones() as usize;
                    self.child(10 + idx)
                } else {
                    NIL_STATE
                }
            }
            15 => self.child(2 + ch as usize),
            _ => NIL_STATE,
        }
    }

    pub fn zpath_slice(&self) -> &'a [u8] {
        let zlen = self.zpath_len();
        if zlen == 0 {
            return &[];
        }
        let skip = self.skip_slots();
        let n_children = self.n_children();
        let offset = skip + n_children;
        // SAFETY: zpath at byte offset (curr+offset)*4, length zlen, allocated during node creation
        unsafe {
            let ptr = self.nodes.as_ptr().add(self.curr as usize + offset) as *const u8;
            std::slice::from_raw_parts(ptr, zlen)
        }
    }

    pub fn valpos(&self) -> usize {
        if (self.meta.flags & HAS_VAL_SLOT) == 0 {
            return 0;
        }
        let skip = self.skip_slots();
        let n_children = self.n_children();
        let zlen = self.zpath_len();
        let offset = skip + n_children;
        let zpath_slots = (zlen + 3) >> 2;
        let val_slot = self.curr as usize + offset + zpath_slots;
        if val_slot < self.nodes.len() {
            // SAFETY: val_slot < self.nodes.len() checked above; PatriciaNode union fields are all 4-byte Copy POD views of the same word.
            let idx = unsafe { self.nodes.get_unchecked(val_slot).child as usize };
            idx * (self.val_step as usize)
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn for_each_child<F>(&self, mut f: F)
    where
        F: FnMut(u8, u32),
    {
        if !self.is_well_formed() {
            return;
        }
        let cnt_type = self.cnt_type();
        match cnt_type {
            0 => {}
            1 => {
                f(self.meta().c_label[0], self.child(1));
            }
            2 => {
                f(self.meta().c_label[0], self.child(1));
                f(self.meta().c_label[1], self.child(2));
            }
            3 => {
                f(self.get_label(0), self.child(2));
                f(self.get_label(1), self.child(3));
                f(self.get_label(2), self.child(4));
            }
            4 => {
                f(self.get_label(0), self.child(2));
                f(self.get_label(1), self.child(3));
                f(self.get_label(2), self.child(4));
                f(self.get_label(3), self.child(5));
            }
            5 => {
                f(self.get_label(0), self.child(2));
                f(self.get_label(1), self.child(3));
                f(self.get_label(2), self.child(4));
                f(self.get_label(3), self.child(5));
                f(self.get_label(4), self.child(6));
            }
            6 => {
                f(self.get_label(0), self.child(2));
                f(self.get_label(1), self.child(3));
                f(self.get_label(2), self.child(4));
                f(self.get_label(3), self.child(5));
                f(self.get_label(4), self.child(6));
                f(self.get_label(5), self.child(7));
            }
            7 => {
                let n_children = self.n_children();
                let label_slice = unsafe {
                    // SAFETY: cnt_type 7 labels at slots 1-4 (16 bytes), curr+1..curr+5 within mempool bounds
                    let ptr = self.nodes.as_ptr().add(self.curr as usize + 1) as *const u8;
                    std::slice::from_raw_parts(ptr, 16)
                };
                for i in 0..n_children {
                    f(label_slice[i], self.child(5 + i));
                }
            }
            8 => {
                // SAFETY: cnt_type 8 bitmap at slots 2-9 (32 bytes), curr+2..curr+10 within mempool bounds
                let bitmap_slice = unsafe {
                    let ptr = self.nodes.as_ptr().add(self.curr as usize + 2) as *const u8;
                    std::slice::from_raw_parts(ptr, 32)
                };
                let mut child_idx = 0;
                for byte_idx in 0..32 {
                    let mut b = bitmap_slice[byte_idx];
                    while b != 0 {
                        let tz = b.trailing_zeros();
                        let ch = (byte_idx * 8) as u8 + tz as u8;
                        f(ch, self.child(10 + child_idx));
                        child_idx += 1;
                        b &= b - 1;
                    }
                }
            }
            15 => {
                for ch in 0..=255 {
                    let child = self.child(2 + ch as usize);
                    if child != NIL_STATE {
                        f(ch as u8, child);
                    }
                }
            }
            _ => {}
        }
    }
}

impl std::fmt::Debug for CsppTrie {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CsppTrie")
            .field("n_words", &self.n_words)
            .field("n_nodes", &self.n_nodes)
            .finish()
    }
}

pub struct CsppTrie {
    pub(crate) mempool: Vec<PatriciaNode>,
    pub(crate) values: Vec<u8>,
    pub(crate) n_words: usize,
    pub(crate) n_nodes: usize,
    pub(crate) valsize: usize,
    pub(crate) max_word_len: usize,
    // Phase C: size-bucketed free list (word 0 holds FREED marker 0x29; word 1 holds next link for slots >= 2)
    fast_bins: Vec<u32>, // fast_bins[slots-1] = head of free list for that slot count
    free_bin1: std::collections::HashMap<u32, u32>, // next link only for rare 1-slot leftover blocks
    large_list: Vec<(u32, u32)>, // (slot, n_slots) for blocks > FREE_LIST_MAX_SLOTS
    frag_size: usize,            // total bytes in all free lists
    // Phase C.2: lazy free list for reader safety
    lazy_free_list: Vec<LazyFreeItem>,
}

impl CsppTrie {
    pub fn new(valsize: usize) -> Self {
        assert!(
            valsize <= u32::MAX as usize,
            "CsppTrie::new: valsize exceeds u32::MAX"
        );
        let mut trie = Self {
            mempool: Vec::new(),
            values: vec![0u8; valsize],
            n_words: 0,
            n_nodes: 1, // root
            valsize,
            max_word_len: 0,
            fast_bins: vec![FREE_LIST_NIL; FREE_LIST_MAX_SLOTS],
            free_bin1: std::collections::HashMap::new(),
            large_list: Vec::new(),
            frag_size: 0,
            lazy_free_list: Vec::new(),
        };
        trie.init_root();
        trie
    }

    #[inline(always)]
    fn val_slot_bytes(&self) -> usize {
        if self.valsize > 0 { ALIGN_SIZE } else { 0 }
    }

    #[inline(always)]
    fn final_flags(&self) -> u8 {
        if self.valsize > 0 {
            0x10 | HAS_VAL_SLOT
        } else {
            0x10
        }
    }

    /// Allocate a new value slot in `self.values`.
    /// Returns `(byte_offset, slot_index_in_valsize_units)`.
    #[inline]
    fn alloc_valpos(&mut self) -> (usize, u32) {
        if self.valsize == 0 {
            return (0, 0);
        }
        let vp = self.values.len();
        let idx = vp / self.valsize;
        assert!(
            idx <= u32::MAX as usize,
            "CsppTrie: value slot count exceeds u32::MAX"
        );
        self.values.resize(vp + self.valsize, 0);
        (vp, idx as u32)
    }

    fn init_root(&mut self) {
        // Fast node (15) takes 258 slots (meta + real_cnt + 256 children)
        // plus 1 value-offset slot when valsize > 0.
        let val_slots = usize::from(self.valsize > 0);
        let root_slots = 2 + 256 + val_slots;
        self.mempool.resize(root_slots, PatriciaNode::empty());

        // Setup root meta
        self.mempool[0].meta = MetaInfo {
            flags: 15, // cnt_type = 15
            n_zpath_len: 0,
            c_label: [0, 0],
        };
        // Setup big.n_children
        // SAFETY: root slot 0 initialized, write u16 at bytes 2-3 (n_children field of BigCount union variant)
        unsafe {
            let meta_ptr = &mut self.mempool[0].meta as *mut MetaInfo as *mut u8;
            std::ptr::write_unaligned(meta_ptr.add(2) as *mut u16, 256);
        }
        // Setup real_cnt (0 children initially)
        self.mempool[1].big = BigCount {
            _unused: 0,
            n_children: 0,
        };
        // All children are already NIL_STATE because we initialized with PatriciaNode::empty()
    }

    #[inline]
    pub fn node_view(&self, pos: u32) -> NodeView<'_> {
        NodeView::with_valsize(&self.mempool, pos, self.valsize as u32)
    }

    #[inline(always)]
    fn node_view_trusted(&self, pos: u32) -> NodeView<'_> {
        NodeView::new_trusted(&self.mempool, pos, self.valsize as u32)
    }

    /// Safe single-byte transition from `state` on `ch`. Returns `NIL_STATE`
    /// if `state` is out-of-bounds, freed, or has no transition for `ch`.
    #[inline]
    pub fn state_move(&self, state: u32, ch: u8) -> u32 {
        self.node_view(state).state_move(ch)
    }

    /// Returns true iff `state` is a valid, non-freed final state.
    #[inline]
    pub fn is_term(&self, state: u32) -> bool {
        self.node_view(state).is_final()
    }

    #[inline]
    pub fn total_states(&self) -> usize {
        self.mempool.len()
    }

    #[inline]
    pub fn num_words(&self) -> usize {
        self.n_words
    }

    /// Read a value at `valpos` (byte offset into the value arena returned by
    /// [`insert`](Self::insert) or [`lookup`](Self::lookup)).
    ///
    /// Because values live in a dedicated arena separate from the node
    /// `mempool`, `valpos` remains valid and stable across all subsequent
    /// insertions and node splits.
    ///
    /// # Panics
    ///
    /// Panics if `size_of::<T>() > valsize`, if `valpos + size_of::<T>()`
    /// exceeds the value arena size (§8.5: `valpos` is caller-provided on this
    /// safe public API, so the bound is enforced at runtime, not just in debug
    /// builds), or if `valpos` is not a value-slot offset
    /// (`valpos % valsize != 0`).
    ///
    /// `T` must be plain old data: any bytes stored in the arena are read back
    /// as a `T`, so types with invalid bit patterns are rejected at compile
    /// time:
    ///
    /// ```compile_fail,E0277
    /// use zipora::fsa::cspp_trie::CsppTrie;
    ///
    /// let mut trie = CsppTrie::new(4);
    /// let (_, valpos) = trie.insert(b"key");
    /// trie.set_value::<u32>(valpos, 2);
    /// let _flag: bool = trie.get_value::<bool>(valpos); // 2 is not a valid `bool`
    /// ```
    ///
    /// A plain-old-data value of at most `valsize` bytes round-trips:
    ///
    /// ```
    /// use zipora::fsa::cspp_trie::CsppTrie;
    ///
    /// let mut trie = CsppTrie::new(4);
    /// let (_, valpos) = trie.insert(b"key");
    /// trie.set_value::<u32>(valpos, 2);
    /// assert_eq!(trie.get_value::<u32>(valpos), 2);
    /// ```
    #[inline]
    pub fn get_value<T: bytemuck::Pod>(&self, valpos: usize) -> T {
        let size = std::mem::size_of::<T>();
        assert!(
            size <= self.valsize,
            "get_value: size_of::<T>() ({size}) exceeds configured valsize ({})",
            self.valsize
        );
        assert!(
            valpos
                .checked_add(size)
                .is_some_and(|end| end <= self.values.len()),
            "get_value: valpos out of bounds"
        );
        assert!(
            self.valsize == 0 || valpos.is_multiple_of(self.valsize),
            "get_value: valpos is not a value-slot offset"
        );
        bytemuck::pod_read_unaligned(&self.values[valpos..valpos + size])
    }

    /// Write a value at `valpos` (byte offset into the value arena returned by
    /// [`insert`](Self::insert) or [`lookup`](Self::lookup)).
    ///
    /// Because values live in a dedicated arena separate from the node
    /// `mempool`, `set_value` can never overwrite trie node headers or child
    /// pointers, and `valpos` remains valid across all subsequent insertions.
    ///
    /// # Panics
    ///
    /// Panics if `size_of::<T>() > valsize`, if `valpos + size_of::<T>()`
    /// exceeds the value arena size (§8.5), or if `valpos` is not a value-slot
    /// offset (`valpos % valsize != 0`).
    #[inline]
    pub fn set_value<T: bytemuck::Pod>(&mut self, valpos: usize, val: T) {
        let size = std::mem::size_of::<T>();
        assert!(
            size <= self.valsize,
            "set_value: size_of::<T>() ({size}) exceeds configured valsize ({})",
            self.valsize
        );
        assert!(
            valpos
                .checked_add(size)
                .is_some_and(|end| end <= self.values.len()),
            "set_value: valpos out of bounds"
        );
        assert!(
            self.valsize == 0 || valpos.is_multiple_of(self.valsize),
            "set_value: valpos is not a value-slot offset"
        );
        self.values[valpos..valpos + size].copy_from_slice(bytemuck::bytes_of(&val));
    }

    /// Read the value associated with `key`, if present.
    #[inline]
    pub fn get_value_by_key<T: bytemuck::Pod>(&self, key: &[u8]) -> Option<T> {
        let valpos = self.lookup(key)?;
        Some(self.get_value(valpos))
    }

    /// Write `val` for an existing `key`. Returns `true` if `key` was found.
    #[inline]
    pub fn set_value_by_key<T: bytemuck::Pod>(&mut self, key: &[u8], val: T) -> bool {
        if let Some(valpos) = self.lookup(key) {
            self.set_value(valpos, val);
            true
        } else {
            false
        }
    }

    pub fn lookup(&self, key: &[u8]) -> Option<usize> {
        let mut curr = INITIAL_STATE;
        let mut pos = 0;

        loop {
            let view = self.node_view_trusted(curr);
            let zlen = view.zpath_len();

            if zlen > 0 {
                if key.len() - pos < zlen {
                    return None;
                }
                let zpath = view.zpath_slice();
                if !bytes_eq_short(&key[pos..pos + zlen], zpath) {
                    return None;
                }
                pos += zlen;
                if key.len() == pos {
                    return if view.is_final() {
                        Some(view.valpos())
                    } else {
                        None
                    };
                }
            } else if key.len() == pos {
                return if view.is_final() {
                    Some(view.valpos())
                } else {
                    None
                };
            }

            let next = view.state_move(key[pos]);
            if next == NIL_STATE {
                return None;
            }
            curr = next;
            pos += 1;
        }
    }

    pub fn contains(&self, key: &[u8]) -> bool {
        self.lookup(key).is_some()
    }

    // ========== Phase C: Memory Pool ==========

    /// Allocate `byte_size` bytes from the mempool.
    /// Checks size-bucketed free list first, then bump-allocates.
    fn alloc_node(&mut self, byte_size: usize) -> u32 {
        let slots = byte_size.div_ceil(4);

        // Fast path: check free list for this slot count
        if slots > 0 && slots <= FREE_LIST_MAX_SLOTS {
            let bin_idx = slots - 1;
            let head = self.fast_bins[bin_idx];
            if head != FREE_LIST_NIL {
                let next = if slots >= 2 {
                    // SAFETY: PatriciaNode union fields are all 4-byte Copy POD views of the same word.
                    unsafe { self.mempool[head as usize + 1].child }
                } else {
                    self.free_bin1.remove(&head).unwrap_or(FREE_LIST_NIL)
                };
                self.fast_bins[bin_idx] = next;
                self.frag_size -= slots * ALIGN_SIZE;
                return head;
            }
        } else if slots > FREE_LIST_MAX_SLOTS {
            // Search large block list for first-fit
            if let Some(idx) = self
                .large_list
                .iter()
                .position(|&(_, s)| s as usize >= slots)
            {
                let (pos, block_slots) = self.large_list.swap_remove(idx);
                self.frag_size -= block_slots as usize * ALIGN_SIZE;
                // Split remainder back to free list if leftover is significant
                let leftover = block_slots as usize - slots;
                if leftover > 0 {
                    self.free_node(pos + slots as u32, leftover * ALIGN_SIZE);
                }
                return pos;
            }
        }

        // Slow path: bump allocation
        let pos = self.mempool.len() as u32;
        self.mempool
            .resize(self.mempool.len() + slots, PatriciaNode::empty());
        pos
    }

    /// Free `byte_size` bytes starting at `slot` back to the free list.
    fn free_node(&mut self, slot: u32, byte_size: usize) {
        let slots = byte_size.div_ceil(4);
        if slots == 0 {
            return;
        }

        if slot as usize + slots == self.mempool.len() {
            self.mempool.truncate(slot as usize);
            return;
        }

        // Mark word 0 of the freed block with b_lazy_free (0x20) and invalid cnt_type (9)
        // so any stale NodeView(slot) immediately sees `!is_well_formed()`.
        if (slot as usize) < self.mempool.len() {
            self.mempool[slot as usize].meta = MetaInfo {
                flags: 0x29,
                n_zpath_len: 0xFF,
                c_label: [0, 0],
            };
        }

        if slots <= FREE_LIST_MAX_SLOTS {
            let bin_idx = slots - 1;
            let prev_head = self.fast_bins[bin_idx];
            if slots >= 2 {
                self.mempool[slot as usize + 1].child = prev_head;
            } else {
                self.free_bin1.insert(slot, prev_head);
            }
            self.fast_bins[bin_idx] = slot;
        } else {
            // Large block list
            self.large_list.push((slot, slots as u32));
        }
        self.frag_size += slots * ALIGN_SIZE;
    }

    /// Defer freeing a node until all readers have finished (EBR).
    /// For `SingleThreadStrict` mode, call `free_node` directly instead.
    #[cfg(test)]
    pub(crate) fn free_node_deferred_pub(&mut self, slot: u32, byte_size: usize) {
        self.free_node_deferred(slot, byte_size);
    }

    #[cfg(test)]
    fn free_node_deferred(&mut self, slot: u32, byte_size: usize) {
        let slots = byte_size.div_ceil(4) as u32;
        if (slot as usize) < self.mempool.len() {
            self.mempool[slot as usize].meta = MetaInfo {
                flags: 0x29,
                n_zpath_len: 0xFF,
                c_label: [0, 0],
            };
        }
        self.lazy_free_list.push(LazyFreeItem { slot, slots });
    }

    /// Reclaim all deferred free nodes. Call when no readers are active.
    pub fn reclaim_lazy_frees(&mut self) {
        let items = std::mem::take(&mut self.lazy_free_list);
        for item in items {
            self.free_node(item.slot, item.slots as usize * ALIGN_SIZE);
        }
    }

    fn realloc_node(&mut self, old_slot: u32, old_size: usize, new_size: usize) -> u32 {
        let old_slots = old_size.div_ceil(4);
        let new_slots = new_size.div_ceil(4);
        if old_slots == new_slots {
            return old_slot;
        }
        // If at end of mempool, extend in place
        if old_slot as usize + old_slots == self.mempool.len() {
            self.mempool
                .resize(old_slot as usize + new_slots, PatriciaNode::empty());
            return old_slot;
        }
        // Allocate new, copy old data
        let new_slot = self.alloc_node(new_size);
        let copy_slots = old_slots.min(new_slots);
        // SAFETY: old_slot and new_slot from alloc_node, copy_slots ≤ min(old_slots, new_slots), no overlap
        unsafe {
            let src = self.mempool.as_ptr().add(old_slot as usize);
            let dst = self.mempool.as_mut_ptr().add(new_slot as usize);
            std::ptr::copy_nonoverlapping(src, dst, copy_slots);
        }
        self.free_node(old_slot, old_size);
        new_slot
    }

    /// Return memory statistics matching C++ Patricia::MemStat.
    pub fn mem_get_stat(&self) -> MemStat {
        let mut fastbin = Vec::with_capacity(FREE_LIST_MAX_SLOTS);
        for bin_idx in 0..FREE_LIST_MAX_SLOTS {
            let mut count = 0;
            let mut head = self.fast_bins[bin_idx];
            while head != FREE_LIST_NIL {
                count += 1;
                head = if bin_idx + 1 >= 2 {
                    // SAFETY: PatriciaNode union fields are all 4-byte Copy POD views of the same word.
                    unsafe { self.mempool[head as usize + 1].child }
                } else {
                    self.free_bin1.get(&head).copied().unwrap_or(FREE_LIST_NIL)
                };
            }
            fastbin.push(count);
        }

        let large_size: usize = self
            .large_list
            .iter()
            .map(|&(_, s)| s as usize * ALIGN_SIZE)
            .sum();
        let lazy_sum: usize = self
            .lazy_free_list
            .iter()
            .map(|i| i.slots as usize * ALIGN_SIZE)
            .sum();

        MemStat {
            fastbin,
            used_size: self.mempool.len() * ALIGN_SIZE + self.values.len(),
            capacity: self.mempool.capacity() * ALIGN_SIZE + self.values.capacity(),
            frag_size: self.frag_size,
            large_size,
            large_cnt: self.large_list.len(),
            lazy_free_sum: lazy_sum,
            lazy_free_cnt: self.lazy_free_list.len(),
        }
    }

    /// Total fragmented (reclaimable) bytes across all free lists.
    pub fn mem_frag_size(&self) -> usize {
        self.frag_size
    }

    /// Create a chain of nodes for the remaining key suffix.
    /// Returns (head_slot, valpos_byte_offset).
    fn new_suffix_chain(&mut self, suffix: &[u8]) -> (u32, usize) {
        let mut remaining = suffix;
        let mut head = NIL_STATE;
        let mut prev_child_slot: u32 = NIL_STATE;

        // Link nodes for suffix segments > MAX_ZPATH
        while remaining.len() > MAX_ZPATH {
            let link_size = ALIGN_SIZE * 2 + MAX_ZPATH; // meta(4) + child(4) + zpath(254)
            let node = self.alloc_node(link_size);
            // SAFETY: node from alloc_node is uninitialized, writing valid cnt_type=1 layout
            unsafe {
                let p = self.mempool.as_mut_ptr().add(node as usize);
                (*p).meta = MetaInfo {
                    flags: 1, // cnt_type=1
                    n_zpath_len: MAX_ZPATH as u8,
                    c_label: [remaining[MAX_ZPATH], 0],
                };
                (*p.add(1)).child = NIL_STATE; // initialized to NIL_STATE, linked by next iteration
                let zpath_dst = p.add(2) as *mut u8;
                std::ptr::copy_nonoverlapping(remaining.as_ptr(), zpath_dst, MAX_ZPATH);
                // Pad 254 → 256 (2 bytes)
                *zpath_dst.add(254) = 0;
                *zpath_dst.add(255) = 0;
            }
            if head == NIL_STATE {
                head = node;
            }
            if prev_child_slot != NIL_STATE {
                // SAFETY: prev_child_slot is node+1 from previous iteration, validated mempool index
                unsafe {
                    (*self.mempool.as_mut_ptr().add(prev_child_slot as usize)).child = node;
                }
            }
            prev_child_slot = node + 1; // child pointer is at slot node+1
            remaining = &remaining[MAX_ZPATH + 1..];
        }

        // Final leaf node: cnt_type=0, is_final=true
        let zpath_padded = (remaining.len() + 3) & !3;
        let leaf_size = ALIGN_SIZE + zpath_padded + self.val_slot_bytes();
        let node = self.alloc_node(leaf_size);
        let (valpos, val_idx) = self.alloc_valpos();
        let final_flags = self.final_flags();
        // SAFETY: node from alloc_node is uninitialized, writing valid cnt_type=0 is_final layout
        unsafe {
            let p = self.mempool.as_mut_ptr().add(node as usize);
            (*p).meta = MetaInfo {
                flags: final_flags, // cnt_type=0, is_final=true (+ HAS_VAL_SLOT if valsize > 0)
                n_zpath_len: remaining.len() as u8,
                c_label: [0, 0],
            };
            let zpath_dst = (p as *mut u8).add(ALIGN_SIZE);
            std::ptr::copy_nonoverlapping(remaining.as_ptr(), zpath_dst, remaining.len());
            for i in remaining.len()..zpath_padded {
                *zpath_dst.add(i) = 0;
            }
            if self.valsize > 0 {
                let val_slot = node as usize + 1 + (zpath_padded >> 2);
                (*self.mempool.as_mut_ptr().add(val_slot)).child = val_idx;
            }
        }
        if head == NIL_STATE {
            head = node;
        }
        if prev_child_slot != NIL_STATE {
            // SAFETY: prev_child_slot is node+1 from previous iteration, validated mempool index
            unsafe {
                (*self.mempool.as_mut_ptr().add(prev_child_slot as usize)).child = node;
            }
        }
        (head, valpos)
    }

    /// Build a cnt_type 8 (bitmap) node from sorted labels and children.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)] // internal recursive helper; arg bundle would add indirection on a hot path
    fn build_bitmap_node(
        &mut self,
        labels: &[u8],
        children: &[u32],
        n_children: usize,
        flags: u8,
        zpath_len: usize,
        trailing: &[u8],
        trailing_len: usize,
    ) -> u32 {
        let node_size = (10 + n_children) * ALIGN_SIZE + trailing_len;
        let node = self.alloc_node(node_size);
        // SAFETY: node from alloc_node is uninitialized, writing valid cnt_type=8 bitmap layout
        unsafe {
            let p = self.mempool.as_mut_ptr().add(node as usize);
            // Meta: cnt_type=8
            let new_flags = (flags & !0x0F) | 8;
            (*p).meta = MetaInfo {
                flags: new_flags,
                n_zpath_len: zpath_len as u8,
                c_label: [0, 0],
            };
            // n_children in slot 0 bytes 2-3
            std::ptr::write_unaligned((p as *mut u8).add(2) as *mut u16, n_children as u16);
            // Build bitmap at slots 2-9 (32 bytes)
            let bmp = p.add(2) as *mut u8;
            std::ptr::write_bytes(bmp, 0, 32);
            for i in 0..n_children {
                let label = labels[i];
                *bmp.add(label as usize / 8) |= 1 << (label % 8);
            }
            // Compute rank prefix at slot 1 bytes 0-3
            let rank = p.add(1) as *mut u8;
            let mut cumulative = 0u32;
            for q in 0..4 {
                *rank.add(q) = cumulative as u8;
                let w = std::ptr::read_unaligned(bmp.add(q * 8) as *const u64);
                cumulative += w.count_ones();
            }
            // Children at slots 10+
            for i in 0..n_children {
                (*p.add(10 + i)).child = children[i];
            }
            // Trailing data
            if trailing_len > 0 {
                let dst = (p as *mut u8).add((10 + n_children) * ALIGN_SIZE);
                std::ptr::copy_nonoverlapping(trailing.as_ptr(), dst, trailing_len);
            }
        }
        node
    }

    /// Add a child to an existing cnt_type 8 (bitmap) node.
    #[inline(never)]
    fn add_state_move_bitmap(&mut self, curr: u32, ch: u8, suffix_node: u32) -> u32 {
        // Phase 1: Extract all data from old node
        // SAFETY: curr validated as existing node index by caller
        let meta = unsafe { self.mempool[curr as usize].meta };
        let zpath_len = meta.n_zpath_len as usize;
        let is_final = meta.flags & 0x10 != 0;
        // SAFETY: cnt_type=8 stores n_children in BigCount union variant at slot 0
        let old_n = unsafe { self.mempool[curr as usize].big }.n_children as usize;

        let mut bitmap = [0u8; 32];
        let mut rank_prefix = [0u8; 4];
        // SAFETY: cnt_type=8 bitmap at slots 2-9 (32 bytes), rank at slot 1 (4 bytes)
        unsafe {
            let bmp_src = self.mempool.as_ptr().add(curr as usize + 2) as *const u8;
            std::ptr::copy_nonoverlapping(bmp_src, bitmap.as_mut_ptr(), 32);
            let rank_src = self.mempool.as_ptr().add(curr as usize + 1) as *const u8;
            std::ptr::copy_nonoverlapping(rank_src, rank_prefix.as_mut_ptr(), 4);
        }
        assert!(
            old_n < 256,
            "add_state_move_bitmap: node child count {old_n} out of range"
        );
        let mut old_children = [0u32; 257];
        for (i, slot) in old_children[..old_n].iter_mut().enumerate() {
            // SAFETY: cnt_type=8 children at slots 10+, checked index on self.mempool.
            *slot = unsafe { self.mempool[curr as usize + 10 + i].child };
        }
        let zpath_padded = (zpath_len + 3) & !3;
        let trailing_len = zpath_padded + if is_final { self.val_slot_bytes() } else { 0 };
        let mut trailing = [0u8; 512];
        if trailing_len > 0 {
            assert!(
                trailing_len <= trailing.len(),
                "add_state_move_bitmap: trailing_len {trailing_len} exceeds 512"
            );
            let off = (10 + old_n) * ALIGN_SIZE;
            assert!(
                (curr as usize) * ALIGN_SIZE + off + trailing_len
                    <= self.mempool.len() * ALIGN_SIZE,
                "add_state_move_bitmap: trailing read out of mempool bounds"
            );
            // SAFETY: bounds checked above against both `self.mempool` and `trailing`.
            unsafe {
                let src = (self.mempool.as_ptr().add(curr as usize) as *const u8).add(off);
                std::ptr::copy_nonoverlapping(src, trailing.as_mut_ptr(), trailing_len);
            }
        }

        // Phase 2: Find ch's insertion rank, update bitmap
        let ch_rank = {
            let q = (ch / 64) as usize;
            // SAFETY: q < 4, bitmap is [u8; 32], reading u64 at q*8 is aligned within bounds
            let w = unsafe { std::ptr::read_unaligned(bitmap.as_ptr().add(q * 8) as *const u64) };
            let mask = (1u64 << (ch % 64)) - 1;
            rank_prefix[q] as usize + (w & mask).count_ones() as usize
        };
        assert!(
            ch_rank <= old_n,
            "add_state_move_bitmap: rank {ch_rank} exceeds old_n {old_n}"
        );
        bitmap[(ch / 8) as usize] |= 1 << (ch % 8);
        // Recompute rank prefix
        let mut cumulative = 0u32;
        for q in 0..4 {
            rank_prefix[q] = cumulative as u8;
            // SAFETY: q < 4, bitmap is [u8; 32], reading u64 at q*8 is aligned within bounds
            let w = unsafe { std::ptr::read_unaligned(bitmap.as_ptr().add(q * 8) as *const u64) };
            cumulative += w.count_ones();
        }
        // Insert child at ch_rank using checked slice copy
        old_children.copy_within(ch_rank..old_n, ch_rank + 1);
        old_children[ch_rank] = suffix_node;
        let new_n = old_n + 1;

        // Phase 3: Build new node
        let node_size = (10 + new_n) * ALIGN_SIZE + trailing_len;
        let node = self.alloc_node(node_size);
        // SAFETY: node from alloc_node has capacity for `node_size` bytes; `new_n <= 256 < old_children.len()`
        // and `trailing_len <= trailing.len()` were asserted above.
        unsafe {
            let p = self.mempool.as_mut_ptr().add(node as usize);
            (*p).meta = MetaInfo {
                flags: meta.flags, // cnt_type stays 8
                n_zpath_len: zpath_len as u8,
                c_label: [0, 0],
            };
            std::ptr::write_unaligned((p as *mut u8).add(2) as *mut u16, new_n as u16);
            let rank_dst = p.add(1) as *mut u8;
            std::ptr::copy_nonoverlapping(rank_prefix.as_ptr(), rank_dst, 4);
            let bmp_dst = p.add(2) as *mut u8;
            std::ptr::copy_nonoverlapping(bitmap.as_ptr(), bmp_dst, 32);
            for (i, &child) in old_children[..new_n].iter().enumerate() {
                (*p.add(10 + i)).child = child;
            }
            if trailing_len > 0 {
                let dst = (p as *mut u8).add((10 + new_n) * ALIGN_SIZE);
                std::ptr::copy_nonoverlapping(trailing.as_ptr(), dst, trailing_len);
            }
        }
        node
    }

    /// Add a child transition to an existing node, handling all cnt_type transitions.
    /// Returns the slot of the new node (which replaces curr).
    fn add_state_move(&mut self, curr: u32, ch: u8, suffix_node: u32) -> u32 {
        // Phase 1: Extract ALL data from old node into locals
        // SAFETY: curr validated as existing node index by caller
        let meta = unsafe { self.mempool[curr as usize].meta };
        let cnt_type = meta.flags & 0x0F;

        if cnt_type == 8 {
            return self.add_state_move_bitmap(curr, ch, suffix_node);
        }

        let zpath_len = meta.n_zpath_len as usize;
        let is_final = meta.flags & 0x10 != 0;
        let old_skip = SKIP_SLOTS[cnt_type as usize] as usize;
        let old_n: usize = if cnt_type <= 6 {
            cnt_type as usize
        } else {
            // SAFETY: cnt_type=7 stores n_children in BigCount union variant at slot 0
            unsafe { self.mempool[curr as usize].big }.n_children as usize
        };

        assert!(
            old_n <= 16,
            "add_state_move: node child count {old_n} exceeds 16"
        );

        // Extract labels
        let mut labels = [0u8; 17];
        match cnt_type {
            0 => {}
            1 | 2 => {
                labels[0] = meta.c_label[0];
                if cnt_type >= 2 {
                    labels[1] = meta.c_label[1];
                }
            }
            3..=6 => {
                labels[0] = meta.c_label[0];
                labels[1] = meta.c_label[1];
                // SAFETY: cnt_type 3-6 extra labels at slot 1 bytes 0-3
                let pad = unsafe { self.mempool[curr as usize + 1].bytes };
                labels[2..old_n].copy_from_slice(&pad[..old_n - 2]);
            }
            7 => {
                assert!(
                    curr as usize + 5 <= self.mempool.len(),
                    "add_state_move: cnt_type 7 label slots out of mempool bounds"
                );
                // SAFETY: `old_n <= 16 < labels.len()` and `curr + 5 <= self.mempool.len()` asserted above.
                unsafe {
                    let src = self.mempool.as_ptr().add(curr as usize + 1) as *const u8;
                    std::ptr::copy_nonoverlapping(src, labels.as_mut_ptr(), old_n);
                }
            }
            _ => unreachable!(),
        }

        // Extract children
        let mut children = [0u32; 17];
        for (i, slot) in children[..old_n].iter_mut().enumerate() {
            // SAFETY: children at old_skip+i, checked index on self.mempool.
            *slot = unsafe { self.mempool[curr as usize + old_skip + i].child };
        }

        // Extract trailing data (zpath + optional value-offset slot)
        let zpath_padded = (zpath_len + 3) & !3;
        let trailing_len = zpath_padded + if is_final { self.val_slot_bytes() } else { 0 };
        let mut trailing = std::mem::MaybeUninit::<[u8; 512]>::uninit();
        if trailing_len > 0 {
            assert!(
                trailing_len <= 512,
                "add_state_move: trailing_len {trailing_len} exceeds 512"
            );
            let trailing_start = (old_skip + old_n) * ALIGN_SIZE;
            assert!(
                (curr as usize) * ALIGN_SIZE + trailing_start + trailing_len
                    <= self.mempool.len() * ALIGN_SIZE,
                "add_state_move: trailing read out of mempool bounds"
            );
            // SAFETY: bounds checked above against both `self.mempool` and the 512-byte `trailing` buffer.
            unsafe {
                let src =
                    (self.mempool.as_ptr().add(curr as usize) as *const u8).add(trailing_start);
                std::ptr::copy_nonoverlapping(src, trailing.as_mut_ptr() as *mut u8, trailing_len);
            }
        }
        let trailing_slice: &[u8] = if trailing_len > 0 {
            // SAFETY: `0..trailing_len` of `trailing` was initialized above.
            unsafe { std::slice::from_raw_parts(trailing.as_ptr() as *const u8, trailing_len) }
        } else {
            &[]
        };

        // Phase 2: Insert ch into sorted labels
        let idx = labels[..old_n].partition_point(|&l| l < ch);
        for i in (idx..old_n).rev() {
            labels[i + 1] = labels[i];
            children[i + 1] = children[i];
        }
        labels[idx] = ch;
        children[idx] = suffix_node;
        let new_n = old_n + 1;

        // Phase 3: Determine new cnt_type and build new node
        let new_cnt_type: u8 = match cnt_type {
            0..=5 => cnt_type + 1,
            6 => 7,
            7 if old_n < 16 => 7,
            7 => 8, // 16 → 17
            _ => unreachable!(),
        };

        if new_cnt_type == 8 {
            return self.build_bitmap_node(
                &labels,
                &children,
                new_n,
                meta.flags,
                zpath_len,
                trailing_slice,
                trailing_len,
            );
        }

        let new_skip = SKIP_SLOTS[new_cnt_type as usize] as usize;
        let new_size = (new_skip + new_n) * ALIGN_SIZE + trailing_len;
        let node = self.alloc_node(new_size);

        // SAFETY: node from alloc_node is uninitialized, writing valid layout for new_cnt_type
        unsafe {
            let p = self.mempool.as_mut_ptr().add(node as usize);
            let new_flags = (meta.flags & !0x0F) | new_cnt_type;

            match new_cnt_type {
                1 | 2 => {
                    (*p).meta = MetaInfo {
                        flags: new_flags,
                        n_zpath_len: zpath_len as u8,
                        c_label: [labels[0], if new_cnt_type >= 2 { labels[1] } else { 0 }],
                    };
                }
                3..=6 => {
                    (*p).meta = MetaInfo {
                        flags: new_flags,
                        n_zpath_len: zpath_len as u8,
                        c_label: [labels[0], labels[1]],
                    };
                    // Extra labels in slot 1 bytes
                    let pad_ptr = p.add(1) as *mut u8;
                    for i in 2..new_n {
                        *pad_ptr.add(i - 2) = labels[i];
                    }
                    for i in (new_n - 2)..4 {
                        *pad_ptr.add(i) = 0;
                    }
                }
                7 => {
                    (*p).meta = MetaInfo {
                        flags: new_flags,
                        n_zpath_len: zpath_len as u8,
                        c_label: [0, 0],
                    };
                    // n_children in slot 0 bytes 2-3
                    std::ptr::write_unaligned((p as *mut u8).add(2) as *mut u16, new_n as u16);
                    // Labels in slots 1-4
                    let lbl_ptr = p.add(1) as *mut u8;
                    std::ptr::copy_nonoverlapping(labels.as_ptr(), lbl_ptr, new_n);
                    for i in new_n..16 {
                        *lbl_ptr.add(i) = 0;
                    }
                }
                _ => unreachable!(),
            }

            // Write children
            for i in 0..new_n {
                (*p.add(new_skip + i)).child = children[i];
            }

            // Write trailing data
            if trailing_len > 0 {
                let dst = (p as *mut u8).add((new_skip + new_n) * ALIGN_SIZE);
                std::ptr::copy_nonoverlapping(trailing_slice.as_ptr(), dst, trailing_len);
            }
        }
        node
    }

    /// Split a node at a zpath mismatch position.
    /// Creates a new parent (cnt_type=2) with two children: old suffix and new suffix.
    /// Returns (new_parent_slot, old_suffix_slot).
    #[allow(clippy::too_many_arguments)] // internal recursive helper; arg bundle would add indirection on a hot path
    fn fork(
        &mut self,
        curr: u32,
        zidx: usize,
        old_skip: usize,
        old_n_children: usize,
        zpath_len: usize,
        node_size: usize,
        zpath_buf: &[u8],
        new_char: u8,
        new_suffix_node: u32,
    ) -> (u32, u32) {
        let old_char = zpath_buf[zidx];
        let suffix_zlen = zpath_len - zidx - 1;
        let suffix_zpath_padded = (suffix_zlen + 3) & !3;
        let val_size =
            node_size - ((old_skip + old_n_children) * ALIGN_SIZE + ((zpath_len + 3) & !3));
        let suffix_size = (old_skip + old_n_children) * ALIGN_SIZE + suffix_zpath_padded + val_size;

        // Allocate suffix node (copy of old node with shortened zpath)
        let suffix_node = self.alloc_node(suffix_size);
        // SAFETY: suffix_node from alloc_node, copying old node structure with modified zpath
        unsafe {
            let base = self.mempool.as_mut_ptr();
            let src = base.add(curr as usize) as *const u8;
            let dst = base.add(suffix_node as usize) as *mut u8;
            // Copy structural part (skip + children area)
            let struct_size = (old_skip + old_n_children) * ALIGN_SIZE;
            std::ptr::copy_nonoverlapping(src, dst, struct_size);
            // Set new zpath_len
            (*base.add(suffix_node as usize)).meta.n_zpath_len = suffix_zlen as u8;
            // Copy suffix zpath (after the split point)
            let zpath_dst = dst.add(struct_size);
            for i in 0..suffix_zlen {
                *zpath_dst.add(i) = zpath_buf[zidx + 1 + i];
            }
            for i in suffix_zlen..suffix_zpath_padded {
                *zpath_dst.add(i) = 0;
            }
            // Copy value data (if any)
            if val_size > 0 {
                let old_val_off = struct_size + ((zpath_len + 3) & !3);
                std::ptr::copy_nonoverlapping(
                    src.add(old_val_off),
                    zpath_dst.add(suffix_zpath_padded),
                    val_size,
                );
            }
        }

        // Allocate new parent (cnt_type=2, 2 children, zpath prefix)
        let prefix_zpath_padded = (zidx + 3) & !3;
        let parent_size = 3 * ALIGN_SIZE + prefix_zpath_padded; // meta + child0 + child1 + zpath
        let parent = self.alloc_node(parent_size);
        // SAFETY: parent from alloc_node is uninitialized, writing valid cnt_type=2 layout
        unsafe {
            let base = self.mempool.as_mut_ptr();
            let p = base.add(parent as usize);
            let (label0, child0, label1, child1) = if old_char < new_char {
                (old_char, suffix_node, new_char, new_suffix_node)
            } else {
                (new_char, new_suffix_node, old_char, suffix_node)
            };
            (*p).meta = MetaInfo {
                flags: 2, // cnt_type=2
                n_zpath_len: zidx as u8,
                c_label: [label0, label1],
            };
            (*p.add(1)).child = child0;
            (*p.add(2)).child = child1;
            // Copy zpath prefix
            let zpath_dst = (p as *mut u8).add(3 * ALIGN_SIZE);
            for i in 0..zidx {
                *zpath_dst.add(i) = zpath_buf[i];
            }
            for i in zidx..prefix_zpath_padded {
                *zpath_dst.add(i) = 0;
            }
        }
        (parent, suffix_node)
    }

    /// Split at a position where the key is a prefix of an existing node's zpath.
    /// Creates a prefix node (cnt_type=1, is_final) and a suffix node.
    /// Returns (prefix_node_slot, valpos).
    #[allow(clippy::too_many_arguments)] // internal recursive helper; arg bundle would add indirection on a hot path
    fn split_zpath(
        &mut self,
        curr: u32,
        split_pos: usize,
        old_skip: usize,
        old_n_children: usize,
        zpath_len: usize,
        node_size: usize,
        zpath_buf: &[u8],
    ) -> (u32, usize) {
        let split_char = zpath_buf[split_pos];
        let suffix_zlen = zpath_len - split_pos - 1;
        let suffix_zpath_padded = (suffix_zlen + 3) & !3;
        let val_size =
            node_size - ((old_skip + old_n_children) * ALIGN_SIZE + ((zpath_len + 3) & !3));
        let suffix_size = (old_skip + old_n_children) * ALIGN_SIZE + suffix_zpath_padded + val_size;

        // Allocate suffix (same structure as old node, shortened zpath)
        let suffix_node = self.alloc_node(suffix_size);
        // SAFETY: suffix_node from alloc_node, copying old node structure with modified zpath
        unsafe {
            let base = self.mempool.as_mut_ptr();
            let src = base.add(curr as usize) as *const u8;
            let dst = base.add(suffix_node as usize) as *mut u8;
            let struct_size = (old_skip + old_n_children) * ALIGN_SIZE;
            std::ptr::copy_nonoverlapping(src, dst, struct_size);
            (*base.add(suffix_node as usize)).meta.n_zpath_len = suffix_zlen as u8;
            let zpath_dst = dst.add(struct_size);
            for i in 0..suffix_zlen {
                *zpath_dst.add(i) = zpath_buf[split_pos + 1 + i];
            }
            for i in suffix_zlen..suffix_zpath_padded {
                *zpath_dst.add(i) = 0;
            }
            if val_size > 0 {
                let old_val_off = struct_size + ((zpath_len + 3) & !3);
                std::ptr::copy_nonoverlapping(
                    src.add(old_val_off),
                    zpath_dst.add(suffix_zpath_padded),
                    val_size,
                );
            }
        }

        // Allocate prefix node (cnt_type=1, is_final=true)
        let prefix_zpath_padded = (split_pos + 3) & !3;
        let prefix_size = 2 * ALIGN_SIZE + prefix_zpath_padded + self.val_slot_bytes();
        let prefix_node = self.alloc_node(prefix_size);
        let (valpos, val_idx) = self.alloc_valpos();
        let final_flags = 1 | self.final_flags();
        // SAFETY: prefix_node from alloc_node is uninitialized, writing valid cnt_type=1 is_final layout
        unsafe {
            let base = self.mempool.as_mut_ptr();
            let p = base.add(prefix_node as usize);
            (*p).meta = MetaInfo {
                flags: final_flags, // cnt_type=1, is_final=true (+ HAS_VAL_SLOT if valsize > 0)
                n_zpath_len: split_pos as u8,
                c_label: [split_char, 0],
            };
            (*p.add(1)).child = suffix_node;
            let zpath_dst = (p as *mut u8).add(2 * ALIGN_SIZE);
            for i in 0..split_pos {
                *zpath_dst.add(i) = zpath_buf[i];
            }
            for i in split_pos..prefix_zpath_padded {
                *zpath_dst.add(i) = 0;
            }
            if self.valsize > 0 {
                let val_slot = prefix_node as usize + 2 + (prefix_zpath_padded >> 2);
                (*base.add(val_slot)).child = val_idx;
            }
        }
        (prefix_node, valpos)
    }

    /// Find the mempool slot containing the child pointer for label `ch`.
    /// Returns NIL_STATE if `ch` is not a child of this node.
    #[inline]
    fn find_child_slot(&self, curr: u32, ch: u8) -> u32 {
        let view = self.node_view_trusted(curr);
        let cnt_type = view.cnt_type();
        match cnt_type {
            0 => NIL_STATE,
            1 => {
                if ch == view.meta().c_label[0] {
                    curr + 1
                } else {
                    NIL_STATE
                }
            }
            2 => {
                let meta = view.meta();
                if ch == meta.c_label[1] {
                    curr + 2
                } else if ch == meta.c_label[0] {
                    curr + 1
                } else {
                    NIL_STATE
                }
            }
            3 => {
                let pad = view.bytes(1);
                if ch == pad[0] {
                    return curr + 4;
                }
                let meta = view.meta();
                if ch == meta.c_label[1] {
                    return curr + 3;
                }
                if ch == meta.c_label[0] {
                    return curr + 2;
                }
                NIL_STATE
            }
            4 => {
                let pad = view.bytes(1);
                if ch == pad[1] {
                    return curr + 5;
                }
                if ch == pad[0] {
                    return curr + 4;
                }
                let meta = view.meta();
                if ch == meta.c_label[1] {
                    return curr + 3;
                }
                if ch == meta.c_label[0] {
                    return curr + 2;
                }
                NIL_STATE
            }
            5 => {
                let pad = view.bytes(1);
                if ch == pad[2] {
                    return curr + 6;
                }
                if ch == pad[1] {
                    return curr + 5;
                }
                if ch == pad[0] {
                    return curr + 4;
                }
                let meta = view.meta();
                if ch == meta.c_label[1] {
                    return curr + 3;
                }
                if ch == meta.c_label[0] {
                    return curr + 2;
                }
                NIL_STATE
            }
            6 => {
                let pad = view.bytes(1);
                if ch == pad[3] {
                    return curr + 7;
                }
                if ch == pad[2] {
                    return curr + 6;
                }
                if ch == pad[1] {
                    return curr + 5;
                }
                if ch == pad[0] {
                    return curr + 4;
                }
                let meta = view.meta();
                if ch == meta.c_label[1] {
                    return curr + 3;
                }
                if ch == meta.c_label[0] {
                    return curr + 2;
                }
                NIL_STATE
            }
            7 => {
                let n = view.n_children();
                // SAFETY: cnt_type 7 labels live at slots 1..5 (16 initialized bytes),
                // curr+1..curr+5 within mempool bounds for trusted live nodes.
                let labels: &[u8; 16] =
                    unsafe { &*(self.mempool.as_ptr().add(curr as usize + 1) as *const [u8; 16]) };
                match crate::fsa::fast_search::label_search16(labels, n, ch) {
                    Some(idx) => curr + 5 + idx as u32,
                    None => NIL_STATE,
                }
            }
            8 => {
                // SAFETY: cnt_type 8 bitmap at slots 2-9 (32 bytes), curr+2..curr+10 within mempool bounds
                let bitmap_slice = unsafe {
                    let ptr = self.mempool.as_ptr().add(curr as usize + 2) as *const u8;
                    std::slice::from_raw_parts(ptr, 32)
                };
                let byte_idx = (ch / 8) as usize;
                let bit_idx = ch % 8;
                if (bitmap_slice[byte_idx] & (1 << bit_idx)) != 0 {
                    // SAFETY: cnt_type 8 rank prefix at slot 1, curr+1 within mempool bounds
                    let data_ptr =
                        unsafe { self.mempool.as_ptr().add(curr as usize + 1) as *const u8 };
                    let i = (ch / 64) as usize;
                    // SAFETY: i < 4, data_ptr+4+i*8 points within rank array (4 u64s = 32 bytes)
                    let w =
                        unsafe { std::ptr::read_unaligned(data_ptr.add(4 + i * 8) as *const u64) };
                    // SAFETY: i < 4, data_ptr+i points to rank prefix byte
                    let b = unsafe { *data_ptr.add(i) } as usize;
                    let mask = (1u64 << (ch % 64)) - 1;
                    let idx = b + (w & mask).count_ones() as usize;
                    curr + 10 + idx as u32
                } else {
                    NIL_STATE
                }
            }
            15 => curr + 2 + ch as u32,
            _ => NIL_STATE,
        }
    }

    /// Insert a key into the trie.
    /// Returns (is_new_insertion, valpos_byte_offset).
    pub fn insert(&mut self, key: &[u8]) -> (bool, usize) {
        let mut curr_slot: u32 = NIL_STATE; // slot containing parent's child pointer to curr
        let mut curr: u32 = INITIAL_STATE;
        let mut pos: usize = 0;

        loop {
            // SAFETY: `curr` starts at `INITIAL_STATE` (0) and follows live child transitions
            // constructed by `CsppTrie`, so `curr < self.mempool.len()`.
            let meta = unsafe { self.mempool.get_unchecked(curr as usize).meta };
            let zpath_len = meta.n_zpath_len as usize;

            if zpath_len > 0 {
                let (skip, n_children) = {
                    let view = self.node_view_trusted(curr);
                    (view.skip_slots(), view.n_children())
                };
                let zpath_off = (skip + n_children) * ALIGN_SIZE;
                let remaining_key = key.len() - pos;

                // Fast path: compare directly against mempool without copying zpath to the stack.
                let full_match = {
                    // SAFETY: zpath lives at byte offset `(curr + skip + n_children) * 4`,
                    // length `zpath_len <= MAX_ZPATH`, within `self.mempool`.
                    let zpath = unsafe {
                        let src =
                            (self.mempool.as_ptr().add(curr as usize) as *const u8).add(zpath_off);
                        std::slice::from_raw_parts(src, zpath_len)
                    };
                    remaining_key >= zpath_len && bytes_eq_short(&key[pos..pos + zpath_len], zpath)
                };

                if full_match {
                    pos += zpath_len;
                } else {
                    // Copy zpath into a stack buffer only on actual divergence or prefix split.
                    let mut zpath_buf = std::mem::MaybeUninit::<[u8; 256]>::uninit();
                    let match_len = std::cmp::min(zpath_len, remaining_key);
                    let mut mismatch_at: Option<usize> = None;
                    // SAFETY: zpath lives at `(curr + skip + n_children) * 4`, length `zpath_len <= 254 <= 256`.
                    let zpath_slice: &[u8] = unsafe {
                        let src =
                            (self.mempool.as_ptr().add(curr as usize) as *const u8).add(zpath_off);
                        let zpath = std::slice::from_raw_parts(src, zpath_len);
                        for i in 0..match_len {
                            if key[pos + i] != zpath[i] {
                                mismatch_at = Some(i);
                                break;
                            }
                        }
                        std::ptr::copy_nonoverlapping(
                            src,
                            zpath_buf.as_mut_ptr() as *mut u8,
                            zpath_len,
                        );
                        std::slice::from_raw_parts(zpath_buf.as_ptr() as *const u8, zpath_len)
                    };

                    let is_final = (meta.flags & 0x10) != 0;
                    let node_size = (skip + n_children) * ALIGN_SIZE
                        + ((zpath_len + 3) & !3)
                        + if is_final { self.val_slot_bytes() } else { 0 };

                    if let Some(zidx) = mismatch_at {
                        // ForkBranch: divergence within zpath
                        let (new_suffix, valpos) = self.new_suffix_chain(&key[pos + zidx + 1..]);
                        let (new_parent, _old_suffix) = self.fork(
                            curr,
                            zidx,
                            skip,
                            n_children,
                            zpath_len,
                            node_size,
                            zpath_slice,
                            key[pos + zidx],
                            new_suffix,
                        );
                        if curr_slot != NIL_STATE {
                            // SAFETY: curr_slot validated as parent's child pointer slot by find_child_slot
                            unsafe {
                                (*self.mempool.as_mut_ptr().add(curr_slot as usize)).child =
                                    new_parent;
                            }
                        }
                        self.free_node(curr, node_size);
                        self.n_words += 1;
                        if key.len() > self.max_word_len {
                            self.max_word_len = key.len();
                        }
                        return (true, valpos);
                    }

                    // SplitZpath: key exhausted within zpath (`remaining_key < zpath_len`).
                    let (prefix_node, valpos) = self.split_zpath(
                        curr,
                        match_len,
                        skip,
                        n_children,
                        zpath_len,
                        node_size,
                        zpath_slice,
                    );
                    if curr_slot != NIL_STATE {
                        // SAFETY: curr_slot validated as parent's child pointer slot by find_child_slot
                        unsafe {
                            (*self.mempool.as_mut_ptr().add(curr_slot as usize)).child =
                                prefix_node;
                        }
                    }
                    self.free_node(curr, node_size);
                    self.n_words += 1;
                    if key.len() > self.max_word_len {
                        self.max_word_len = key.len();
                    }
                    return (true, valpos);
                }
            }

            if pos == key.len() {
                let is_final = (meta.flags & 0x10) != 0;
                if is_final {
                    return (false, self.node_view_trusted(curr).valpos());
                }
                let cnt_type = meta.flags & 0x0F;
                if cnt_type == 15 {
                    // MarkFinalStateOnFastNode: value-offset slot already allocated in init_root
                    let (vp, val_idx) = self.alloc_valpos();
                    let final_flags = self.final_flags();
                    // SAFETY: curr validated as fast node (cnt_type=15), setting is_final flag bit and value offset slot
                    unsafe {
                        let base = self.mempool.as_mut_ptr();
                        (*base.add(curr as usize)).meta.flags |= final_flags;
                        if self.valsize > 0 {
                            (*base.add(curr as usize + 2 + 256)).child = val_idx;
                        }
                    }
                    self.n_words += 1;
                    if key.len() > self.max_word_len {
                        self.max_word_len = key.len();
                    }
                    return (true, vp);
                }
                // MarkFinalState for non-fast node (with or without zpath)
                let (skip, n_children) = {
                    let view = self.node_view_trusted(curr);
                    (view.skip_slots(), view.n_children())
                };
                let old_size = (skip + n_children) * ALIGN_SIZE + ((zpath_len + 3) & !3);
                let new_size = old_size + self.val_slot_bytes();
                let new_curr = self.realloc_node(curr, old_size, new_size);
                let (vp, val_idx) = self.alloc_valpos();
                let final_flags = self.final_flags();
                // SAFETY: new_curr from realloc_node, setting is_final flag bit and value offset slot
                unsafe {
                    let base = self.mempool.as_mut_ptr();
                    (*base.add(new_curr as usize)).meta.flags |= final_flags;
                    if self.valsize > 0 {
                        let val_slot =
                            new_curr as usize + skip + n_children + ((zpath_len + 3) >> 2);
                        (*base.add(val_slot)).child = val_idx;
                    }
                }
                if curr_slot != NIL_STATE && new_curr != curr {
                    // SAFETY: curr_slot validated as parent's child pointer slot by find_child_slot
                    unsafe {
                        (*self.mempool.as_mut_ptr().add(curr_slot as usize)).child = new_curr;
                    }
                }
                self.n_words += 1;
                if key.len() > self.max_word_len {
                    self.max_word_len = key.len();
                }
                return (true, vp);
            }

            // Single child lookup returning the slot directly (avoids a duplicate search on descent).
            let ch = key[pos];
            let slot = self.find_child_slot(curr, ch);
            let next = if slot != NIL_STATE {
                // SAFETY: `find_child_slot` returns a live child-pointer slot within `self.mempool`.
                unsafe { self.mempool.get_unchecked(slot as usize).child }
            } else {
                NIL_STATE
            };

            if next == NIL_STATE {
                // MatchFail: no child for this byte
                let (suffix_node, valpos) = self.new_suffix_chain(&key[pos + 1..]);
                let cnt_type = meta.flags & 0x0F;

                if cnt_type != 15 {
                    let (skip, n_children) = {
                        let view = self.node_view_trusted(curr);
                        (view.skip_slots(), view.n_children())
                    };
                    let is_final = (meta.flags & 0x10) != 0;
                    let node_size = (skip + n_children) * ALIGN_SIZE
                        + ((zpath_len + 3) & !3)
                        + if is_final { self.val_slot_bytes() } else { 0 };
                    let new_curr = self.add_state_move(curr, ch, suffix_node);
                    if curr_slot != NIL_STATE {
                        // SAFETY: curr_slot validated as parent's child pointer slot by find_child_slot
                        unsafe {
                            (*self.mempool.as_mut_ptr().add(curr_slot as usize)).child = new_curr;
                        }
                    }
                    self.free_node(curr, node_size);
                } else {
                    // SAFETY: fast node (cnt_type=15) child at slot 2+ch (`slot`), slot 1 holds real_cnt BigCount
                    unsafe {
                        (*self.mempool.as_mut_ptr().add(slot as usize)).child = suffix_node;
                        // Increment real count at slot 1
                        let real_cnt = &mut (*self.mempool.as_mut_ptr().add(curr as usize + 1)).big;
                        real_cnt.n_children += 1;
                    }
                }
                self.n_words += 1;
                if key.len() > self.max_word_len {
                    self.max_word_len = key.len();
                }
                return (true, valpos);
            }

            // Advance to next node
            curr_slot = slot;
            curr = next;
            pos += 1;
        }
    }
}

pub struct IterEntry {
    pub state: u32,
    pub child_idx: usize,
    pub n_children: usize,
    pub zpath_consumed: bool,
}

pub struct CsppTrieIterator<'a, T> {
    trie: &'a CsppTrie,
    stack: Vec<IterEntry>,
    word: Vec<u8>,
    _marker: std::marker::PhantomData<T>,
}

impl<'a, T: Copy> CsppTrieIterator<'a, T> {
    pub fn new(trie: &'a CsppTrie) -> Self {
        Self {
            trie,
            stack: Vec::with_capacity(32),
            word: Vec::with_capacity(32),
            _marker: std::marker::PhantomData,
        }
    }

    pub fn seek_begin(&mut self) -> bool {
        self.stack.clear();
        self.word.clear();
        self.stack.push(IterEntry {
            state: INITIAL_STATE,
            child_idx: 0,
            n_children: self.trie.node_view(INITIAL_STATE).n_children(),
            zpath_consumed: false,
        });
        self.descend_leftmost()
    }

    fn descend_leftmost(&mut self) -> bool {
        while let Some(mut top) = self.stack.pop() {
            let view = self.trie.node_view(top.state);

            if !top.zpath_consumed {
                let zlen = view.zpath_len();
                if zlen > 0 {
                    self.word.extend_from_slice(view.zpath_slice());
                }
                top.zpath_consumed = true;

                // `top` is held locally; only push it back when we actually
                // stop here (final node) so `value()` can read it. Otherwise
                // fall through with `top` still owned, which avoids a redundant
                // push-then-pop (and its unreachable `expect`).
                if view.is_final() {
                    self.stack.push(top);
                    return true;
                }
            }

            if top.child_idx < view.n_children() {
                let mut first_child = None;
                let mut current_idx = 0;
                view.for_each_child(|ch, child_state| {
                    if current_idx == top.child_idx {
                        first_child = Some((ch, child_state));
                    }
                    current_idx += 1;
                });

                top.child_idx += 1;
                self.stack.push(top);

                if let Some((ch, child_state)) = first_child {
                    self.word.push(ch);
                    self.stack.push(IterEntry {
                        state: child_state,
                        child_idx: 0,
                        n_children: self.trie.node_view(child_state).n_children(),
                        zpath_consumed: false,
                    });
                }
            } else {
                self.stack.push(top);
                return self.incr();
            }
        }
        false
    }

    pub fn incr(&mut self) -> bool {
        while let Some(mut top) = self.stack.pop() {
            let view = self.trie.node_view(top.state);

            if top.child_idx < view.n_children() {
                let mut next_child = None;
                let mut current_idx = 0;
                view.for_each_child(|ch, child_state| {
                    if current_idx == top.child_idx {
                        next_child = Some((ch, child_state));
                    }
                    current_idx += 1;
                });

                top.child_idx += 1;
                self.stack.push(top);

                if let Some((ch, child_state)) = next_child {
                    self.word.push(ch);
                    self.stack.push(IterEntry {
                        state: child_state,
                        child_idx: 0,
                        n_children: self.trie.node_view(child_state).n_children(),
                        zpath_consumed: false,
                    });
                    if self.descend_leftmost() {
                        return true;
                    }
                }
            } else {
                if self.stack.last().is_some() {
                    let backtrack_len = 1 + view.zpath_len();
                    self.word
                        .truncate(self.word.len().saturating_sub(backtrack_len));
                } else {
                    self.word.clear();
                    return false;
                }
            }
        }
        false
    }

    pub fn word(&self) -> &[u8] {
        &self.word
    }

    /// Value at the current position, or `None` if the iterator is not
    /// positioned on a node (e.g. before `seek_begin` or after it is exhausted).
    pub fn value(&self) -> Option<T>
    where
        T: bytemuck::Pod,
    {
        let top = self.stack.last()?;
        let view = self.trie.node_view(top.state);
        Some(self.trie.get_value(view.valpos()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §8.5: out-of-bounds valpos must panic (runtime check), never read or
    /// write past the mempool in release builds.
    #[test]
    #[should_panic(expected = "get_value: valpos out of bounds")]
    fn test_get_value_out_of_bounds_panics() {
        let mut trie = CsppTrie::new(16);
        trie.insert(b"a");
        let _: u64 = trie.get_value(usize::MAX - 4);
    }

    #[test]
    #[should_panic(expected = "set_value: valpos out of bounds")]
    fn test_set_value_out_of_bounds_panics() {
        let mut trie = CsppTrie::new(16);
        trie.insert(b"a");
        trie.set_value(usize::MAX - 4, 42u32);
    }

    #[test]
    #[should_panic(expected = "get_value: valpos is not a value-slot offset")]
    fn test_get_value_mid_slot_panics() {
        let mut trie = CsppTrie::new(4);
        let (_, vp_a) = trie.insert(b"alpha");
        trie.insert(b"bravo");
        let _: u32 = trie.get_value(vp_a + 2);
    }

    #[test]
    fn test_zero_valsize_zst_roundtrip() {
        let mut trie = CsppTrie::new(0);
        let (_, vp) = trie.insert(b"alpha");
        trie.set_value::<()>(vp, ());
        assert_eq!(trie.get_value::<()>(vp), ());
        assert_eq!(trie.get_value_by_key::<()>(b"alpha"), Some(()));
    }

    #[test]
    fn test_cspp_trie_basic_insertion_and_lookup() {
        let mut trie = CsppTrie::new(16);
        assert_eq!(trie.num_words(), 0);

        let key1 = b"apple";
        let key2 = b"application";
        let key3 = b"banana";

        trie.insert(key1);
        trie.insert(key2);
        trie.insert(key3);

        assert_eq!(trie.num_words(), 3);

        assert!(trie.contains(key1));
        assert!(trie.contains(key2));
        assert!(trie.contains(key3));
        assert!(!trie.contains(b"app"));
        assert!(!trie.contains(b"bananas"));
    }

    #[test]
    fn test_cspp_trie_large_dataset() {
        let mut trie = CsppTrie::new(16);
        for i in 0..1000 {
            let key = format!("key{:05}", i);
            trie.insert(key.as_bytes());
        }

        assert_eq!(trie.num_words(), 1000);
        for i in 0..1000 {
            let key = format!("key{:05}", i);
            assert!(trie.contains(key.as_bytes()));
        }
        assert!(!trie.contains(b"key10000"));
    }

    // ========== Core Operations Tests ==========

    #[test]
    fn test_empty_trie_state() {
        let trie = CsppTrie::new(0);
        assert_eq!(trie.num_words(), 0);
        assert!(trie.total_states() >= 1, "root node should exist");
        assert!(!trie.contains(b"anything"));
    }

    #[test]
    fn test_single_key_insert_lookup() {
        let mut trie = CsppTrie::new(0);
        let key = b"hello";
        let (is_new, _valpos) = trie.insert(key);
        assert!(is_new);
        assert_eq!(trie.num_words(), 1);
        assert!(trie.lookup(key).is_some());
        assert!(trie.contains(key));
    }

    #[test]
    fn test_duplicate_insert_returns_same_valpos() {
        let mut trie = CsppTrie::new(4);
        let key = b"duplicate";
        let (is_new1, valpos1) = trie.insert(key);
        assert!(is_new1);
        let (is_new2, valpos2) = trie.insert(key);
        assert!(!is_new2, "second insert should not be new");
        assert_eq!(valpos1, valpos2, "valpos should be identical");
        assert_eq!(trie.num_words(), 1, "word count should not increase");
    }

    #[test]
    fn test_empty_key_insertion() {
        let mut trie = CsppTrie::new(0);
        let (is_new, _valpos) = trie.insert(b"");
        assert!(is_new);
        assert_eq!(trie.num_words(), 1);
        assert!(trie.contains(b""));
        assert!(!trie.contains(b"x"));
    }

    #[test]
    fn test_prefix_keys() {
        let mut trie = CsppTrie::new(0);
        trie.insert(b"a");
        trie.insert(b"ab");
        trie.insert(b"abc");

        assert_eq!(trie.num_words(), 3);
        assert!(trie.contains(b"a"));
        assert!(trie.contains(b"ab"));
        assert!(trie.contains(b"abc"));
        assert!(!trie.contains(b"abcd"));
    }

    #[test]
    fn test_shared_prefix_keys() {
        let mut trie = CsppTrie::new(0);
        trie.insert(b"apple");
        trie.insert(b"application");
        trie.insert(b"app");

        assert_eq!(trie.num_words(), 3);
        assert!(trie.contains(b"apple"));
        assert!(trie.contains(b"application"));
        assert!(trie.contains(b"app"));
        assert!(!trie.contains(b"appl"));
    }

    #[test]
    fn test_diverging_keys() {
        let mut trie = CsppTrie::new(0);
        trie.insert(b"cat");
        trie.insert(b"car");
        trie.insert(b"cab");

        assert_eq!(trie.num_words(), 3);
        assert!(trie.contains(b"cat"));
        assert!(trie.contains(b"car"));
        assert!(trie.contains(b"cab"));
        assert!(!trie.contains(b"ca"));
        assert!(!trie.contains(b"can"));
    }

    #[test]
    fn test_contains_method() {
        let mut trie = CsppTrie::new(0);
        let keys = [b"foo", b"bar", b"baz"];
        for &key in &keys {
            trie.insert(key);
        }

        for &key in &keys {
            assert!(trie.contains(key), "should contain inserted key");
        }
        assert!(!trie.contains(b"missing"), "should not contain missing key");
        assert!(!trie.contains(b"fo"), "should not contain prefix");
        assert!(!trie.contains(b"foobar"), "should not contain extension");
    }

    // ========== Value Storage Tests ==========

    #[test]
    fn test_value_u32() {
        let mut trie = CsppTrie::new(4);
        let key = b"test";
        let (is_new, valpos) = trie.insert(key);
        assert!(is_new);

        let value = 0x12345678u32;
        trie.set_value(valpos, value);
        let retrieved: u32 = trie.get_value(valpos);
        assert_eq!(retrieved, value);
        assert_eq!(trie.get_value_by_key::<u32>(key), Some(value));
        assert!(trie.set_value_by_key::<u32>(key, 0x87654321));
        assert_eq!(trie.get_value::<u32>(valpos), 0x87654321);
        assert!(!trie.set_value_by_key::<u32>(b"missing", 1));
    }

    #[test]
    fn test_value_u64() {
        let mut trie = CsppTrie::new(8);
        let key = b"test64";
        let (is_new, valpos) = trie.insert(key);
        assert!(is_new);

        let value = 0x123456789ABCDEF0u64;
        trie.set_value(valpos, value);
        let retrieved: u64 = trie.get_value(valpos);
        assert_eq!(retrieved, value);
    }

    #[test]
    fn test_valsize_zero() {
        let mut trie = CsppTrie::new(0);
        trie.insert(b"key1");
        trie.insert(b"key2");
        trie.insert(b"key3");

        assert_eq!(trie.num_words(), 3);
        assert!(trie.lookup(b"key1").is_some());
        assert!(trie.lookup(b"key2").is_some());
        assert!(trie.lookup(b"key3").is_some());
    }

    // ========== Node Type Transition Tests ==========

    #[test]
    fn test_cnt_type_growth() {
        let mut trie = CsppTrie::new(0);
        // Insert keys forcing cnt_type transitions: 0 -> 1 -> 2 -> ... -> 8
        for i in 0u8..17 {
            let key = [b'x', i];
            trie.insert(&key);
        }
        assert_eq!(trie.num_words(), 17);
        for i in 0u8..17 {
            let key = [b'x', i];
            assert!(trie.contains(&key));
        }
    }

    #[test]
    fn test_bitmap_node_17_children() {
        let mut trie = CsppTrie::new(0);
        // 17 children forces cnt_type 8 (bitmap)
        for i in 0u8..17 {
            let key = [i];
            trie.insert(&key);
        }
        assert_eq!(trie.num_words(), 17);
        for i in 0u8..17 {
            assert!(trie.contains(&[i]));
        }
    }

    #[test]
    fn test_many_children_single_parent() {
        let mut trie = CsppTrie::new(0);
        // Insert all 256 single-byte keys (forces fast node at root)
        for i in 0u8..=255 {
            trie.insert(&[i]);
        }
        assert_eq!(trie.num_words(), 256);
        for i in 0u8..=255 {
            assert!(trie.contains(&[i]));
        }
    }

    #[test]
    fn test_mixed_depth_keys() {
        let mut trie = CsppTrie::new(0);
        trie.insert(b"a");
        trie.insert(b"ab");
        trie.insert(b"abc");
        trie.insert(b"abcd");
        trie.insert(b"abcde");
        trie.insert(b"b");
        trie.insert(b"bc");

        assert_eq!(trie.num_words(), 7);
        assert!(trie.contains(b"a"));
        assert!(trie.contains(b"ab"));
        assert!(trie.contains(b"abc"));
        assert!(trie.contains(b"abcd"));
        assert!(trie.contains(b"abcde"));
        assert!(trie.contains(b"b"));
        assert!(trie.contains(b"bc"));
    }

    // ========== Zpath Operations Tests ==========

    #[test]
    fn test_long_common_prefix() {
        let mut trie = CsppTrie::new(0);
        let mut key1 = vec![b'a'; 200];
        key1.push(b'x');
        let mut key2 = vec![b'a'; 200];
        key2.push(b'y');

        trie.insert(&key1);
        trie.insert(&key2);

        assert_eq!(trie.num_words(), 2);
        assert!(trie.contains(&key1));
        assert!(trie.contains(&key2));
    }

    #[test]
    fn test_max_zpath_boundary() {
        let mut trie = CsppTrie::new(0);
        let key = vec![b'z'; 254];
        trie.insert(&key);

        assert_eq!(trie.num_words(), 1);
        assert!(trie.contains(&key));
    }

    #[test]
    fn test_very_long_key() {
        let mut trie = CsppTrie::new(0);
        let key = vec![b'm'; 1000];
        trie.insert(&key);

        assert_eq!(trie.num_words(), 1);
        assert!(trie.contains(&key));
        assert!(!trie.contains(&key[..999]));
    }

    // ========== Memory Management Tests ==========

    #[test]
    fn test_mem_stat_after_inserts() {
        let mut trie = CsppTrie::new(4);
        for i in 0..100 {
            let key = format!("key{:03}", i);
            trie.insert(key.as_bytes());
        }

        let stat = trie.mem_get_stat();
        assert_eq!(trie.num_words(), 100);
        assert!(
            stat.used_size > 1000,
            "used_size should reflect 100 insertions (usually > 1000 bytes, got {})",
            stat.used_size
        );
        assert!(
            stat.capacity >= stat.used_size,
            "capacity {} should be >= used_size {}",
            stat.capacity,
            stat.used_size
        );
        // The node pool usually expands to at least 4096 capacity during this test
        assert!(
            stat.capacity >= 4096,
            "capacity should have grown significantly, got {}",
            stat.capacity
        );
    }

    #[test]
    fn test_mem_frag_size() {
        let mut trie = CsppTrie::new(0);
        let frag_initial = trie.mem_frag_size();
        assert_eq!(frag_initial, 0, "new trie should have zero fragmentation");

        trie.insert(b"test1");
        trie.insert(b"test2");
        trie.insert(b"test3");

        // Let's cause structural mutations, which will leave old nodes in memory.
        trie.insert(b"test1xyz");
        trie.insert(b"test2abc");

        trie.reclaim_lazy_frees(); // Reclaim memory to turn it into proper fragmentation
        let frag_after = trie.mem_frag_size();
        assert!(
            frag_after > 0,
            "Trie should have memory fragmentation after mutations"
        );
    }

    #[test]
    fn test_lazy_free_and_reclaim() {
        let mut trie = CsppTrie::new(4);
        trie.insert(b"test");

        // Defer freeing a 1-slot (4 bytes) and a 2-slot (8 bytes) mid-pool block
        trie.free_node_deferred_pub(10, 4);
        trie.free_node_deferred_pub(20, 8);

        let stat_before = trie.mem_get_stat();
        assert_eq!(stat_before.lazy_free_cnt, 2);
        assert_eq!(stat_before.lazy_free_sum, 12);
        assert_eq!(stat_before.frag_size, 0);

        // Reclaim lazy frees
        trie.reclaim_lazy_frees();

        let stat_after = trie.mem_get_stat();
        assert_eq!(stat_after.lazy_free_cnt, 0);
        assert_eq!(stat_after.lazy_free_sum, 0);
        assert_eq!(stat_after.frag_size, 12);
        assert_eq!(stat_after.fastbin[0], 1);
        assert_eq!(stat_after.fastbin[1], 1);
    }

    // ========== Iterator Tests ==========

    #[test]
    fn test_iterator_empty() {
        let trie = CsppTrie::new(0);
        let mut iter = CsppTrieIterator::<u32>::new(&trie);
        assert!(
            !iter.seek_begin(),
            "seek_begin on empty trie should return false"
        );
    }

    #[test]
    fn test_iterator_sorted_order() {
        let mut trie = CsppTrie::new(0);
        let keys = [b"dog".as_slice(), b"cat", b"bird", b"ant", b"elephant"];
        for &key in &keys {
            trie.insert(key);
        }

        let mut iter = CsppTrieIterator::<u32>::new(&trie);
        let mut words = Vec::new();
        if iter.seek_begin() {
            words.push(iter.word().to_vec());
            while iter.incr() {
                words.push(iter.word().to_vec());
            }
        }

        // Should be in lexicographic order
        let mut expected: Vec<Vec<u8>> = keys.iter().map(|k| k.to_vec()).collect();
        expected.sort();
        assert_eq!(words, expected);
    }

    #[test]
    fn test_iterator_all_words() {
        let mut trie = CsppTrie::new(0);
        let n = 20;
        for i in 0..n {
            let key = format!("key{:02}", i);
            trie.insert(key.as_bytes());
        }

        let mut iter = CsppTrieIterator::<u32>::new(&trie);
        let mut count = 0;
        if iter.seek_begin() {
            count = 1;
            while iter.incr() {
                count += 1;
            }
        }

        assert_eq!(count, n, "iterator should visit all words");
    }

    #[test]
    fn test_iterator_value_retrieval() {
        let mut trie = CsppTrie::new(8); // Allocate space for values

        let keys = [
            b"apple".as_slice(),
            b"banana".as_slice(),
            b"cherry".as_slice(),
        ];
        for (i, &key) in keys.iter().enumerate() {
            let (_, valpos) = trie.insert(key);
            trie.set_value::<u64>(valpos, (i * 100) as u64);
        }

        let mut iter = CsppTrieIterator::<u64>::new(&trie);
        let mut found_values = Vec::new();
        if iter.seek_begin() {
            found_values.push(iter.value().expect("value at valid position"));
            while iter.incr() {
                found_values.push(iter.value().expect("value at valid position"));
            }
        }

        // Lexicographical order: "apple" (0), "banana" (100), "cherry" (200)
        assert_eq!(found_values, vec![0, 100, 200]);
    }

    #[test]
    fn test_iterator_value_none_when_not_positioned() {
        // Regression: value() must return None instead of panicking when the
        // iterator is not positioned on a node.
        let mut trie = CsppTrie::new(8);

        // Fresh iterator, before any seek: nothing on the stack.
        let iter = CsppTrieIterator::<u64>::new(&trie);
        assert_eq!(iter.value(), None);

        // After exhausting a non-empty trie, value() must also be None.
        let (_, valpos) = trie.insert(b"apple");
        trie.set_value::<u64>(valpos, 7u64);
        let mut iter = CsppTrieIterator::<u64>::new(&trie);
        assert!(iter.seek_begin());
        assert_eq!(iter.value(), Some(7u64));
        while iter.incr() {}
        assert_eq!(iter.value(), None);
    }

    #[test]
    fn test_cspp_node_view_oob_and_freed_state_safety() {
        let mut trie = CsppTrie::new(4);

        // Slot 2 is inside root's child array (initialized to NIL_STATE = 0xFFFF_FFFF).
        // Calling zpath_slice / state_move / for_each_child on it must not read out of bounds.
        let non_node = trie.node_view(2);
        assert!(non_node.zpath_slice().is_empty());
        assert_eq!(non_node.state_move(b'a'), NIL_STATE);
        assert!(!non_node.is_final());
        let mut children = Vec::new();
        non_node.for_each_child(|ch, st| children.push((ch, st)));
        assert!(children.is_empty());

        // Out-of-bounds state must not panic or read out of bounds.
        let oob = trie.node_view(u32::MAX);
        assert!(oob.zpath_slice().is_empty());
        assert_eq!(oob.state_move(b'a'), NIL_STATE);
        assert!(!oob.is_final());

        // Insert "ab" then "abc" so the node for "ab" is replaced/freed.
        trie.insert(b"ab");
        let ab_slot = trie.node_view(INITIAL_STATE).state_move(b'a');
        assert_ne!(ab_slot, NIL_STATE);
        assert!(trie.node_view(ab_slot).is_final());

        // Adding "abc" splits/grows `ab_slot`, freeing `ab_slot` and replacing it.
        trie.insert(b"abc");
        let new_a_slot = trie.node_view(INITIAL_STATE).state_move(b'a');
        assert_ne!(new_a_slot, ab_slot);

        // The old freed slot `ab_slot` must now report non-final and no transitions.
        let freed_view = trie.node_view(ab_slot);
        assert!(!freed_view.is_final());
        assert!(freed_view.zpath_slice().is_empty());
        assert_eq!(freed_view.state_move(b'b'), NIL_STATE);
    }

    #[test]
    fn test_cspp_trie_cleared_or_truncated_mempool_lookup_is_safe() {
        let mut trie = CsppTrie::new(4);
        trie.insert(b"alpha");
        trie.insert(b"beta");
        assert!(trie.lookup(b"alpha").is_some());

        // Public `NodeView::new` on a 1-word truncated slice leaves root slot 0 in-bounds
        // for the header read but out-of-bounds for its 256-entry fast child table;
        // accessors must degrade to empty / NIL_STATE without reading out of bounds.
        let truncated_view = NodeView::new(&trie.mempool[..1], INITIAL_STATE);
        assert!(!truncated_view.is_well_formed());
        assert!(truncated_view.zpath_slice().is_empty());
        assert_eq!(truncated_view.n_children(), 0);
        assert_eq!(truncated_view.state_move(b'a'), NIL_STATE);

        // Public `NodeView::new` on an empty slice must also return an invalid view
        // without invoking out-of-bounds `get_unchecked(0)`.
        let empty_view = NodeView::new(&[], INITIAL_STATE);
        assert!(!empty_view.is_well_formed());
        assert!(empty_view.zpath_slice().is_empty());
        assert_eq!(empty_view.n_children(), 0);
        assert_eq!(empty_view.state_move(b'a'), NIL_STATE);
    }

    #[test]
    fn test_manual_trie_construction_and_lookup() {
        let mut trie = CsppTrie::new(4);
        trie.values.clear();

        // Node 1: leaf for "a" (valpos = 0 in trie.values)
        let node_a_state = trie.mempool.len() as u32;
        trie.mempool.push(PatriciaNode {
            meta: MetaInfo {
                flags: 0x10 | HAS_VAL_SLOT,
                n_zpath_len: 0,
                c_label: [0, 0],
            },
        });
        trie.mempool.push(PatriciaNode { child: 0 });
        trie.values.extend_from_slice(&10u32.to_le_bytes());

        // Node 2: leaf for "b" (val_idx = 1 -> valpos = 4 in trie.values)
        let node_b_state = trie.mempool.len() as u32;
        trie.mempool.push(PatriciaNode {
            meta: MetaInfo {
                flags: 0x10 | HAS_VAL_SLOT,
                n_zpath_len: 0,
                c_label: [0, 0],
            },
        });
        trie.mempool.push(PatriciaNode { child: 1 });
        trie.values.extend_from_slice(&20u32.to_le_bytes());

        // Node 3: leaf for "ccc" (zpath="cc", val_idx = 2 -> valpos = 8 in trie.values)
        let node_c_state = trie.mempool.len() as u32;
        trie.mempool.push(PatriciaNode {
            meta: MetaInfo {
                flags: 0x10 | HAS_VAL_SLOT,
                n_zpath_len: 2,
                c_label: [0, 0],
            },
        });
        trie.mempool.push(PatriciaNode {
            bytes: [b'c', b'c', 0, 0],
        });
        trie.mempool.push(PatriciaNode { child: 2 });
        trie.values.extend_from_slice(&30u32.to_le_bytes());

        trie.mempool[2 + b'a' as usize].child = node_a_state;
        trie.mempool[2 + b'b' as usize].child = node_b_state;
        trie.mempool[2 + b'c' as usize].child = node_c_state;

        let pos_a = trie.lookup(b"a").unwrap();
        assert_eq!(trie.get_value::<u32>(pos_a), 10);
        let pos_b = trie.lookup(b"b").unwrap();
        assert_eq!(trie.get_value::<u32>(pos_b), 20);
        let pos_c = trie.lookup(b"ccc").unwrap();
        assert_eq!(trie.get_value::<u32>(pos_c), 30);
        assert!(trie.lookup(b"c").is_none());
        assert!(trie.lookup(b"cc").is_none());
        assert!(trie.lookup(b"cccc").is_none());
        assert!(trie.lookup(b"d").is_none());

        let mut iter = CsppTrieIterator::<u32>::new(&trie);
        assert!(iter.seek_begin());
        assert_eq!(iter.word(), b"a");
        assert_eq!(iter.value(), Some(10));
        assert!(iter.incr());
        assert_eq!(iter.word(), b"b");
        assert_eq!(iter.value(), Some(20));
        assert!(iter.incr());
        assert_eq!(iter.word(), b"ccc");
        assert_eq!(iter.value(), Some(30));
        assert!(!iter.incr());
    }

    #[test]
    fn test_set_value_cannot_corrupt_mempool_and_valpos_is_stable_across_splits() {
        // Probe 1a: Overwrite root's child pointer for 'a' (slot 2 + b'a' = 99,
        // byte offset 396) via the byte-offset API, then lookup("alpha").
        // On the parent commit, `set_value` succeeded without panicking and
        // `lookup(b"alpha")` dereferenced `mempool[0x7FFF_FFF0]` via `get_unchecked`.
        {
            let mut t = CsppTrie::new(4);
            for k in [&b"alpha"[..], b"alpine", b"beta"] {
                t.insert(k);
            }
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                t.set_value::<u32>((2 + b'a' as usize) * 4, 0x7FFF_FFF0);
            }));
            assert!(t.lookup(b"alpha").is_some());
        }

        // Probe 1b: Even when byte offset (2 + b'a') * 4 = 396 is in-bounds of
        // the value arena (after >= 100 inserts), `set_value` writes only to the
        // separate value arena and never alters root's child pointer in `mempool`.
        {
            let mut t = CsppTrie::new(4);
            for k in [&b"alpha"[..], b"alpine", b"beta"] {
                t.insert(k);
            }
            for i in 0..120u32 {
                let k = format!("k{i:04}");
                t.insert(k.as_bytes());
            }
            t.set_value::<u32>((2 + b'a' as usize) * 4, 0x7FFF_FFF0);
            assert!(t.lookup(b"alpha").is_some());
        }

        // Probe 2a: Attempt to read the 'a' subtree node slot from `(2 + b'a') * 4`
        // and set its `n_zpath_len` byte to 254 via `set_value`, then look up a
        // 250-byte key starting with "alpha".
        // On the parent commit, `get_value`/`set_value` mutated the node header in
        // `mempool` without panicking, and `lookup` read past the end of `mempool`.
        {
            let mut t = CsppTrie::new(4);
            for k in [&b"alpha"[..], b"beta"] {
                t.insert(k);
            }
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let child = t.get_value::<u32>((2 + b'a' as usize) * 4) as usize;
                let mut w = t.get_value::<u32>(child * 4);
                w = (w & !0x0000_FF00) | (254 << 8);
                t.set_value::<u32>(child * 4, w);
            }));
            let long_key = b"alphaxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";
            assert_eq!(t.lookup(long_key), None);
            assert!(t.lookup(b"alpha").is_some());
        }

        // Probe 2b: Even when byte offset 259 * 4 = 1036 is in-bounds of the value arena
        // (after >= 260 inserts), `set_value(259 * 4, 0x0000_FE10)` only modifies the
        // value slot at offset 1036 and cannot corrupt any node header in `mempool`.
        {
            let mut t = CsppTrie::new(4);
            t.insert(b"a");
            for i in 0..270u32 {
                let k = format!("key_{i:04}");
                t.insert(k.as_bytes());
            }
            t.set_value::<u32>(259 * 4, 0x0000_FE10);
            assert_eq!(t.lookup(&vec![b'a'; 300]), None);
            assert!(t.lookup(b"a").is_some());
        }

        // Probe 3: `valpos` returned by `insert` remains permanently valid across
        // arbitrary subsequent inserts that split, fork, and relocate trie nodes.
        let mut trie = CsppTrie::new(4);
        let count = if cfg!(miri) { 250usize } else { 5_000usize };
        let mut recorded = Vec::with_capacity(count);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..count {
            let mut key = [0u8; 10];
            for b in &mut key {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *b = b'a' + (rng as u8 % 8);
            }
            let val = (i as u32).wrapping_mul(2654435761);
            let (_, vp) = trie.insert(&key);
            trie.set_value(vp, val);
            recorded.push((key, vp, val));
        }

        for (key, orig_vp, expected_val) in &recorded {
            let cur_vp = trie.lookup(key).expect("inserted key must be found");
            assert_eq!(
                *orig_vp, cur_vp,
                "valpos returned by insert must remain stable after subsequent node splits"
            );
            assert_eq!(trie.get_value::<u32>(*orig_vp), *expected_val);
        }
    }

    #[test]
    fn test_value_arena_4gib_scaling_and_valsize_zero_and_mem_stat() {
        // 1. When valsize == 0, insert and lookup must agree on valpos == 0.
        let mut t0 = CsppTrie::new(0);
        for k in [&b"alpha"[..], b"alpine", b"beta", b""] {
            let (is_new, vp_ins) = t0.insert(k);
            assert!(is_new);
            assert_eq!(vp_ins, 0);
            let (is_new_dup, vp_dup) = t0.insert(k);
            assert!(!is_new_dup);
            assert_eq!(vp_dup, 0);
            assert_eq!(t0.lookup(k), Some(0));
        }

        // 2. mem_get_stat must include the values arena in used_size and capacity.
        let mut t_mem = CsppTrie::new(1024);
        t_mem.insert(b"k1");
        t_mem.insert(b"k2");
        let stat = t_mem.mem_get_stat();
        assert!(
            stat.used_size >= t_mem.mempool.len() * ALIGN_SIZE + t_mem.values.len(),
            "mem_get_stat().used_size must include values.len()"
        );
        assert!(
            stat.capacity >= t_mem.mempool.capacity() * ALIGN_SIZE + t_mem.values.capacity(),
            "mem_get_stat().capacity must include values.capacity()"
        );
    }

    #[test]
    #[ignore = "allocates >4 GiB value arena (~42 s); run explicitly with --ignored"]
    fn test_value_arena_4gib_scaling_beyond_u32_max() {
        // Value arena offsets past 4 GiB must not wrap mod 2^32 when stored in
        // the node's 32-bit value slot (scaled by valsize).
        #[cfg(not(miri))]
        {
            const VALSIZE: usize = 64 * 1024 * 1024; // 64 MiB
            let mut big_trie = CsppTrie::new(VALSIZE);
            let mut vps = Vec::with_capacity(66);
            for i in 0..66u32 {
                let k = format!("key_{i:02}");
                let (is_new, vp) = big_trie.insert(k.as_bytes());
                assert!(is_new);
                assert_eq!(vp, (i as usize + 1) * VALSIZE);
                big_trie.set_value::<u64>(vp, 0xCAFE_0000_0000_0000u64 | (i as u64));
                vps.push((k, vp, i));
            }
            assert!(
                big_trie.values.len() > u32::MAX as usize,
                "values arena must exceed 4 GiB"
            );
            for (k, expected_vp, i) in &vps {
                let looked_up = big_trie.lookup(k.as_bytes()).expect("key must exist");
                assert_eq!(
                    looked_up, *expected_vp,
                    "lookup valpos wrapped at 4 GiB for key {k}"
                );
                assert_eq!(
                    big_trie.get_value_by_key::<u64>(k.as_bytes()),
                    Some(0xCAFE_0000_0000_0000u64 | (*i as u64)),
                    "value corrupted via 32-bit offset wrap for key {k}"
                );
            }
        }
    }

    #[test]
    fn test_t38_bytes_eq_short_exhaustive() {
        // Sweep every length up to MAX_ZPATH + 2 (0..=256), including mismatched lengths
        // and single-bit flips at every position (exercises scalar, SSE2, and AVX2 paths).
        let max_len = if cfg!(miri) { 130usize } else { 256usize };
        for len in 0..=max_len {
            let a: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let mut b = a.clone();
            assert!(bytes_eq_short(&a, &b), "len={len} equal failed");
            // Mismatched lengths must safely return false (rule 8.5).
            b.push(0);
            assert!(!bytes_eq_short(&a, &b), "len={len} longer b matched");
            assert!(!bytes_eq_short(&b, &a), "len={len} longer a matched");
            b.pop();
            for pos in 0..len {
                b[pos] ^= 0x01;
                assert!(
                    !bytes_eq_short(&a, &b),
                    "len={len} mismatch at pos={pos} missed"
                );
                b[pos] ^= 0x01;
            }
        }
    }
}
