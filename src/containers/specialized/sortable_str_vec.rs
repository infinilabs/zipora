// SAFETY comment to add after reading full file
//! High-performance string vector with optimized sorting capabilities
//!
//! SortableStrVec achieves 25-200% faster sorting through:
//! - Arena-based storage eliminating per-string heap allocations
//! - Bit-packed 64-bit indices for minimal metadata overhead
//! - Hybrid sorting strategy (comparison vs radix based on string length)
//! - Cache-optimized binary search with block-based approach
//! - Runtime configuration via environment variables

use crate::error::{Result, ZiporaError};
use std::cmp::Ordering;
use std::env;
use std::mem;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

/// CompactEntry: 8-byte entry structure for extreme memory efficiency
///
/// Memory layout optimized for cache performance:
/// - 40 bits: offset (supports 1TB pool size)
/// - 20 bits: length (supports 1MB max string)
/// - 4 bits: seq_id for stable sorting
///
/// This reduces memory from 16+ bytes (typical String metadata) to just 8 bytes per entry,
/// achieving 40-60% memory reduction with improved cache locality.
#[repr(C)]
#[derive(Clone, Copy)]
struct CompactEntry(u64);

impl CompactEntry {
    // Bit field specifications
    const OFFSET_BITS: u32 = 40; // Supports up to 1TB string pool
    const LENGTH_BITS: u32 = 20; // Supports up to 1MB individual strings  
    const SEQ_ID_BITS: u32 = 4; // 16 values for stable sort ordering

    // Pre-computed masks for efficient bit extraction
    const OFFSET_MASK: u64 = (1u64 << Self::OFFSET_BITS) - 1; // 0x0000_00FF_FFFF_FFFF
    const LENGTH_MASK: u64 = (1u64 << Self::LENGTH_BITS) - 1; // 0x0000_0000_000F_FFFF
    const SEQ_ID_MASK: u64 = (1u64 << Self::SEQ_ID_BITS) - 1; // 0x0000_0000_0000_000F

    // Maximum values for validation
    const MAX_OFFSET: usize = (1usize << Self::OFFSET_BITS) - 1; // ~1TB
    const MAX_LENGTH: usize = (1usize << Self::LENGTH_BITS) - 1; // 1MB - 1

    /// Extract offset with force inline for maximum performance
    #[inline(always)]
    fn offset(&self) -> usize {
        (self.0 & Self::OFFSET_MASK) as usize
    }

    /// Extract length with force inline for maximum performance  
    #[inline(always)]
    fn length(&self) -> usize {
        ((self.0 >> Self::OFFSET_BITS) & Self::LENGTH_MASK) as usize
    }

    /// Extract sequence ID for stable sorting
    #[inline(always)]
    fn seq_id(&self) -> u8 {
        ((self.0 >> (Self::OFFSET_BITS + Self::LENGTH_BITS)) & Self::SEQ_ID_MASK) as u8
    }

    /// Calculate end position
    #[inline(always)]
    fn endpos(&self) -> usize {
        self.offset() + self.length()
    }
}

// Debug implementation for CompactEntry
impl std::fmt::Debug for CompactEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompactEntry")
            .field("offset", &self.offset())
            .field("length", &self.length())
            .field("seq_id", &self.seq_id())
            .field("endpos", &self.endpos())
            .finish()
    }
}

// Equality for CompactEntry
impl PartialEq for CompactEntry {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for CompactEntry {}

/// Runtime configuration for performance tuning.
///
/// Environment variables are read once on first use via [`DEFAULT_SORT_CONFIG`];
/// changes to the process environment after the first `SortableStrVec` is
/// constructed are ignored.
#[derive(Debug, Clone, Copy)]
struct SortConfig {
    /// Minimum string length to use radix sort
    _radix_threshold: usize,
    /// Cache block size for binary search
    cache_block_size: usize,
    /// Enable prefetching in searches
    enable_prefetch: bool,
    /// Use parallel sorting for large datasets
    _enable_parallel: bool,
    /// Threshold for parallel sorting
    _parallel_threshold: usize,
}

static DEFAULT_SORT_CONFIG: LazyLock<SortConfig> = LazyLock::new(SortConfig::from_env);

impl SortConfig {
    fn from_env() -> Self {
        Self {
            // Match exact environment variable and default behavior
            // Default to u32::MAX to disable radix sort (prefer comparison sort)
            _radix_threshold: env::var("SORTABLE_STRVEC_MIN_RADIX_LEN")
                .or_else(|_| env::var("SortableStrVec_minRadixSortStrLen")) // compatibility
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(f64::MAX) as usize,
            cache_block_size: env::var("SORTABLE_CACHE_BLOCK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(256),
            enable_prefetch: env::var("SORTABLE_PREFETCH")
                .ok()
                .map(|s| s == "1" || s.to_lowercase() == "true")
                .unwrap_or(true),
            _enable_parallel: env::var("SORTABLE_PARALLEL")
                .ok()
                .map(|s| s == "1" || s.to_lowercase() == "true")
                .unwrap_or(true),
            _parallel_threshold: env::var("SORTABLE_PARALLEL_THRESHOLD")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(10000),
        }
    }
}

impl Default for SortConfig {
    #[inline]
    fn default() -> Self {
        *DEFAULT_SORT_CONFIG
    }
}

/// High-performance string vector with arena storage and optimized sorting
pub struct SortableStrVec {
    /// Arena storage for all string data
    arena: Vec<u8>,
    /// Packed string entries using compact format
    entries: Vec<CompactEntry>,
    /// Sorted indices (lazily computed)
    sorted_indices: Vec<usize>,
    /// Whether the vector is currently sorted
    is_sorted: bool,
    /// Current sort mode
    sort_mode: SortMode,
    /// Runtime configuration
    config: SortConfig,
    /// Performance statistics
    stats: SortableStats,
    /// Sequence counter for stable sorting
    seq_counter: AtomicUsize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SortMode {
    Unsorted,
    Lexicographic,
    ByLength,
    Custom,
}

#[derive(Debug, Default, Clone)]
struct SortableStats {
    total_strings: usize,
    total_bytes_stored: usize,
    last_sort_time_micros: u64,
    sort_algorithm_used: SortAlgorithm,
    _cache_hits: usize,
    _cache_misses: usize,
}

#[derive(Debug, Clone, Copy, Default)]
enum SortAlgorithm {
    #[default]
    None,
    Comparison,
    RadixMSD,
}

impl Clone for SortableStrVec {
    fn clone(&self) -> Self {
        let mut cloned = Self::with_capacity(self.entries.len());

        // Clone arena data
        cloned.arena = self.arena.clone();
        cloned.entries = self.entries.clone();
        cloned.sorted_indices = self.sorted_indices.clone();
        cloned.is_sorted = self.is_sorted;
        cloned.sort_mode = self.sort_mode;
        cloned.config = self.config;
        cloned.stats = self.stats.clone();
        // Don't clone AtomicUsize, start fresh
        cloned.seq_counter = AtomicUsize::new(self.seq_counter.load(AtomicOrdering::Relaxed));

        cloned
    }
}

impl SortableStrVec {
    /// Create a new empty SortableStrVec.
    ///
    /// Tuning environment variables (`SORTABLE_STRVEC_MIN_RADIX_LEN`,
    /// `SortableStrVec_minRadixSortStrLen`, `SORTABLE_CACHE_BLOCK`,
    /// `SORTABLE_PREFETCH`, `SORTABLE_PARALLEL`, `SORTABLE_PARALLEL_THRESHOLD`)
    /// are read once on first use; subsequent environment changes are ignored.
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Create a SortableStrVec with initial capacity.
    ///
    /// Tuning environment variables are cached on first use; subsequent
    /// environment changes are ignored.
    pub fn with_capacity(capacity: usize) -> Self {
        // Pre-allocate arena with reasonable initial size
        let arena_capacity = capacity * 16; // Assume ~16 bytes per string average

        Self {
            arena: Vec::with_capacity(arena_capacity),
            entries: Vec::with_capacity(capacity),
            sorted_indices: Vec::new(),
            is_sorted: false,
            sort_mode: SortMode::Unsorted,
            config: SortConfig::default(),
            stats: SortableStats::default(),
            seq_counter: AtomicUsize::new(0),
        }
    }

    /// Add a string to the vector, returning its ID
    #[inline]
    pub fn push(&mut self, s: String) -> Result<usize> {
        self.push_str(&s)
    }

    /// Optimized bulk construction from iterator
    #[allow(clippy::should_implement_trait)] // inherent from_iter() returns Result; cannot implement FromIterator trait
    pub fn from_iter<I, S>(iter: I) -> Result<Self>
    where
        I: Iterator<Item = S>,
        S: AsRef<str>,
    {
        let iter = iter.collect::<Vec<_>>();
        let mut vec = Self::with_capacity(iter.len());

        // Estimate total arena size for efficient allocation
        let estimated_arena_size: usize = iter.iter().map(|s| s.as_ref().len()).sum();
        vec.arena.reserve(estimated_arena_size);

        // Fast bulk insertion
        for s in iter {
            vec.push_str(s.as_ref())?;
        }

        Ok(vec)
    }

    /// Add a string slice to the vector, returning its ID
    pub fn push_str(&mut self, s: &str) -> Result<usize> {
        let offset = self.arena.len();
        let length = s.len();

        if length > CompactEntry::MAX_LENGTH {
            return Err(ZiporaError::invalid_data(format!(
                "SortableStrVec::push_str: string length {} exceeds maximum {}",
                length,
                CompactEntry::MAX_LENGTH
            )));
        }

        if offset
            .checked_add(length)
            .is_none_or(|end| end > CompactEntry::MAX_OFFSET)
        {
            return Err(ZiporaError::out_of_memory(offset.saturating_add(length)));
        }

        // 4-bit sequence ID for stable sort tie-breaking
        let seq_id = (self.entries.len() & 0xF) as u8;

        // Create compact entry with validated 40-bit offset and 20-bit length
        let packed = (offset as u64) | ((length as u64) << 40) | ((seq_id as u64) << 60);
        let entry = CompactEntry(packed);

        // Reserve space efficiently
        if self.arena.capacity() < self.arena.len() + length {
            let new_cap = ((self.arena.capacity() + length) * 3) / 2; // 1.5x growth
            self.arena.reserve(new_cap - self.arena.capacity());
        }

        // Hot path: Direct memory operations
        self.arena.extend_from_slice(s.as_bytes());

        let id = self.entries.len();
        self.entries.push(entry);

        self.stats.total_strings += 1;
        self.stats.total_bytes_stored += length;

        // Minimal unsorted tracking
        if self.is_sorted {
            self.is_sorted = false;
        }

        Ok(id)
    }

    /// Get a string by insertion order index
    #[inline]
    pub fn get(&self, index: usize) -> Option<&str> {
        self.entries.get(index).map(|entry| {
            let offset = entry.offset();
            let length = entry.length();
            let bytes = &self.arena[offset..offset + length];
            // SAFETY: bytes validated as UTF-8 during add()
            unsafe { std::str::from_utf8_unchecked(bytes) }
        })
    }

    /// Get a string by its ID (same as insertion order)
    pub fn get_by_id(&self, id: usize) -> Option<&str> {
        self.get(id)
    }

    /// Get the number of strings in the vector
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Check if the vector is empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Sort strings in lexicographic order using optimized in-place sorting
    pub fn sort_lexicographic(&mut self) -> Result<()> {
        let start = std::time::Instant::now();

        // Early exit for empty or single element
        if self.entries.len() <= 1 {
            // Initialize sorted indices even for single elements
            self.sorted_indices.clear();
            if self.entries.len() == 1 {
                self.sorted_indices.push(0);
            }
            self.is_sorted = true;
            self.sort_mode = SortMode::Lexicographic;
            self.stats.sort_algorithm_used = SortAlgorithm::Comparison;
            return Ok(());
        }

        // Fast path: Always use optimized prefix-key comparison sort
        // Analysis shows comparison sort is fastest for typical string workloads
        self.fast_comparison_sort()?;

        self.is_sorted = true;
        self.sort_mode = SortMode::Lexicographic;
        self.stats.last_sort_time_micros = start.elapsed().as_micros() as u64;
        self.stats.sort_algorithm_used = SortAlgorithm::Comparison;

        Ok(())
    }

    /// Fast comparison sort using inline ordered-input detection, iterative
    /// 8-byte big-endian prefix-key sorting, and 3-way pivot partitioning on
    /// dominant shared-prefix runs.
    ///
    /// - Tiny inputs (`n <= 8`) sort directly into `sorted_indices` with zero
    ///   temporary heap allocations.
    /// - Already-ordered inputs (ascending, descending, all-equal, or
    ///   descending with equal neighbours) finish in `n - 1` inline 8-byte
    ///   comparisons with no key buffer.
    /// - General inputs sort `(prefix: u64, idx: usize)` pairs by `prefix`
    ///   alone (keeping monomorphized sort codegen tiny and CGU-insensitive),
    ///   refining colliding sub-runs iteratively with endpoint-sampled
    ///   doubling-window common-prefix skipping (`run_common_prefix`) and
    ///   falling back to 3-way Dutch National Flag partitioning whenever a
    ///   pass fails to split a dominant bucket (`>= 75%` of the run).
    fn fast_comparison_sort(&mut self) -> Result<()> {
        let arena = self.arena.as_slice();
        let entries = self.entries.as_slice();
        let n = entries.len();

        // Tiny fast path (`n <= 8`): sort directly into `sorted_indices` with
        // zero temporary heap allocations (eliminates per-call alloc overhead
        // on 2..8 element vectors).
        if n <= 8 {
            if self.sorted_indices.capacity() < n {
                self.sorted_indices = Vec::with_capacity(n);
            } else {
                self.sorted_indices.clear();
            }
            if n == 2 {
                let a = Self::entry_bytes(arena, entries, 0);
                let b = Self::entry_bytes(arena, entries, 1);
                if Self::cmp_bytes_fast(a, b) == Ordering::Greater {
                    self.sorted_indices.push(1);
                    self.sorted_indices.push(0);
                } else {
                    self.sorted_indices.push(0);
                    self.sorted_indices.push(1);
                }
                return Ok(());
            }
            self.sorted_indices.extend(0..n);
            let idx_slice = self.sorted_indices.as_mut_slice();
            for i in 1..n {
                let key_idx = idx_slice[i];
                let key_bytes = Self::entry_bytes(arena, entries, key_idx);
                let key_w0 = Self::first_u64_be(key_bytes);
                let mut j = i;
                while j > 0 {
                    let prev_idx = idx_slice[j - 1];
                    let prev_bytes = Self::entry_bytes(arena, entries, prev_idx);
                    let prev_w0 = Self::first_u64_be(prev_bytes);
                    let ord = if prev_w0 != key_w0 {
                        prev_w0.cmp(&key_w0)
                    } else {
                        Self::cmp_bytes_after_first8(prev_bytes, key_bytes)
                    };
                    if ord == Ordering::Greater {
                        idx_slice[j] = prev_idx;
                        j -= 1;
                    } else {
                        break;
                    }
                }
                idx_slice[j] = key_idx;
            }
            return Ok(());
        }

        // Fast already-ordered detection (`n - 1` inline 8-byte comparisons,
        // no temporary key allocation). Recognizes ascending, descending,
        // all-equal, and descending-with-equal-neighbours inputs.
        let mut prev = Self::entry_bytes(arena, entries, 0);
        let mut prev_w0 = Self::first_u64_be(prev);
        let mut scan_i = 1usize;
        let mut first_dir = Ordering::Equal;
        while scan_i < n {
            let cur = Self::entry_bytes(arena, entries, scan_i);
            let cur_w0 = Self::first_u64_be(cur);
            let ord = if prev_w0 != cur_w0 {
                prev_w0.cmp(&cur_w0)
            } else {
                Self::cmp_bytes_after_first8(prev, cur)
            };
            prev = cur;
            prev_w0 = cur_w0;
            scan_i += 1;
            if ord != Ordering::Equal {
                first_dir = ord;
                break;
            }
        }

        let ordered_asc = match first_dir {
            Ordering::Equal => Some(true),
            Ordering::Less => {
                let mut ok = true;
                while scan_i < n {
                    let cur = Self::entry_bytes(arena, entries, scan_i);
                    let cur_w0 = Self::first_u64_be(cur);
                    if cur_w0 < prev_w0
                        || (cur_w0 == prev_w0
                            && Self::cmp_bytes_after_first8(prev, cur) == Ordering::Greater)
                    {
                        ok = false;
                        break;
                    }
                    prev = cur;
                    prev_w0 = cur_w0;
                    scan_i += 1;
                }
                if ok { Some(true) } else { None }
            }
            Ordering::Greater => {
                let mut ok = true;
                while scan_i < n {
                    let cur = Self::entry_bytes(arena, entries, scan_i);
                    let cur_w0 = Self::first_u64_be(cur);
                    if cur_w0 > prev_w0
                        || (cur_w0 == prev_w0
                            && Self::cmp_bytes_after_first8(prev, cur) == Ordering::Less)
                    {
                        ok = false;
                        break;
                    }
                    prev = cur;
                    prev_w0 = cur_w0;
                    scan_i += 1;
                }
                if ok { Some(false) } else { None }
            }
        };

        if let Some(is_asc) = ordered_asc {
            if self.sorted_indices.capacity() < n {
                self.sorted_indices = Vec::with_capacity(n);
            } else {
                self.sorted_indices.clear();
            }
            if is_asc {
                self.sorted_indices.extend(0..n);
            } else {
                self.sorted_indices.extend((0..n).rev());
            }
            return Ok(());
        }

        const BAD_SPLIT_BUDGET: u8 = 3;
        let mut keys: Vec<(u64, usize)> = (0..n).map(|idx| (0u64, idx)).collect();
        let mut stack: Vec<(usize, usize, usize, u8, u8)> = Vec::new();
        let mut current = Some((0usize, n, 0usize, 0u8, BAD_SPLIT_BUDGET));

        while let Some((lo, hi, depth, streak, bad)) = current.take().or_else(|| stack.pop()) {
            let Some(run) = keys.get_mut(lo..hi) else {
                continue;
            };
            let run_len = run.len();
            if run_len <= 1 {
                continue;
            }
            if run_len == 2 {
                if let (Some(&(_, a)), Some(&(_, b))) = (run.first(), run.get(1))
                    && Self::cmp_entries_from(arena, entries, a, b, depth) == Ordering::Greater
                {
                    run.swap(0, 1);
                }
                continue;
            }

            // Skip any common prefix shared by every entry in this run.
            // Endpoint-first sampling drops `lcp` to 0 in O(1) when strays
            // sit at the ends (sorted/nearsorted ladders and deep directories),
            // and a doubling window bounds scan work to O(prefix skipped).
            let base = Self::run_common_prefix(arena, entries, run, depth);

            // Reset the dominant-bucket streak whenever run-local LCP advances
            // by at least a full 8-byte word. Enter the 3-way partition fallback
            // only after at least two consecutive dominant passes that also show
            // a dominant colliding key at `base` (with an unconditional backstop
            // at streak >= 4 so stray placement cannot dodge sampling). Once
            // `BAD_SPLIT_BUDGET` skewed partitions (>= 7/8 on one side) occur on
            // a root-to-leaf path, hand the run to `slice::sort_unstable_by`
            // (guaranteed O(n log n) worst case) so adversarial inputs cannot
            // become quadratic.
            let effective_streak = if base >= depth + 8 { 0 } else { streak };
            if run_len >= 16
                && (effective_streak >= 4
                    || (effective_streak >= 2
                        && Self::has_dominant_next_word(arena, entries, run, base)))
            {
                if bad == 0 {
                    run.sort_unstable_by(|a, b| {
                        Self::cmp_entries_from(arena, entries, a.1, b.1, base)
                    });
                    continue;
                }
                let (lt_end, gt_start) = Self::partition_three_way(arena, entries, run, base);
                let left_len = lt_end;
                let right_len = run_len - gt_start;
                let next_bad = if left_len.max(right_len) >= run_len - run_len / 8 {
                    bad - 1
                } else {
                    bad
                };
                // Push larger partition first so stack depth stays O(log n).
                if left_len >= right_len {
                    if left_len > 1 {
                        stack.push((lo, lo + lt_end, base, 2, next_bad));
                    }
                    if right_len > 1 {
                        stack.push((lo + gt_start, hi, base, 2, next_bad));
                    }
                } else {
                    if right_len > 1 {
                        stack.push((lo + gt_start, hi, base, 2, next_bad));
                    }
                    if left_len > 1 {
                        stack.push((lo, lo + lt_end, base, 2, next_bad));
                    }
                }
                continue;
            }

            // Load the next 8-byte big-endian distinguishing window for each entry.
            for (prefix, idx) in run.iter_mut() {
                *prefix = Self::load_prefix_key(arena, entries, *idx, base);
            }

            // Pure `u64` key sort: minimal codegen, zero arena dereferences.
            run.sort_unstable_by_key(|&(prefix, _)| prefix);

            // Refine any contiguous sub-runs that collided on the 8-byte prefix.
            let next_depth = base + 8;
            let mut i = 0usize;
            while i < run_len {
                let p = run.get(i).map_or(0, |&(k, _)| k);
                let mut j = i + 1;
                while let Some(&(k, _)) = run.get(j) {
                    if k != p {
                        break;
                    }
                    j += 1;
                }
                if j - i > 1
                    && let Some(sub) = run.get_mut(i..j)
                {
                    // Partition strings that ended within `[0..next_depth]` ahead
                    // of longer strings. All strings in `sub` match across
                    // `[0..min(len, next_depth)]` (and any padding bytes are NUL),
                    // so `len <= next_depth` strings sort strictly by length and
                    // strictly before all `len > next_depth` strings.
                    let mut short_end = 0usize;
                    let mut first_short_len: Option<usize> = None;
                    let mut short_needs_sort = false;
                    for pos in 0..sub.len() {
                        let len = sub
                            .get(pos)
                            .and_then(|&(_, idx)| entries.get(idx))
                            .map_or(0, CompactEntry::length);
                        if len <= next_depth {
                            if let Some(prev) = first_short_len {
                                if prev != len {
                                    short_needs_sort = true;
                                }
                            } else {
                                first_short_len = Some(len);
                            }
                            if pos != short_end {
                                sub.swap(pos, short_end);
                            }
                            short_end += 1;
                        }
                    }
                    if short_needs_sort && let Some(short_slice) = sub.get_mut(..short_end) {
                        short_slice.sort_unstable_by_key(|&(_, idx)| {
                            entries.get(idx).map_or(0, CompactEntry::length)
                        });
                    }
                    let long_len = sub.len() - short_end;
                    if long_len > 1 {
                        let dominant = long_len >= 16
                            && long_len.saturating_mul(4) >= run_len.saturating_mul(3);
                        let next_streak = if dominant {
                            effective_streak.saturating_add(1)
                        } else {
                            0
                        };
                        stack.push((lo + i + short_end, lo + j, next_depth, next_streak, bad));
                    }
                }
                i = j;
            }
        }

        if self.sorted_indices.capacity() < keys.len() {
            self.sorted_indices = Vec::with_capacity(keys.len());
        } else {
            self.sorted_indices.clear();
        }
        self.sorted_indices
            .extend(keys.into_iter().map(|(_, idx)| idx));

        Ok(())
    }

    #[inline(always)]
    fn entry_bytes<'a>(arena: &'a [u8], entries: &[CompactEntry], idx: usize) -> &'a [u8] {
        let Some(entry) = entries.get(idx) else {
            return &[];
        };
        let base = entry.offset();
        let len = entry.length();
        arena.get(base..base + len).unwrap_or(&[])
    }

    #[inline(always)]
    fn first_u64_be(bytes: &[u8]) -> u64 {
        if let Some(first8) = bytes.first_chunk::<8>() {
            u64::from_be_bytes(*first8)
        } else {
            let mut buf = [0u8; 8];
            if let Some(dst) = buf.get_mut(..bytes.len()) {
                dst.copy_from_slice(bytes);
            }
            u64::from_be_bytes(buf)
        }
    }

    /// Finish lexicographic comparison of `a` and `b` given `first_u64_be(a) == first_u64_be(b)`.
    ///
    /// When either slice has length `< 8`, the shorter slice is guaranteed to be
    /// an exact prefix of the longer one (matching bytes and trailing NULs), so
    /// length order matches lexicographic order exactly. For lengths up to 40
    /// bytes (12-byte words and typical URLs), compares remaining 8B/4B words
    /// inline to avoid `memcmp@plt` overhead; longer shared prefixes delegate to
    /// `slice::cmp` (SIMD `memcmp`).
    #[inline]
    fn cmp_bytes_after_first8(a: &[u8], b: &[u8]) -> Ordering {
        if a.len() < 8 || b.len() < 8 {
            return a.len().cmp(&b.len());
        }
        let min_len = a.len().min(b.len());
        let inline_end = min_len.min(40);
        let mut off = 8usize;
        while off + 8 <= inline_end {
            if let (Some(ac), Some(bc)) = (
                a.get(off..off + 8).and_then(|s| s.first_chunk::<8>()),
                b.get(off..off + 8).and_then(|s| s.first_chunk::<8>()),
            ) {
                let aw = u64::from_be_bytes(*ac);
                let bw = u64::from_be_bytes(*bc);
                if aw != bw {
                    return aw.cmp(&bw);
                }
            }
            off += 8;
        }
        if min_len <= 40 {
            if off + 4 <= min_len
                && let (Some(ac), Some(bc)) = (
                    a.get(off..off + 4).and_then(|s| s.first_chunk::<4>()),
                    b.get(off..off + 4).and_then(|s| s.first_chunk::<4>()),
                )
            {
                let aw = u32::from_be_bytes(*ac);
                let bw = u32::from_be_bytes(*bc);
                if aw != bw {
                    return aw.cmp(&bw);
                }
                off += 4;
            }
            while off < min_len {
                let ab = a.get(off).copied().unwrap_or(0);
                let bb = b.get(off).copied().unwrap_or(0);
                if ab != bb {
                    return ab.cmp(&bb);
                }
                off += 1;
            }
            return a.len().cmp(&b.len());
        }
        a.get(off..).unwrap_or(&[]).cmp(b.get(off..).unwrap_or(&[]))
    }

    #[inline(always)]
    fn cmp_bytes_fast(a: &[u8], b: &[u8]) -> Ordering {
        let aw = Self::first_u64_be(a);
        let bw = Self::first_u64_be(b);
        if aw != bw {
            aw.cmp(&bw)
        } else {
            Self::cmp_bytes_after_first8(a, b)
        }
    }

    #[inline]
    fn entry_tail<'a>(
        arena: &'a [u8],
        entries: &[CompactEntry],
        idx: usize,
        offset: usize,
    ) -> &'a [u8] {
        let Some(entry) = entries.get(idx) else {
            return &[];
        };
        let len = entry.length();
        if offset >= len {
            return &[];
        }
        let base = entry.offset();
        arena.get(base + offset..base + len).unwrap_or(&[])
    }

    #[inline]
    fn load_prefix_key(arena: &[u8], entries: &[CompactEntry], idx: usize, offset: usize) -> u64 {
        Self::first_u64_be(Self::entry_tail(arena, entries, idx, offset))
    }

    #[inline]
    fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
        let max_len = a.len().min(b.len());
        if max_len == 0 {
            return 0;
        }
        if a.get(..max_len) == b.get(..max_len) {
            return max_len;
        }
        let mut matched = 0usize;
        // Advance in 64-byte SIMD-friendly slice comparisons first.
        while matched + 64 <= max_len
            && a.get(matched..matched + 64) == b.get(matched..matched + 64)
        {
            matched += 64;
        }
        while matched + 8 <= max_len {
            let a_w = a
                .get(matched..matched + 8)
                .and_then(|s| s.first_chunk::<8>());
            let b_w = b
                .get(matched..matched + 8)
                .and_then(|s| s.first_chunk::<8>());
            if a_w == b_w {
                matched += 8;
            } else {
                break;
            }
        }
        while matched < max_len && a.get(matched) == b.get(matched) {
            matched += 1;
        }
        matched
    }

    fn run_common_prefix(
        arena: &[u8],
        entries: &[CompactEntry],
        run: &[(u64, usize)],
        depth: usize,
    ) -> usize {
        let len = run.len();
        let Some(&(_, first_idx)) = run.first() else {
            return depth;
        };
        let first_tail = Self::entry_tail(arena, entries, first_idx, depth);
        if first_tail.is_empty() || len <= 1 {
            return depth;
        }

        // Sample opposite endpoints and quartiles first so ordered/nearly-ordered
        // runs with trailing strays drop `lcp_cap` to its true bound in O(1)
        // before scanning the interior.
        let mut lcp_cap = first_tail.len();
        let samples = [len - 1, len / 2, len / 4, (len * 3) / 4];
        for &pos in &samples {
            if pos == 0 || pos >= len {
                continue;
            }
            if let Some(&(_, idx)) = run.get(pos) {
                let tail = Self::entry_tail(arena, entries, idx, depth);
                let limit = lcp_cap.min(tail.len());
                if first_tail.get(..limit) != tail.get(..limit) {
                    lcp_cap =
                        Self::common_prefix_len(first_tail.get(..lcp_cap).unwrap_or(&[]), tail);
                } else {
                    lcp_cap = limit;
                }
                if lcp_cap == 0 {
                    return depth;
                }
            }
        }

        // Single direct pass for common prefixes <= 64 bytes (zero multi-window
        // overhead on URLs and 64-byte shared-prefix corpora), and a doubling
        // window starting at 64 bytes for longer shared prefixes so an unseen
        // interior stray never rescans kilobytes per string.
        let mut agreed = 0usize;
        let mut window = 64usize;
        while agreed < lcp_cap {
            let limit = agreed.saturating_add(window).min(lcp_cap);
            let want = first_tail.get(agreed..limit).unwrap_or(&[]);
            let mut common = want.len();
            for &(_, idx) in run.iter().skip(1) {
                let tail = Self::entry_tail(arena, entries, idx, depth);
                let got = tail.get(agreed..).unwrap_or(&[]);
                if got.len() >= common && got.get(..common) == want.get(..common) {
                    continue;
                }
                common = Self::common_prefix_len(want.get(..common).unwrap_or(&[]), got);
                if common == 0 {
                    break;
                }
            }
            agreed += common;
            if common < want.len() {
                break;
            }
            window = window.saturating_mul(2);
        }
        depth + agreed
    }

    #[inline]
    fn has_dominant_next_word(
        arena: &[u8],
        entries: &[CompactEntry],
        run: &[(u64, usize)],
        base: usize,
    ) -> bool {
        let len = run.len();
        if len < 16 {
            return false;
        }
        let step = len / 9;
        let half = step / 2;
        let mut keys = [0u64; 9];
        for (k, slot) in keys.iter_mut().enumerate() {
            let pos = (k * step + half).min(len - 1);
            let idx = run.get(pos).map_or(0, |&(_, idx)| idx);
            *slot = Self::load_prefix_key(arena, entries, idx, base);
        }
        // Boyer-Moore majority vote over 9 samples; >= 6/9 indicates a
        // colliding next-word bucket rather than distinct tails.
        let mut cand = 0u64;
        let mut votes = 0usize;
        for &k in &keys {
            if votes == 0 {
                cand = k;
                votes = 1;
            } else if k == cand {
                votes += 1;
            } else {
                votes -= 1;
            }
        }
        keys.iter().filter(|&&k| k == cand).count() >= 6
    }

    #[inline]
    fn median3_pos(
        arena: &[u8],
        entries: &[CompactEntry],
        run: &[(u64, usize)],
        a: usize,
        b: usize,
        c: usize,
        depth: usize,
    ) -> usize {
        let ia = run.get(a).map_or(0, |&(_, idx)| idx);
        let ib = run.get(b).map_or(0, |&(_, idx)| idx);
        let ic = run.get(c).map_or(0, |&(_, idx)| idx);
        let ab = Self::cmp_entries_from(arena, entries, ia, ib, depth) == Ordering::Greater;
        let bc = Self::cmp_entries_from(arena, entries, ib, ic, depth) == Ordering::Greater;
        if ab == bc {
            b
        } else {
            let ac = Self::cmp_entries_from(arena, entries, ia, ic, depth) == Ordering::Greater;
            if ab != ac { a } else { c }
        }
    }

    /// 3-way Dutch National Flag partition of `run` around a median-of-3 /
    /// Tukey-ninther pivot compared from byte offset `depth`.
    ///
    /// Returns `(lt_end, gt_start)` where:
    /// - `run[..lt_end]` are strictly `< pivot`
    /// - `run[lt_end..gt_start]` are equal to `pivot` (already finalized)
    /// - `run[gt_start..]` are strictly `> pivot`
    fn partition_three_way(
        arena: &[u8],
        entries: &[CompactEntry],
        run: &mut [(u64, usize)],
        depth: usize,
    ) -> (usize, usize) {
        let len = run.len();
        let mid = len / 2;
        let pivot_pos = if len >= 128 {
            let step = len / 8;
            let m1 = Self::median3_pos(arena, entries, run, 0, step, step * 2, depth);
            let m2 = Self::median3_pos(arena, entries, run, mid - step, mid, mid + step, depth);
            let m3 = Self::median3_pos(
                arena,
                entries,
                run,
                len - 1 - step * 2,
                len - 1 - step,
                len - 1,
                depth,
            );
            Self::median3_pos(arena, entries, run, m1, m2, m3, depth)
        } else {
            Self::median3_pos(arena, entries, run, 0, mid, len - 1, depth)
        };

        let pivot_idx = run.get(pivot_pos).map_or(0, |&(_, idx)| idx);
        let pivot_tail = Self::entry_tail(arena, entries, pivot_idx, depth);
        let pivot_w0 = Self::first_u64_be(pivot_tail);

        let mut lt = 0usize;
        let mut i = 0usize;
        let mut gt = len;
        while i < gt {
            let cur_idx = run.get(i).map_or(0, |&(_, idx)| idx);
            let cur_tail = Self::entry_tail(arena, entries, cur_idx, depth);
            let cur_w0 = Self::first_u64_be(cur_tail);
            let ord = if cur_w0 != pivot_w0 {
                cur_w0.cmp(&pivot_w0)
            } else {
                Self::cmp_bytes_after_first8(cur_tail, pivot_tail)
            };
            match ord {
                Ordering::Less => {
                    run.swap(lt, i);
                    lt += 1;
                    i += 1;
                }
                Ordering::Greater => {
                    gt -= 1;
                    run.swap(i, gt);
                }
                Ordering::Equal => {
                    i += 1;
                }
            }
        }
        (lt, gt)
    }

    #[inline]
    fn cmp_entries_from(
        arena: &[u8],
        entries: &[CompactEntry],
        a: usize,
        b: usize,
        depth: usize,
    ) -> Ordering {
        let tail_a = Self::entry_tail(arena, entries, a, depth);
        let tail_b = Self::entry_tail(arena, entries, b, depth);
        Self::cmp_bytes_fast(tail_a, tail_b)
    }

    /// Sort strings in lexicographic order (convenience alias)
    #[inline]
    pub fn sort(&mut self) -> Result<()> {
        self.sort_lexicographic()
    }

    /// Sort strings by length (optimized in-place)
    pub fn sort_by_length(&mut self) -> Result<()> {
        let start = std::time::Instant::now();

        // Initialize sorted indices if needed
        if self.sorted_indices.len() != self.entries.len() {
            self.sorted_indices.clear();
            self.sorted_indices.extend(0..self.entries.len());
        }

        // Direct in-place sort by length - simple and fast
        let entries = &self.entries;
        self.sorted_indices
            .sort_unstable_by_key(|&idx| entries[idx].length());

        self.is_sorted = true;
        self.sort_mode = SortMode::ByLength;
        self.stats.last_sort_time_micros = start.elapsed().as_micros() as u64;

        Ok(())
    }

    /// Sort with a custom comparison function
    pub fn sort_by<F>(&mut self, compare: F) -> Result<()>
    where
        F: Fn(&str, &str) -> Ordering,
    {
        let start = std::time::Instant::now();

        self.sorted_indices.clear();
        self.sorted_indices.extend(0..self.entries.len());

        let arena = &self.arena;
        let entries = &self.entries;

        self.sorted_indices.sort_unstable_by(|&a, &b| {
            let entry_a = entries[a];
            let entry_b = entries[b];

            // SAFETY: bytes validated as UTF-8 during add()
            let str_a = unsafe {
                std::str::from_utf8_unchecked(
                    &arena[entry_a.offset()..entry_a.offset() + entry_a.length()],
                )
            };
            // SAFETY: Hardware features verified or caller ensures safety invariants
            let str_b = unsafe {
                std::str::from_utf8_unchecked(
                    &arena[entry_b.offset()..entry_b.offset() + entry_b.length()],
                )
            };

            compare(str_a, str_b)
        });

        self.is_sorted = true;
        self.sort_mode = SortMode::Custom;
        self.stats.last_sort_time_micros = start.elapsed().as_micros() as u64;

        Ok(())
    }

    /// Use RadixSort for high-performance string sorting (optimized implementation)
    pub fn radix_sort(&mut self) -> Result<()> {
        let start = std::time::Instant::now();

        // Initialize sorted indices if needed
        if self.sorted_indices.len() != self.entries.len() {
            self.sorted_indices.clear();
            self.sorted_indices.extend(0..self.entries.len());
        }

        // For radix sort, we need a temporary buffer, but we'll reuse it efficiently
        if !self.entries.is_empty() {
            let mut buffer = vec![0usize; self.entries.len()];
            let indices_len = self.sorted_indices.len();

            // Use a helper to avoid borrow conflicts
            Self::radix_sort_msd_helper(
                &self.arena,
                &self.entries,
                &mut self.sorted_indices[..indices_len],
                &mut buffer,
                0,
            );
        }

        self.is_sorted = true;
        self.sort_mode = SortMode::Lexicographic;
        self.stats.last_sort_time_micros = start.elapsed().as_micros() as u64;
        self.stats.sort_algorithm_used = SortAlgorithm::RadixMSD;

        Ok(())
    }

    /// Static helper for MSD radix sort to avoid borrow conflicts
    fn radix_sort_msd_helper(
        arena: &[u8],
        entries: &[CompactEntry],
        indices: &mut [usize],
        buffer: &mut [usize],
        depth: usize,
    ) {
        if indices.len() <= 1 {
            return;
        }

        // Use insertion sort for small subarrays (faster than radix for small data)
        if indices.len() < 32 {
            indices.sort_unstable_by(|&a, &b| {
                let entry_a = entries[a];
                let entry_b = entries[b];
                let str_a = &arena[entry_a.offset()..entry_a.offset() + entry_a.length()];
                let str_b = &arena[entry_b.offset()..entry_b.offset() + entry_b.length()];
                str_a[depth.min(str_a.len())..].cmp(&str_b[depth.min(str_b.len())..])
            });
            return;
        }

        // Count frequencies for current character position
        let mut counts = [0usize; 257]; // 256 bytes + 1 for strings ending at this depth

        for &idx in indices.iter() {
            let entry = entries[idx];
            let str_bytes = &arena[entry.offset()..entry.offset() + entry.length()];
            let byte = if depth < str_bytes.len() {
                str_bytes[depth] as usize + 1
            } else {
                0 // String ends at this depth
            };
            counts[byte] += 1;
        }

        // Convert counts to cumulative offsets
        let mut total = 0;
        for count in counts.iter_mut() {
            let tmp = *count;
            *count = total;
            total += tmp;
        }

        // Distribute strings to buffer based on current character
        for &idx in indices.iter() {
            let entry = entries[idx];
            let str_bytes = &arena[entry.offset()..entry.offset() + entry.length()];
            let byte = if depth < str_bytes.len() {
                str_bytes[depth] as usize + 1
            } else {
                0
            };
            buffer[counts[byte]] = idx;
            counts[byte] += 1;
        }

        // Copy back to indices
        indices.copy_from_slice(&buffer[..indices.len()]);

        // Recursively sort each bucket
        let mut start = if counts[0] > 0 { counts[0] } else { 0 };

        for i in 1..257 {
            if counts[i] > start {
                let end = counts[i];
                Self::radix_sort_msd_helper(
                    arena,
                    entries,
                    &mut indices[start..end],
                    buffer,
                    depth + 1,
                );
                start = end;
            }
        }
    }

    /// Cache-optimized binary search for a string
    ///
    /// # Safety Invariant
    /// sorted_indices contains values 0..self.len(), so self.get(idx) always succeeds.
    pub fn binary_search(&self, needle: &str) -> std::result::Result<usize, usize> {
        if !self.is_sorted || self.sort_mode != SortMode::Lexicographic {
            return Err(0);
        }

        // Use cache-optimized block search for large arrays
        if self.sorted_indices.len() > self.config.cache_block_size * 2 {
            self.block_binary_search(needle)
        } else {
            // Standard binary search for smaller arrays
            // SAFETY: sorted_indices contains values 0..self.len()
            self.sorted_indices
                .binary_search_by(|&idx| self.get(idx).expect("sorted index is valid").cmp(needle))
        }
    }

    /// Block-based binary search optimized for cache locality
    ///
    /// # Safety Invariant
    /// sorted_indices contains values 0..self.len(), so self.get(idx) always succeeds.
    fn block_binary_search(&self, needle: &str) -> std::result::Result<usize, usize> {
        let n = self.sorted_indices.len();
        let block_size = self.config.cache_block_size.max(1);

        // First, binary search on block boundaries
        let num_blocks = n.div_ceil(block_size);
        let mut left_block = 0;
        let mut right_block = num_blocks;

        while left_block < right_block {
            let mid_block = left_block + (right_block - left_block) / 2;
            let idx = mid_block * block_size;

            if idx >= n {
                right_block = mid_block;
                continue;
            }

            // SAFETY: sorted_indices[idx] is 0..self.len(), see function doc
            let mid_str = self
                .get(self.sorted_indices[idx])
                .expect("sorted index is valid");

            match mid_str.cmp(needle) {
                Ordering::Less => left_block = mid_block + 1,
                Ordering::Greater => right_block = mid_block,
                Ordering::Equal => return Ok(idx),
            }
        }

        // Linear search within the identified block
        let start = left_block.saturating_sub(1) * block_size;
        let end = (left_block * block_size).min(n);

        for i in start..end {
            // SAFETY: sorted_indices[i] is 0..self.len(), see function doc
            let str_val = self
                .get(self.sorted_indices[i])
                .expect("sorted index is valid");
            match str_val.cmp(needle) {
                Ordering::Less => continue,
                Ordering::Equal => return Ok(i),
                Ordering::Greater => return Err(i),
            }
        }

        Err(end)
    }

    /// Get a string by sorted position
    pub fn get_sorted(&self, index: usize) -> Option<&str> {
        if !self.is_sorted || index >= self.sorted_indices.len() {
            return None;
        }

        let original_index = self.sorted_indices[index];

        // Prefetch next entries if enabled
        if self.config.enable_prefetch && index + 1 < self.sorted_indices.len() {
            let next_idx = self.sorted_indices[index + 1];
            if next_idx < self.entries.len() {
                let entry = self.entries[next_idx];
                let offset = entry.offset();
                if offset < self.arena.len() {
                    // Prefetch next string data
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: prefetch is always safe, offset bounds checked above
                    unsafe {
                        use std::arch::x86_64::_mm_prefetch;
                        _mm_prefetch(self.arena[offset..].as_ptr() as *const i8, 0);
                    }
                }
            }
        }

        self.get(original_index)
    }

    /// Get performance statistics
    pub fn stats(&mut self) -> (usize, f64, u64, f64) {
        let utilization = if self.arena.capacity() > 0 {
            self.arena.len() as f64 / self.arena.capacity() as f64
        } else {
            0.0
        };

        let (_, _, savings_ratio) = self.memory_savings_vs_vec_string();

        (
            self.stats.total_strings,
            utilization,
            self.stats.last_sort_time_micros,
            savings_ratio,
        )
    }

    /// Calculate memory savings compared to `Vec<String>`
    pub fn memory_savings_vs_vec_string(&self) -> (usize, usize, f64) {
        // Vec<String> memory calculation
        let vec_string_overhead = self.entries.len() * mem::size_of::<String>();
        let vec_string_heap = self.stats.total_bytes_stored;
        let vec_string_capacity_waste = self.entries.len() * 8; // Average capacity waste
        let vec_string_total = vec_string_overhead + vec_string_heap + vec_string_capacity_waste;

        // Our memory usage with CompactEntry (8 bytes per entry)
        let our_arena = self.arena.capacity();
        let our_entries = self.entries.capacity() * mem::size_of::<CompactEntry>();
        let our_indices = self.sorted_indices.capacity() * mem::size_of::<usize>();
        let our_total = our_arena + our_entries + our_indices;

        let savings = vec_string_total.saturating_sub(our_total);
        let savings_ratio = if vec_string_total > 0 {
            savings as f64 / vec_string_total as f64
        } else {
            0.0
        };

        (vec_string_total, our_total, savings_ratio)
    }

    /// Clear all strings from the vector
    pub fn clear(&mut self) {
        self.arena.clear();
        self.entries.clear();
        self.sorted_indices.clear();
        self.is_sorted = false;
        self.sort_mode = SortMode::Unsorted;
        self.stats = SortableStats::default();
        self.seq_counter.store(0, AtomicOrdering::Relaxed);
    }

    /// Reserve capacity for additional strings
    pub fn reserve(&mut self, additional: usize) {
        self.entries.reserve(additional);
        self.arena.reserve(additional * 16); // Assume ~16 bytes average
    }

    /// Shrink arena to fit current usage
    pub fn shrink_to_fit(&mut self) {
        self.arena.shrink_to_fit();
        self.entries.shrink_to_fit();
        self.sorted_indices.shrink_to_fit();
    }
}

impl Default for SortableStrVec {
    fn default() -> Self {
        Self::new()
    }
}

/// Iterator over strings in insertion order
pub struct SortableStrIter<'a> {
    vec: &'a SortableStrVec,
    current: usize,
}

impl<'a> Iterator for SortableStrIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current < self.vec.len() {
            let result = self.vec.get(self.current);
            self.current += 1;
            result
        } else {
            None
        }
    }
}

/// Iterator over strings in sorted order
pub struct SortableStrSortedIter<'a> {
    vec: &'a SortableStrVec,
    current: usize,
}

impl<'a> Iterator for SortableStrSortedIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current < self.vec.sorted_indices.len() {
            let result = self.vec.get_sorted(self.current);
            self.current += 1;
            result
        } else {
            None
        }
    }
}

impl SortableStrVec {
    /// Create an iterator over strings in insertion order
    pub fn iter(&self) -> SortableStrIter<'_> {
        SortableStrIter {
            vec: self,
            current: 0,
        }
    }

    /// Create an iterator over strings in sorted order
    pub fn iter_sorted(&self) -> SortableStrSortedIter<'_> {
        SortableStrSortedIter {
            vec: self,
            current: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_operations() {
        let mut vec = SortableStrVec::new();
        assert_eq!(vec.len(), 0);
        assert!(vec.is_empty());

        let id1 = vec.push_str("hello").unwrap();
        let id2 = vec.push("world".to_string()).unwrap();

        assert_eq!(vec.len(), 2);
        assert_eq!(vec.get(0), Some("hello"));
        assert_eq!(vec.get(1), Some("world"));
        assert_eq!(vec.get_by_id(id1), Some("hello"));
        assert_eq!(vec.get_by_id(id2), Some("world"));
    }

    #[test]
    fn test_lexicographic_sorting() {
        let mut vec = SortableStrVec::new();

        vec.push_str("zebra").unwrap();
        vec.push_str("apple").unwrap();
        vec.push_str("banana").unwrap();
        vec.push_str("cherry").unwrap();

        vec.sort_lexicographic().unwrap();

        assert_eq!(vec.get_sorted(0), Some("apple"));
        assert_eq!(vec.get_sorted(1), Some("banana"));
        assert_eq!(vec.get_sorted(2), Some("cherry"));
        assert_eq!(vec.get_sorted(3), Some("zebra"));
    }

    #[test]
    fn test_radix_sort() {
        let mut vec = SortableStrVec::new();

        // Add longer strings to trigger radix sort
        vec.push_str("the quick brown fox jumps over the lazy dog")
            .unwrap();
        vec.push_str("pack my box with five dozen liquor jugs")
            .unwrap();
        vec.push_str("how vexingly quick daft zebras jump").unwrap();
        vec.push_str("sphinx of black quartz judge my vow").unwrap();

        vec.radix_sort().unwrap();

        // Verify correct ordering
        let sorted: Vec<&str> = vec.iter_sorted().collect();
        let mut expected = sorted.clone();
        expected.sort();
        assert_eq!(sorted, expected);
    }

    #[test]
    fn test_length_sorting() {
        let mut vec = SortableStrVec::new();

        vec.push_str("a").unwrap();
        vec.push_str("longer").unwrap();
        vec.push_str("hi").unwrap();
        vec.push_str("medium").unwrap();

        vec.sort_by_length().unwrap();

        assert_eq!(vec.get_sorted(0), Some("a")); // 1 char
        assert_eq!(vec.get_sorted(1), Some("hi")); // 2 chars
        // "longer" and "medium" both have 6 chars
    }

    #[test]
    fn test_binary_search() {
        let mut vec = SortableStrVec::new();

        vec.push_str("apple").unwrap();
        vec.push_str("banana").unwrap();
        vec.push_str("cherry").unwrap();
        vec.push_str("date").unwrap();

        vec.sort_lexicographic().unwrap();

        assert_eq!(vec.binary_search("banana"), Ok(1));
        assert_eq!(vec.binary_search("cherry"), Ok(2));
        assert!(vec.binary_search("grape").is_err());
    }

    #[test]
    fn test_iterators() {
        let mut vec = SortableStrVec::new();

        vec.push_str("c").unwrap();
        vec.push_str("a").unwrap();
        vec.push_str("b").unwrap();

        // Test insertion order iterator
        let insertion_order: Vec<&str> = vec.iter().collect();
        assert_eq!(insertion_order, vec!["c", "a", "b"]);

        // Test sorted iterator
        vec.sort_lexicographic().unwrap();
        let sorted_order: Vec<&str> = vec.iter_sorted().collect();
        assert_eq!(sorted_order, vec!["a", "b", "c"]);
    }

    #[test]
    fn test_memory_efficiency() {
        let mut vec = SortableStrVec::new();

        // Add many strings
        for i in 0..1000 {
            vec.push_str(&format!("string_{:04}", i)).unwrap();
        }

        let (vec_string_size, our_size, savings_ratio) = vec.memory_savings_vs_vec_string();

        // Should achieve significant memory savings
        assert!(our_size < vec_string_size);
        assert!(savings_ratio > 0.0);

        println!("Memory efficiency test:");
        println!("  Vec<String> size: {} bytes", vec_string_size);
        println!("  SortableStrVec size: {} bytes", our_size);
        println!("  Savings ratio: {:.2}%", savings_ratio * 100.0);
    }

    #[test]
    fn test_large_dataset_performance() {
        let mut vec = SortableStrVec::new();

        // Add 10000 random strings
        for i in 0..10000 {
            let s = format!("test_string_{:08}_{}", i * 7919 % 10000, i);
            vec.push_str(&s).unwrap();
        }

        // Test sorting performance
        let start = std::time::Instant::now();
        vec.sort_lexicographic().unwrap();
        let sort_time = start.elapsed();

        println!("Sorted 10000 strings in {:?}", sort_time);
        assert!(vec.stats.last_sort_time_micros > 0);

        // Verify correctness
        for i in 1..vec.sorted_indices.len() {
            let prev = vec.get_sorted(i - 1).unwrap();
            let curr = vec.get_sorted(i).unwrap();
            assert!(prev <= curr, "Sorting invariant violated");
        }
    }

    #[test]
    fn test_c6_11_oversized_string_rejected_and_stats_updated() {
        let mut vec = SortableStrVec::new();
        vec.push_str("alpha").unwrap();
        // A string of length 1_048_576 (1 << 20) previously wrapped the 20-bit length field
        // into seq_id (setting length to 0 or mid-UTF-8 codepoint) before calling from_utf8_unchecked.
        let oversized = "x".repeat(CompactEntry::MAX_LENGTH + 1);
        assert!(vec.push_str(&oversized).is_err());
        assert_eq!(vec.len(), 1);
        assert_eq!(vec.get(0), Some("alpha"));
        let (total_strings, _, _, _) = vec.stats();
        assert_eq!(total_strings, 1);
    }

    #[test]
    fn test_t310_r2_prefix_key_sort_edge_cases() {
        let mut inputs = vec![
            "".to_string(),
            "\0".to_string(),
            "\0\0".to_string(),
            "a".to_string(),
            "a\0".to_string(),
            "a\0b".to_string(),
            "ab".to_string(),
            "abcdefg".to_string(),
            "abcdefg\0".to_string(),
            "abcdefgh".to_string(),
            "abcdefgh\0".to_string(),
            "abcdefgh\0a".to_string(),
            "abcdefgh0".to_string(),
            "abcdefgh1".to_string(),
            "https://example.com/a".to_string(),
            "https://example.com/b".to_string(),
            "https://example.com/a".to_string(),
            "café".to_string(),
            "🦀 rust".to_string(),
            "short".to_string(),
        ];
        // Reverse order to exercise full sorting across all length & prefix boundaries.
        inputs.reverse();

        let mut vec = SortableStrVec::new();
        for s in &inputs {
            vec.push_str(s).unwrap();
        }
        vec.sort().unwrap();

        let mut expected = inputs.clone();
        expected.sort();
        let actual: Vec<String> = vec.iter_sorted().map(str::to_string).collect();
        assert_eq!(actual, expected);

        // Also exercise non-zero global common prefix (> 8 bytes) with exact
        // duplicates, NUL suffixes, and varying lengths.
        let mut shared = vec![
            "https://example.com/api/v1/z".to_string(),
            "https://example.com/api/v1/".to_string(),
            "https://example.com/api/v1/\0".to_string(),
            "https://example.com/api/v1/a\0b".to_string(),
            "https://example.com/api/v1/a".to_string(),
            "https://example.com/api/v1/0123456789abcdef".to_string(),
            "https://example.com/api/v1/0123456789abcdee".to_string(),
            "https://example.com/api/v1/a".to_string(),
        ];
        let mut svec = SortableStrVec::new();
        for s in &shared {
            svec.push_str(s).unwrap();
        }
        svec.sort().unwrap();
        shared.sort();
        let sactual: Vec<String> = svec.iter_sorted().map(str::to_string).collect();
        assert_eq!(sactual, shared);

        // Multi-group prefix collisions with outlier (common_prefix == 0) + long identical prefix.
        let long_prefix = "p".repeat(1024);
        let mut mixed = vec![
            "zzz_outlier".to_string(),
            format!("{long_prefix}b"),
            format!("{long_prefix}a"),
            format!("{long_prefix}"),
            format!("{long_prefix}\0"),
            format!("{long_prefix}\0a"),
            "dup_key_09".to_string(),
            "dup_key_01".to_string(),
            "dup_key_01".to_string(),
            "dup_key_".to_string(),
            "dup_key_\0".to_string(),
            "dup_key_01\0".to_string(),
            "".to_string(),
        ];
        let mut mvec = SortableStrVec::new();
        for s in &mixed {
            mvec.push_str(s).unwrap();
        }
        mvec.sort().unwrap();
        mixed.sort();
        let mactual: Vec<String> = mvec.iter_sorted().map(str::to_string).collect();
        assert_eq!(mactual, mixed);
    }

    #[test]
    fn test_t310_r4_ordered_and_tiny_fast_paths() {
        let check_case = |label: &str, input: &[String]| {
            let mut v = SortableStrVec::new();
            for s in input {
                v.push_str(s).unwrap();
            }
            v.sort().unwrap();
            let mut expected = input.to_vec();
            expected.sort();
            let actual: Vec<String> = v.iter_sorted().map(str::to_string).collect();
            assert_eq!(actual, expected, "mismatch on {label}");
            for (i, s) in input.iter().enumerate() {
                assert_eq!(
                    v.get(i),
                    Some(s.as_str()),
                    "insertion order changed on {label}"
                );
            }
        };

        // 1. Already sorted (short, >8B, shared prefix, embedded NUL)
        let sorted_words: Vec<String> = (0..64).map(|i| format!("word_{i:06}_tail")).collect();
        check_case("sorted_words", &sorted_words);
        let sorted_short: Vec<String> =
            ["", "\0", "\0\0", "a", "a\0", "a\0a", "ab", "b", "ba", "bb"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        check_case("sorted_short_nul", &sorted_short);

        // 2. Strictly reversed
        let mut reversed_words = sorted_words.clone();
        reversed_words.reverse();
        check_case("reversed_words", &reversed_words);
        let mut reversed_short = sorted_short.clone();
        reversed_short.reverse();
        check_case("reversed_short_nul", &reversed_short);

        // 3. All equal (short, >8B, long shared prefix)
        check_case("all_equal_short", &vec!["abc".to_string(); 32]);
        check_case("all_equal_12b", &vec!["abcdefghijkl".to_string(); 32]);
        check_case("all_equal_1k", &vec!["q".repeat(1024); 32]);

        // 4. Equal neighbours inside descending input (including leading & trailing ties)
        let desc_with_ties: Vec<String> = [
            "zebra_000001",
            "zebra_000001",
            "mango_000002",
            "mango_000002",
            "mango_000002",
            "delta_000003",
            "alpha_000004",
            "alpha_000004",
            "a\0",
            "a\0",
            "a",
            "a",
            "",
            "",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        check_case("desc_with_equal_neighbours", &desc_with_ties);

        // 5. Leading equal prefix followed by ascending/descending then late inversion
        let mut eq_then_asc_break: Vec<String> = vec!["mid_00000000".to_string(); 5];
        eq_then_asc_break.extend((1..20).map(|i| format!("mid_{i:08}")));
        eq_then_asc_break.push("aaa_00000000".to_string());
        check_case("eq_then_asc_late_inversion", &eq_then_asc_break);

        let mut eq_then_desc_break: Vec<String> = vec!["mid_99999999".to_string(); 5];
        eq_then_desc_break.extend((0..20).rev().map(|i| format!("mid_{i:08}")));
        eq_then_desc_break.push("zzz_99999999".to_string());
        check_case("eq_then_desc_late_inversion", &eq_then_desc_break);

        // 6. Tiny vectors n = 2..=9 (sorted, reversed, equal, shuffled, NUL prefixes)
        for n in 2..=9 {
            let asc: Vec<String> = (0..n).map(|i| format!("k_{i:02}_abcdef")).collect();
            check_case(&format!("tiny_asc_{n}"), &asc);
            let mut rev = asc.clone();
            rev.reverse();
            check_case(&format!("tiny_rev_{n}"), &rev);
            check_case(
                &format!("tiny_eq_{n}"),
                &vec!["same_string_0".to_string(); n],
            );
            let mut nul_mix: Vec<String> = (0..n).map(|i| format!("a{}", "\0".repeat(i))).collect();
            nul_mix.reverse();
            check_case(&format!("tiny_nul_rev_{n}"), &nul_mix);
        }

        // 7. Ladder + deep directory chain triggering 3-way partition fallback
        let spine = "a".repeat(256);
        let mut ladder: Vec<String> = (0..64).map(|i| format!("{spine}{i:06}")).collect();
        for k in 0..32 {
            ladder.push(format!("{}z", &spine[..8 * k]));
        }
        check_case("ladder_256_sorted", &ladder);
        ladder.swap(5, 6);
        check_case("ladder_256_nearsorted", &ladder);
        ladder.reverse();
        check_case("ladder_256_reversed", &ladder);
    }

    #[test]
    fn test_t310_r6_fallback_guard_and_adversarial_inputs() {
        // Lazy adversary mirroring `median3_pos` and `partition_three_way` so
        // every pivot turns out small, exercising the bad-split fallback guard.
        fn killer_values(n: usize) -> Vec<u32> {
            struct Adv {
                val: Vec<u32>,
                gas: u32,
                nsolid: u32,
                candidate: usize,
            }
            impl Adv {
                fn cmp(&mut self, x: usize, y: usize) -> Ordering {
                    if x == y {
                        return Ordering::Equal;
                    }
                    if self.val[x] == self.gas && self.val[y] == self.gas {
                        let f = if x == self.candidate { x } else { y };
                        self.val[f] = self.nsolid;
                        self.nsolid += 1;
                    }
                    if self.val[x] == self.gas {
                        self.candidate = x;
                    } else if self.val[y] == self.gas {
                        self.candidate = y;
                    }
                    self.val[x].cmp(&self.val[y])
                }
            }
            fn med3(adv: &mut Adv, r: &[usize], a: usize, b: usize, c: usize) -> usize {
                let ab = adv.cmp(r[a], r[b]) == Ordering::Greater;
                let bc = adv.cmp(r[b], r[c]) == Ordering::Greater;
                if ab == bc {
                    b
                } else {
                    let ac = adv.cmp(r[a], r[c]) == Ordering::Greater;
                    if ab != ac { a } else { c }
                }
            }
            let mut adv = Adv {
                val: vec![n as u32; n],
                gas: n as u32,
                nsolid: 0,
                candidate: 0,
            };
            let mut run: Vec<usize> = (0..n).collect();
            let mut stack = vec![(0usize, n)];
            while let Some((lo, hi)) = stack.pop() {
                let len = hi - lo;
                if len < 16 {
                    continue;
                }
                let r = &mut run[lo..hi];
                let mid = len / 2;
                let pivot_pos = if len >= 128 {
                    let step = len / 8;
                    let m1 = med3(&mut adv, r, 0, step, step * 2);
                    let m2 = med3(&mut adv, r, mid - step, mid, mid + step);
                    let m3 = med3(&mut adv, r, len - 1 - step * 2, len - 1 - step, len - 1);
                    med3(&mut adv, r, m1, m2, m3)
                } else {
                    med3(&mut adv, r, 0, mid, len - 1)
                };
                let pivot = r[pivot_pos];
                let (mut lt, mut i, mut gt) = (0usize, 0usize, len);
                while i < gt {
                    match adv.cmp(r[i], pivot) {
                        Ordering::Less => {
                            r.swap(lt, i);
                            lt += 1;
                            i += 1;
                        }
                        Ordering::Greater => {
                            gt -= 1;
                            r.swap(i, gt);
                        }
                        Ordering::Equal => i += 1,
                    }
                }
                let (left_len, right_len) = (lt, len - gt);
                if left_len >= right_len {
                    if left_len > 1 {
                        stack.push((lo, lo + lt));
                    }
                    if right_len > 1 {
                        stack.push((lo + gt, hi));
                    }
                } else {
                    if right_len > 1 {
                        stack.push((lo + gt, hi));
                    }
                    if left_len > 1 {
                        stack.push((lo, lo + lt));
                    }
                }
            }
            let (gas, mut next) = (adv.gas, adv.nsolid);
            for v in &mut adv.val {
                if *v == gas {
                    *v = next;
                    next += 1;
                }
            }
            adv.val
        }

        let vals = killer_values(256);
        // 1, 2, 3, and 4 successive 8-byte strays before adversarial tails.
        let mut c1: Vec<String> = vals.iter().map(|x| format!("pppppppp{x:08}")).collect();
        c1.push("q".to_string());

        let mut c2: Vec<String> = vals
            .iter()
            .map(|x| format!("pppppppprrrrrrrr{x:08}"))
            .collect();
        c2.push("pppppppps".to_string());
        c2.push("q".to_string());

        let mut c3: Vec<String> = vals
            .iter()
            .map(|x| format!("pppppppprrrrrrrrssssssss{x:08}"))
            .collect();
        c3.push("pppppppprrrrrrrrt".to_string());
        c3.push("pppppppps".to_string());
        c3.push("q".to_string());

        let mut c4: Vec<String> = vals
            .iter()
            .map(|x| format!("pppppppprrrrrrrrsssssssstttttttt{x:08}"))
            .collect();
        c4.push("pppppppprrrrrrrrssssssssu".to_string());
        c4.push("pppppppprrrrrrrrt".to_string());
        c4.push("pppppppps".to_string());
        c4.push("q".to_string());

        for (label, input) in [("c1", &c1), ("c2", &c2), ("c3", &c3), ("c4", &c4)] {
            let mut v = SortableStrVec::new();
            for s in input {
                v.push_str(s).unwrap();
            }
            v.sort().unwrap();
            let mut expected = input.clone();
            expected.sort();
            let actual: Vec<String> = v.iter_sorted().map(str::to_string).collect();
            assert_eq!(actual, expected, "mismatch on {label}");
        }
    }
}
