//! Block-Max WAND (BMW) BM25 top-K search index over `DoubleArrayTrieMap` +
//! `HybridPostingList` + `CompactTfList` + `FieldnormEncoder` + `Bm25BatchScorer`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::algorithms::{simd_block_filter, simd_gallop_to};
use crate::error::{Result, ZiporaError};
use crate::fsa::DoubleArrayTrieMap;
use crate::scoring::{Bm25BatchScorer, FieldnormEncoder};
use crate::succinct::elias_fano::{
    ClusteredEliasFano, EliasFanoCursor, HybridPostingList, OptimalPefCursor,
    PartitionedEliasFanoCursor,
};

use super::compact_tf::{CompactTfList, TF_BLOCK_SIZE};

/// Block size (64 postings) used for Block-Max WAND upper-bound metadata and TF packing.
pub const BMW_BLOCK_SIZE: usize = TF_BLOCK_SIZE;

/// Upper cap on initial top-K heap/output pre-allocation so huge `top_k` values (such as
/// `usize::MAX`) never panic on capacity overflow or over-allocate gigabytes; the heap and
/// output vector grow on demand if a query genuinely produces more hits.
const MAX_INITIAL_TOPK_CAP: usize = 1024;

/// Maximum number of remaining query terms for which the IEEE-754 `f64` conservative
/// pruning factor `1 + (2r + 4) * EPSILON` is applied; queries exceeding this count fall
/// back to non-pruning evaluation (`f64::INFINITY` bound).
const MAX_PRUNING_TERMS: usize = 1_048_576;

/// BM25 scoring hyperparameters (`k1 >= 0.0`, `0.0 <= b <= 1.0`, both finite).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Config {
    /// Term-frequency saturation parameter (default `1.2`).
    pub k1: f32,
    /// Document-length normalization parameter in `[0.0, 1.0]` (default `0.75`).
    pub b: f32,
}

impl Default for Bm25Config {
    fn default() -> Self {
        Self { k1: 1.2, b: 0.75 }
    }
}

/// A scored search hit returned in deterministic order: `score DESC`, `doc_id ASC`.
///
/// Published scores are always finite non-negative `f32` values; positive per-term
/// contributions or multi-term sums exceeding `f32::MAX` saturate at `f32::MAX` (so
/// distinctions above `f32::MAX` collapse into `doc_id ASC` ties).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredDoc {
    /// Zero-based document identifier.
    pub doc_id: u32,
    /// Finite non-negative BM25 relevance score (saturated at `f32::MAX`).
    pub score: f32,
}

/// Compute BM25 IDF in `f64` using `ln_1p` to avoid `f32` cancellation when `df == num_docs`
/// at large corpus sizes (e.g., `N = df = 8_388_608`).
#[inline]
fn compute_bm25_idf(num_docs: usize, df: usize) -> f32 {
    if df == 0 || num_docs == 0 || df > num_docs {
        0.0
    } else {
        let ratio = ((num_docs - df) as f64 + 0.5) / (df as f64 + 0.5);
        ratio.ln_1p() as f32
    }
}

/// Clamp a non-negative `f64` score to a finite `f32` in `[0.0, f32::MAX]`.
#[inline]
fn saturate_f64_to_f32(v: f64) -> f32 {
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v >= f32::MAX as f64 {
        f32::MAX
    } else {
        v as f32
    }
}

/// Compute one per-term BM25 contribution using wide `f64` intermediates formed from `idf`
/// and `k1` separately (never `idf_k1p1: f32`), saturating to finite `f32` in `[0.0, f32::MAX]`.
#[inline]
fn score_wide_term(
    norm_table_f64: &[f64; 256],
    idf: f32,
    k1: f32,
    fieldnorm_byte: u8,
    tf: u16,
) -> f32 {
    let tf_64 = tf as f64;
    let norm_64 = norm_table_f64[fieldnorm_byte as usize];
    let numer = (idf as f64) * ((k1 as f64) + 1.0) * tf_64;
    let denom = tf_64 + norm_64;
    saturate_f64_to_f32(numer / denom)
}

/// Build the fast `f32` norm table and, only when extreme `k1` or length ratios could
/// overflow `f32` intermediates, an owned wide `f64` norm table (`+2,048` B).
///
/// Mirrors `FieldnormEncoder::build_norm_table`'s zero-average rule: when `avg_dl_64 == 0.0`
/// (empty corpus or all-zero document lengths), `ratio` is `0.0` rather than `0.0 / 0.0`.
fn build_norm_tables(
    doc_lengths: &[u32],
    config: Bm25Config,
) -> ([f32; 256], Option<Box<[f64; 256]>>) {
    let sum_dl: u64 = doc_lengths.iter().map(|&dl| dl as u64).sum();
    let avg_dl_64 = if doc_lengths.is_empty() {
        0.0f64
    } else {
        sum_dl as f64 / doc_lengths.len() as f64
    };
    let k1_64 = config.k1 as f64;
    let b_64 = config.b as f64;
    let wide_norm_limit = 0.25 * (f32::MAX as f64);
    let mut needs_wide = config.k1 > 1e30;
    let mut norm_table_f64 = [f32::MIN_POSITIVE as f64; 256];

    for (i, dst) in norm_table_f64.iter_mut().enumerate() {
        let decoded_len = FieldnormEncoder::decode(i as u8) as f64;
        let ratio = if avg_dl_64 > 0.0 {
            decoded_len / avg_dl_64
        } else {
            0.0
        };
        let raw = k1_64 * (1.0 - b_64 + b_64 * ratio);
        let clamped = raw.max(f32::MIN_POSITIVE as f64);
        *dst = clamped;
        if !clamped.is_finite() || clamped > wide_norm_limit {
            needs_wide = true;
        }
    }

    let avg_dl = avg_dl_64 as f32;
    let mut norm_table = FieldnormEncoder::build_norm_table(avg_dl, config.k1, config.b);
    for v in &mut norm_table {
        *v = v.max(f32::MIN_POSITIVE);
    }

    let wide = if needs_wide {
        Some(Box::new(norm_table_f64))
    } else {
        None
    };
    (norm_table, wide)
}

/// Precomputed exact IEEE-754 `f64` pruning factors `1.0 + ((2 * r + 4) as f64) * f64::EPSILON`
/// for `r = 1..=8` (and `1.0` for `r = 0`), bit-identical to the general formula.
const EXACT_PRUNE_FACTORS: [f64; 9] = [
    1.0,
    1.0 + 6.0 * f64::EPSILON,
    1.0 + 8.0 * f64::EPSILON,
    1.0 + 10.0 * f64::EPSILON,
    1.0 + 12.0 * f64::EPSILON,
    1.0 + 14.0 * f64::EPSILON,
    1.0 + 16.0 * f64::EPSILON,
    1.0 + 18.0 * f64::EPSILON,
    1.0 + 20.0 * f64::EPSILON,
];

/// Return the exact IEEE-754 `f64` multiplicative factor for `r` remaining terms, or
/// `f64::INFINITY` (non-pruning sentinel) when `r > MAX_PRUNING_TERMS`.
#[inline]
fn exact_prune_factor(r: usize) -> f64 {
    if r < EXACT_PRUNE_FACTORS.len() {
        EXACT_PRUNE_FACTORS[r]
    } else if r > MAX_PRUNING_TERMS {
        f64::INFINITY
    } else {
        1.0 + ((2 * r + 4) as f64) * f64::EPSILON
    }
}

/// Core conservative IEEE-754 `f64` upper bound using a precomputed `exact_prune_factor(r)`.
#[inline]
fn conservative_upper_with_factor(acc: f64, rem_sum: f64, r: usize, factor: f64) -> f64 {
    if !acc.is_finite() || !rem_sum.is_finite() {
        return f64::INFINITY;
    }
    if r == 0 {
        return acc;
    }
    if !factor.is_finite() {
        return f64::INFINITY;
    }
    let bound = ((acc + rem_sum) * factor).next_up();
    if bound.is_finite() {
        bound
    } else {
        f64::INFINITY
    }
}

/// Conservative IEEE-754 `f64` upper bound on `acc + sum_{j=1..r} c_j` where `rem_sum` is
/// the accumulated `f64` sum of `r` finite non-negative `f32` upper bounds `>= c_j`.
///
/// Guards `r > MAX_PRUNING_TERMS` and non-finite inputs before computing the multiplicative
/// factor, falling back to `f64::INFINITY` (non-pruning) whenever an assumption is exceeded.
#[cfg(test)]
#[inline]
fn conservative_upper_f64(acc: f64, rem_sum: f64, r: usize) -> f64 {
    conservative_upper_with_factor(acc, rem_sum, r, exact_prune_factor(r))
}

/// Exact pruning predicate equivalent to `conservative_upper_f64(acc, rem_sum, r) <= floor`,
/// short-circuiting the `.next_up()` bit manipulation whenever `r > 0` and
/// `acc + rem_sum >= 0.0 && acc + rem_sum > floor` (monotone for `factor > 1.0`).
#[inline]
fn can_prune_with_factor(acc: f64, rem_sum: f64, r: usize, factor: f64, floor: f64) -> bool {
    if r == 0 {
        conservative_upper_with_factor(acc, rem_sum, 0, factor) <= floor
    } else {
        let sum = acc + rem_sum;
        if sum >= 0.0 && sum > floor {
            false
        } else {
            conservative_upper_with_factor(acc, rem_sum, r, factor) <= floor
        }
    }
}

/// Compute a self-verified `f32` threshold `t` for `simd_block_filter` (`scores[i] > t`)
/// such that every filtered-out doc (`scores[i] <= t`) is provably below `prune_floor_f64()`.
/// Falls back to `f32::NEG_INFINITY` (non-pruning) if any guard or self-check fails.
#[inline(never)]
fn multi_term_simd_filter_threshold(
    collector: &TopKCollector,
    rem_upper: f64,
    n_tail: usize,
) -> f32 {
    if !collector.is_full()
        || n_tail > MAX_PRUNING_TERMS
        || !rem_upper.is_finite()
        || !collector.theta.is_finite()
    {
        return f32::NEG_INFINITY;
    }
    let floor = collector.prune_floor_f64();
    if !floor.is_finite() {
        return f32::NEG_INFINITY;
    }
    let factor = exact_prune_factor(n_tail);
    let raw_t = (floor / factor).next_down().next_down() - rem_upper;
    if !raw_t.is_finite() || raw_t <= 0.0 {
        return -1.0f32;
    }
    let cand = if raw_t >= f32::MAX as f64 {
        f32::MAX.next_down()
    } else {
        (raw_t as f32).next_down().next_down()
    };
    if cand.is_finite()
        && conservative_upper_with_factor(cand as f64, rem_upper, n_tail, factor) <= floor
    {
        cand
    } else {
        f32::NEG_INFINITY
    }
}

/// Memory and posting-count breakdown for a [`BmwIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexStats {
    pub num_docs: usize,
    pub num_terms: usize,
    pub total_postings: usize,
    pub dict_bytes: usize,
    pub fieldnorm_bytes: usize,
    pub postings_bytes: usize,
    pub tf_bytes: usize,
    pub bmw_metadata_bytes: usize,
    /// Sum of the five logical index payload components (`dict_bytes + fieldnorm_bytes +
    /// postings_bytes + tf_bytes + bmw_metadata_bytes`). Excludes the fixed
    /// `size_of::<BmwIndex>()` header and the per-term `TermPostingData` struct array,
    /// which are included in [`BmwIndex::mem_size`].
    pub total_bytes: usize,
}

impl IndexStats {
    /// Doc-ID postings bytes per posting (`0.0` when `total_postings == 0`).
    pub fn postings_bytes_per_posting(&self) -> f64 {
        if self.total_postings == 0 {
            0.0
        } else {
            self.postings_bytes as f64 / self.total_postings as f64
        }
    }

    /// Combined `(postings_bytes + tf_bytes + bmw_metadata_bytes) / total_postings`
    /// (`0.0` when `total_postings == 0`).
    pub fn postings_plus_bmw_bytes_per_posting(&self) -> f64 {
        if self.total_postings == 0 {
            0.0
        } else {
            (self.postings_bytes + self.tf_bytes + self.bmw_metadata_bytes) as f64
                / self.total_postings as f64
        }
    }

    /// Whole-index `total_bytes / total_postings` (`0.0` when `total_postings == 0`).
    pub fn total_bytes_per_posting(&self) -> f64 {
        if self.total_postings == 0 {
            0.0
        } else {
            self.total_bytes as f64 / self.total_postings as f64
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct HeapEntry(ScoredDoc);

impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by `(score ASC, doc_id DESC)` so `BinaryHeap::peek` holds the worst top-K hit.
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.doc_id.cmp(&other.0.doc_id))
    }
}

impl PartialOrd for HeapEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct TopKCollector {
    heap: BinaryHeap<HeapEntry>,
    k: usize,
    theta: f32,
    floor_f64: f64,
    single_filter_theta: f32,
}

impl TopKCollector {
    fn new(k: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(k.min(MAX_INITIAL_TOPK_CAP).saturating_add(1)),
            k,
            theta: 0.0,
            floor_f64: f64::NEG_INFINITY,
            single_filter_theta: -1.0,
        }
    }

    #[inline]
    fn reset(&mut self, k: usize) {
        self.heap.clear();
        self.k = k;
        self.theta = 0.0;
        self.floor_f64 = f64::NEG_INFINITY;
        self.single_filter_theta = -1.0;
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.k > 0 && self.heap.len() == self.k
    }

    /// Refresh cached `floor_f64` and `single_filter_theta` whenever `self.theta` becomes
    /// active (transition to full, including `0.0` score) or changes on a root update.
    #[inline]
    fn update_cached_thresholds(&mut self) {
        if self.is_full() && self.theta.is_finite() {
            let nd = self.theta.next_down();
            self.single_filter_theta = nd;
            self.floor_f64 = nd as f64;
        } else {
            self.single_filter_theta = -1.0;
            self.floor_f64 = f64::NEG_INFINITY;
        }
    }

    /// Strict `f64` pruning floor (`theta.next_down() as f64`) when the heap holds `k` finite
    /// entries, else `f64::NEG_INFINITY`. Cached on `reset()` and heap-root updates.
    #[inline]
    fn prune_floor_f64(&self) -> f64 {
        self.floor_f64
    }

    /// Strict single-term SIMD filter threshold (`scores[i] > threshold`): keeps every score
    /// `>= theta` (so equal-score tie-breaks survive), or all non-negative scores when unfilled.
    /// Cached on `reset()` and heap-root updates.
    #[inline]
    fn single_term_filter_threshold(&self) -> f32 {
        self.single_filter_theta
    }

    /// Single-term block skip predicate: skip iff the heap is full and `block_max < theta`
    /// (strict `<`, preserving equal-score lower-ID ties).
    #[inline]
    fn single_term_can_skip(&self, block_max: f32) -> bool {
        self.is_full() && self.theta.is_finite() && block_max < self.theta
    }

    #[inline]
    fn push(&mut self, doc_id: u32, score: f32) {
        if self.k == 0 {
            return;
        }
        if self.heap.len() < self.k {
            self.heap.push(HeapEntry(ScoredDoc { doc_id, score }));
            if self.heap.len() == self.k
                && let Some(top) = self.heap.peek()
            {
                self.theta = top.0.score;
                self.update_cached_thresholds();
            }
        } else {
            if score < self.theta {
                return;
            }
            let mut updated = false;
            if let Some(mut top) = self.heap.peek_mut()
                && (score > top.0.score || (score == top.0.score && doc_id < top.0.doc_id))
            {
                top.0 = ScoredDoc { doc_id, score };
                updated = true;
            }
            if updated && let Some(top) = self.heap.peek() {
                let new_theta = top.0.score;
                if new_theta.to_bits() != self.theta.to_bits() {
                    self.theta = new_theta;
                    self.update_cached_thresholds();
                }
            }
        }
    }

    #[inline]
    fn drain_sorted_into(&mut self, out: &mut Vec<ScoredDoc>) {
        out.clear();
        out.extend(self.heap.drain().map(|e| e.0));
        out.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
    }
}

#[repr(C, align(64))]
struct AlignedBlockScratch {
    docs: [u32; BMW_BLOCK_SIZE],
    tfs: [u16; BMW_BLOCK_SIZE],
    scores: [f32; BMW_BLOCK_SIZE],
}

impl AlignedBlockScratch {
    fn new() -> Self {
        Self {
            docs: [0u32; BMW_BLOCK_SIZE],
            tfs: [0u16; BMW_BLOCK_SIZE],
            scores: [0.0f32; BMW_BLOCK_SIZE],
        }
    }
}

/// Reusable per-thread query scratch buffers.
///
/// When passed alongside a caller-supplied `out` buffer to [`BmwIndex::search_with_scratch`]
/// or [`BmwIndex::search_term_ids_with_scratch`] after warming both buffers to sufficient
/// capacity (including the pre-deduplication input query length and `top_k`):
/// - Queries with `<= 8` distinct active terms perform **zero** steady-state heap allocations.
/// - Queries with `> 8` distinct active terms perform **one** query-scoped heap allocation
///   for the `m - 1` cursor slots (reused across all leads and peak/non-peak passes).
///
/// [`BmwIndex::search`] allocates a fresh `SearchScratch` and result `Vec` per call.
pub struct SearchScratch {
    collector: TopKCollector,
    block: AlignedBlockScratch,
    term_ids: Vec<usize>,
    suffix_max: Vec<f64>,
    tail_blk_max: Vec<f32>,
    tail_suffix_bmax: Vec<f64>,
}

impl Default for SearchScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchScratch {
    /// Create a reusable scratch buffer sized for typical top-K (`<= 16`) queries.
    pub fn new() -> Self {
        Self::with_top_k_capacity(16)
    }

    /// Create a reusable scratch buffer pre-sized for `top_k` results.
    pub fn with_top_k_capacity(top_k: usize) -> Self {
        Self {
            collector: TopKCollector::new(top_k),
            block: AlignedBlockScratch::new(),
            term_ids: Vec::with_capacity(8),
            suffix_max: Vec::with_capacity(9),
            tail_blk_max: Vec::with_capacity(8),
            tail_suffix_bmax: Vec::with_capacity(9),
        }
    }
}

enum HybridCursor<'a> {
    Dense {
        slice: &'a [u32],
        idx: usize,
    },
    EliasFano(EliasFanoCursor<'a>),
    Partitioned(PartitionedEliasFanoCursor<'a>),
    Optimal(OptimalPefCursor<'a>),
    Clustered {
        cef: &'a ClusteredEliasFano,
        idx: usize,
        cur_doc: u32,
        len: usize,
        run_end_idx: usize,
    },
}

impl<'a> HybridCursor<'a> {
    #[inline]
    fn new(postings: &'a HybridPostingList) -> Option<(Self, usize, u32)> {
        match postings {
            HybridPostingList::Dense(v) => {
                let &first = v.first()?;
                Some((Self::Dense { slice: v, idx: 0 }, 0, first))
            }
            HybridPostingList::EliasFano(ef) => {
                let c = ef.cursor();
                let first = c.current()? as u32;
                Some((Self::EliasFano(c), 0, first))
            }
            HybridPostingList::Partitioned(pef) => {
                let c = pef.cursor();
                let first = c.current()? as u32;
                Some((Self::Partitioned(c), 0, first))
            }
            HybridPostingList::Optimal(opef) => {
                let c = opef.cursor();
                let first = c.current()? as u32;
                Some((Self::Optimal(c), 0, first))
            }
            HybridPostingList::Clustered(cef) => {
                let len = cef.len();
                if len == 0 {
                    None
                } else {
                    let first = cef.get(0)? as u32;
                    let chunk_end = 128.min(len);
                    let last_in_chunk = cef.get(chunk_end - 1)? as u32;
                    let run_end_idx = if last_in_chunk - first == (chunk_end - 1) as u32 {
                        chunk_end
                    } else {
                        0
                    };
                    Some((
                        Self::Clustered {
                            cef,
                            idx: 0,
                            cur_doc: first,
                            len,
                            run_end_idx,
                        },
                        0,
                        first,
                    ))
                }
            }
        }
    }

    #[inline]
    fn advance(&mut self) -> Option<(usize, u32)> {
        match self {
            Self::Dense { slice, idx } => {
                *idx += 1;
                slice.get(*idx).map(|&d| (*idx, d))
            }
            Self::EliasFano(c) => {
                if c.advance() {
                    Some((c.index(), c.current()? as u32))
                } else {
                    None
                }
            }
            Self::Partitioned(c) => {
                if c.advance() {
                    Some((c.index(), c.current()? as u32))
                } else {
                    None
                }
            }
            Self::Optimal(c) => {
                if c.advance() {
                    Some((c.index(), c.current()? as u32))
                } else {
                    None
                }
            }
            Self::Clustered {
                cef,
                idx,
                cur_doc,
                len,
                run_end_idx,
            } => {
                *idx += 1;
                if *idx >= *len {
                    return None;
                }
                if *idx < *run_end_idx {
                    *cur_doc += 1;
                    return Some((*idx, *cur_doc));
                }
                let d = cef.get(*idx)? as u32;
                *cur_doc = d;
                if (*idx & 127) == 0 {
                    let chunk_end = (*idx + 128).min(*len);
                    if let Some(last_in_chunk) = cef.get(chunk_end - 1)
                        && (last_in_chunk as u32) - d == (chunk_end - 1 - *idx) as u32
                    {
                        *run_end_idx = chunk_end;
                    }
                }
                Some((*idx, d))
            }
        }
    }

    #[inline]
    fn advance_to_geq(&mut self, target: u32) -> Option<(usize, u32)> {
        match self {
            Self::Dense { slice, idx } => {
                if simd_gallop_to(slice, idx, target) {
                    Some((*idx, slice[*idx]))
                } else {
                    None
                }
            }
            Self::EliasFano(c) => {
                if c.advance_to_geq(target as u64) {
                    Some((c.index(), c.current()? as u32))
                } else {
                    None
                }
            }
            Self::Partitioned(c) => {
                if c.advance_to_geq(target as u64) {
                    Some((c.index(), c.current()? as u32))
                } else {
                    None
                }
            }
            Self::Optimal(c) => {
                if c.advance_to_geq(target as u64) {
                    Some((c.index(), c.current()? as u32))
                } else {
                    None
                }
            }
            Self::Clustered {
                cef,
                idx,
                cur_doc,
                len,
                run_end_idx,
            } => {
                if *idx >= *len {
                    None
                } else if *cur_doc >= target {
                    Some((*idx, *cur_doc))
                } else {
                    if *idx < *run_end_idx {
                        let max_run_doc = *cur_doc + (*run_end_idx - 1 - *idx) as u32;
                        if target <= max_run_doc {
                            let step = (target - *cur_doc) as usize;
                            *idx += step;
                            *cur_doc = target;
                            return Some((*idx, target));
                        }
                    }
                    let (i, v) = cef.next_geq(target as u64)?;
                    let v32 = v as u32;
                    *idx = i;
                    *cur_doc = v32;
                    let chunk_end = ((i & !127) + 128).min(*len);
                    if let Some(last_in_chunk) = cef.get(chunk_end - 1)
                        && (last_in_chunk as u32) - v32 == (chunk_end - 1 - i) as u32
                    {
                        *run_end_idx = chunk_end;
                    } else {
                        *run_end_idx = 0;
                    }
                    Some((i, v32))
                }
            }
        }
    }
}

struct TermPostingData {
    postings: HybridPostingList,
    tfs: CompactTfList,
    block_max_doc_ids: Box<[u32]>,
    block_max_scores: Box<[f32]>,
    peak_blocks: [u32; 2],
    max_term_score: f32,
    idf: f32,
    idf_k1p1: f32,
}

type TermCursorSlot<'a> = Option<(&'a TermPostingData, HybridCursor<'a>, usize, u32, usize)>;

struct LeadPassCtx<'idx, 'sc> {
    lead_term: &'idx TermPostingData,
    lead_scorer: &'sc Bm25BatchScorer<'static>,
    rem_upper: f64,
    only_peaks: bool,
    p0: usize,
    p1: usize,
}

struct TailBounds<'a> {
    blk_max: &'a mut [f32],
    suffix_max: &'a mut [f64],
}

/// Builder for an immutable in-memory [`BmwIndex`].
pub struct BmwIndexBuilder {
    config: Bm25Config,
    fieldnorms: Box<[u8]>,
    norm_table: [f32; 256],
    norm_table_f64: Option<Box<[f64; 256]>>,
    dict: DoubleArrayTrieMap<u32>,
    terms: Vec<TermPostingData>,
    total_postings: usize,
    postings_bytes: usize,
    tf_bytes: usize,
    bmw_metadata_bytes: usize,
}

impl BmwIndexBuilder {
    /// Start building a [`BmwIndex`] with default BM25 parameters (`k1 = 1.2, b = 0.75`).
    pub fn new(doc_lengths: &[u32]) -> Result<Self> {
        Self::with_config(doc_lengths, Bm25Config::default())
    }

    /// Start building a [`BmwIndex`] with explicit [`Bm25Config`].
    ///
    /// Rejects non-finite or negative `k1`, non-finite or out-of-range `b` (`!(0.0..=1.0)`),
    /// or `doc_lengths.len() > u32::MAX as usize`.
    pub fn with_config(doc_lengths: &[u32], config: Bm25Config) -> Result<Self> {
        if !config.k1.is_finite() || config.k1 < 0.0 {
            return Err(ZiporaError::invalid_data(
                "BM25 k1 must be finite and >= 0.0",
            ));
        }
        if !config.b.is_finite() || !(0.0..=1.0).contains(&config.b) {
            return Err(ZiporaError::invalid_data(
                "BM25 b must be finite and in [0.0, 1.0]",
            ));
        }
        if u32::try_from(doc_lengths.len()).is_err() {
            return Err(ZiporaError::invalid_data("document count exceeds u32::MAX"));
        }

        let (norm_table, norm_table_f64) = build_norm_tables(doc_lengths, config);
        let fieldnorms: Box<[u8]> = doc_lengths
            .iter()
            .map(|&dl| FieldnormEncoder::encode(dl))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Ok(Self {
            config,
            fieldnorms,
            norm_table,
            norm_table_f64,
            dict: DoubleArrayTrieMap::new(),
            terms: Vec::new(),
            total_postings: 0,
            postings_bytes: 0,
            tf_bytes: 0,
            bmw_metadata_bytes: 0,
        })
    }

    /// Add one term and its parallel strictly-increasing `doc_ids` and positive `tfs`.
    ///
    /// Atomic on error: if validation fails, the builder's dictionary and term list remain
    /// unchanged. Empty posting lists (`doc_ids.is_empty()`) are permitted.
    pub fn add_term(&mut self, term: &[u8], doc_ids: &[u32], tfs: &[u16]) -> Result<()> {
        if doc_ids.len() != tfs.len() {
            return Err(ZiporaError::invalid_data(
                "doc_ids and tfs must have identical length",
            ));
        }
        if self.terms.len() >= u32::MAX as usize {
            return Err(ZiporaError::invalid_data("term count exceeds u32::MAX - 1"));
        }
        if self.dict.get(term).is_some() {
            return Err(ZiporaError::invalid_data(
                "duplicate term in BmwIndexBuilder",
            ));
        }

        let num_docs = self.fieldnorms.len();
        let mut prev_doc: Option<u32> = None;
        for (&doc_id, &tf) in doc_ids.iter().zip(tfs.iter()) {
            if (doc_id as usize) >= num_docs {
                return Err(ZiporaError::invalid_data(
                    "posting doc_id is out of range (>= num_docs)",
                ));
            }
            if let Some(prev) = prev_doc
                && doc_id <= prev
            {
                return Err(ZiporaError::invalid_data(
                    "posting doc_ids must be strictly increasing",
                ));
            }
            if tf == 0 {
                return Err(ZiporaError::invalid_data(
                    "posting term frequency must be >= 1",
                ));
            }
            prev_doc = Some(doc_id);
        }

        let compact_tfs = CompactTfList::from_tfs(tfs)?;
        let df = doc_ids.len();
        let idf = compute_bm25_idf(num_docs, df);
        let scorer = Bm25BatchScorer::from_owned_norm_table(self.norm_table, idf, self.config.k1);

        let postings = HybridPostingList::from_sorted(doc_ids);
        let num_blocks = df.div_ceil(BMW_BLOCK_SIZE);
        let mut bmax_docs = Vec::with_capacity(num_blocks);
        let mut bmax_scores = Vec::with_capacity(num_blocks);
        let mut max_term_score = 0.0f32;
        let mut best0 = (0u32, -1.0f32);
        let mut best1 = (0u32, -1.0f32);

        for blk_idx in 0..num_blocks {
            let start = blk_idx * BMW_BLOCK_SIZE;
            let end = (start + BMW_BLOCK_SIZE).min(df);
            let mut bmax = 0.0f32;
            for i in start..end {
                let fn_byte = self.fieldnorms[doc_ids[i] as usize];
                let s = if let Some(ref nt64) = self.norm_table_f64 {
                    score_wide_term(nt64, idf, self.config.k1, fn_byte, tfs[i])
                } else {
                    scorer.score(fn_byte, tfs[i])
                };
                if s > bmax {
                    bmax = s;
                }
            }
            if bmax > max_term_score {
                max_term_score = bmax;
            }
            if bmax > best0.1 {
                best1 = best0;
                best0 = (blk_idx as u32, bmax);
            } else if bmax > best1.1 {
                best1 = (blk_idx as u32, bmax);
            }
            bmax_docs.push(doc_ids[end - 1]);
            bmax_scores.push(bmax);
        }

        let tid = self.terms.len() as u32;
        self.dict.insert(term, tid)?;

        let p_bytes = postings.size_bytes();
        let t_bytes = compact_tfs.mem_bytes();
        let bmw_bytes = bmax_docs.len() * std::mem::size_of::<u32>()
            + bmax_scores.len() * std::mem::size_of::<f32>()
            + std::mem::size_of::<[u32; 2]>();

        self.total_postings += df;
        self.postings_bytes += p_bytes;
        self.tf_bytes += t_bytes;
        self.bmw_metadata_bytes += bmw_bytes;

        self.terms.push(TermPostingData {
            postings,
            tfs: compact_tfs,
            block_max_doc_ids: bmax_docs.into_boxed_slice(),
            block_max_scores: bmax_scores.into_boxed_slice(),
            peak_blocks: [best0.0, best1.0],
            max_term_score,
            idf,
            idf_k1p1: idf * (self.config.k1 + 1.0),
        });
        Ok(())
    }

    /// Finalize the immutable [`BmwIndex`], shrinking the term dictionary to fit.
    pub fn build(mut self) -> Result<BmwIndex> {
        self.dict.shrink_to_fit();
        let dict_bytes = self.dict.mem_size();
        let fieldnorm_bytes = self.fieldnorms.len();
        let total_bytes = dict_bytes
            + fieldnorm_bytes
            + self.postings_bytes
            + self.tf_bytes
            + self.bmw_metadata_bytes;
        let stats = IndexStats {
            num_docs: fieldnorm_bytes,
            num_terms: self.terms.len(),
            total_postings: self.total_postings,
            dict_bytes,
            fieldnorm_bytes,
            postings_bytes: self.postings_bytes,
            tf_bytes: self.tf_bytes,
            bmw_metadata_bytes: self.bmw_metadata_bytes,
            total_bytes,
        };
        Ok(BmwIndex {
            config: self.config,
            norm_table: self.norm_table,
            norm_table_f64: self.norm_table_f64,
            dict: self.dict,
            fieldnorms: self.fieldnorms,
            terms: self.terms.into_boxed_slice(),
            stats,
        })
    }
}

/// Immutable in-memory Block-Max WAND BM25 top-K search index.
///
/// Stores a single clamped 256-entry BM25 norm table (`1,024` B) per index (plus an optional
/// `2,048` B wide `f64` table only for extreme `Bm25Config` parameters that could overflow
/// `f32` intermediates) and builds each lead term's [`Bm25BatchScorer`] on the stack per
/// query, avoiding per-term scorer tables.
pub struct BmwIndex {
    config: Bm25Config,
    norm_table: [f32; 256],
    norm_table_f64: Option<Box<[f64; 256]>>,
    dict: DoubleArrayTrieMap<u32>,
    fieldnorms: Box<[u8]>,
    terms: Box<[TermPostingData]>,
    stats: IndexStats,
}

impl BmwIndex {
    /// Score one trailing-term posting on the wide `f64` fallback path.
    #[cold]
    #[inline(never)]
    fn score_term_wide(&self, term: &TermPostingData, fieldnorm_byte: u8, tf: u16) -> f32 {
        if let Some(ref nt64) = self.norm_table_f64 {
            score_wide_term(nt64, term.idf, self.config.k1, fieldnorm_byte, tf)
        } else {
            let tf_f = tf as f32;
            term.idf_k1p1 * tf_f / (tf_f + self.norm_table[fieldnorm_byte as usize])
        }
    }

    /// Score one trailing-term posting using the hoisted fast/wide mode, bit-identical to
    /// the block-max and lead-block scoring paths.
    #[inline]
    fn score_term_mode<const WIDE: bool>(
        &self,
        term: &TermPostingData,
        fieldnorm_byte: u8,
        tf: u16,
    ) -> f32 {
        if WIDE {
            self.score_term_wide(term, fieldnorm_byte, tf)
        } else {
            let tf_f = tf as f32;
            term.idf_k1p1 * tf_f / (tf_f + self.norm_table[fieldnorm_byte as usize])
        }
    }

    /// Score one decoded block on the wide `f64` fallback path.
    #[cold]
    #[inline(never)]
    fn score_block_wide(
        &self,
        term: &TermPostingData,
        count: usize,
        block: &mut AlignedBlockScratch,
    ) {
        if let Some(ref nt64) = self.norm_table_f64 {
            for i in 0..count {
                block.scores[i] = score_wide_term(
                    nt64,
                    term.idf,
                    self.config.k1,
                    self.fieldnorms[block.docs[i] as usize],
                    block.tfs[i],
                );
            }
        }
    }

    /// Score one decoded block (`count <= BMW_BLOCK_SIZE`) into `block.scores[..count]` using
    /// the hoisted fast SIMD `Bm25BatchScorer` path or the cold wide `f64` fallback.
    #[inline]
    fn score_block_mode<const WIDE: bool>(
        &self,
        term: &TermPostingData,
        scorer: &Bm25BatchScorer<'static>,
        count: usize,
        block: &mut AlignedBlockScratch,
    ) {
        if WIDE {
            self.score_block_wide(term, count, block);
        } else {
            scorer.batch_score_with_prefetch(
                &self.fieldnorms,
                &block.docs[..count],
                &block.tfs[..count],
                &mut block.scores[..count],
            );
        }
    }

    /// Score one decoded block using dynamic dispatch (used by single-term helpers).
    #[inline]
    fn score_block_into(
        &self,
        term: &TermPostingData,
        scorer: &Bm25BatchScorer<'static>,
        count: usize,
        block: &mut AlignedBlockScratch,
    ) {
        if self.norm_table_f64.is_some() {
            self.score_block_wide(term, count, block);
        } else {
            scorer.batch_score_with_prefetch(
                &self.fieldnorms,
                &block.docs[..count],
                &block.tfs[..count],
                &mut block.scores[..count],
            );
        }
    }

    /// Execute a top-K OR-disjunction BM25 query. Repeated query terms are counted once.
    ///
    /// Initial heap/output pre-allocation is capped (`top_k.min(self.num_docs()).min(1024)`)
    /// so huge `top_k` values (such as `usize::MAX`) never panic or over-allocate.
    pub fn search(&self, query_terms: &[&[u8]], top_k: usize) -> Vec<ScoredDoc> {
        let effective_k = top_k.min(self.num_docs());
        let init_cap = effective_k.min(MAX_INITIAL_TOPK_CAP);
        let mut scratch = SearchScratch::with_top_k_capacity(init_cap);
        let mut out = Vec::with_capacity(init_cap);
        self.search_with_scratch(query_terms, effective_k, &mut scratch, &mut out);
        out
    }

    /// Execute a top-K OR-disjunction BM25 query reusing caller-supplied `scratch` and `out`.
    /// Repeated query terms are counted once; unknown terms are ignored.
    pub fn search_with_scratch(
        &self,
        query_terms: &[&[u8]],
        top_k: usize,
        scratch: &mut SearchScratch,
        out: &mut Vec<ScoredDoc>,
    ) {
        out.clear();
        let effective_k = top_k.min(self.num_docs());
        if effective_k == 0 || query_terms.is_empty() || self.terms.is_empty() {
            return;
        }
        scratch.term_ids.clear();
        for &qt in query_terms {
            if let Some(tid) = self.dict.get(qt) {
                let idx = tid as usize;
                if idx < self.terms.len() && !self.terms[idx].postings.is_empty() {
                    scratch.term_ids.push(idx);
                }
            }
        }
        self.execute_resolved_query(effective_k, scratch, out);
    }

    /// Like [`BmwIndex::search_with_scratch`], taking pre-resolved term IDs from
    /// [`BmwIndex::lookup_term`]. Any `tid as usize >= self.num_terms()` is silently ignored,
    /// and repeated term IDs are counted once.
    pub fn search_term_ids_with_scratch(
        &self,
        term_ids: &[u32],
        top_k: usize,
        scratch: &mut SearchScratch,
        out: &mut Vec<ScoredDoc>,
    ) {
        out.clear();
        let effective_k = top_k.min(self.num_docs());
        if effective_k == 0 || term_ids.is_empty() || self.terms.is_empty() {
            return;
        }
        scratch.term_ids.clear();
        for &tid in term_ids {
            let idx = tid as usize;
            if idx < self.terms.len() && !self.terms[idx].postings.is_empty() {
                scratch.term_ids.push(idx);
            }
        }
        self.execute_resolved_query(effective_k, scratch, out);
    }

    /// Look up a term's dense `u32` ID in the trie dictionary.
    #[inline]
    pub fn lookup_term(&self, term: &[u8]) -> Option<u32> {
        self.dict.get(term)
    }

    /// Number of indexed documents.
    #[inline]
    pub fn num_docs(&self) -> usize {
        self.stats.num_docs
    }

    /// Number of indexed terms (including terms with empty posting lists).
    #[inline]
    pub fn num_terms(&self) -> usize {
        self.stats.num_terms
    }

    /// Total number of postings across all terms.
    #[inline]
    pub fn total_postings(&self) -> usize {
        self.stats.total_postings
    }

    /// BM25 hyperparameters used to build this index.
    #[inline]
    pub fn bm25_config(&self) -> Bm25Config {
        self.config
    }

    /// Detailed memory and posting statistics.
    #[inline]
    pub fn stats(&self) -> IndexStats {
        self.stats
    }

    /// Total in-memory footprint in bytes:
    /// `size_of::<BmwIndex>() + wide_norm_bytes + stats().total_bytes + num_terms() * size_of::<TermPostingData>()`
    /// (covers the fixed index header, optional `2,048` B wide `f64` norm table on extreme
    /// configs, all five logical payload components, and the per-term `TermPostingData` array).
    #[inline]
    pub fn mem_size(&self) -> usize {
        let wide_norm_bytes = if self.norm_table_f64.is_some() {
            std::mem::size_of::<[f64; 256]>()
        } else {
            0
        };
        std::mem::size_of::<Self>()
            + wide_norm_bytes
            + self.stats.total_bytes
            + self.terms.len() * std::mem::size_of::<TermPostingData>()
    }

    fn execute_resolved_query(
        &self,
        top_k: usize,
        scratch: &mut SearchScratch,
        out: &mut Vec<ScoredDoc>,
    ) {
        if scratch.term_ids.len() > 1 {
            scratch.term_ids.sort_unstable();
            scratch.term_ids.dedup();
        }
        if scratch.term_ids.is_empty() {
            return;
        }
        scratch.collector.reset(top_k);
        if scratch.term_ids.len() == 1 {
            let tid = scratch.term_ids[0];
            self.search_single_term(tid, &mut scratch.block, &mut scratch.collector);
        } else {
            self.search_multi_term_bmw(scratch);
        }
        scratch.collector.drain_sorted_into(out);
    }

    fn score_single_block_direct(
        &self,
        term: &TermPostingData,
        scorer: &Bm25BatchScorer<'static>,
        blk_idx: usize,
        block: &mut AlignedBlockScratch,
        collector: &mut TopKCollector,
    ) {
        let df = term.postings.len();
        let start = blk_idx * BMW_BLOCK_SIZE;
        if start >= df {
            return;
        }
        let end = (start + BMW_BLOCK_SIZE).min(df);
        let count = end - start;

        match &term.postings {
            HybridPostingList::Dense(slice) => {
                block.docs[..count].copy_from_slice(&slice[start..end]);
            }
            HybridPostingList::Clustered(cef) => {
                let first_doc = cef.get(start).unwrap_or(0) as u32;
                let last_doc = term.block_max_doc_ids[blk_idx];
                if last_doc - first_doc == (count - 1) as u32 {
                    for (i, slot) in block.docs[..count].iter_mut().enumerate() {
                        *slot = first_doc + i as u32;
                    }
                } else {
                    for (i, slot) in block.docs[..count].iter_mut().enumerate() {
                        *slot = cef.get(start + i).unwrap_or(0) as u32;
                    }
                }
            }
            other => {
                if let Some((mut cur, mut cur_idx, mut cur_doc)) = HybridCursor::new(other) {
                    if cur_idx < start {
                        let min_target = if blk_idx > 0 {
                            term.block_max_doc_ids[blk_idx - 1].saturating_add(1)
                        } else {
                            0
                        };
                        if let Some((i, d)) = cur.advance_to_geq(min_target) {
                            cur_idx = i;
                            cur_doc = d;
                        }
                        while cur_idx < start {
                            if let Some((i, d)) = cur.advance() {
                                cur_idx = i;
                                cur_doc = d;
                            } else {
                                break;
                            }
                        }
                    }
                    for slot in &mut block.docs[..count] {
                        *slot = cur_doc;
                        if let Some((i, d)) = cur.advance() {
                            cur_idx = i;
                            cur_doc = d;
                        }
                    }
                    let _ = cur_idx;
                }
            }
        }

        term.tfs.decode_block(blk_idx, count, &mut block.tfs);
        self.score_block_into(term, scorer, count, block);

        let filter_theta = collector.single_term_filter_threshold();
        let (mut mask, _) =
            simd_block_filter(&block.docs[..count], &block.scores[..count], filter_theta);
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            collector.push(block.docs[bit], block.scores[bit]);
        }
    }

    fn search_single_term(
        &self,
        tid: usize,
        block: &mut AlignedBlockScratch,
        collector: &mut TopKCollector,
    ) {
        let term = &self.terms[tid];
        let df = term.postings.len();
        if df == 0 {
            return;
        }
        let scorer =
            Bm25BatchScorer::from_owned_norm_table(self.norm_table, term.idf, self.config.k1);
        let num_blocks = term.block_max_scores.len();

        let mut primed_0 = usize::MAX;
        let mut primed_1 = usize::MAX;
        if num_blocks > 2 {
            primed_0 = term.peak_blocks[0] as usize;
            self.score_single_block_direct(term, &scorer, primed_0, block, collector);
            let p1 = term.peak_blocks[1] as usize;
            if p1 != primed_0 && !collector.single_term_can_skip(term.block_max_scores[p1]) {
                primed_1 = p1;
                self.score_single_block_direct(term, &scorer, primed_1, block, collector);
            }
        }

        let dense_slice = match &term.postings {
            HybridPostingList::Dense(v) => Some(v.as_slice()),
            _ => None,
        };
        let mut cursor_opt = if dense_slice.is_none() {
            HybridCursor::new(&term.postings)
        } else {
            None
        };

        for blk_idx in 0..num_blocks {
            if blk_idx == primed_0 || blk_idx == primed_1 {
                continue;
            }
            if collector.single_term_can_skip(term.block_max_scores[blk_idx]) {
                continue;
            }

            let start = blk_idx * BMW_BLOCK_SIZE;
            let end = (start + BMW_BLOCK_SIZE).min(df);
            let count = end - start;

            if let Some(slice) = dense_slice {
                block.docs[..count].copy_from_slice(&slice[start..end]);
            } else if let Some((ref mut cur, ref mut cur_idx, ref mut cur_doc)) = cursor_opt {
                if *cur_idx < start {
                    let min_target = if blk_idx > 0 {
                        term.block_max_doc_ids[blk_idx - 1].saturating_add(1)
                    } else {
                        0
                    };
                    if let Some((i, d)) = cur.advance_to_geq(min_target) {
                        *cur_idx = i;
                        *cur_doc = d;
                    }
                    while *cur_idx < start {
                        if let Some((i, d)) = cur.advance() {
                            *cur_idx = i;
                            *cur_doc = d;
                        } else {
                            break;
                        }
                    }
                }
                for slot in &mut block.docs[..count] {
                    *slot = *cur_doc;
                    if let Some((i, d)) = cur.advance() {
                        *cur_idx = i;
                        *cur_doc = d;
                    }
                }
            }

            term.tfs.decode_block(blk_idx, count, &mut block.tfs);
            self.score_block_into(term, &scorer, count, block);

            let filter_theta = collector.single_term_filter_threshold();
            let (mut mask, _) =
                simd_block_filter(&block.docs[..count], &block.scores[..count], filter_theta);
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                collector.push(block.docs[bit], block.scores[bit]);
            }
        }
    }

    fn init_cursor_slots<'a>(&'a self, tids: &[usize], slots: &mut [TermCursorSlot<'a>]) {
        for (slot, &tid) in slots.iter_mut().zip(tids.iter()) {
            let term = &self.terms[tid];
            *slot = HybridCursor::new(&term.postings)
                .map(|(cur, idx, first_doc)| (term, cur, idx, first_doc, 0));
        }
    }

    #[inline]
    fn gallop_tail_bmax(slot: &mut TermCursorSlot<'_>, doc_id: u32) -> f32 {
        if let Some((t_term, _, _, ref mut t_doc, ref mut t_blk)) = *slot {
            if *t_doc < doc_id && !simd_gallop_to(&t_term.block_max_doc_ids, t_blk, doc_id) {
                *t_doc = u32::MAX;
            }
            if *t_doc != u32::MAX {
                return t_term.block_max_scores[*t_blk];
            }
        }
        0.0
    }

    #[inline]
    fn doc_seen_in_prev(prev_cursors: &mut [TermCursorSlot<'_>], doc_id: u32) -> bool {
        for p_slot in prev_cursors.iter_mut().flatten() {
            let (p_term, ref mut p_cur, ref mut p_post_idx, ref mut p_doc, ref mut p_blk) = *p_slot;
            if *p_doc < doc_id {
                if !simd_gallop_to(&p_term.block_max_doc_ids, p_blk, doc_id) {
                    *p_doc = u32::MAX;
                } else if let Some((i, d)) = p_cur.advance_to_geq(doc_id) {
                    *p_post_idx = i;
                    *p_doc = d;
                } else {
                    *p_doc = u32::MAX;
                }
            }
            if *p_doc == doc_id {
                return true;
            }
        }
        false
    }

    #[inline]
    fn score_tail_slot<const WIDE: bool>(
        &self,
        slot: &mut TermCursorSlot<'_>,
        doc_id: u32,
        norm_id: u8,
    ) -> f64 {
        if let Some((t_term, ref mut t_cur, ref mut t_post_idx, ref mut t_doc, _)) = *slot {
            if *t_doc < doc_id {
                if let Some((i, d)) = t_cur.advance_to_geq(doc_id) {
                    *t_post_idx = i;
                    *t_doc = d;
                } else {
                    *t_doc = u32::MAX;
                }
            }
            if *t_doc == doc_id {
                let tf = t_term.tfs.get(*t_post_idx);
                return self.score_term_mode::<WIDE>(t_term, norm_id, tf) as f64;
            }
        }
        0.0
    }

    fn eval_lead_block_pass<'idx, 'sc>(
        &'idx self,
        ctx: &LeadPassCtx<'idx, 'sc>,
        prev_cursors: &mut [TermCursorSlot<'idx>],
        tail_cursors: &mut [TermCursorSlot<'idx>],
        tail_bounds: &mut TailBounds<'_>,
        block: &mut AlignedBlockScratch,
        collector: &mut TopKCollector,
    ) {
        if self.norm_table_f64.is_some() {
            self.eval_lead_block_pass_impl::<true>(
                ctx,
                prev_cursors,
                tail_cursors,
                tail_bounds,
                block,
                collector,
            );
        } else {
            self.eval_lead_block_pass_impl::<false>(
                ctx,
                prev_cursors,
                tail_cursors,
                tail_bounds,
                block,
                collector,
            );
        }
    }

    fn eval_lead_block_pass_impl<'idx, 'sc, const WIDE: bool>(
        &'idx self,
        ctx: &LeadPassCtx<'idx, 'sc>,
        prev_cursors: &mut [TermCursorSlot<'idx>],
        tail_cursors: &mut [TermCursorSlot<'idx>],
        tail_bounds: &mut TailBounds<'_>,
        block: &mut AlignedBlockScratch,
        collector: &mut TopKCollector,
    ) {
        let lead_term = ctx.lead_term;
        let df = lead_term.postings.len();
        let num_blocks = lead_term.block_max_scores.len();
        let n_tail = tail_cursors.len();
        let rem_factor = exact_prune_factor(n_tail);

        let dense_slice = match &lead_term.postings {
            HybridPostingList::Dense(v) => Some(v.as_slice()),
            _ => None,
        };
        let mut lead_cursor = if dense_slice.is_none() {
            HybridCursor::new(&lead_term.postings)
        } else {
            None
        };

        let pass_len = if ctx.only_peaks {
            if ctx.p0 == ctx.p1 { 1 } else { 2 }
        } else {
            num_blocks
        };

        let mut cached_floor_bits = f64::NAN.to_bits();
        let mut cached_filter_theta = f32::NEG_INFINITY;

        for step_idx in 0..pass_len {
            let blk_idx = if ctx.only_peaks {
                if step_idx == 0 { ctx.p0 } else { ctx.p1 }
            } else {
                if step_idx == ctx.p0 || step_idx == ctx.p1 {
                    continue;
                }
                step_idx
            };

            let blk_floor = collector.prune_floor_f64();
            // Site 2 — Lead block skip:
            if can_prune_with_factor(
                lead_term.block_max_scores[blk_idx] as f64,
                ctx.rem_upper,
                n_tail,
                rem_factor,
                blk_floor,
            ) {
                continue;
            }

            let start = blk_idx * BMW_BLOCK_SIZE;
            let end = (start + BMW_BLOCK_SIZE).min(df);
            let count = end - start;

            if let Some(slice) = dense_slice {
                block.docs[..count].copy_from_slice(&slice[start..end]);
            } else if let Some((ref mut cur, ref mut cur_idx, ref mut cur_doc)) = lead_cursor {
                if *cur_idx < start {
                    let min_target = if blk_idx > 0 {
                        lead_term.block_max_doc_ids[blk_idx - 1].saturating_add(1)
                    } else {
                        0
                    };
                    if let Some((i, d)) = cur.advance_to_geq(min_target) {
                        *cur_idx = i;
                        *cur_doc = d;
                    }
                    while *cur_idx < start {
                        if let Some((i, d)) = cur.advance() {
                            *cur_idx = i;
                            *cur_doc = d;
                        } else {
                            break;
                        }
                    }
                }
                for slot in &mut block.docs[..count] {
                    *slot = *cur_doc;
                    if let Some((i, d)) = cur.advance() {
                        *cur_idx = i;
                        *cur_doc = d;
                    }
                }
            }

            lead_term.tfs.decode_block(blk_idx, count, &mut block.tfs);
            self.score_block_mode::<WIDE>(lead_term, ctx.lead_scorer, count, block);

            let cur_floor_bits = blk_floor.to_bits();
            if cur_floor_bits != cached_floor_bits {
                cached_filter_theta =
                    multi_term_simd_filter_threshold(collector, ctx.rem_upper, n_tail);
                cached_floor_bits = cur_floor_bits;
            }
            let (mut mask, _) = simd_block_filter(
                &block.docs[..count],
                &block.scores[..count],
                cached_filter_theta,
            );

            'doc_loop: while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let doc_id = block.docs[bit];
                let mut acc_score = block.scores[bit] as f64;

                let doc_floor = collector.prune_floor_f64();
                // Site 3 — Per-doc global suffix check:
                if can_prune_with_factor(acc_score, ctx.rem_upper, n_tail, rem_factor, doc_floor) {
                    continue;
                }

                match n_tail {
                    0 => {
                        if Self::doc_seen_in_prev(prev_cursors, doc_id) {
                            continue 'doc_loop;
                        }
                    }
                    1 => {
                        let bmax0 = Self::gallop_tail_bmax(&mut tail_cursors[0], doc_id);
                        // Site 4 — Pre-tail block-max check (exact single tail, no suffix write):
                        if can_prune_with_factor(acc_score, bmax0 as f64, 1, rem_factor, doc_floor)
                        {
                            continue 'doc_loop;
                        }
                        if Self::doc_seen_in_prev(prev_cursors, doc_id) {
                            continue 'doc_loop;
                        }
                        if bmax0 != 0.0 {
                            let norm_id = self.fieldnorms[doc_id as usize];
                            acc_score +=
                                self.score_tail_slot::<WIDE>(&mut tail_cursors[0], doc_id, norm_id);
                        }
                    }
                    2 => {
                        let bmax0 = Self::gallop_tail_bmax(&mut tail_cursors[0], doc_id);
                        let bmax1 = Self::gallop_tail_bmax(&mut tail_cursors[1], doc_id);
                        // Site 4 — Pre-tail block-max check (exact pair sum, no suffix write):
                        if can_prune_with_factor(
                            acc_score,
                            (bmax0 as f64) + (bmax1 as f64),
                            2,
                            rem_factor,
                            doc_floor,
                        ) {
                            continue 'doc_loop;
                        }
                        if Self::doc_seen_in_prev(prev_cursors, doc_id) {
                            continue 'doc_loop;
                        }
                        if bmax0 != 0.0 || bmax1 != 0.0 {
                            let norm_id = self.fieldnorms[doc_id as usize];
                            if bmax0 != 0.0 {
                                acc_score += self.score_tail_slot::<WIDE>(
                                    &mut tail_cursors[0],
                                    doc_id,
                                    norm_id,
                                );
                                // Site 5 — In-loop tail check after first of two tail terms:
                                if can_prune_with_factor(
                                    acc_score,
                                    bmax1 as f64,
                                    1,
                                    EXACT_PRUNE_FACTORS[1],
                                    doc_floor,
                                ) {
                                    continue 'doc_loop;
                                }
                            }
                            if bmax1 != 0.0 {
                                acc_score += self.score_tail_slot::<WIDE>(
                                    &mut tail_cursors[1],
                                    doc_id,
                                    norm_id,
                                );
                            }
                        }
                    }
                    _ => {
                        let mut tail_bmax_sum = 0.0f64;
                        for (t_slot, bmax_slot) in
                            tail_cursors.iter_mut().zip(tail_bounds.blk_max.iter_mut())
                        {
                            let bmax = Self::gallop_tail_bmax(t_slot, doc_id);
                            *bmax_slot = bmax;
                            tail_bmax_sum += bmax as f64;
                        }
                        // Site 4 — Pre-tail block-max check (before writing suffix array):
                        if can_prune_with_factor(
                            acc_score,
                            tail_bmax_sum,
                            n_tail,
                            rem_factor,
                            doc_floor,
                        ) {
                            continue 'doc_loop;
                        }
                        if Self::doc_seen_in_prev(prev_cursors, doc_id) {
                            continue 'doc_loop;
                        }

                        if tail_bmax_sum > 0.0 {
                            // Deferred suffix fill only for docs surviving Site 4 and duplicate rejection:
                            tail_bounds.suffix_max[n_tail] = 0.0;
                            for j in (1..n_tail).rev() {
                                tail_bounds.suffix_max[j] =
                                    tail_bounds.suffix_max[j + 1] + (tail_bounds.blk_max[j] as f64);
                            }

                            let norm_id = self.fieldnorms[doc_id as usize];
                            let last_j = n_tail - 1;
                            for (j, (t_slot, &bmax)) in tail_cursors
                                .iter_mut()
                                .zip(tail_bounds.blk_max.iter())
                                .enumerate()
                            {
                                if bmax == 0.0 {
                                    continue;
                                }
                                acc_score += self.score_tail_slot::<WIDE>(t_slot, doc_id, norm_id);
                                // Site 5 — In-loop tail check (skip redundant check on fully scored last term):
                                if j < last_j {
                                    let rem_terms = last_j - j;
                                    if can_prune_with_factor(
                                        acc_score,
                                        tail_bounds.suffix_max[j + 1],
                                        rem_terms,
                                        exact_prune_factor(rem_terms),
                                        doc_floor,
                                    ) {
                                        continue 'doc_loop;
                                    }
                                }
                            }
                        }
                    }
                }

                collector.push(doc_id, saturate_f64_to_f32(acc_score));
            }
        }
    }

    fn search_multi_term_bmw(&self, scratch: &mut SearchScratch) {
        let m = scratch.term_ids.len();
        // Canonical deterministic order: `max_term_score DESC`, then `tid ASC` (allocation-free).
        scratch.term_ids.sort_unstable_by(|&a, &b| {
            self.terms[b]
                .max_term_score
                .total_cmp(&self.terms[a].max_term_score)
                .then_with(|| a.cmp(&b))
        });

        scratch.suffix_max.resize(m + 1, 0.0);
        scratch.suffix_max[m] = 0.0;
        for i in (0..m).rev() {
            scratch.suffix_max[i] =
                scratch.suffix_max[i + 1] + (self.terms[scratch.term_ids[i]].max_term_score as f64);
        }
        scratch.tail_blk_max.resize(m, 0.0);
        scratch.tail_suffix_bmax.resize(m + 1, 0.0);

        let mut cursor_buf: Vec<TermCursorSlot<'_>> = Vec::new();
        if m > 8 {
            cursor_buf.resize_with(m - 1, || None);
        }

        for lead_pos in 0..m {
            let lead_rem = m - lead_pos;
            // Site 1 — Outer lead break:
            if can_prune_with_factor(
                0.0,
                scratch.suffix_max[lead_pos],
                lead_rem,
                exact_prune_factor(lead_rem),
                scratch.collector.prune_floor_f64(),
            ) {
                break;
            }

            let lead_tid = scratch.term_ids[lead_pos];
            let lead_term = &self.terms[lead_tid];
            let lead_scorer = Bm25BatchScorer::from_owned_norm_table(
                self.norm_table,
                lead_term.idf,
                self.config.k1,
            );
            let num_blocks = lead_term.block_max_scores.len();
            let rem_upper = scratch.suffix_max[lead_pos + 1];
            let n_tail = m - (lead_pos + 1);
            let prev_tids = &scratch.term_ids[..lead_pos];
            let tail_tids = &scratch.term_ids[(lead_pos + 1)..m];
            let mut tail_bounds = TailBounds {
                blk_max: &mut scratch.tail_blk_max[..n_tail],
                suffix_max: &mut scratch.tail_suffix_bmax[..=n_tail],
            };

            let (use_peaks, p0, p1) = if num_blocks > 4 {
                let b0 = lead_term.peak_blocks[0] as usize;
                let b1 = lead_term.peak_blocks[1] as usize;
                (true, b0.min(b1), b0.max(b1))
            } else {
                (false, usize::MAX, usize::MAX)
            };

            let passes: &[(bool, usize, usize)] = if use_peaks {
                &[(true, p0, p1), (false, p0, p1)]
            } else {
                &[(false, usize::MAX, usize::MAX)]
            };

            for &(only_peaks, pass_p0, pass_p1) in passes {
                let ctx = LeadPassCtx {
                    lead_term,
                    lead_scorer: &lead_scorer,
                    rem_upper,
                    only_peaks,
                    p0: pass_p0,
                    p1: pass_p1,
                };
                if m <= 8 {
                    let mut prev_arr: [TermCursorSlot<'_>; 8] = Default::default();
                    let mut tail_arr: [TermCursorSlot<'_>; 8] = Default::default();
                    self.init_cursor_slots(prev_tids, &mut prev_arr[..lead_pos]);
                    self.init_cursor_slots(tail_tids, &mut tail_arr[..n_tail]);
                    self.eval_lead_block_pass(
                        &ctx,
                        &mut prev_arr[..lead_pos],
                        &mut tail_arr[..n_tail],
                        &mut tail_bounds,
                        &mut scratch.block,
                        &mut scratch.collector,
                    );
                } else {
                    let (prev_slots, tail_slots) = cursor_buf.split_at_mut(lead_pos);
                    self.init_cursor_slots(prev_tids, prev_slots);
                    self.init_cursor_slots(tail_tids, tail_slots);
                    self.eval_lead_block_pass(
                        &ctx,
                        prev_slots,
                        tail_slots,
                        &mut tail_bounds,
                        &mut scratch.block,
                        &mut scratch.collector,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exhaustive_bm25(
        doc_lengths: &[u32],
        config: Bm25Config,
        postings: &[(&[u8], Vec<u32>, Vec<u16>)],
        query_terms: &[&[u8]],
        top_k: usize,
    ) -> Vec<ScoredDoc> {
        if top_k == 0 || doc_lengths.is_empty() {
            return Vec::new();
        }
        // Mirror the exact zero-average rule (`ratio = 0.0` when `avg_dl_64 == 0.0`),
        // `f64` `ln_1p` IDF, wide/fast selection, canonical `(max_term_score DESC, tid ASC)`
        // order, `f64` accumulation, and `f32::MAX` saturation.
        let sum_dl: u64 = doc_lengths.iter().map(|&d| d as u64).sum();
        let avg_dl_64 = sum_dl as f64 / doc_lengths.len() as f64;
        let (norm_table, norm_table_f64) = build_norm_tables(doc_lengths, config);
        let fieldnorms: Vec<u8> = doc_lengths
            .iter()
            .map(|&d| FieldnormEncoder::encode(d))
            .collect();

        let mut unique_tids: Vec<usize> = Vec::new();
        for &qt in query_terms {
            if let Some(pos) = postings.iter().position(|(t, _, _)| *t == qt)
                && !postings[pos].1.is_empty()
                && !unique_tids.contains(&pos)
            {
                unique_tids.push(pos);
            }
        }
        let _ = avg_dl_64;

        // Compute per-term IDF and max_term_score so we can sort in canonical order.
        let mut term_meta: Vec<(usize, f32, f32)> = Vec::with_capacity(unique_tids.len());
        for &tid in &unique_tids {
            let (_, ref docs, ref tfs) = postings[tid];
            let idf = compute_bm25_idf(doc_lengths.len(), docs.len());
            let scorer = Bm25BatchScorer::new(&norm_table, idf, config.k1);
            let mut max_s = 0.0f32;
            for (&doc_id, &tf) in docs.iter().zip(tfs.iter()) {
                let fn_b = fieldnorms[doc_id as usize];
                let s = if let Some(ref nt64) = norm_table_f64 {
                    score_wide_term(nt64, idf, config.k1, fn_b, tf)
                } else {
                    scorer.score(fn_b, tf)
                };
                if s > max_s {
                    max_s = s;
                }
            }
            term_meta.push((tid, idf, max_s));
        }
        term_meta.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut doc_scores = vec![0.0f64; doc_lengths.len()];
        let mut matched = vec![false; doc_lengths.len()];
        for (tid, idf, _) in term_meta {
            let (_, ref docs, ref tfs) = postings[tid];
            let scorer = Bm25BatchScorer::new(&norm_table, idf, config.k1);
            for (&doc_id, &tf) in docs.iter().zip(tfs.iter()) {
                let d = doc_id as usize;
                let fn_b = fieldnorms[d];
                let contrib = if let Some(ref nt64) = norm_table_f64 {
                    score_wide_term(nt64, idf, config.k1, fn_b, tf)
                } else {
                    scorer.score(fn_b, tf)
                };
                doc_scores[d] += contrib as f64;
                matched[d] = true;
            }
        }

        let mut hits: Vec<ScoredDoc> = (0..doc_lengths.len())
            .filter(|&d| matched[d])
            .map(|d| ScoredDoc {
                doc_id: d as u32,
                score: saturate_f64_to_f32(doc_scores[d]),
            })
            .collect();
        hits.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits.truncate(top_k);
        hits
    }

    /// Guards practical `BmwIndexBuilder` validation checks (`k1`, `b`, length mismatch,
    /// duplicate/decreasing `doc_id`, `doc_id >= num_docs`, `tf == 0`, duplicate term),
    /// error atomicity (failed `add_term` must not insert into `dict`), empty posting lists,
    /// and `IndexStats` / `mem_size` invariants (including per-term `TermPostingData`
    /// accounting). Three multi-gigabyte capacity limits (`doc_lengths.len() > u32::MAX`,
    /// `terms.len() >= u32::MAX`, and `CompactTfList` payload `>= 512 MiB`) are impractical
    /// to allocate in unit tests and are checked by code inspection. Fails if any tested
    /// validation branch or memory accounting formula is broken.
    #[test]
    fn test_bmw_builder_rejects_invalid_inputs_atomically() {
        assert!(BmwIndexBuilder::with_config(&[10], Bm25Config { k1: -0.1, b: 0.75 }).is_err());
        assert!(
            BmwIndexBuilder::with_config(
                &[10],
                Bm25Config {
                    k1: f32::NAN,
                    b: 0.75
                }
            )
            .is_err()
        );
        assert!(
            BmwIndexBuilder::with_config(
                &[10],
                Bm25Config {
                    k1: f32::INFINITY,
                    b: 0.75
                }
            )
            .is_err()
        );
        assert!(BmwIndexBuilder::with_config(&[10], Bm25Config { k1: 1.2, b: -0.01 }).is_err());
        assert!(BmwIndexBuilder::with_config(&[10], Bm25Config { k1: 1.2, b: 1.01 }).is_err());
        assert!(
            BmwIndexBuilder::with_config(
                &[10],
                Bm25Config {
                    k1: 1.2,
                    b: f32::NAN
                }
            )
            .is_err()
        );
        assert!(
            BmwIndexBuilder::with_config(
                &[10],
                Bm25Config {
                    k1: 1.2,
                    b: f32::INFINITY
                }
            )
            .is_err()
        );

        let mut b = BmwIndexBuilder::new(&[10, 20, 30]).unwrap();
        assert!(b.add_term(b"a", &[0, 1], &[1]).is_err());
        assert!(b.add_term(b"a", &[1, 1], &[1, 1]).is_err());
        assert!(b.add_term(b"a", &[2, 1], &[1, 1]).is_err());
        assert!(b.add_term(b"a", &[0, 3], &[1, 1]).is_err());
        assert!(b.add_term(b"a", &[0, 1], &[1, 0]).is_err());

        // None of the rejected attempts above may have inserted "a" into `dict`:
        b.add_term(b"a", &[0, 2], &[1, 3]).unwrap();
        assert!(b.add_term(b"a", &[1], &[1]).is_err());

        // Empty posting list is allowed and never matches:
        b.add_term(b"empty", &[], &[]).unwrap();
        let idx = b.build().unwrap();
        assert_eq!(idx.num_docs(), 3);
        assert_eq!(idx.num_terms(), 2);
        assert_eq!(idx.total_postings(), 2);
        let st = idx.stats();
        assert_eq!(
            st.total_bytes,
            st.dict_bytes
                + st.fieldnorm_bytes
                + st.postings_bytes
                + st.tf_bytes
                + st.bmw_metadata_bytes
        );
        assert_eq!(
            idx.mem_size(),
            std::mem::size_of::<BmwIndex>()
                + st.total_bytes
                + idx.num_terms() * std::mem::size_of::<TermPostingData>()
        );
        assert!(
            (st.postings_plus_bmw_bytes_per_posting()
                - (st.postings_bytes + st.tf_bytes + st.bmw_metadata_bytes) as f64 / 2.0)
                .abs()
                < 1e-12
        );
        assert!(idx.lookup_term(b"empty").is_some());
        assert!(idx.search(&[b"empty"], 5).is_empty());
        assert_eq!(idx.search(&[b"empty", b"a"], 5), idx.search(&[b"a"], 5));
    }

    /// Guards zero-document index construction (`doc_lengths = &[]`), rejection of `doc_id = 0`
    /// when `num_docs == 0`, empty-corpus search, and zero-posting `IndexStats` ratios returning
    /// `0.0` (never `NaN`). Note: `FieldnormEncoder::build_norm_table` already handles
    /// `avg_dl == 0.0`, while `with_config`'s empty-slice branch avoids `0.0 / 0.0 = NaN` in
    /// `avg_dl`. Fails if empty-corpus construction, range rejection, or `total_postings == 0`
    /// guards are removed.
    #[test]
    fn test_bmw_zero_doc_index_edge_case() {
        let mut b = BmwIndexBuilder::new(&[]).unwrap();
        assert!(b.add_term(b"bad", &[0], &[1]).is_err());
        b.add_term(b"empty", &[], &[]).unwrap();
        let idx = b.build().unwrap();
        assert_eq!(idx.num_docs(), 0);
        assert_eq!(idx.num_terms(), 1);
        assert_eq!(idx.total_postings(), 0);
        assert!(idx.search(&[b"empty"], 10).is_empty());
        let st = idx.stats();
        assert_eq!(st.postings_bytes_per_posting(), 0.0);
        assert_eq!(st.postings_plus_bmw_bytes_per_posting(), 0.0);
        assert_eq!(st.total_bytes_per_posting(), 0.0);
    }

    /// Guards indexing and scoring when every document has length `0` (`avg_dl == 0.0`).
    /// Fails if `build_norm_table` or BM25 scoring produces `NaN`/`Inf` or diverges from
    /// exhaustive BM25.
    #[test]
    fn test_bmw_all_zero_doc_lengths_edge_case() {
        let zero_lens = [0u32; 80];
        let docs0: Vec<u32> = (0..80).step_by(2).collect();
        let tfs0: Vec<u16> = (0..docs0.len()).map(|i| 1 + (i % 5) as u16).collect();
        let docs1: Vec<u32> = (0..80).step_by(3).collect();
        let tfs1: Vec<u16> = vec![2u16; docs1.len()];
        let mut b = BmwIndexBuilder::new(&zero_lens).unwrap();
        b.add_term(b"z0", &docs0, &tfs0).unwrap();
        b.add_term(b"z1", &docs1, &tfs1).unwrap();
        let idx = b.build().unwrap();
        let got = idx.search(&[b"z0", b"z1"], 10);
        let want = exhaustive_bm25(
            &zero_lens,
            Bm25Config::default(),
            &[(b"z0", docs0, tfs0), (b"z1", docs1, tfs1)],
            &[b"z0", b"z1"],
            10,
        );
        assert_eq!(got.len(), want.len());
        assert!(!got.is_empty());
        for (g, w) in got.iter().zip(want.iter()) {
            assert!(g.score.is_finite() && g.score > 0.0);
            assert!((g.score - w.score).abs() < 1e-4);
            assert_eq!(g.doc_id, w.doc_id);
        }
    }

    /// Guards exactness of Block-Max WAND across 1..=8 terms (stack-inline cursor path)
    /// and 12 terms (`m > 8` heap cursor fallback), plus lossless `tf = u16::MAX` scoring.
    /// Fails if BMW pruning drops a top-K hit, if the `m > 8` branch is broken, or if
    /// `tf = u16::MAX` is clamped to `u8`.
    #[test]
    fn test_bmw_queries_1_to_8_and_12_terms_and_max_tf_match_exhaustive() {
        let num_docs = 600usize;
        let doc_lengths: Vec<u32> = (0..num_docs)
            .map(|d| 10 + ((d * 37) % 180) as u32)
            .collect();
        let names: Vec<String> = (0..12).map(|i| format!("term_{i:02}")).collect();
        let mut postings_raw: Vec<(Vec<u8>, Vec<u32>, Vec<u16>)> = Vec::new();
        let mut b = BmwIndexBuilder::new(&doc_lengths).unwrap();
        for (i, name) in names.iter().enumerate() {
            let step = 2 + (i % 7);
            let docs: Vec<u32> = ((i as u32)..num_docs as u32).step_by(step).collect();
            let tfs: Vec<u16> = docs
                .iter()
                .enumerate()
                .map(|(j, _)| {
                    if i == 0 && j == 5 {
                        u16::MAX
                    } else {
                        1 + (((j * 11 + i * 3) % 35) as u16)
                    }
                })
                .collect();
            b.add_term(name.as_bytes(), &docs, &tfs).unwrap();
            postings_raw.push((name.as_bytes().to_vec(), docs, tfs));
        }
        let idx = b.build().unwrap();
        let ref_postings: Vec<(&[u8], Vec<u32>, Vec<u16>)> = postings_raw
            .iter()
            .map(|(t, d, f)| (t.as_slice(), d.clone(), f.clone()))
            .collect();

        for q_len in [1usize, 2, 3, 4, 5, 6, 7, 8, 12] {
            let q: Vec<&[u8]> = names[..q_len].iter().map(|s| s.as_bytes()).collect();
            let got = idx.search(&q, 10);
            let want = exhaustive_bm25(&doc_lengths, Bm25Config::default(), &ref_postings, &q, 10);
            assert_eq!(got.len(), want.len(), "q_len={q_len}");
            for (g, w) in got.iter().zip(want.iter()) {
                assert!(
                    (g.score - w.score).abs() < 1e-4,
                    "q_len={q_len} got={g:?} want={w:?}"
                );
                assert_eq!(g.doc_id, w.doc_id, "q_len={q_len} tie-break mismatch");
            }
        }

        // Verify `tf = u16::MAX` doc score matches lossless `u16::MAX` (strictly > clamped 255).
        let max_tf_hits = idx.search(&[b"term_00"], 5);
        let max_tf_want = exhaustive_bm25(
            &doc_lengths,
            Bm25Config::default(),
            &ref_postings,
            &[b"term_00"],
            5,
        );
        assert_eq!(max_tf_hits[0].doc_id, max_tf_want[0].doc_id);
        assert!((max_tf_hits[0].score - max_tf_want[0].score).abs() < 1e-4);
    }

    /// Guards repeated query term deduplication (counted once), silent ignoring of
    /// out-of-range term IDs in `search_term_ids_with_scratch`, and `top_k == 0` clearing
    /// `out`. Fails if deduplication, bounds filtering, or `out.clear()` is removed.
    #[test]
    fn test_bmw_repeated_terms_out_of_range_ids_and_top_k_zero() {
        let doc_lengths = [20u32, 40, 60, 80, 100, 120];
        let mut b = BmwIndexBuilder::new(&doc_lengths).unwrap();
        b.add_term(b"alpha", &[0, 2, 4], &[1, 3, 2]).unwrap();
        b.add_term(b"beta", &[1, 2, 5], &[2, 4, 1]).unwrap();
        let idx = b.build().unwrap();

        let single = idx.search(&[b"alpha", b"beta"], 5);
        let dup = idx.search(&[b"alpha", b"alpha", b"beta", b"alpha"], 5);
        assert_eq!(dup, single);

        let solo = idx.search(&[b"alpha"], 5);
        let solo_dup = idx.search(&[b"alpha", b"alpha"], 5);
        assert_eq!(solo_dup, solo);
        assert!(solo[0].score > 0.0 && solo_dup[0].score < solo[0].score * 1.5);

        let mut scratch = SearchScratch::new();
        let mut out = Vec::new();
        let tid_a = idx.lookup_term(b"alpha").unwrap();
        let tid_b = idx.lookup_term(b"beta").unwrap();
        idx.search_term_ids_with_scratch(
            &[999_999, tid_a, u32::MAX, tid_b, tid_a],
            5,
            &mut scratch,
            &mut out,
        );
        assert_eq!(out, single);

        idx.search_term_ids_with_scratch(&[999_999, u32::MAX], 5, &mut scratch, &mut out);
        assert!(out.is_empty());

        out.push(ScoredDoc {
            doc_id: 3,
            score: 1.0,
        });
        idx.search_with_scratch(&[b"alpha"], 0, &mut scratch, &mut out);
        assert!(out.is_empty());
        assert!(idx.search(&[b"alpha"], 0).is_empty());
    }

    /// Guards per-index owned norm-table isolation (no global `OnceLock` state pollution).
    /// Uses identical `k1 = 1.2` with distinct `b` (`0.0` vs `1.0`) on unequal doc lengths
    /// `[10, 200, 10, 200]` and compares both indices against `exhaustive_bm25` for their own
    /// configs. Fails if two coexisting indices share one static norm table.
    #[test]
    fn test_bmw_coexisting_instances_with_distinct_configs() {
        let lens = [10u32, 200, 10, 200];
        let cfg1 = Bm25Config { k1: 1.2, b: 0.0 };
        let cfg2 = Bm25Config { k1: 1.2, b: 1.0 };
        let mut b1 = BmwIndexBuilder::with_config(&lens, cfg1).unwrap();
        b1.add_term(b"x", &[0, 1, 2, 3], &[2, 2, 2, 2]).unwrap();
        let idx1 = b1.build().unwrap();

        let mut b2 = BmwIndexBuilder::with_config(&lens, cfg2).unwrap();
        b2.add_term(b"x", &[0, 1, 2, 3], &[2, 2, 2, 2]).unwrap();
        let idx2 = b2.build().unwrap();

        assert_eq!(idx1.bm25_config(), cfg1);
        assert_eq!(idx2.bm25_config(), cfg2);
        let ref_p: Vec<(&[u8], Vec<u32>, Vec<u16>)> =
            vec![(b"x", vec![0, 1, 2, 3], vec![2, 2, 2, 2])];
        let h1 = idx1.search(&[b"x"], 4);
        let h2 = idx2.search(&[b"x"], 4);
        let w1 = exhaustive_bm25(&lens, cfg1, &ref_p, &[b"x"], 4);
        let w2 = exhaustive_bm25(&lens, cfg2, &ref_p, &[b"x"], 4);
        for (g, w) in h1.iter().zip(w1.iter()) {
            assert_eq!(g.doc_id, w.doc_id);
            assert!((g.score - w.score).abs() < 1e-6);
        }
        for (g, w) in h2.iter().zip(w2.iter()) {
            assert_eq!(g.doc_id, w.doc_id);
            assert!((g.score - w.score).abs() < 1e-6);
        }
        assert!((h1[0].score - h2[0].score).abs() > 0.05);
    }

    /// Guards all five `HybridPostingList` cursor arms (`Dense`, `EliasFano`, `Partitioned`,
    /// `Optimal`, `Clustered`) and deterministic equal-score tie-breaking (`doc_id ASC`).
    /// Fails if any cursor encoding arm or tie-break comparator is wrong.
    #[test]
    fn test_bmw_all_five_posting_encodings_and_deterministic_tie_break() {
        let num_docs = 15_000usize;
        let doc_lengths: Vec<u32> = (0..num_docs)
            .map(|d| {
                if d < 20 {
                    10
                } else {
                    50 + ((d * 29) % 200) as u32
                }
            })
            .collect();
        let dense_docs: Vec<u32> = (0..30).collect();
        let dense_tfs: Vec<u16> = vec![3; dense_docs.len()];
        let ef_docs: Vec<u32> = (0..150).map(|i| i * 5).collect();
        let ef_tfs: Vec<u16> = (0..ef_docs.len()).map(|i| 1 + (i % 7) as u16).collect();
        let part_docs: Vec<u32> = (0..500).map(|i| i * 5).collect();
        let part_tfs: Vec<u16> = (0..part_docs.len()).map(|i| 1 + (i % 20) as u16).collect();
        let opt_docs: Vec<u32> = (0..4_500).map(|i| i * 3).collect();
        let opt_tfs: Vec<u16> = (0..opt_docs.len()).map(|i| 1 + (i % 30) as u16).collect();
        let clus_docs: Vec<u32> = (0..300).collect();
        let clus_tfs: Vec<u16> = (0..clus_docs.len()).map(|i| 1 + (i % 4) as u16).collect();

        let mut b = BmwIndexBuilder::new(&doc_lengths).unwrap();
        b.add_term(b"t_dense", &dense_docs, &dense_tfs).unwrap();
        b.add_term(b"t_ef", &ef_docs, &ef_tfs).unwrap();
        b.add_term(b"t_part", &part_docs, &part_tfs).unwrap();
        b.add_term(b"t_opt", &opt_docs, &opt_tfs).unwrap();
        b.add_term(b"t_clus", &clus_docs, &clus_tfs).unwrap();
        let idx = b.build().unwrap();

        assert!(matches!(idx.terms[0].postings, HybridPostingList::Dense(_)));
        assert!(matches!(
            idx.terms[1].postings,
            HybridPostingList::EliasFano(_)
        ));
        assert!(matches!(
            idx.terms[2].postings,
            HybridPostingList::Partitioned(_)
        ));
        assert!(matches!(
            idx.terms[3].postings,
            HybridPostingList::Optimal(_)
        ));
        assert!(matches!(
            idx.terms[4].postings,
            HybridPostingList::Clustered(_)
        ));

        let ref_postings: Vec<(&[u8], Vec<u32>, Vec<u16>)> = vec![
            (b"t_dense", dense_docs, dense_tfs),
            (b"t_ef", ef_docs, ef_tfs),
            (b"t_part", part_docs, part_tfs),
            (b"t_opt", opt_docs, opt_tfs),
            (b"t_clus", clus_docs, clus_tfs),
        ];

        // Docs 0..20 all have identical length (10) and TF (3) -> exact equal-score tie-break:
        let tie_hits = idx.search(&[b"t_dense"], 5);
        assert_eq!(
            tie_hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );

        for q in [
            &[b"t_ef".as_slice()][..],
            &[b"t_part".as_slice()][..],
            &[b"t_opt".as_slice()][..],
            &[b"t_clus".as_slice()][..],
            &[
                b"t_dense".as_slice(),
                b"t_ef",
                b"t_part",
                b"t_opt",
                b"t_clus",
            ][..],
        ] {
            let got = idx.search(q, 10);
            let want = exhaustive_bm25(&doc_lengths, Bm25Config::default(), &ref_postings, q, 10);
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g.score - w.score).abs() < 1e-4, "got={g:?} want={w:?}");
                assert_eq!(g.doc_id, w.doc_id);
            }
        }
    }

    /// Guards capped initial allocation in `BmwIndex::search` and `SearchScratch::with_top_k_capacity`
    /// when `top_k` is huge (`usize::MAX`, `1_000_000_000`). Fails (panics with capacity overflow
    /// or OOM) if initial `BinaryHeap`/`Vec` pre-allocation is uncapped.
    #[test]
    fn test_bmw_large_top_k_does_not_panic_or_overallocate() {
        let mut b = BmwIndexBuilder::new(&[10, 20, 30, 40]).unwrap();
        b.add_term(b"a", &[0, 2], &[1, 3]).unwrap();
        b.add_term(b"b", &[1, 2, 3], &[2, 1, 4]).unwrap();
        let idx = b.build().unwrap();

        let h_max = idx.search(&[b"a", b"b"], usize::MAX);
        assert_eq!(h_max.len(), 4);
        assert_eq!(idx.search(&[b"a", b"b"], 1_000_000_000), h_max);

        let mut scratch = SearchScratch::with_top_k_capacity(usize::MAX);
        let mut out = Vec::new();
        idx.search_with_scratch(&[b"a", b"b"], usize::MAX, &mut scratch, &mut out);
        assert_eq!(out, h_max);
    }

    /// Guards the two-pass peak-block path in `search_multi_term_bmw` (`num_blocks > 4`,
    /// `passes = [(true, p0, p1), (false, p0, p1)]`). Both query terms have `> 256` postings
    /// (`7` and `8` blocks), guaranteeing the lead term enters `use_peaks == true`. Fails if
    /// peak blocks are skipped, double-scored (checked via unique `doc_id` set), or diverge
    /// from exhaustive BM25.
    #[test]
    fn test_bmw_multi_term_peak_block_pass_matches_exhaustive() {
        let num_docs = 2_000usize;
        let doc_lens: Vec<u32> = (0..num_docs)
            .map(|d| 40 + ((d * 31) % 160) as u32)
            .collect();
        let docs_a: Vec<u32> = (0..400u32).map(|i| i * 4).collect();
        let mut tfs_a: Vec<u16> = (0..400).map(|i| 1 + (i % 3) as u16).collect();
        tfs_a[330] = 40; // block 5 peak
        tfs_a[385] = 35; // block 6 peak
        let docs_b: Vec<u32> = (0..450u32).map(|i| i * 4 + (i % 2) * 2).collect();
        let mut tfs_b: Vec<u16> = (0..450).map(|i| 1 + (i % 4) as u16).collect();
        tfs_b[340] = 50; // block 5 peak
        tfs_b[400] = 45; // block 6 peak

        let mut b = BmwIndexBuilder::new(&doc_lens).unwrap();
        b.add_term(b"pa", &docs_a, &tfs_a).unwrap();
        b.add_term(b"pb", &docs_b, &tfs_b).unwrap();
        let idx = b.build().unwrap();
        assert!(idx.terms[0].block_max_scores.len() > 4);
        assert!(idx.terms[1].block_max_scores.len() > 4);

        let ref_p: Vec<(&[u8], Vec<u32>, Vec<u16>)> =
            vec![(b"pa", docs_a, tfs_a), (b"pb", docs_b, tfs_b)];
        for &k in &[10usize, 50] {
            let got = idx.search(&[b"pa", b"pb"], k);
            let want =
                exhaustive_bm25(&doc_lens, Bm25Config::default(), &ref_p, &[b"pa", b"pb"], k);
            assert_eq!(got.len(), want.len());
            let mut seen = std::collections::HashSet::new();
            for (g, w) in got.iter().zip(want.iter()) {
                assert!(seen.insert(g.doc_id), "duplicate doc_id {}", g.doc_id);
                assert!(
                    (g.score - w.score).abs() < 1e-4,
                    "k={k} got={g:?} want={w:?}"
                );
                assert_eq!(g.doc_id, w.doc_id);
            }
        }
    }

    /// Guards `TopKCollector::prune_threshold` when the K-th score exceeds `32.0` (where a
    /// fixed `theta - 1e-6` rounds back to `theta` in `f32`). Places both `peak_blocks`
    /// (`[3, 4]`) strictly after block 0 so peak blocks fill the heap first and block 0's
    /// equal-score lower-ID docs arrive later. Fails on both single-term and two-term queries
    /// if `theta - 1e-6` is used instead of relative epsilon.
    #[test]
    fn test_bmw_high_score_tie_break_single_and_multi_term() {
        let num_docs = 50_000usize;
        let doc_lens = vec![50u32; num_docs];
        let cfg = Bm25Config { k1: 10.0, b: 0.75 };
        let docs_a: Vec<u32> = (0..320u32).collect();
        let mut tfs_a = vec![20u16; 320];
        tfs_a[200] = 100; // block 3 peak
        tfs_a[260] = 50; // block 4 peak
        let docs_b: Vec<u32> = (0..330u32).collect();
        let mut tfs_b = vec![20u16; 330];
        tfs_b[260] = 50;
        tfs_b[300] = 100;

        let mut b = BmwIndexBuilder::with_config(&doc_lens, cfg).unwrap();
        b.add_term(b"a", &docs_a, &tfs_a).unwrap();
        b.add_term(b"b", &docs_b, &tfs_b).unwrap();
        let idx = b.build().unwrap();
        assert!(idx.terms[0].block_max_scores.len() > 4);
        assert!(idx.terms[1].block_max_scores.len() > 4);
        assert_eq!(idx.terms[0].peak_blocks, [3, 4]);

        let ref_p: Vec<(&[u8], Vec<u32>, Vec<u16>)> =
            vec![(b"a", docs_a, tfs_a), (b"b", docs_b, tfs_b)];
        for q in [&[b"a".as_slice()][..], &[b"a".as_slice(), b"b"][..]] {
            let got = idx.search(q, 5);
            let want = exhaustive_bm25(&doc_lens, cfg, &ref_p, q, 5);
            assert!(
                want[4].score > 32.0,
                "K-th score must exceed 32.0 to exercise f32 ULP rounding, got {}",
                want[4].score
            );
            assert_eq!(
                got.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
                want.iter().map(|h| h.doc_id).collect::<Vec<_>>()
            );
        }
    }

    /// Guards against premature BMW pruning on a 101-term query where doc 1 beats doc 0 only
    /// after adding 100 small tail contributions, across all three public query APIs (`search`,
    /// `search_with_scratch`, `search_term_ids_with_scratch`) and `top_k` in `{1, 2, 10}`.
    /// Fails on fixed-epsilon / `f32` accumulation where `doc1_lead + suffix_max[1] <= doc_theta`
    /// drops doc 1 at `top_k = 1`.
    #[test]
    fn test_bmw_101_term_prefix_pruning_all_three_apis() {
        let num_docs = 200usize;
        let doc_lens = vec![2048u32; num_docs];
        let mut b = BmwIndexBuilder::new(&doc_lens).unwrap();
        let lead_docs = vec![0u32, 1u32];
        let lead_tfs = vec![1000u16, 1001u16];
        b.add_term(b"lead", &lead_docs, &lead_tfs).unwrap();

        let tail_docs: Vec<u32> = (0..num_docs as u32).collect();
        let tail_tfs = vec![1u16; num_docs];
        let tail_names: Vec<String> = (0..100).map(|i| format!("tail_{i:03}")).collect();
        for name in &tail_names {
            b.add_term(name.as_bytes(), &tail_docs, &tail_tfs).unwrap();
        }
        let idx = b.build().unwrap();

        let mut ref_postings: Vec<(&[u8], Vec<u32>, Vec<u16>)> = Vec::with_capacity(101);
        ref_postings.push((b"lead", lead_docs, lead_tfs));
        for name in &tail_names {
            ref_postings.push((name.as_bytes(), tail_docs.clone(), tail_tfs.clone()));
        }

        let mut query: Vec<&[u8]> = Vec::with_capacity(101);
        query.push(b"lead");
        for name in &tail_names {
            query.push(name.as_bytes());
        }
        let query_tids: Vec<u32> = query.iter().map(|t| idx.lookup_term(t).unwrap()).collect();

        // Top-1 MUST be doc 1 (strictly higher lead TF on identical doc length and identical
        // 100 tail contributions) and MUST equal exhaustive and the prefix of top-2/top-10
        // across all 3 APIs.
        let want1 = exhaustive_bm25(&doc_lens, Bm25Config::default(), &ref_postings, &query, 1);
        let want2 = exhaustive_bm25(&doc_lens, Bm25Config::default(), &ref_postings, &query, 2);
        let want10 = exhaustive_bm25(&doc_lens, Bm25Config::default(), &ref_postings, &query, 10);

        let top1_search = idx.search(&query, 1);
        let top2_search = idx.search(&query, 2);
        let top10_search = idx.search(&query, 10);
        assert_eq!(top1_search, want1);
        assert_eq!(top2_search, want2);
        assert_eq!(top10_search, want10);
        assert_eq!(
            top1_search[0].doc_id, 1,
            "search(top_k=1) dropped true winner doc 1: top1={top1_search:?} top2={top2_search:?}"
        );
        assert_eq!(top1_search[0], top2_search[0]);
        assert_eq!(top2_search[..], top10_search[..2]);
        assert!(top2_search[0].score > top2_search[1].score);

        let mut scratch = SearchScratch::new();
        let mut out = Vec::new();
        idx.search_with_scratch(&query, 1, &mut scratch, &mut out);
        assert_eq!(
            out, top1_search,
            "search_with_scratch(top_k=1) diverged: {out:?} vs {top1_search:?}"
        );
        idx.search_with_scratch(&query, 2, &mut scratch, &mut out);
        assert_eq!(out, top2_search);

        idx.search_term_ids_with_scratch(&query_tids, 1, &mut scratch, &mut out);
        assert_eq!(
            out, top1_search,
            "search_term_ids_with_scratch(top_k=1) diverged: {out:?} vs {top1_search:?}"
        );
        idx.search_term_ids_with_scratch(&query_tids, 2, &mut scratch, &mut out);
        assert_eq!(out, top2_search);
    }

    /// Guards the mandatory `avg_dl_64 == 0.0` ratio guard in the wide norm table: with
    /// `doc_lengths = [0, 0]`, `k1 = f32::MAX`, `b = 0.0`, and one term on `[0, 1]` with
    /// TFs `[8, 16]`, dividing `decode(0) / 0.0` would produce `NaN` clamped to `MIN_POSITIVE`
    /// (`~6.204e37`, doc 0 first). Independent arithmetic with `ratio = 0.0` gives
    /// `idf = ln(1.2) = 0.1823215567939546`, `doc 1 ~ 2.917145`, `doc 0 ~ 1.458572`, doc 1 first.
    #[test]
    fn test_bmw_wide_config_two_zero_docs_independent_expected_scores() {
        let cfg = Bm25Config {
            k1: f32::MAX,
            b: 0.0,
        };
        let mut b = BmwIndexBuilder::with_config(&[0, 0], cfg).unwrap();
        b.add_term(b"t", &[0, 1], &[8, 16]).unwrap();
        let idx = b.build().unwrap();

        let hits = idx.search(&[b"t"], 2);
        assert_eq!(hits.len(), 2);
        // Independently computed expected scores (not derived from any shared helper):
        // N = 2, df = 2 => idf = ln(1 + (2 - 2 + 0.5) / (2 + 0.5)) = ln(1.2) = 0.1823215567939546.
        // With ratio = 0.0 and b = 0.0: norm = k1 = f32::MAX, so (k1 + 1) / (tf + k1) == 1.0 in f64.
        // Expected score(tf) = idf * tf => doc 1 (tf=16): 2.9171449, doc 0 (tf=8): 1.4585725.
        let expected_idf = (0.5_f64 / 2.5_f64).ln_1p();
        let expected_doc1 = (expected_idf * 16.0) as f32;
        let expected_doc0 = (expected_idf * 8.0) as f32;

        assert!(
            hits[0].score.is_finite() && hits[1].score.is_finite(),
            "wide-path all-zero corpus produced non-finite scores: {hits:?}"
        );
        assert_eq!(hits[0].doc_id, 1, "expected doc 1 first, got {hits:?}");
        assert_eq!(hits[1].doc_id, 0, "expected doc 0 second, got {hits:?}");
        assert!(
            (hits[0].score - expected_doc1).abs() < 1e-4,
            "doc 1 score {} != independent expected {}",
            hits[0].score,
            expected_doc1
        );
        assert!(
            (hits[1].score - expected_doc0).abs() < 1e-4,
            "doc 0 score {} != independent expected {}",
            hits[1].score,
            expected_doc0
        );
        // Verify wide norm table (+2,048 B) is accounted for in mem_size():
        let st = idx.stats();
        assert_eq!(
            idx.mem_size(),
            std::mem::size_of::<BmwIndex>()
                + std::mem::size_of::<[f64; 256]>()
                + st.total_bytes
                + idx.num_terms() * std::mem::size_of::<TermPostingData>()
        );
        // Also verify exhaustive_bm25 matches the same zero-avg rule:
        let want = exhaustive_bm25(&[0, 0], cfg, &[(b"t", vec![0, 1], vec![8, 16])], &[b"t"], 2);
        assert_eq!(hits, want);
    }

    /// Guards extreme `k1 = f32::MAX` configurations across four distinct overflow regimes:
    /// (A) `b = 0.0`, `[100, 100]` single & two-term finite independent scores, winner doc 1;
    /// (B) `b = 1.0`, `[0, 1, 1, 1]` single-term per-term saturation to finite `f32::MAX`;
    /// (C) `b = 1.0`, `[0, 1]` two-term summed saturation to finite `f32::MAX` (plus above-cap tie);
    /// (D) `b = 0.5`, `[100, 1000]` unequal document lengths finite and ordered accurately.
    #[test]
    fn test_bmw_wide_config_extreme_k1_and_saturation() {
        // Case A: k1 = f32::MAX, b = 0.0, [100, 100], TFs [8, 16] (single-term & multi-term)
        let cfg_b0 = Bm25Config {
            k1: f32::MAX,
            b: 0.0,
        };
        let mut ba = BmwIndexBuilder::with_config(&[100, 100], cfg_b0).unwrap();
        ba.add_term(b"a", &[0, 1], &[8, 16]).unwrap();
        ba.add_term(b"b", &[0, 1], &[2, 4]).unwrap();
        let idx_a = ba.build().unwrap();
        let expected_idf_a = (0.5_f64 / 2.5_f64).ln_1p();

        let h1 = idx_a.search(&[b"a"], 2);
        assert_eq!(h1.len(), 2);
        assert!(h1[0].score.is_finite() && h1[1].score.is_finite());
        assert_eq!(h1[0].doc_id, 1, "Case A single-term wrong winner: {h1:?}");
        assert!((h1[0].score - (expected_idf_a * 16.0) as f32).abs() < 1e-4);
        assert!((h1[1].score - (expected_idf_a * 8.0) as f32).abs() < 1e-4);

        let h2 = idx_a.search(&[b"a", b"b"], 2);
        assert_eq!(h2.len(), 2);
        assert!(h2[0].score.is_finite() && h2[1].score.is_finite());
        assert_eq!(h2[0].doc_id, 1, "Case A multi-term wrong winner: {h2:?}");
        assert!((h2[0].score - (expected_idf_a * 20.0) as f32).abs() < 1e-4);
        assert!((h2[1].score - (expected_idf_a * 10.0) as f32).abs() < 1e-4);

        // Case B: k1 = f32::MAX, b = 1.0, [0, 1, 1, 1], 1 term on doc 0 TF 1 -> per-term saturation
        let cfg_b1 = Bm25Config {
            k1: f32::MAX,
            b: 1.0,
        };
        let mut bb = BmwIndexBuilder::with_config(&[0, 1, 1, 1], cfg_b1).unwrap();
        bb.add_term(b"only0", &[0], &[1]).unwrap();
        let idx_b = bb.build().unwrap();
        let hb = idx_b.search(&[b"only0"], 1);
        assert_eq!(hb.len(), 1);
        assert_eq!(hb[0].doc_id, 0);
        assert_eq!(hb[0].score, f32::MAX, "Case B per-term saturation: {hb:?}");

        // Case C: k1 = f32::MAX, b = 1.0, [0, 1], 2 distinct terms each on doc 0 TF 1 -> sum saturation
        let mut bc = BmwIndexBuilder::with_config(&[0, 1], cfg_b1).unwrap();
        bc.add_term(b"t0", &[0], &[1]).unwrap();
        bc.add_term(b"t1", &[0], &[1]).unwrap();
        let idx_c = bc.build().unwrap();
        let hc1 = idx_c.search(&[b"t0"], 1);
        assert_eq!(hc1.len(), 1);
        assert!(hc1[0].score.is_finite() && hc1[0].score < f32::MAX);
        let hc2 = idx_c.search(&[b"t0", b"t1"], 1);
        assert_eq!(hc2.len(), 1);
        assert_eq!(hc2[0].doc_id, 0);
        assert_eq!(hc2[0].score, f32::MAX, "Case C summed saturation: {hc2:?}");

        // Case C2: two docs both saturating above f32::MAX collapse to deterministic `doc_id ASC`
        // tie even when doc 1 has a strictly larger unsaturated `f64` sum (extra 3rd term `t2`).
        let mut bc2 = BmwIndexBuilder::with_config(&[0, 0, 1, 1], cfg_b1).unwrap();
        bc2.add_term(b"t0", &[0, 1], &[1, 10]).unwrap();
        bc2.add_term(b"t1", &[0, 1], &[1, 10]).unwrap();
        bc2.add_term(b"t2", &[1], &[10]).unwrap();
        let idx_c2 = bc2.build().unwrap();
        let hc2_tie = idx_c2.search(&[b"t0", b"t1", b"t2"], 2);
        assert_eq!(
            hc2_tie,
            vec![
                ScoredDoc {
                    doc_id: 0,
                    score: f32::MAX,
                },
                ScoredDoc {
                    doc_id: 1,
                    score: f32::MAX,
                },
            ]
        );

        // Case D: k1 = f32::MAX, b = 0.5, unequal doc lengths [100, 1000], TFs [8, 16]
        let cfg_b05 = Bm25Config {
            k1: f32::MAX,
            b: 0.5,
        };
        let mut bd = BmwIndexBuilder::with_config(&[100, 1000], cfg_b05).unwrap();
        bd.add_term(b"u", &[0, 1], &[8, 16]).unwrap();
        let idx_d = bd.build().unwrap();
        let hd = idx_d.search(&[b"u"], 2);
        assert_eq!(hd.len(), 2);
        assert!(hd[0].score.is_finite() && hd[1].score.is_finite());
        // Independent f64 expected scores for [100, 1000] (avg_dl = 550):
        // ratio_i = decode(encode(dl_i)) / 550.0; factor_i = 0.5 + 0.5 * ratio_i;
        // limit as k1 -> f32::MAX: score_i = idf * tf_i / factor_i.
        let dl0 = FieldnormEncoder::decode(FieldnormEncoder::encode(100)) as f64;
        let dl1 = FieldnormEncoder::decode(FieldnormEncoder::encode(1000)) as f64;
        let exp0 = (expected_idf_a * 8.0 / (0.5 + 0.5 * (dl0 / 550.0))) as f32;
        let exp1 = (expected_idf_a * 16.0 / (0.5 + 0.5 * (dl1 / 550.0))) as f32;
        assert!(exp0 > exp1, "shorter doc 0 should outscore doc 1");
        assert_eq!(hd[0].doc_id, 0);
        assert_eq!(hd[1].doc_id, 1);
        assert!(
            (hd[0].score - exp0).abs() < 1e-3,
            "got {} vs {exp0}",
            hd[0].score
        );
        assert!(
            (hd[1].score - exp1).abs() < 1e-3,
            "got {} vs {exp1}",
            hd[1].score
        );
    }

    /// Guards deterministic bit-identical results across arbitrary query term permutations,
    /// including terms with identical `max_term_score` and small-plus-large non-associative terms.
    #[test]
    fn test_bmw_query_permutation_bit_identical() {
        let num_docs = 300usize;
        let doc_lens: Vec<u32> = (0..num_docs)
            .map(|d| 30 + ((d * 19) % 150) as u32)
            .collect();
        let mut b = BmwIndexBuilder::new(&doc_lens).unwrap();
        let names: Vec<String> = (0..12).map(|i| format!("p_{i:02}")).collect();
        for (i, name) in names.iter().enumerate() {
            // Make pairs (0,1), (2,3) have identical postings & TFs -> identical max_term_score.
            let step = if i < 4 { 3 } else { 2 + (i % 5) };
            let docs: Vec<u32> = ((i % 2) as u32..num_docs as u32).step_by(step).collect();
            let tfs: Vec<u16> = docs
                .iter()
                .enumerate()
                .map(|(j, _)| 1 + ((j * 7 + (i / 2)) % 15) as u16)
                .collect();
            b.add_term(name.as_bytes(), &docs, &tfs).unwrap();
        }
        let idx = b.build().unwrap();

        let q_fwd: Vec<&[u8]> = names.iter().map(|s| s.as_bytes()).collect();
        let q_rev: Vec<&[u8]> = names.iter().rev().map(|s| s.as_bytes()).collect();
        let mut q_rot = q_fwd.clone();
        q_rot.rotate_left(5);

        let h_fwd = idx.search(&q_fwd, 15);
        let h_rev = idx.search(&q_rev, 15);
        let h_rot = idx.search(&q_rot, 15);
        assert_eq!(h_fwd.len(), 15);
        for ((a, b_hit), c) in h_fwd.iter().zip(h_rev.iter()).zip(h_rot.iter()) {
            assert_eq!(a.doc_id, b_hit.doc_id);
            assert_eq!(a.doc_id, c.doc_id);
            assert_eq!(a.score.to_bits(), b_hit.score.to_bits());
            assert_eq!(a.score.to_bits(), c.score.to_bits());
        }
    }

    /// Guards `compute_bm25_idf` against `f32` `1.0 + eps == 1.0` cancellation at large
    /// corpus sizes (`N = df = 8_388_608` and `16_777_216`) without allocating millions of
    /// postings, plus empty/out-of-range guards (`df == 0`, `num_docs == 0`, `df > num_docs`).
    #[test]
    fn test_compute_bm25_idf_boundary_no_cancellation() {
        let idf_8m = compute_bm25_idf(8_388_608, 8_388_608);
        let expected_8m = (0.5_f64 / 8_388_608.5_f64).ln_1p() as f32;
        assert!(idf_8m.is_finite() && idf_8m > 0.0, "got {idf_8m}");
        assert!(
            (idf_8m - expected_8m).abs() < 1e-12,
            "got {idf_8m} expected {expected_8m}"
        );

        let idf_16m = compute_bm25_idf(16_777_216, 16_777_216);
        let expected_16m = (0.5_f64 / 16_777_216.5_f64).ln_1p() as f32;
        assert!(idf_16m.is_finite() && idf_16m > 0.0, "got {idf_16m}");
        assert!((idf_16m - expected_16m).abs() < 1e-12);

        assert_eq!(compute_bm25_idf(0, 0), 0.0);
        assert_eq!(compute_bm25_idf(100, 0), 0.0);
        assert_eq!(compute_bm25_idf(100, 101), 0.0);
    }

    /// Guards near-tie pruning across `simd_block_filter` and all 5 scalar early-exit sites
    /// for both `m <= 8` (`m = 4`) and `m > 8` (`m = 12`) with multi-block posting lists
    /// (`num_blocks > 4` so peak-block priming fills the heap early), comparing bit-exact
    /// `(doc_id, score.to_bits())` against canonical `exhaustive_bm25`.
    #[test]
    fn test_bmw_near_tie_pruning_all_sites_m_le_8_and_m_gt_8() {
        let num_docs = 640usize; // 10 blocks of 64
        let doc_lens = vec![1024u32; num_docs];
        let mut b = BmwIndexBuilder::new(&doc_lens).unwrap();
        let names: Vec<String> = (0..12).map(|i| format!("nt_{i:02}")).collect();
        let mut raw: Vec<(Vec<u8>, Vec<u32>, Vec<u16>)> = Vec::new();
        for (i, name) in names.iter().enumerate() {
            // Every term has > 4 blocks (>= 320 postings) with peak blocks placed late so
            // earlier blocks hit tight near-tie thresholds against the primed heap.
            let docs: Vec<u32> = if i == 0 {
                (0..num_docs as u32).collect()
            } else {
                (0..num_docs as u32)
                    .filter(|&d| (d as usize + i).is_multiple_of(2) || !(16..560).contains(&d))
                    .collect()
            };
            let tfs: Vec<u16> = docs
                .iter()
                .map(|&d| {
                    if d == 580 || d == 581 {
                        // Peak block 9 (primes heap early)
                        100 + (i as u16)
                    } else if d == 520 {
                        // Peak block 8
                        100 + (i as u16)
                    } else if d < 16 {
                        // Block 0: exact ties and +1 ULP near-ties with lower doc_ids!
                        100 + (i as u16) + if d == 3 && i == 0 { 1 } else { 0 }
                    } else {
                        1 + ((d as usize + i) % 5) as u16
                    }
                })
                .collect();
            b.add_term(name.as_bytes(), &docs, &tfs).unwrap();
            raw.push((name.as_bytes().to_vec(), docs, tfs));
        }
        let idx = b.build().unwrap();
        let ref_p: Vec<(&[u8], Vec<u32>, Vec<u16>)> = raw
            .iter()
            .map(|(t, d, f)| (t.as_slice(), d.clone(), f.clone()))
            .collect();

        for &m in &[4usize, 12usize] {
            let q: Vec<&[u8]> = names[..m].iter().map(|s| s.as_bytes()).collect();
            for &k in &[1usize, 3, 5, 10] {
                let got = idx.search(&q, k);
                let want = exhaustive_bm25(&doc_lens, Bm25Config::default(), &ref_p, &q, k);
                assert_eq!(got.len(), want.len(), "m={m} k={k}");
                for (g, w) in got.iter().zip(want.iter()) {
                    assert_eq!(g.doc_id, w.doc_id, "m={m} k={k} got={g:?} want={w:?}");
                    assert_eq!(
                        g.score.to_bits(),
                        w.score.to_bits(),
                        "m={m} k={k} bit-exact score mismatch: got={g:?} want={w:?}"
                    );
                }
            }
        }
    }

    /// Guards non-pruning fallbacks in `conservative_upper_f64` and
    /// `multi_term_simd_filter_threshold` when `r > MAX_PRUNING_TERMS`, when operands are
    /// non-finite, when the collector is unfilled, and at `theta == 0.0` / `theta == f32::MAX`.
    #[test]
    fn test_bmw_conservative_upper_and_simd_filter_non_pruning_fallbacks() {
        // r > MAX_PRUNING_TERMS must fall back to +infinity (never prune):
        assert!(conservative_upper_f64(1.0, 2.0, MAX_PRUNING_TERMS + 1).is_infinite());
        assert!(conservative_upper_f64(1.0, 2.0, usize::MAX).is_infinite());
        // Non-finite inputs must fall back to +infinity:
        assert!(conservative_upper_f64(f64::NAN, 1.0, 2).is_infinite());
        assert!(conservative_upper_f64(f64::INFINITY, 1.0, 2).is_infinite());
        assert!(conservative_upper_f64(1.0, f64::NAN, 2).is_infinite());
        assert!(conservative_upper_f64(1.0, f64::INFINITY, 2).is_infinite());
        // r == 0 returns exact finite acc (and +inf on non-finite):
        assert_eq!(conservative_upper_f64(3.25, 0.0, 0), 3.25);
        assert!(conservative_upper_f64(f64::NAN, 0.0, 0).is_infinite());

        // Unfilled collector -> NEG_INFINITY (non-pruning):
        let mut c = TopKCollector::new(2);
        c.push(0, 10.0);
        assert_eq!(
            multi_term_simd_filter_threshold(&c, 1.0, 4),
            f32::NEG_INFINITY
        );

        // Filled collector with normal finite theta:
        c.push(1, 10.0);
        assert_eq!(
            multi_term_simd_filter_threshold(&c, 1.0, MAX_PRUNING_TERMS + 1),
            f32::NEG_INFINITY
        );
        assert_eq!(
            multi_term_simd_filter_threshold(&c, f64::INFINITY, 4),
            f32::NEG_INFINITY
        );
        assert_eq!(
            multi_term_simd_filter_threshold(&c, f64::NAN, 4),
            f32::NEG_INFINITY
        );
        let t_ok = multi_term_simd_filter_threshold(&c, 2.0, 4);
        assert!(t_ok.is_finite() && t_ok > 0.0);
        assert!(conservative_upper_f64(t_ok as f64, 2.0, 4) <= c.prune_floor_f64());

        // rem_upper >= floor -> -1.0f32 (all non-negative scores pass `scores[i] > -1.0`):
        assert_eq!(multi_term_simd_filter_threshold(&c, 20.0, 4), -1.0f32);

        // theta == 0.0 -> non-pruning (-1.0f32):
        let mut c_zero = TopKCollector::new(1);
        c_zero.push(0, 0.0);
        assert_eq!(multi_term_simd_filter_threshold(&c_zero, 0.0, 2), -1.0f32);
        assert!(c_zero.single_term_filter_threshold() < 0.0);
        assert!(!c_zero.single_term_can_skip(0.0));

        // theta == f32::MAX -> self-verified finite threshold below f32::MAX:
        let mut c_max = TopKCollector::new(1);
        c_max.push(0, f32::MAX);
        let t_max = multi_term_simd_filter_threshold(&c_max, 0.0, 2);
        assert!(t_max.is_finite() && t_max < f32::MAX);
        assert!(conservative_upper_f64(t_max as f64, 0.0, 2) <= c_max.prune_floor_f64());
        assert!(!c_max.single_term_can_skip(f32::MAX));
        assert!(c_max.single_term_can_skip(f32::MAX.next_down()));
    }

    /// Guards cursor buffer reuse across `m = 8`, `m = 9`, `m = 101`, `m = 150`, and
    /// repeated/shrinking query length sequences (`101 -> 9 -> 8 -> 150 -> 8`) reusing one
    /// `SearchScratch` + `out` (including sentinel resets on `suffix_max` / `tail_suffix_bmax`
    /// and multi-block `num_blocks > 4` peak-block passes) across both scratch APIs.
    #[test]
    fn test_bmw_long_query_reuse_and_shrinking_sequences() {
        let num_docs = 360usize;
        let doc_lens: Vec<u32> = (0..num_docs)
            .map(|d| 32 + ((d * 23) % 128) as u32)
            .collect();
        let mut b = BmwIndexBuilder::new(&doc_lens).unwrap();
        let names: Vec<String> = (0..150).map(|i| format!("lq_{i:03}")).collect();
        let mut raw: Vec<(Vec<u8>, Vec<u32>, Vec<u16>)> = Vec::new();
        for (i, name) in names.iter().enumerate() {
            // First 12 terms have > 256 postings (`num_blocks > 4`) so two-pass peak-block
            // cursor re-initialization runs on both `m <= 8` and `m > 8`.
            let docs: Vec<u32> = if i < 12 {
                (0..300u32)
                    .map(|j| (j + (i as u32 % 5)) % num_docs as u32)
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect()
            } else {
                ((i % 7) as u32..num_docs as u32)
                    .step_by(3 + (i % 5))
                    .collect()
            };
            let tfs: Vec<u16> = docs
                .iter()
                .enumerate()
                .map(|(j, _)| 1 + ((j * 5 + i) % 12) as u16)
                .collect();
            b.add_term(name.as_bytes(), &docs, &tfs).unwrap();
            raw.push((name.as_bytes().to_vec(), docs, tfs));
        }
        let idx = b.build().unwrap();
        let ref_p: Vec<(&[u8], Vec<u32>, Vec<u16>)> = raw
            .iter()
            .map(|(t, d, f)| (t.as_slice(), d.clone(), f.clone()))
            .collect();

        let mut scratch = SearchScratch::with_top_k_capacity(10);
        let mut out = Vec::with_capacity(10);
        for &m in &[8usize, 9, 101, 150, 101, 9, 8, 150, 8] {
            let q: Vec<&[u8]> = names[..m].iter().map(|s| s.as_bytes()).collect();
            let q_tids: Vec<u32> = q.iter().map(|t| idx.lookup_term(t).unwrap()).collect();
            let want = exhaustive_bm25(&doc_lens, Bm25Config::default(), &ref_p, &q, 10);

            idx.search_with_scratch(&q, 10, &mut scratch, &mut out);
            assert_eq!(out, want, "search_with_scratch mismatch at m={m}");

            idx.search_term_ids_with_scratch(&q_tids, 10, &mut scratch, &mut out);
            assert_eq!(out, want, "search_term_ids_with_scratch mismatch at m={m}");
        }
    }

    /// Guards `TopKCollector` cached threshold transitions: empty (`NEG_INFINITY` / `-1.0`),
    /// filling (`< k`), transition to full at a `0.0` score, equal-score tie replacement at
    /// `0.0`, root-score increase, saturation at `f32::MAX`, and `reset()`.
    #[test]
    fn test_topk_collector_cached_floor_transitions() {
        let mut c = TopKCollector::new(2);
        assert_eq!(c.prune_floor_f64(), f64::NEG_INFINITY);
        assert_eq!(c.single_term_filter_threshold(), -1.0);
        assert!(!c.single_term_can_skip(0.0));

        // 1 of 2: still unfilled -> non-pruning.
        c.push(10, 0.0);
        assert_eq!(c.prune_floor_f64(), f64::NEG_INFINITY);
        assert_eq!(c.single_term_filter_threshold(), -1.0);

        // 2 of 2 (transition to full at score 0.0): must update cached floor to 0.0.next_down().
        c.push(5, 0.0);
        assert_eq!(c.prune_floor_f64(), 0.0f32.next_down() as f64);
        assert_eq!(c.single_term_filter_threshold(), 0.0f32.next_down());
        assert!(!c.single_term_can_skip(0.0));

        // Equal-score tie replacement (doc 2 beats doc 10 at score 0.0): floor remains exact.
        c.push(2, 0.0);
        assert_eq!(c.prune_floor_f64(), 0.0f32.next_down() as f64);
        assert_eq!(c.single_term_filter_threshold(), 0.0f32.next_down());

        // Root rises: push 5.0 (replaces doc 5@0.0 -> root still doc 2@0.0), then push 10.0
        // (replaces doc 2@0.0 -> root becomes 5.0).
        c.push(7, 5.0);
        assert_eq!(c.prune_floor_f64(), 0.0f32.next_down() as f64);
        c.push(1, 10.0);
        assert_eq!(c.prune_floor_f64(), 5.0f32.next_down() as f64);
        assert_eq!(c.single_term_filter_threshold(), 5.0f32.next_down());
        assert!(c.single_term_can_skip(5.0f32.next_down()));
        assert!(!c.single_term_can_skip(5.0));

        // Saturation at f32::MAX:
        c.push(3, f32::MAX);
        c.push(4, f32::MAX);
        assert_eq!(c.prune_floor_f64(), f32::MAX.next_down() as f64);
        assert_eq!(c.single_term_filter_threshold(), f32::MAX.next_down());
        assert!(c.single_term_can_skip(f32::MAX.next_down()));
        assert!(!c.single_term_can_skip(f32::MAX));

        // Reset restores unfilled non-pruning sentinels:
        c.reset(3);
        assert_eq!(c.prune_floor_f64(), f64::NEG_INFINITY);
        assert_eq!(c.single_term_filter_threshold(), -1.0);
        assert!(!c.single_term_can_skip(0.0));
    }

    /// Guards bit-exact equivalence between `can_prune_with_factor` + `exact_prune_factor`
    /// and the reference `conservative_upper_f64(acc, rem, r) <= floor` across normal,
    /// zero, subnormal, extreme, NaN, infinite, and `r > MAX_PRUNING_TERMS` operands.
    #[test]
    fn test_can_prune_with_factor_matches_conservative_upper_exhaustively() {
        let vals = [
            -1.0f64,
            -1e-6,
            -0.0,
            0.0,
            f32::from_bits(1) as f64,
            f32::MIN_POSITIVE as f64,
            1e-6,
            1.0,
            100.0,
            f32::MAX as f64,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let rs = [
            0usize,
            1,
            2,
            3,
            8,
            9,
            64,
            MAX_PRUNING_TERMS,
            MAX_PRUNING_TERMS + 1,
        ];
        let floors = [
            f64::NEG_INFINITY,
            -1.0f64.next_down(),
            -1.0,
            0.0f32.next_down() as f64,
            -0.0,
            0.0,
            1.0,
            100.0,
            f32::MAX.next_down() as f64,
            f64::INFINITY,
            f64::NAN,
        ];

        for &r in &rs {
            let factor = exact_prune_factor(r);
            for &acc in &vals {
                for &rem in &vals {
                    for &floor in &floors {
                        let fast = can_prune_with_factor(acc, rem, r, factor, floor);
                        let reference = conservative_upper_f64(acc, rem, r) <= floor;
                        assert_eq!(
                            fast, reference,
                            "mismatch for acc={acc:?} rem={rem:?} r={r} floor={floor:?}"
                        );
                    }
                }
            }
        }
    }

    /// Guards bit-exact parity across specialized tail counts `n_tail` in `{0, 1, 2}` and
    /// general deferred-suffix tails (`3, 7, 8, 9, 11`), including equal-score ties,
    /// multi-block (`num_blocks > 4`) priming, scratch reuse across growing/shrinking queries,
    /// and both normal and wide (`k1 = f32::MAX`) configs.
    #[test]
    fn test_bmw_tail_lengths_0_1_2_3_8_9_12_ties_and_scratch_reuse_bit_exact() {
        let num_docs = 420usize;
        let doc_lens: Vec<u32> = (0..num_docs)
            .map(|d| {
                if d < 24 {
                    80
                } else {
                    40 + ((d * 17) % 120) as u32
                }
            })
            .collect();
        let names: Vec<String> = (0..12).map(|i| format!("tl_{i:02}")).collect();
        let mut raw: Vec<(Vec<u8>, Vec<u32>, Vec<u16>)> = Vec::new();
        for (i, name) in names.iter().enumerate() {
            // > 256 postings per term (`num_blocks > 4`) so peak-block passes execute, plus
            // identical lengths/TFs on docs 0..24 so exact equal-score ties occur at every length.
            let docs: Vec<u32> = (0..num_docs as u32)
                .filter(|&d| d < 24 || !(d as usize + i).is_multiple_of(3))
                .collect();
            let tfs: Vec<u16> = docs
                .iter()
                .map(|&d| {
                    if d < 24 {
                        5 + (i as u16 % 3)
                    } else if d == 380 || d == 381 {
                        // Late peak block triggers early heap fill before block 0 ties.
                        5 + (i as u16 % 3)
                    } else {
                        1 + ((d as usize + i * 3) % 4) as u16
                    }
                })
                .collect();
            raw.push((name.as_bytes().to_vec(), docs, tfs));
        }
        let ref_p: Vec<(&[u8], Vec<u32>, Vec<u16>)> = raw
            .iter()
            .map(|(t, d, f)| (t.as_slice(), d.clone(), f.clone()))
            .collect();

        for cfg in [
            Bm25Config::default(),
            Bm25Config {
                k1: f32::MAX,
                b: 0.0,
            },
        ] {
            let mut b = BmwIndexBuilder::with_config(&doc_lens, cfg).unwrap();
            for (t, docs, tfs) in &ref_p {
                b.add_term(t, docs, tfs).unwrap();
            }
            let idx = b.build().unwrap();
            let mut scratch = SearchScratch::with_top_k_capacity(10);
            let mut out = Vec::with_capacity(10);

            for &m in &[12usize, 1, 2, 3, 4, 8, 9, 10, 12, 2, 1, 3, 9, 4] {
                let q: Vec<&[u8]> = names[..m].iter().map(|s| s.as_bytes()).collect();
                let q_tids: Vec<u32> = q.iter().map(|t| idx.lookup_term(t).unwrap()).collect();
                let want = exhaustive_bm25(&doc_lens, cfg, &ref_p, &q, 10);

                idx.search_with_scratch(&q, 10, &mut scratch, &mut out);
                assert_eq!(out.len(), want.len(), "cfg={cfg:?} m={m}");
                for (g, w) in out.iter().zip(want.iter()) {
                    assert_eq!(g.doc_id, w.doc_id, "cfg={cfg:?} m={m} got={g:?} want={w:?}");
                    assert_eq!(
                        g.score.to_bits(),
                        w.score.to_bits(),
                        "cfg={cfg:?} m={m} score bits mismatch: got={g:?} want={w:?}"
                    );
                }

                idx.search_term_ids_with_scratch(&q_tids, 10, &mut scratch, &mut out);
                assert_eq!(out, want, "cfg={cfg:?} m={m} tid API mismatch");
            }
        }
    }
}
