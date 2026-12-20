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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredDoc {
    /// Zero-based document identifier.
    pub doc_id: u32,
    /// BM25 relevance score.
    pub score: f32,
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
}

impl TopKCollector {
    fn new(k: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(k.min(MAX_INITIAL_TOPK_CAP).saturating_add(1)),
            k,
            theta: 0.0,
        }
    }

    #[inline]
    fn reset(&mut self, k: usize) {
        self.heap.clear();
        self.k = k;
        self.theta = 0.0;
    }

    /// Strict lower bound strictly below `self.theta` at every finite `f32` magnitude so
    /// equal-score ties with smaller `doc_id` are never pruned before [`Self::push`]
    /// (unlike a fixed `theta - 1e-6`, which rounds back to `theta` once `theta > 32.0`).
    #[inline]
    fn prune_threshold(&self) -> f32 {
        if self.heap.len() < self.k {
            -1.0
        } else {
            let eps = (self.theta.abs() * 2e-6).max(1e-6);
            self.theta - eps
        }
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
            }
        } else {
            let mut updated = false;
            if let Some(mut top) = self.heap.peek_mut()
                && (score > top.0.score || (score == top.0.score && doc_id < top.0.doc_id))
            {
                top.0 = ScoredDoc { doc_id, score };
                updated = true;
            }
            if updated && let Some(top) = self.heap.peek() {
                self.theta = top.0.score;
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

/// Reusable per-thread query scratch buffers eliminating steady-state heap allocations
/// for queries of up to 8 terms (and reusing term/bound buffers for arbitrary lengths).
pub struct SearchScratch {
    collector: TopKCollector,
    block: AlignedBlockScratch,
    term_ids: Vec<usize>,
    suffix_max: Vec<f32>,
    tail_blk_max: Vec<f32>,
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

struct LeadPassCtx<'a> {
    lead_term: &'a TermPostingData,
    lead_scorer: &'a Bm25BatchScorer<'static>,
    rem_upper: f32,
    only_peaks: bool,
    p0: usize,
    p1: usize,
}

/// Builder for an immutable in-memory [`BmwIndex`].
pub struct BmwIndexBuilder {
    config: Bm25Config,
    fieldnorms: Box<[u8]>,
    norm_table: [f32; 256],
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
            return Err(ZiporaError::invalid_data(
                "document count exceeds u32::MAX",
            ));
        }

        let sum_dl: u64 = doc_lengths.iter().map(|&dl| dl as u64).sum();
        let avg_dl = if doc_lengths.is_empty() {
            0.0f32
        } else {
            (sum_dl as f64 / doc_lengths.len() as f64) as f32
        };
        let fieldnorms: Box<[u8]> = doc_lengths
            .iter()
            .map(|&dl| FieldnormEncoder::encode(dl))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mut norm_table = FieldnormEncoder::build_norm_table(avg_dl, config.k1, config.b);
        for v in &mut norm_table {
            *v = v.max(f32::MIN_POSITIVE);
        }

        Ok(Self {
            config,
            fieldnorms,
            norm_table,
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
            return Err(ZiporaError::invalid_data(
                "term count exceeds u32::MAX - 1",
            ));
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
        let idf = if df == 0 || num_docs == 0 {
            0.0f32
        } else {
            ((num_docs as f32 - df as f32 + 0.5) / (df as f32 + 0.5) + 1.0).ln()
        };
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
                let s = scorer.score(self.fieldnorms[doc_ids[i] as usize], tfs[i]);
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
            dict: self.dict,
            fieldnorms: self.fieldnorms,
            terms: self.terms.into_boxed_slice(),
            stats,
        })
    }
}

/// Immutable in-memory Block-Max WAND BM25 top-K search index.
///
/// Stores a single clamped 256-entry BM25 norm table (`1,024` B) per index and builds each
/// lead term's [`Bm25BatchScorer`] on the stack per query, avoiding per-term scorer tables.
pub struct BmwIndex {
    config: Bm25Config,
    norm_table: [f32; 256],
    dict: DoubleArrayTrieMap<u32>,
    fieldnorms: Box<[u8]>,
    terms: Box<[TermPostingData]>,
    stats: IndexStats,
}

impl BmwIndex {
    /// Score one trailing-term posting using the shared clamped `norm_table`, bit-identical
    /// to [`Bm25BatchScorer::score`].
    #[inline]
    fn score_term(&self, idf_k1p1: f32, fieldnorm_byte: u8, tf: u16) -> f32 {
        let tf_f = tf as f32;
        idf_k1p1 * tf_f / (tf_f + self.norm_table[fieldnorm_byte as usize])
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
    /// `size_of::<BmwIndex>() + stats().total_bytes + num_terms() * size_of::<TermPostingData>()`
    /// (covers the fixed index header, all five logical payload components, and the per-term
    /// `TermPostingData` struct array).
    #[inline]
    pub fn mem_size(&self) -> usize {
        std::mem::size_of::<Self>()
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
        scorer.batch_score_with_prefetch(
            &self.fieldnorms,
            &block.docs[..count],
            &block.tfs[..count],
            &mut block.scores[..count],
        );

        let filter_theta = collector.prune_threshold();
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
            if p1 != primed_0 && term.block_max_scores[p1] > collector.prune_threshold() {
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
            if term.block_max_scores[blk_idx] <= collector.prune_threshold() {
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
            scorer.batch_score_with_prefetch(
                &self.fieldnorms,
                &block.docs[..count],
                &block.tfs[..count],
                &mut block.scores[..count],
            );

            let filter_theta = collector.prune_threshold();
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

    fn eval_lead_block_pass<'a>(
        &'a self,
        ctx: &LeadPassCtx<'a>,
        prev_cursors: &mut [TermCursorSlot<'a>],
        tail_cursors: &mut [TermCursorSlot<'a>],
        tail_blk_max: &mut [f32],
        block: &mut AlignedBlockScratch,
        collector: &mut TopKCollector,
    ) {
        let lead_term = ctx.lead_term;
        let df = lead_term.postings.len();
        let num_blocks = lead_term.block_max_scores.len();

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

        for step_idx in 0..pass_len {
            let blk_idx = if ctx.only_peaks {
                if step_idx == 0 { ctx.p0 } else { ctx.p1 }
            } else {
                if step_idx == ctx.p0 || step_idx == ctx.p1 {
                    continue;
                }
                step_idx
            };

            let cur_theta = collector.prune_threshold();
            if lead_term.block_max_scores[blk_idx] + ctx.rem_upper <= cur_theta {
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
            ctx.lead_scorer.batch_score_with_prefetch(
                &self.fieldnorms,
                &block.docs[..count],
                &block.tfs[..count],
                &mut block.scores[..count],
            );

            let block_filter_theta = cur_theta - ctx.rem_upper;
            let (mut mask, _) = simd_block_filter(
                &block.docs[..count],
                &block.scores[..count],
                block_filter_theta,
            );

            'doc_loop: while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let doc_id = block.docs[bit];
                let mut acc_score = block.scores[bit];

                let doc_theta = collector.prune_threshold();
                if acc_score + ctx.rem_upper <= doc_theta {
                    continue;
                }

                let mut potential_upper = acc_score;
                for (t_slot, bmax_slot) in tail_cursors.iter_mut().zip(tail_blk_max.iter_mut()) {
                    *bmax_slot = 0.0;
                    if let Some((t_term, _, _, ref mut t_doc, ref mut t_blk)) = *t_slot {
                        if *t_doc < doc_id
                            && !simd_gallop_to(&t_term.block_max_doc_ids, t_blk, doc_id)
                        {
                            *t_doc = u32::MAX;
                        }
                        if *t_doc != u32::MAX {
                            let bmax = t_term.block_max_scores[*t_blk];
                            *bmax_slot = bmax;
                            potential_upper += bmax;
                        }
                    }
                }
                if potential_upper <= doc_theta {
                    continue 'doc_loop;
                }

                for p_slot in prev_cursors.iter_mut().flatten() {
                    let (p_term, ref mut p_cur, ref mut p_post_idx, ref mut p_doc, ref mut p_blk) =
                        *p_slot;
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
                        continue 'doc_loop;
                    }
                }

                let norm_id = self.fieldnorms[doc_id as usize];
                for (t_slot, &bmax) in tail_cursors.iter_mut().zip(tail_blk_max.iter()) {
                    if bmax == 0.0 {
                        continue;
                    }
                    let mut term_contrib = 0.0f32;
                    if let Some((t_term, ref mut t_cur, ref mut t_post_idx, ref mut t_doc, _)) =
                        *t_slot
                    {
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
                            term_contrib = self.score_term(t_term.idf_k1p1, norm_id, tf);
                            acc_score += term_contrib;
                        }
                    }
                    potential_upper = potential_upper - bmax + term_contrib;
                    if potential_upper <= doc_theta {
                        continue 'doc_loop;
                    }
                }

                collector.push(doc_id, acc_score);
            }
        }
    }

    fn search_multi_term_bmw(&self, scratch: &mut SearchScratch) {
        let m = scratch.term_ids.len();
        scratch.term_ids.sort_by(|&a, &b| {
            self.terms[b]
                .max_term_score
                .total_cmp(&self.terms[a].max_term_score)
        });

        scratch.suffix_max.clear();
        scratch.suffix_max.resize(m + 1, 0.0);
        for i in (0..m).rev() {
            scratch.suffix_max[i] =
                scratch.suffix_max[i + 1] + self.terms[scratch.term_ids[i]].max_term_score;
        }
        scratch.tail_blk_max.resize(m, 0.0);

        for lead_pos in 0..m {
            if scratch.suffix_max[lead_pos] <= scratch.collector.prune_threshold() {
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
            let tail_bmax = &mut scratch.tail_blk_max[..n_tail];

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
                        tail_bmax,
                        &mut scratch.block,
                        &mut scratch.collector,
                    );
                } else {
                    let mut prev_vec: Vec<TermCursorSlot<'_>> =
                        std::iter::repeat_with(|| None).take(lead_pos).collect();
                    let mut tail_vec: Vec<TermCursorSlot<'_>> =
                        std::iter::repeat_with(|| None).take(n_tail).collect();
                    self.init_cursor_slots(prev_tids, &mut prev_vec);
                    self.init_cursor_slots(tail_tids, &mut tail_vec);
                    self.eval_lead_block_pass(
                        &ctx,
                        &mut prev_vec,
                        &mut tail_vec,
                        tail_bmax,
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
        let sum_dl: u64 = doc_lengths.iter().map(|&d| d as u64).sum();
        let avg_dl = (sum_dl as f64 / doc_lengths.len() as f64) as f32;
        let norm_table = FieldnormEncoder::build_norm_table(avg_dl, config.k1, config.b);
        let fieldnorms: Vec<u8> = doc_lengths
            .iter()
            .map(|&d| FieldnormEncoder::encode(d))
            .collect();

        let mut unique_tids: Vec<usize> = Vec::new();
        for &qt in query_terms {
            if let Some(pos) = postings.iter().position(|(t, _, _)| *t == qt)
                && !unique_tids.contains(&pos)
            {
                unique_tids.push(pos);
            }
        }

        let mut doc_scores = vec![0.0f32; doc_lengths.len()];
        let mut matched = vec![false; doc_lengths.len()];
        for tid in unique_tids {
            let (_, ref docs, ref tfs) = postings[tid];
            if docs.is_empty() {
                continue;
            }
            let df = docs.len();
            let idf = ((doc_lengths.len() as f32 - df as f32 + 0.5) / (df as f32 + 0.5) + 1.0).ln();
            let scorer = Bm25BatchScorer::new(&norm_table, idf, config.k1);
            for (&doc_id, &tf) in docs.iter().zip(tfs.iter()) {
                let d = doc_id as usize;
                doc_scores[d] += scorer.score(fieldnorms[d], tf);
                matched[d] = true;
            }
        }

        let mut hits: Vec<ScoredDoc> = (0..doc_lengths.len())
            .filter(|&d| matched[d])
            .map(|d| ScoredDoc {
                doc_id: d as u32,
                score: doc_scores[d],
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
        assert!(BmwIndexBuilder::with_config(&[10], Bm25Config { k1: f32::NAN, b: 0.75 }).is_err());
        assert!(
            BmwIndexBuilder::with_config(&[10], Bm25Config { k1: f32::INFINITY, b: 0.75 }).is_err()
        );
        assert!(BmwIndexBuilder::with_config(&[10], Bm25Config { k1: 1.2, b: -0.01 }).is_err());
        assert!(BmwIndexBuilder::with_config(&[10], Bm25Config { k1: 1.2, b: 1.01 }).is_err());
        assert!(BmwIndexBuilder::with_config(&[10], Bm25Config { k1: 1.2, b: f32::NAN }).is_err());
        assert!(
            BmwIndexBuilder::with_config(&[10], Bm25Config { k1: 1.2, b: f32::INFINITY }).is_err()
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
            .map(|d| if d < 20 { 10 } else { 50 + ((d * 29) % 200) as u32 })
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
            &[b"t_dense".as_slice(), b"t_ef", b"t_part", b"t_opt", b"t_clus"][..],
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
                assert!((g.score - w.score).abs() < 1e-4, "k={k} got={g:?} want={w:?}");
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
}
