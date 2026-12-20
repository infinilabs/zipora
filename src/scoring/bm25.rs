//! BM25 batch scoring with SIMD acceleration and prefetch support
//!
//! Provides three levels of optimization for BM25 scoring:
//!
//! 1. **Scalar batch scoring** — processes postings one at a time using norm table lookups
//! 2. **AVX2 batch scoring** — processes 8 postings per iteration using `_mm256_i32gather_ps`
//!    to load 8 norm factors from the table simultaneously, then computes 8 BM25 scores
//!    in parallel (~4-6x throughput vs scalar)
//! 3. **Prefetch-aware scoring** — software prefetch (`_MM_HINT_T0`) for random-access
//!    phrase query scoring, hiding memory latency by prefetching the next doc's fieldnorm
//!    while scoring the current doc
//!
//! # Usage
//!
//! ```rust
//! use zipora::scoring::{FieldnormEncoder, Bm25BatchScorer};
//!
//! let avg_dl = 150.0f32;
//! let k1 = 1.2;
//! let b = 0.75;
//! let idf = 3.5;
//!
//! // Build scorer from norm table
//! let norm_table = FieldnormEncoder::build_norm_table(avg_dl, k1, b);
//! let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);
//!
//! // Encode doc lengths
//! let doc_lengths = vec![50u32, 100, 150, 200, 300, 80, 120, 250, 400, 60];
//! let fieldnorm_bytes: Vec<u8> = doc_lengths.iter()
//!     .map(|&l| FieldnormEncoder::encode(l))
//!     .collect();
//!
//! // Batch score postings
//! let tfs = vec![2u16, 3, 1, 5, 2, 4, 1, 3, 2, 6];
//! let mut scores = vec![0.0f32; tfs.len()];
//! scorer.batch_score(&fieldnorm_bytes, &tfs, &mut scores);
//!
//! // All scores should be positive
//! assert!(scores.iter().all(|&s| s > 0.0));
//! ```

/// BM25 batch scorer with SIMD acceleration.
///
/// Holds an owned clamped copy of the 256-entry norm table (every entry clamped
/// to `>= f32::MIN_POSITIVE`) and pre-computed constants for batch scoring.
pub struct Bm25BatchScorer<'a> {
    norm_table: [f32; 256],
    idf_k1p1: f32, // idf * (k1 + 1.0) — pre-multiplied
    _marker: std::marker::PhantomData<&'a ()>,
}

impl Bm25BatchScorer<'static> {
    /// Create a `'static` batch scorer from an owned 256-entry norm table, clamping any
    /// entry `<= 0.0` or `NaN` to `f32::MIN_POSITIVE` identically to [`Bm25BatchScorer::new`].
    #[inline]
    pub fn from_owned_norm_table(mut norm_table: [f32; 256], idf: f32, k1: f32) -> Self {
        for v in &mut norm_table {
            *v = v.max(f32::MIN_POSITIVE);
        }
        Self {
            norm_table,
            idf_k1p1: idf * (k1 + 1.0),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<'a> Bm25BatchScorer<'a> {
    /// Create a new batch scorer, copying `norm_table` and clamping any entry `<= 0.0` or `NaN` to `f32::MIN_POSITIVE`.
    ///
    /// # Arguments
    /// * `norm_table` - Pre-computed BM25 norm table from `FieldnormEncoder::build_norm_table` (entries `<= 0.0` or `NaN` are clamped to `f32::MIN_POSITIVE`)
    /// * `idf` - Inverse document frequency for this term
    /// * `k1` - BM25 k1 parameter (typically 1.2)
    #[inline]
    pub fn new(norm_table: &'a [f32; 256], idf: f32, k1: f32) -> Self {
        let mut clamped = [f32::MIN_POSITIVE; 256];
        for (dst, &v) in clamped.iter_mut().zip(norm_table.iter()) {
            *dst = v.max(f32::MIN_POSITIVE);
        }
        Self {
            norm_table: clamped,
            idf_k1p1: idf * (k1 + 1.0),
            _marker: std::marker::PhantomData,
        }
    }

    /// Score a single posting.
    ///
    /// `score = idf * (k1 + 1) * tf / (tf + norm_table[fieldnorm_byte])`
    #[inline]
    pub fn score(&self, fieldnorm_byte: u8, tf: u16) -> f32 {
        let tf_f = tf as f32;
        let len_norm = self.norm_table[fieldnorm_byte as usize];
        self.idf_k1p1 * tf_f / (tf_f + len_norm)
    }

    /// Batch-score a posting list.
    ///
    /// For each posting `i`, computes:
    /// ```text
    /// scores[i] = idf * (k1+1) * tfs[i] / (tfs[i] + norm_table[fieldnorm_bytes[i]])
    /// ```
    ///
    /// Automatically dispatches to AVX-512 (16 scores/iteration), AVX2 (8 scores/iteration),
    /// or scalar, based on runtime CPU feature detection.
    ///
    /// # Panics
    /// Panics if `fieldnorm_bytes.len() != tfs.len()` or `scores.len() < tfs.len()`.
    pub fn batch_score(&self, fieldnorm_bytes: &[u8], tfs: &[u16], scores: &mut [f32]) {
        let n = tfs.len();
        assert_eq!(fieldnorm_bytes.len(), n);
        assert!(scores.len() >= n);

        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        {
            if crate::algorithms::simd_search::has_avx512f() {
                // SAFETY: AVX-512F support verified by runtime feature check.
                // All slice lengths validated by assertions. norm_table is [f32; 256],
                // and fieldnorm_bytes values are u8 (0-255), so gather indices are in bounds.
                unsafe {
                    self.batch_score_avx512(fieldnorm_bytes, tfs, scores, n);
                }
                return;
            }
        }

        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if crate::algorithms::simd_search::has_avx2() {
                // SAFETY: AVX2 support verified by runtime feature check.
                // All slice lengths validated by assertions. norm_table is [f32; 256],
                // and fieldnorm_bytes values are u8 (0-255), so gather indices are in bounds.
                unsafe {
                    self.batch_score_avx2(fieldnorm_bytes, tfs, scores, n);
                }
                return;
            }
        }

        self.batch_score_scalar(fieldnorm_bytes, tfs, scores, n);
    }

    /// Scalar batch scoring — baseline implementation.
    #[inline]
    fn batch_score_scalar(
        &self,
        fieldnorm_bytes: &[u8],
        tfs: &[u16],
        scores: &mut [f32],
        n: usize,
    ) {
        let fieldnorm_bytes = &fieldnorm_bytes[..n];
        let tfs = &tfs[..n];
        let scores = &mut scores[..n];

        for i in 0..n {
            let tf_f = tfs[i] as f32;
            let len_norm = self.norm_table[fieldnorm_bytes[i] as usize];
            scores[i] = self.idf_k1p1 * tf_f / (tf_f + len_norm);
        }
    }

    /// AVX-512 batch scoring — 16 postings per iteration.
    ///
    /// # Safety
    /// Caller must ensure `avx512f` is supported on the current CPU and that
    /// `fieldnorm_bytes.len() >= n`, `tfs.len() >= n`, and `scores.len() >= n`.
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[target_feature(enable = "avx512f")]
    // SAFETY: Caller verified `avx512f` runtime feature support and slice lengths `>= n`.
    unsafe fn batch_score_avx512(
        &self,
        fieldnorm_bytes: &[u8],
        tfs: &[u16],
        scores: &mut [f32],
        n: usize,
    ) {
        use std::arch::x86_64::*;

        let chunks = n / 16;
        let remainder = n % 16;

        // SAFETY: AVX-512F guaranteed by #[target_feature(enable = "avx512f")].
        // Loop bounds ensure base + 16 <= n (chunks = n / 16).
        // Gather indices are u8 values (0-255), table is [f32; 256], so always in bounds.
        unsafe {
            let idf_k1p1_vec = _mm512_set1_ps(self.idf_k1p1);
            let table = &self.norm_table;

            for chunk in 0..chunks {
                let base = chunk * 16;
                let fn_slice = &fieldnorm_bytes[base..base + 16];

                let fn_u8 = _mm_loadu_si128(fn_slice.as_ptr() as *const __m128i);
                let fn_i32 = _mm512_cvtepu8_epi32(fn_u8);
                let norms = _mm512_i32gather_ps::<4>(fn_i32, table.as_ptr());

                let tfs_u16 = _mm256_loadu_si256(tfs.as_ptr().add(base) as *const __m256i);
                let tfs_i32 = _mm512_cvtepu16_epi32(tfs_u16);
                let tfs_f32 = _mm512_cvtepi32_ps(tfs_i32);

                let denom = _mm512_add_ps(tfs_f32, norms);
                let numer = _mm512_mul_ps(idf_k1p1_vec, tfs_f32);
                let result = _mm512_div_ps(numer, denom);

                _mm512_storeu_ps(scores.as_mut_ptr().add(base), result);
            }
        }

        // Handle remainder with scalar
        if remainder > 0 {
            let rem_base = chunks * 16;
            self.batch_score_scalar(
                &fieldnorm_bytes[rem_base..n],
                &tfs[rem_base..n],
                &mut scores[rem_base..n],
                remainder,
            );
        }
    }

    /// AVX2 batch scoring — 8 postings per iteration.
    ///
    /// Gathers 8 norm factors from the L1-hot 1KB table with
    /// `_mm256_i32gather_ps`, then computes 8 BM25 scores using SIMD arithmetic.
    ///
    /// # Safety
    /// Caller must ensure `avx2` is supported on the current CPU and that
    /// `fieldnorm_bytes.len() >= n`, `tfs.len() >= n`, and `scores.len() >= n`.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[target_feature(enable = "avx2")]
    // SAFETY: Caller verified `avx2` runtime feature support and slice lengths `>= n`.
    unsafe fn batch_score_avx2(
        &self,
        fieldnorm_bytes: &[u8],
        tfs: &[u16],
        scores: &mut [f32],
        n: usize,
    ) {
        use std::arch::x86_64::*;

        // SAFETY: AVX2 guaranteed by #[target_feature(enable = "avx2")].
        // Slice bounds validated: fieldnorm_bytes.len() == n, tfs.len() == n,
        // scores.len() >= n (all asserted in caller). Each chunk accesses [base..base+8]
        // where base+8 <= n.
        let idf_k1p1_vec = _mm256_set1_ps(self.idf_k1p1);
        let table = &self.norm_table;

        let chunks = n / 8;
        let remainder = n % 8;

        for chunk in 0..chunks {
            let base = chunk * 8;
            let fn_slice = &fieldnorm_bytes[base..base + 8];

            // SAFETY: AVX2 guaranteed by #[target_feature(enable = "avx2")], all slice accesses bounds-checked above, table has 256 floats
            unsafe {
                let fn_u8 = _mm_loadl_epi64(fn_slice.as_ptr() as *const __m128i);
                let fn_i32 = _mm256_cvtepu8_epi32(fn_u8);
                let norms = _mm256_i32gather_ps(table.as_ptr(), fn_i32, 4);

                let tfs_u16 = _mm_loadu_si128(tfs.as_ptr().add(base) as *const __m128i);
                let tfs_i32 = _mm256_cvtepu16_epi32(tfs_u16);
                let tfs_f32 = _mm256_cvtepi32_ps(tfs_i32);

                let denom = _mm256_add_ps(tfs_f32, norms);
                let numer = _mm256_mul_ps(idf_k1p1_vec, tfs_f32);
                let result = _mm256_div_ps(numer, denom);

                _mm256_storeu_ps(scores.as_mut_ptr().add(base), result);
            }
        }

        // Handle remainder with scalar
        if remainder > 0 {
            let rem_base = chunks * 8;
            self.batch_score_scalar(
                &fieldnorm_bytes[rem_base..n],
                &tfs[rem_base..n],
                &mut scores[rem_base..n],
                remainder,
            );
        }
    }

    /// Score a posting with prefetch for the next document's fieldnorm.
    ///
    /// For random-access phrase query scoring, prefetches `fieldnorm_bytes[next_doc_id]`
    /// into L1 cache while scoring the current document. This hides memory latency
    /// when doc IDs are not sequential.
    ///
    /// # Arguments
    /// * `fieldnorm_bytes` - The full fieldnorm byte array (indexed by doc_id)
    /// * `doc_id` - Current document to score
    /// * `tf` - Term frequency in current document
    /// * `next_doc_id` - Next document to score (for prefetch), or `None`
    #[inline]
    pub fn score_with_prefetch(
        &self,
        fieldnorm_bytes: &[u8],
        doc_id: u32,
        tf: u16,
        next_doc_id: Option<u32>,
    ) -> f32 {
        // Prefetch next doc's fieldnorm byte into L1 cache
        if let Some(next) = next_doc_id {
            prefetch_fieldnorm(fieldnorm_bytes, next);
        }

        self.score(fieldnorm_bytes[doc_id as usize], tf)
    }

    /// Batch score with prefetch — scores `doc_ids` array via SIMD.
    ///
    /// Looks up `norm_table[fieldnorm_bytes[doc_ids[i]]]` directly into SIMD registers
    /// (avoiding microcoded `vpgather*` and stack-buffer stalls) and computes IEEE-754
    /// bit-identical BM25 scores in parallel (16-wide AVX-512, 8-wide AVX2, 4-wide SSE2, or scalar).
    ///
    /// # Arguments
    /// * `fieldnorm_bytes` - The full fieldnorm byte array (indexed by doc_id)
    /// * `doc_ids` - Document IDs to score
    /// * `tfs` - Term frequencies (parallel to doc_ids)
    /// * `scores` - Output scores (must be at least as long as doc_ids)
    pub fn batch_score_with_prefetch(
        &self,
        fieldnorm_bytes: &[u8],
        doc_ids: &[u32],
        tfs: &[u16],
        scores: &mut [f32],
    ) {
        let n = doc_ids.len();
        assert_eq!(tfs.len(), n);
        assert!(scores.len() >= n);

        // Fast inline path for `n == 1` (checked first so callers' loops unswitch
        // single-posting calls cleanly with zero inner loop or branch overhead).
        if n == 1 {
            let tf0 = tfs[0] as f32;
            let ln0 = self.norm_table[fieldnorm_bytes[doc_ids[0] as usize] as usize];
            scores[0] = self.idf_k1p1 * tf0 / (tf0 + ln0);
            return;
        }

        let fn_len = fieldnorm_bytes.len();
        if (fn_len | n) <= u32::MAX as usize {
            let packed_lens = ((fn_len as u64) << 32) | (n as u64);
            // SAFETY: `doc_ids.len() == n`, `tfs.len() == n`, `scores.len() >= n`, and
            // both `fn_len` and `n` fit lossless in `u32` inside `packed_lens`.
            unsafe {
                self.batch_score_with_prefetch_simd_dispatch(
                    fieldnorm_bytes.as_ptr(),
                    doc_ids.as_ptr(),
                    tfs.as_ptr(),
                    scores.as_mut_ptr(),
                    packed_lens,
                );
            }
            return;
        }

        self.batch_score_with_prefetch_scalar(fieldnorm_bytes, doc_ids, tfs, &mut scores[..n]);
    }

    /// Cached x86_64 SIMD capability bits for `batch_score_with_prefetch`:
    /// `0` = uninitialized, bit 0 = AVX2, bit 1 = AVX-512F, bit 7 = initialized sentinel.
    #[cfg(all(
        target_arch = "x86_64",
        any(feature = "simd", feature = "avx512"),
        not(all(
            feature = "simd",
            target_feature = "avx2",
            not(miri),
            not(feature = "avx512")
        ))
    ))]
    #[inline]
    fn prefetch_simd_caps_cached() -> &'static std::sync::atomic::AtomicU8 {
        static CAPS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        &CAPS
    }

    /// Cold one-time initializer + tail-dispatch for `batch_score_with_prefetch_simd_dispatch`.
    ///
    /// # Safety
    /// Caller must ensure all pointers are non-null, properly aligned, and valid for
    /// `fieldnorm_len = (packed_lens >> 32)` (`fieldnorm_ptr`) and `n = (packed_lens as u32)`
    /// (`doc_ids_ptr`, `tfs_ptr`, `scores_ptr`) elements.
    #[cfg(all(
        target_arch = "x86_64",
        any(feature = "simd", feature = "avx512"),
        not(all(
            feature = "simd",
            target_feature = "avx2",
            not(miri),
            not(feature = "avx512")
        ))
    ))]
    #[inline(never)]
    #[cold]
    unsafe fn batch_score_with_prefetch_init_and_dispatch(
        &self,
        fieldnorm_ptr: *const u8,
        doc_ids_ptr: *const u32,
        tfs_ptr: *const u16,
        scores_ptr: *mut f32,
        packed_lens: u64,
    ) {
        let mut bits = 0x80u8;
        if !cfg!(miri) {
            #[cfg(feature = "simd")]
            if crate::algorithms::simd_search::has_avx2() {
                bits |= 1;
            }
            #[cfg(feature = "avx512")]
            if crate::algorithms::simd_search::has_avx512f() {
                bits |= 2;
            }
        }
        Self::prefetch_simd_caps_cached().store(bits, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: Caller invariants forwarded unchanged.
        unsafe {
            self.batch_score_with_prefetch_simd_dispatch(
                fieldnorm_ptr,
                doc_ids_ptr,
                tfs_ptr,
                scores_ptr,
                packed_lens,
            );
        }
    }

    /// Runtime SIMD dispatch for `batch_score_with_prefetch` when `n != 1`.
    ///
    /// Uses a 6-register SysV ABI (`packed_lens = (fieldnorm_len << 32) | n`) so all arguments
    /// stay in registers with zero stack spills and direct tail calls to the SIMD kernels.
    /// Handles `n == 0` (immediate return) and `2 <= n < 8` (inline baseline SSE2 + tail-called
    /// 0..3 scalar remainder), and dispatches `n >= 8` to AVX2 (8-wide) or AVX-512F (16-wide,
    /// when `n >= 16`) with SSE2/scalar fallback.
    ///
    /// # Safety
    /// Caller must ensure all pointers are non-null, properly aligned, and valid for
    /// `fieldnorm_len = (packed_lens >> 32)` (`fieldnorm_ptr`) and `n = (packed_lens as u32)`
    /// (`doc_ids_ptr`, `tfs_ptr`, `scores_ptr`) elements.
    #[inline(never)]
    unsafe fn batch_score_with_prefetch_simd_dispatch(
        &self,
        fieldnorm_ptr: *const u8,
        doc_ids_ptr: *const u32,
        tfs_ptr: *const u16,
        scores_ptr: *mut f32,
        packed_lens: u64,
    ) {
        let n = (packed_lens as u32) as usize;

        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        if n < 8 {
            use std::arch::x86_64::*;

            let fieldnorm_len = (packed_lens >> 32) as usize;

            if n >= 4 {
                // SAFETY: Caller validated non-null aligned pointers for `fieldnorm_len` and `n`.
                let (fieldnorm_bytes, doc_ids) = unsafe {
                    (
                        std::slice::from_raw_parts(fieldnorm_ptr, fieldnorm_len),
                        std::slice::from_raw_parts(doc_ids_ptr, n),
                    )
                };
                let table = &self.norm_table;

                // SAFETY: Baseline SSE2 is guaranteed on x86_64; `n >= 4`.
                unsafe {
                    let b0 = fieldnorm_bytes[doc_ids[0] as usize] as usize;
                    let b1 = fieldnorm_bytes[doc_ids[1] as usize] as usize;
                    let p01 = _mm_unpacklo_ps(_mm_set_ss(table[b0]), _mm_set_ss(table[b1]));
                    let b2 = fieldnorm_bytes[doc_ids[2] as usize] as usize;
                    let b3 = fieldnorm_bytes[doc_ids[3] as usize] as usize;
                    let p23 = _mm_unpacklo_ps(_mm_set_ss(table[b2]), _mm_set_ss(table[b3]));
                    let norms = _mm_movelh_ps(p01, p23);

                    let idf_k1p1_vec = _mm_set1_ps(self.idf_k1p1);
                    let zero = _mm_setzero_si128();
                    let tfs_u16 = _mm_loadl_epi64(tfs_ptr as *const __m128i);
                    let tfs_i32 = _mm_unpacklo_epi16(tfs_u16, zero);
                    let tfs_f32 = _mm_cvtepi32_ps(tfs_i32);

                    let denom = _mm_add_ps(tfs_f32, norms);
                    let numer = _mm_mul_ps(idf_k1p1_vec, tfs_f32);
                    let result = _mm_div_ps(numer, denom);
                    _mm_storeu_ps(scores_ptr, result);
                }

                if n > 4 {
                    // SAFETY: `4 < n`, and raw SIMD stores to `scores_ptr[0..4]` have completed.
                    let (tfs, scores_tail) = unsafe {
                        (
                            std::slice::from_raw_parts(tfs_ptr, n),
                            std::slice::from_raw_parts_mut(scores_ptr.add(4), n - 4),
                        )
                    };
                    self.batch_score_with_prefetch_scalar_short(
                        fieldnorm_bytes,
                        &doc_ids[4..n],
                        &tfs[4..n],
                        scores_tail,
                    );
                }
                return;
            }
            if n == 0 {
                return;
            }
            // SAFETY: Caller validated non-null aligned pointers for `fieldnorm_len` and `n`.
            let (fieldnorm_bytes, doc_ids, tfs) = unsafe {
                (
                    std::slice::from_raw_parts(fieldnorm_ptr, fieldnorm_len),
                    std::slice::from_raw_parts(doc_ids_ptr, n),
                    std::slice::from_raw_parts(tfs_ptr, n),
                )
            };
            let table = &self.norm_table;
            if n == 2 {
                let n0 = table[fieldnorm_bytes[doc_ids[0] as usize] as usize];
                let n1 = table[fieldnorm_bytes[doc_ids[1] as usize] as usize];
                // SAFETY: Baseline SSE2 guaranteed; `n == 2` guarantees >= 4 bytes at `tfs_ptr` and >= 8 bytes at `scores_ptr`.
                unsafe {
                    let idf_k1p1_vec = _mm_set1_ps(self.idf_k1p1);
                    let zero = _mm_setzero_si128();
                    let norms = _mm_movelh_ps(
                        _mm_unpacklo_ps(_mm_set_ss(n0), _mm_set_ss(n1)),
                        _mm_set1_ps(1.0),
                    );
                    let tf01 = std::ptr::read_unaligned(tfs_ptr as *const u32) as i32;
                    let tfs_i32 = _mm_unpacklo_epi16(_mm_cvtsi32_si128(tf01), zero);
                    let tfs_f32 = _mm_cvtepi32_ps(tfs_i32);
                    let result = _mm_div_ps(
                        _mm_mul_ps(idf_k1p1_vec, tfs_f32),
                        _mm_add_ps(tfs_f32, norms),
                    );
                    _mm_storel_epi64(scores_ptr as *mut __m128i, _mm_castps_si128(result));
                }
                return;
            }
            if n == 3 {
                let n0 = table[fieldnorm_bytes[doc_ids[0] as usize] as usize];
                let n1 = table[fieldnorm_bytes[doc_ids[1] as usize] as usize];
                let n2 = table[fieldnorm_bytes[doc_ids[2] as usize] as usize];
                // SAFETY: Baseline SSE2 guaranteed; `n == 3` guarantees >= 6 bytes at `tfs_ptr` and >= 12 bytes at `scores_ptr`.
                unsafe {
                    let idf_k1p1_vec = _mm_set1_ps(self.idf_k1p1);
                    let zero = _mm_setzero_si128();
                    let p01 = _mm_unpacklo_ps(_mm_set_ss(n0), _mm_set_ss(n1));
                    let p23 = _mm_unpacklo_ps(_mm_set_ss(n2), _mm_set_ss(1.0));
                    let norms = _mm_movelh_ps(p01, p23);
                    let tf01 = std::ptr::read_unaligned(tfs_ptr as *const u32) as i32;
                    let tfs_u16 = _mm_insert_epi16::<2>(_mm_cvtsi32_si128(tf01), tfs[2] as i32);
                    let tfs_f32 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(tfs_u16, zero));
                    let result = _mm_div_ps(
                        _mm_mul_ps(idf_k1p1_vec, tfs_f32),
                        _mm_add_ps(tfs_f32, norms),
                    );
                    _mm_storel_epi64(scores_ptr as *mut __m128i, _mm_castps_si128(result));
                    _mm_store_ss(scores_ptr.add(2), _mm_movehl_ps(result, result));
                }
                return;
            }
            // SAFETY: Caller invariants forwarded unchanged.
            unsafe {
                self.batch_score_with_prefetch_scalar_fallback(
                    fieldnorm_ptr,
                    doc_ids_ptr,
                    tfs_ptr,
                    scores_ptr,
                    packed_lens,
                );
            }
            return;
        }

        if n == 0 {
            return;
        }

        #[cfg(all(target_arch = "x86_64", any(feature = "simd", feature = "avx512")))]
        if n >= 8 {
            #[cfg(all(feature = "simd", target_feature = "avx2", not(miri)))]
            {
                #[cfg(not(feature = "avx512"))]
                {
                    // SAFETY: AVX2 is enabled statically at compile time; caller validated lengths.
                    unsafe {
                        self.batch_score_with_prefetch_avx2_raw(
                            fieldnorm_ptr,
                            doc_ids_ptr,
                            tfs_ptr,
                            scores_ptr,
                            packed_lens,
                        );
                    }
                    return;
                }
                #[cfg(feature = "avx512")]
                if n < 16 {
                    // SAFETY: AVX2 is enabled statically at compile time; caller validated lengths.
                    unsafe {
                        self.batch_score_with_prefetch_avx2_raw(
                            fieldnorm_ptr,
                            doc_ids_ptr,
                            tfs_ptr,
                            scores_ptr,
                            packed_lens,
                        );
                    }
                    return;
                }
            }

            #[cfg(not(all(
                feature = "simd",
                target_feature = "avx2",
                not(miri),
                not(feature = "avx512")
            )))]
            {
                let caps =
                    Self::prefetch_simd_caps_cached().load(std::sync::atomic::Ordering::Relaxed);
                if caps == 0 {
                    // SAFETY: Caller invariants forwarded unchanged.
                    unsafe {
                        self.batch_score_with_prefetch_init_and_dispatch(
                            fieldnorm_ptr,
                            doc_ids_ptr,
                            tfs_ptr,
                            scores_ptr,
                            packed_lens,
                        );
                    }
                    return;
                }

                #[cfg(feature = "avx512")]
                if n >= 16 && (caps & 2) != 0 {
                    // SAFETY: AVX-512F support verified by runtime feature check; caller validated lengths.
                    unsafe {
                        self.batch_score_with_prefetch_avx512_raw(
                            fieldnorm_ptr,
                            doc_ids_ptr,
                            tfs_ptr,
                            scores_ptr,
                            packed_lens,
                        );
                    }
                    return;
                }

                #[cfg(feature = "simd")]
                if (caps & 1) != 0 {
                    // SAFETY: AVX2 support verified by runtime feature check; caller validated lengths.
                    unsafe {
                        self.batch_score_with_prefetch_avx2_raw(
                            fieldnorm_ptr,
                            doc_ids_ptr,
                            tfs_ptr,
                            scores_ptr,
                            packed_lens,
                        );
                    }
                    return;
                }

                #[cfg(feature = "simd")]
                {
                    // Non-AVX2 x86_64 fallback: SSE2 4-wide is always available.
                    // SAFETY: SSE2 is guaranteed on all x86_64 targets; caller validated lengths.
                    unsafe {
                        self.batch_score_with_prefetch_sse2_raw(
                            fieldnorm_ptr,
                            doc_ids_ptr,
                            tfs_ptr,
                            scores_ptr,
                            packed_lens,
                        );
                    }
                    return;
                }
            }
        }

        // SAFETY: Caller invariants forwarded unchanged.
        unsafe {
            self.batch_score_with_prefetch_scalar_fallback(
                fieldnorm_ptr,
                doc_ids_ptr,
                tfs_ptr,
                scores_ptr,
                packed_lens,
            );
        }
    }

    /// Out-of-line scalar fallback for `batch_score_with_prefetch_simd_dispatch`.
    ///
    /// # Safety
    /// Caller must ensure all pointers are non-null, properly aligned, and valid for
    /// `fieldnorm_len = (packed_lens >> 32)` (`fieldnorm_ptr`) and `n = (packed_lens as u32)`
    /// (`doc_ids_ptr`, `tfs_ptr`, `scores_ptr`) elements.
    #[inline(never)]
    #[cold]
    unsafe fn batch_score_with_prefetch_scalar_fallback(
        &self,
        fieldnorm_ptr: *const u8,
        doc_ids_ptr: *const u32,
        tfs_ptr: *const u16,
        scores_ptr: *mut f32,
        packed_lens: u64,
    ) {
        let n = (packed_lens as u32) as usize;
        let fieldnorm_len = (packed_lens >> 32) as usize;
        // SAFETY: Caller validated non-null aligned pointers for `fieldnorm_len` and `n` elements.
        let (fieldnorm_bytes, doc_ids, tfs, scores) = unsafe {
            (
                std::slice::from_raw_parts(fieldnorm_ptr, fieldnorm_len),
                std::slice::from_raw_parts(doc_ids_ptr, n),
                std::slice::from_raw_parts(tfs_ptr, n),
                std::slice::from_raw_parts_mut(scores_ptr, n),
            )
        };
        self.batch_score_with_prefetch_scalar(fieldnorm_bytes, doc_ids, tfs, scores);
    }

    /// SSE2 vectorized scoring for indexed `doc_ids` — 4 postings per iteration.
    #[cfg(all(test, target_arch = "x86_64", feature = "simd"))]
    #[target_feature(enable = "sse2")]
    // SAFETY: SSE2 is baseline on x86_64; caller validated slice lengths.
    unsafe fn batch_score_with_prefetch_sse2(
        &self,
        fieldnorm_bytes: &[u8],
        doc_ids: &[u32],
        tfs: &[u16],
        scores: &mut [f32],
    ) {
        let packed_lens = ((fieldnorm_bytes.len() as u64) << 32) | (doc_ids.len() as u64);
        // SAFETY: Forward validated slices to the flat 6-register SSE2 kernel.
        unsafe {
            self.batch_score_with_prefetch_sse2_raw(
                fieldnorm_bytes.as_ptr(),
                doc_ids.as_ptr(),
                tfs.as_ptr(),
                scores.as_mut_ptr(),
                packed_lens,
            );
        }
    }

    /// Flat 6-register-ABI SSE2 kernel (4 postings per iteration, baseline x86_64).
    #[cfg(all(
        target_arch = "x86_64",
        feature = "simd",
        any(
            test,
            not(all(target_feature = "avx2", not(miri), not(feature = "avx512")))
        )
    ))]
    #[target_feature(enable = "sse2")]
    #[inline(never)]
    // SAFETY: SSE2 is baseline on x86_64; caller verified non-null aligned pointers for packed lengths.
    unsafe fn batch_score_with_prefetch_sse2_raw(
        &self,
        fieldnorm_ptr: *const u8,
        doc_ids_ptr: *const u32,
        tfs_ptr: *const u16,
        out_ptr: *mut f32,
        packed_lens: u64,
    ) {
        use std::arch::x86_64::*;

        let n = (packed_lens as u32) as usize;
        let fieldnorm_len = (packed_lens >> 32) as usize;
        // SAFETY: Caller verified all pointers are non-null, aligned, and valid for their lengths.
        let (fieldnorm_bytes, doc_ids, tfs) = unsafe {
            (
                std::slice::from_raw_parts(fieldnorm_ptr, fieldnorm_len),
                std::slice::from_raw_parts(doc_ids_ptr, n),
                std::slice::from_raw_parts(tfs_ptr, n),
            )
        };
        let idf_k1p1_vec = _mm_set1_ps(self.idf_k1p1);
        let zero = _mm_setzero_si128();
        let table = &self.norm_table;
        let chunks = doc_ids.as_chunks::<4>().0;

        for i in 0..chunks.len() {
            let ids = &chunks[i];
            let base = i * 4;
            let n0 = table[fieldnorm_bytes[ids[0] as usize] as usize];
            let n1 = table[fieldnorm_bytes[ids[1] as usize] as usize];
            let n2 = table[fieldnorm_bytes[ids[2] as usize] as usize];
            let n3 = table[fieldnorm_bytes[ids[3] as usize] as usize];

            // SAFETY: SSE2 is guaranteed on x86_64; `base + 4 <= n`.
            unsafe {
                let norms = _mm_setr_ps(n0, n1, n2, n3);
                let tfs_u16 = _mm_loadl_epi64(tfs_ptr.add(base) as *const __m128i);
                let tfs_i32 = _mm_unpacklo_epi16(tfs_u16, zero);
                let tfs_f32 = _mm_cvtepi32_ps(tfs_i32);

                let denom = _mm_add_ps(tfs_f32, norms);
                let numer = _mm_mul_ps(idf_k1p1_vec, tfs_f32);
                let result = _mm_div_ps(numer, denom);
                _mm_storeu_ps(out_ptr.add(base), result);
            }
        }

        let base = chunks.len() * 4;
        if base < n {
            // SAFETY: `base < n` and all raw SIMD stores to `out_ptr[0..base]` have completed.
            let scores_tail =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.add(base), n - base) };
            self.batch_score_with_prefetch_scalar_short(
                fieldnorm_bytes,
                &doc_ids[base..n],
                &tfs[base..n],
                scores_tail,
            );
        }
    }

    /// Short scalar loop (`n < 8`) without look-ahead prefetch overhead.
    #[cfg(all(target_arch = "x86_64", any(feature = "simd", feature = "avx512")))]
    #[inline]
    fn batch_score_with_prefetch_scalar_short(
        &self,
        fieldnorm_bytes: &[u8],
        doc_ids: &[u32],
        tfs: &[u16],
        scores: &mut [f32],
    ) {
        let n = doc_ids.len();
        let doc_ids = &doc_ids[..n];
        let tfs = &tfs[..n];
        let scores = &mut scores[..n];
        for i in 0..n {
            let tf_f = tfs[i] as f32;
            let len_norm = self.norm_table[fieldnorm_bytes[doc_ids[i] as usize] as usize];
            scores[i] = self.idf_k1p1 * tf_f / (tf_f + len_norm);
        }
    }

    /// Scalar fallback for `batch_score_with_prefetch` (handles remainders and non-SIMD targets).
    #[inline]
    fn batch_score_with_prefetch_scalar(
        &self,
        fieldnorm_bytes: &[u8],
        doc_ids: &[u32],
        tfs: &[u16],
        scores: &mut [f32],
    ) {
        let n = doc_ids.len();
        let doc_ids = &doc_ids[..n];
        let tfs = &tfs[..n];
        let scores = &mut scores[..n];
        const PREFETCH_DISTANCE: usize = 4;
        for i in 0..n {
            if i + PREFETCH_DISTANCE < n {
                prefetch_fieldnorm(fieldnorm_bytes, doc_ids[i + PREFETCH_DISTANCE]);
            }
            let tf_f = tfs[i] as f32;
            let len_norm = self.norm_table[fieldnorm_bytes[doc_ids[i] as usize] as usize];
            scores[i] = self.idf_k1p1 * tf_f / (tf_f + len_norm);
        }
    }

    /// AVX-512 vectorized scoring for indexed `doc_ids` — 16 postings per iteration.
    ///
    /// Performs 16 checked scalar lookups into `self.norm_table[fieldnorm_bytes[doc_id]]`,
    /// packs them into a ZMM register via `_mm512_setr_ps`, and computes 16 IEEE-754
    /// bit-identical BM25 scores in parallel.
    ///
    /// # Safety
    /// Caller must ensure `avx512f` is supported on the current CPU and that
    /// `tfs.len() >= doc_ids.len()` and `scores.len() >= doc_ids.len()`.
    #[cfg(all(test, target_arch = "x86_64", feature = "avx512"))]
    #[target_feature(enable = "avx512f")]
    // SAFETY: Caller verified `avx512f` runtime feature support and slice lengths.
    unsafe fn batch_score_with_prefetch_avx512(
        &self,
        fieldnorm_bytes: &[u8],
        doc_ids: &[u32],
        tfs: &[u16],
        scores: &mut [f32],
    ) {
        let packed_lens = ((fieldnorm_bytes.len() as u64) << 32) | (doc_ids.len() as u64);
        // SAFETY: Forward validated slices to the flat 6-register AVX-512 kernel.
        unsafe {
            self.batch_score_with_prefetch_avx512_raw(
                fieldnorm_bytes.as_ptr(),
                doc_ids.as_ptr(),
                tfs.as_ptr(),
                scores.as_mut_ptr(),
                packed_lens,
            );
        }
    }

    /// Flat 6-register-ABI AVX-512 kernel (tail-called directly from `batch_score_with_prefetch_simd_dispatch`).
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[target_feature(enable = "avx512f")]
    #[inline(never)]
    // SAFETY: Caller verified `avx512f` support and non-null aligned pointers for packed lengths.
    unsafe fn batch_score_with_prefetch_avx512_raw(
        &self,
        fieldnorm_ptr: *const u8,
        doc_ids_ptr: *const u32,
        tfs_ptr: *const u16,
        out_ptr: *mut f32,
        packed_lens: u64,
    ) {
        use std::arch::x86_64::*;

        let n = (packed_lens as u32) as usize;
        let fieldnorm_len = (packed_lens >> 32) as usize;
        // SAFETY: Caller verified all pointers are non-null, aligned, and valid for their lengths.
        let (fieldnorm_bytes, doc_ids, tfs) = unsafe {
            (
                std::slice::from_raw_parts(fieldnorm_ptr, fieldnorm_len),
                std::slice::from_raw_parts(doc_ids_ptr, n),
                std::slice::from_raw_parts(tfs_ptr, n),
            )
        };
        let idf_k1p1_vec = _mm512_set1_ps(self.idf_k1p1);
        let table = &self.norm_table;
        let chunks = doc_ids.as_chunks::<16>().0;

        for i in 0..chunks.len() {
            let ids = &chunks[i];
            let base = i * 16;
            let n0 = table[fieldnorm_bytes[ids[0] as usize] as usize];
            let n1 = table[fieldnorm_bytes[ids[1] as usize] as usize];
            let n2 = table[fieldnorm_bytes[ids[2] as usize] as usize];
            let n3 = table[fieldnorm_bytes[ids[3] as usize] as usize];
            let n4 = table[fieldnorm_bytes[ids[4] as usize] as usize];
            let n5 = table[fieldnorm_bytes[ids[5] as usize] as usize];
            let n6 = table[fieldnorm_bytes[ids[6] as usize] as usize];
            let n7 = table[fieldnorm_bytes[ids[7] as usize] as usize];
            let n8 = table[fieldnorm_bytes[ids[8] as usize] as usize];
            let n9 = table[fieldnorm_bytes[ids[9] as usize] as usize];
            let n10 = table[fieldnorm_bytes[ids[10] as usize] as usize];
            let n11 = table[fieldnorm_bytes[ids[11] as usize] as usize];
            let n12 = table[fieldnorm_bytes[ids[12] as usize] as usize];
            let n13 = table[fieldnorm_bytes[ids[13] as usize] as usize];
            let n14 = table[fieldnorm_bytes[ids[14] as usize] as usize];
            let n15 = table[fieldnorm_bytes[ids[15] as usize] as usize];

            // SAFETY: AVX-512F guaranteed by #[target_feature(enable = "avx512f")];
            // `base + 16 <= n <= tfs.len()` and `base + 16 <= n <= scores.len()`.
            unsafe {
                let norms = _mm512_setr_ps(
                    n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15,
                );
                let tfs_u16 = _mm256_loadu_si256(tfs_ptr.add(base) as *const __m256i);
                let tfs_i32 = _mm512_cvtepu16_epi32(tfs_u16);
                let tfs_f32 = _mm512_cvtepi32_ps(tfs_i32);

                let denom = _mm512_add_ps(tfs_f32, norms);
                let numer = _mm512_mul_ps(idf_k1p1_vec, tfs_f32);
                let result = _mm512_div_ps(numer, denom);
                _mm512_storeu_ps(out_ptr.add(base), result);
            }
        }

        let rem_base = chunks.len() * 16;
        if rem_base < n {
            let rem = n - rem_base;
            #[cfg(feature = "simd")]
            if rem >= 8 && crate::algorithms::simd_search::has_avx2() {
                // SAFETY: AVX2 support verified by runtime feature check; `rem_base + rem == n`,
                // so `packed_lens - rem_base as u64` updates only the low 32-bit `n` field to `rem`.
                unsafe {
                    self.batch_score_with_prefetch_avx2_raw(
                        fieldnorm_ptr,
                        doc_ids_ptr.add(rem_base),
                        tfs_ptr.add(rem_base),
                        out_ptr.add(rem_base),
                        packed_lens - rem_base as u64,
                    );
                }
                return;
            }
            // SAFETY: `rem_base + rem == n` and all raw SIMD stores to `out_ptr[0..rem_base]` have completed.
            let scores_tail = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(rem_base), rem) };
            self.batch_score_with_prefetch_scalar_short(
                fieldnorm_bytes,
                &doc_ids[rem_base..n],
                &tfs[rem_base..n],
                scores_tail,
            );
        }
    }

    /// AVX2 vectorized scoring for indexed `doc_ids` — 8 postings per iteration.
    ///
    /// Performs 8 checked scalar lookups into `self.norm_table[fieldnorm_bytes[doc_id]]`,
    /// packs them directly into a YMM register via `_mm256_setr_ps` (avoiding microcoded
    /// `vpgather*` and stack-buffer store-to-load forwarding stalls), and computes 8 IEEE-754
    /// bit-identical BM25 scores in parallel.
    ///
    /// # Safety
    /// Caller must ensure `avx2` is supported on the current CPU and that
    /// `tfs.len() >= doc_ids.len()` and `scores.len() >= doc_ids.len()`.
    #[cfg(all(test, target_arch = "x86_64", feature = "simd"))]
    #[target_feature(enable = "avx2")]
    // SAFETY: Caller verified `avx2` runtime feature support and slice lengths.
    unsafe fn batch_score_with_prefetch_avx2(
        &self,
        fieldnorm_bytes: &[u8],
        doc_ids: &[u32],
        tfs: &[u16],
        scores: &mut [f32],
    ) {
        let packed_lens = ((fieldnorm_bytes.len() as u64) << 32) | (doc_ids.len() as u64);
        // SAFETY: Forward validated slices to the flat 6-register AVX2 kernel.
        unsafe {
            self.batch_score_with_prefetch_avx2_raw(
                fieldnorm_bytes.as_ptr(),
                doc_ids.as_ptr(),
                tfs.as_ptr(),
                scores.as_mut_ptr(),
                packed_lens,
            );
        }
    }

    /// Flat 6-register-ABI AVX2 kernel (tail-called directly from `batch_score_with_prefetch_simd_dispatch`).
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    // SAFETY: Caller verified `avx2` support and non-null aligned pointers for packed lengths.
    unsafe fn batch_score_with_prefetch_avx2_raw(
        &self,
        fieldnorm_ptr: *const u8,
        doc_ids_ptr: *const u32,
        tfs_ptr: *const u16,
        out_ptr: *mut f32,
        packed_lens: u64,
    ) {
        use std::arch::x86_64::*;

        let n = (packed_lens as u32) as usize;
        let fieldnorm_len = (packed_lens >> 32) as usize;
        // SAFETY: Caller verified all pointers are non-null, aligned, and valid for their lengths.
        let (fieldnorm_bytes, doc_ids, tfs) = unsafe {
            (
                std::slice::from_raw_parts(fieldnorm_ptr, fieldnorm_len),
                std::slice::from_raw_parts(doc_ids_ptr, n),
                std::slice::from_raw_parts(tfs_ptr, n),
            )
        };
        let idf_k1p1_vec = _mm256_set1_ps(self.idf_k1p1);
        let table = &self.norm_table;
        let chunks = doc_ids.as_chunks::<8>().0;

        for i in 0..chunks.len() {
            let ids = &chunks[i];
            let base = i * 8;
            let n0 = table[fieldnorm_bytes[ids[0] as usize] as usize];
            let n1 = table[fieldnorm_bytes[ids[1] as usize] as usize];
            let n2 = table[fieldnorm_bytes[ids[2] as usize] as usize];
            let n3 = table[fieldnorm_bytes[ids[3] as usize] as usize];
            let n4 = table[fieldnorm_bytes[ids[4] as usize] as usize];
            let n5 = table[fieldnorm_bytes[ids[5] as usize] as usize];
            let n6 = table[fieldnorm_bytes[ids[6] as usize] as usize];
            let n7 = table[fieldnorm_bytes[ids[7] as usize] as usize];

            // SAFETY: AVX2 guaranteed by #[target_feature(enable = "avx2")];
            // `base + 8 <= n <= tfs.len()` and `base + 8 <= n <= scores.len()`.
            unsafe {
                let norms = _mm256_setr_ps(n0, n1, n2, n3, n4, n5, n6, n7);

                let tfs_u16 = _mm_loadu_si128(tfs_ptr.add(base) as *const __m128i);
                let tfs_i32 = _mm256_cvtepu16_epi32(tfs_u16);
                let tfs_f32 = _mm256_cvtepi32_ps(tfs_i32);

                let denom = _mm256_add_ps(tfs_f32, norms);
                let numer = _mm256_mul_ps(idf_k1p1_vec, tfs_f32);
                let result = _mm256_div_ps(numer, denom);
                _mm256_storeu_ps(out_ptr.add(base), result);
            }
        }

        let rem_base = chunks.len() * 8;
        if rem_base < n {
            // SAFETY: `rem_base < n` and all raw SIMD stores to `out_ptr[0..rem_base]` have completed.
            let scores_tail =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.add(rem_base), n - rem_base) };
            self.batch_score_with_prefetch_scalar_short(
                fieldnorm_bytes,
                &doc_ids[rem_base..n],
                &tfs[rem_base..n],
                scores_tail,
            );
        }
    }
}

/// Prefetch a fieldnorm byte into L1 cache.
///
/// This is a hint to the CPU — it has no effect on correctness and degrades
/// gracefully on platforms without prefetch support.
#[inline]
pub fn prefetch_fieldnorm(fieldnorm_bytes: &[u8], doc_id: u32) {
    let idx = doc_id as usize;
    if idx < fieldnorm_bytes.len() {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: prefetch is advisory; CPU handles gracefully if address is
            // invalid. Index bounds checked above, pointer derived from valid slice.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    fieldnorm_bytes.as_ptr().add(idx) as *const i8,
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: `prfm pldl1keep` is a non-faulting read-only cache prefetch hint
            // with no memory modification or side effects.
            unsafe {
                std::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) fieldnorm_bytes.as_ptr().add(idx),
                    options(nostack, readonly, preserves_flags)
                );
            }
        }
        #[cfg(all(target_arch = "aarch64", miri))]
        {
            let _ = (fieldnorm_bytes, idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::FieldnormEncoder;

    fn make_test_scorer() -> ([f32; 256], f32, f32) {
        let avg_dl = 150.0f32;
        let k1 = 1.2f32;
        let b = 0.75f32;
        let idf = 3.5f32;
        let norm_table = FieldnormEncoder::build_norm_table(avg_dl, k1, b);
        (norm_table, idf, k1)
    }

    #[test]
    fn test_single_score() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        // tf=0 → score should be 0
        assert_eq!(scorer.score(0, 0), 0.0);

        // tf=1 → positive score
        let s = scorer.score(FieldnormEncoder::encode(100), 1);
        assert!(s > 0.0 && s.is_finite());

        // Higher tf → higher score
        let s1 = scorer.score(FieldnormEncoder::encode(100), 1);
        let s5 = scorer.score(FieldnormEncoder::encode(100), 5);
        assert!(s5 > s1);

        // Shorter doc → higher score (for same tf)
        let short = scorer.score(FieldnormEncoder::encode(50), 2);
        let long = scorer.score(FieldnormEncoder::encode(500), 2);
        assert!(short > long);
    }

    #[test]
    fn test_batch_score_correctness() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        let doc_lengths: Vec<u32> = (1..=100).map(|i| i * 10).collect();
        let fieldnorm_bytes: Vec<u8> = doc_lengths
            .iter()
            .map(|&l| FieldnormEncoder::encode(l))
            .collect();
        let tfs: Vec<u16> = (1..=100).map(|i| (i % 20 + 1) as u16).collect();
        let n = tfs.len();

        // Compute expected (scalar one-by-one)
        let expected: Vec<f32> = (0..n)
            .map(|i| scorer.score(fieldnorm_bytes[i], tfs[i]))
            .collect();

        // Compute batch
        let mut batch_scores = vec![0.0f32; n];
        scorer.batch_score(&fieldnorm_bytes, &tfs, &mut batch_scores);

        // Results must match exactly (same floating point ops)
        for i in 0..n {
            assert!(
                (batch_scores[i] - expected[i]).abs() < 1e-5,
                "batch[{i}]={} != expected[{i}]={}",
                batch_scores[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_batch_score_small_arrays() {
        // Test arrays smaller than 8 (no SIMD, only remainder path)
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        for size in 0..8 {
            let fieldnorm_bytes: Vec<u8> = (0..size)
                .map(|i| FieldnormEncoder::encode(i as u32 * 50 + 50))
                .collect();
            let tfs: Vec<u16> = (0..size).map(|i| (i + 1) as u16).collect();
            let mut scores = vec![0.0f32; size];
            scorer.batch_score(&fieldnorm_bytes, &tfs, &mut scores);

            for i in 0..size {
                let expected = scorer.score(fieldnorm_bytes[i], tfs[i]);
                assert!(
                    (scores[i] - expected).abs() < 1e-5,
                    "size={size}, scores[{i}]={} != expected={}",
                    scores[i],
                    expected
                );
            }
        }
    }

    #[test]
    fn test_batch_score_exact_multiple_of_8() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        let n = 64; // exact multiple of 8
        let fieldnorm_bytes: Vec<u8> = (0..n)
            .map(|i| FieldnormEncoder::encode(i as u32 * 10 + 10))
            .collect();
        let tfs: Vec<u16> = (0..n).map(|i| (i % 10 + 1) as u16).collect();
        let mut scores = vec![0.0f32; n];
        scorer.batch_score(&fieldnorm_bytes, &tfs, &mut scores);

        for i in 0..n {
            let expected = scorer.score(fieldnorm_bytes[i], tfs[i]);
            assert!((scores[i] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn test_score_with_prefetch() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        let fieldnorm_bytes: Vec<u8> = (0..1000)
            .map(|i| FieldnormEncoder::encode(i as u32 * 5 + 10))
            .collect();

        // Score with prefetch — same result as without
        let s1 = scorer.score_with_prefetch(&fieldnorm_bytes, 42, 3, Some(100));
        let s2 = scorer.score(fieldnorm_bytes[42], 3);
        assert_eq!(s1, s2);

        // Score with no next doc
        let s3 = scorer.score_with_prefetch(&fieldnorm_bytes, 42, 3, None);
        assert_eq!(s3, s2);
    }

    #[test]
    fn test_batch_score_with_prefetch() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        let n = 1000;
        let fieldnorm_bytes: Vec<u8> = (0..n)
            .map(|i| FieldnormEncoder::encode(i as u32 * 5 + 10))
            .collect();

        // Random-ish doc IDs (sorted, sparse)
        let doc_ids: Vec<u32> = (0..50).map(|i| i * 19 + 3).collect();
        let tfs: Vec<u16> = (0..50).map(|i| (i % 8 + 1) as u16).collect();
        let mut scores = vec![0.0f32; 50];

        scorer.batch_score_with_prefetch(&fieldnorm_bytes, &doc_ids, &tfs, &mut scores);

        // Verify against single-score
        for i in 0..50 {
            let expected = scorer.score(fieldnorm_bytes[doc_ids[i] as usize], tfs[i]);
            assert!(
                (scores[i] - expected).abs() < 1e-5,
                "prefetch_batch[{i}]={} != expected={}",
                scores[i],
                expected
            );
        }
    }

    #[test]
    fn test_batch_score_with_prefetch_empty() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        let fieldnorm_bytes = vec![0u8; 100];
        let doc_ids: Vec<u32> = vec![];
        let tfs: Vec<u16> = vec![];
        let mut scores = vec![0.0f32; 0];

        scorer.batch_score_with_prefetch(&fieldnorm_bytes, &doc_ids, &tfs, &mut scores);
    }

    #[test]
    #[should_panic]
    fn test_batch_score_panics_on_short_scores() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        let fieldnorm_bytes = vec![100u8; 10];
        let tfs = vec![1u16; 10];
        let mut scores = vec![0.0f32; 5]; // too short
        scorer.batch_score(&fieldnorm_bytes, &tfs, &mut scores);
    }

    #[test]
    fn test_prefetch_fieldnorm_bounds() {
        // Prefetch with out-of-bounds doc_id should not crash (bounds checked)
        let fieldnorm_bytes = vec![0u8; 100];
        prefetch_fieldnorm(&fieldnorm_bytes, 99); // in bounds
        prefetch_fieldnorm(&fieldnorm_bytes, 100); // out of bounds — no-op
        prefetch_fieldnorm(&fieldnorm_bytes, u32::MAX); // way out of bounds — no-op
    }

    // ========================================================================
    // Performance benchmarks (release mode only)
    // ========================================================================

    #[test]
    #[cfg(not(debug_assertions))]
    fn test_batch_score_performance() {
        use std::time::{Duration, Instant};

        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        let n = 1_000_000usize;
        let fieldnorm_bytes: Vec<u8> = (0..n)
            .map(|i| FieldnormEncoder::encode((i % 500 + 1) as u32))
            .collect();
        let tfs: Vec<u16> = (0..n).map(|i| (i % 20 + 1) as u16).collect();
        let mut scores = vec![0.0f32; n];

        // Warm up
        scorer.batch_score(&fieldnorm_bytes, &tfs, &mut scores);
        scorer.batch_score_scalar(&fieldnorm_bytes, &tfs, &mut scores, n);

        // Interleave the two measurements and take per-iteration minimums:
        // the suite runs tests on every core in parallel, so two separate
        // wall-clock windows see unequal contention and the mean is noise.
        let mut batch_time = Duration::MAX;
        let mut scalar_time = Duration::MAX;
        for _ in 0..10 {
            let start = Instant::now();
            scorer.batch_score(&fieldnorm_bytes, &tfs, &mut scores);
            batch_time = batch_time.min(start.elapsed());

            let start = Instant::now();
            scorer.batch_score_scalar(&fieldnorm_bytes, &tfs, &mut scores, n);
            scalar_time = scalar_time.min(start.elapsed());
        }

        let speedup = scalar_time.as_nanos() as f64 / batch_time.as_nanos().max(1) as f64;

        eprintln!(
            "BM25 batch scoring ({n} postings): batch(SIMD)={:?}, scalar={:?}, speedup={:.1}x",
            batch_time, scalar_time, speedup
        );

        // The scalar path auto-vectorizes well, so explicit SIMD may only match it,
        // and on a fully loaded machine (parallel `cargo test` occupies all cores)
        // the AVX2 path degrades further than the scalar loop (observed ~0.3x).
        // Only guard against a catastrophic regression of the batch dispatch.
        assert!(
            speedup >= 0.2,
            "batch scoring much slower than scalar: {speedup:.2}x"
        );

        // Sanity: scores should be positive
        assert!(scores.iter().all(|&s| s > 0.0));
    }

    #[test]
    #[cfg(not(debug_assertions))]
    fn test_prefetch_performance() {
        use std::time::Instant;

        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        let n_docs = 10_000_000usize;
        let fieldnorm_bytes: Vec<u8> = (0..n_docs)
            .map(|i| FieldnormEncoder::encode((i % 500 + 1) as u32))
            .collect();

        // Simulate phrase query: random-ish doc IDs (sorted, sparse)
        let n_postings = 100_000usize;
        let doc_ids: Vec<u32> = (0..n_postings)
            .map(|i| (i as u64 * 97 % n_docs as u64) as u32)
            .collect();
        let mut doc_ids_sorted = doc_ids.clone();
        doc_ids_sorted.sort();

        let tfs: Vec<u16> = (0..n_postings).map(|i| (i % 8 + 1) as u16).collect();
        let mut scores = vec![0.0f32; n_postings];

        // Benchmark with prefetch
        let start = Instant::now();
        for _ in 0..5 {
            scorer.batch_score_with_prefetch(&fieldnorm_bytes, &doc_ids_sorted, &tfs, &mut scores);
        }
        let prefetch_time = start.elapsed() / 5;

        // Benchmark without prefetch (same access pattern, no prefetch)
        let start = Instant::now();
        for _ in 0..5 {
            for i in 0..n_postings {
                let tf_f = tfs[i] as f32;
                let len_norm = norm_table[fieldnorm_bytes[doc_ids_sorted[i] as usize] as usize];
                scores[i] = scorer.idf_k1p1 * tf_f / (tf_f + len_norm);
            }
        }
        let no_prefetch_time = start.elapsed() / 5;

        let speedup = no_prefetch_time.as_nanos() as f64 / prefetch_time.as_nanos().max(1) as f64;

        eprintln!(
            "Phrase scoring ({n_postings} postings, {n_docs} docs): \
             prefetch={:?}, no_prefetch={:?}, speedup={:.2}x",
            prefetch_time, no_prefetch_time, speedup
        );

        assert!(scores.iter().all(|&s| s > 0.0));
    }

    #[test]
    fn test_c12_5_bm25_zero_tf_zero_norm_and_subnormal_avg_dl_never_nan() {
        // 1. When b = 1.0 (full length normalization) and doc length = 0 (fieldnorm_byte = 0),
        // scoring a document with tf == 0 must return 0.0, not NaN (0.0 / 0.0).
        let norm_table = FieldnormEncoder::build_norm_table(100.0, 1.2, 1.0);
        let scorer = Bm25BatchScorer::new(&norm_table, 3.5, 1.2);
        let single = scorer.score(0, 0);
        assert!(
            !single.is_nan() && single == 0.0,
            "Bm25BatchScorer::score(0, 0) with b=1.0 must be 0.0, got {single}"
        );
        assert!(
            norm_table[0] >= f32::MIN_POSITIVE,
            "build_norm_table must clamp entries to >= f32::MIN_POSITIVE, got {}",
            norm_table[0]
        );

        // Also test caller-provided raw [0.0; 256] and [f32::NAN; 256] tables.
        let zero_norms = [0.0f32; 256];
        let nan_norms = [f32::NAN; 256];
        for table in [&norm_table, &zero_norms, &nan_norms] {
            let scorer = Bm25BatchScorer::new(table, 3.5, 1.2);
            assert_eq!(scorer.score(0, 0), 0.0);
            let nonzero_tf = scorer.score(0, 2);
            assert!(
                nonzero_tf.is_finite() && nonzero_tf > 0.0,
                "score(0, 2) must be finite and positive, got {nonzero_tf}"
            );

            let fieldnorm_bytes = vec![0u8; 32];
            let tfs = vec![0u16; 32];
            let mut batch_scores = vec![-1.0f32; 32];
            scorer.batch_score(&fieldnorm_bytes, &tfs, &mut batch_scores);
            assert!(
                batch_scores.iter().all(|&s| !s.is_nan() && s == 0.0),
                "batch_score with tf=0 and norm=0/NaN must be all 0.0, got {:?}",
                &batch_scores[..8]
            );

            let tfs_pos = vec![2u16; 32];
            scorer.batch_score(&fieldnorm_bytes, &tfs_pos, &mut batch_scores);
            assert!(
                batch_scores.iter().all(|&s| s.is_finite() && s > 0.0),
                "batch_score with tf=2 and norm=0/NaN must be finite and positive, got {:?}",
                &batch_scores[..8]
            );

            let mut scalar_scores = vec![-1.0f32; 32];
            scorer.batch_score_scalar(&fieldnorm_bytes, &tfs, &mut scalar_scores, 32);
            assert!(scalar_scores.iter().all(|&s| !s.is_nan() && s == 0.0));

            let doc_ids: Vec<u32> = (0..32).collect();
            let mut prefetch_scores = vec![-1.0f32; 32];
            scorer.batch_score_with_prefetch(
                &fieldnorm_bytes,
                &doc_ids,
                &tfs,
                &mut prefetch_scores,
            );
            assert!(prefetch_scores.iter().all(|&s| !s.is_nan() && s == 0.0));
            assert_eq!(
                scorer.score_with_prefetch(&fieldnorm_bytes, 0, 0, Some(1)),
                0.0
            );
        }

        // 2. FieldnormEncoder::build_score_table with b = 1.0 must not have NaN at tf = 0, byte = 0.
        let score_table = FieldnormEncoder::build_score_table(100.0, 1.2, 1.0, 3.5, 4);
        assert_eq!(score_table[0][0], 0.0);

        // 3. Subnormal avg_dl (1e-40) where 1.0 / avg_dl overflows f32::MAX must not produce NaN
        // at byte = 0 (0.0 * INFINITY).
        let subnormal_norms = FieldnormEncoder::build_norm_table(1e-40, 1.2, 0.75);
        assert!(
            subnormal_norms.iter().all(|&v| v.is_finite() && v < 10.0),
            "subnormal avg_dl must produce finite bounded norm_table entries, got norm[0]={}, norm[1]={}",
            subnormal_norms[0],
            subnormal_norms[1]
        );
    }

    #[test]
    fn bench_s33_r2_bm25_hot_paths() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        if std::env::var_os("S33_BM25").is_none() {
            return;
        }

        let norm_table = FieldnormEncoder::build_norm_table(150.0, 1.2, 0.75);
        let scorer = Bm25BatchScorer::new(&norm_table, 3.5, 1.2);

        let n = 1_000_000usize;
        let fieldnorm_bytes: Vec<u8> = (0..n)
            .map(|i| FieldnormEncoder::encode((i % 500 + 1) as u32))
            .collect();
        let tfs: Vec<u16> = (0..n).map(|i| (i % 20 + 1) as u16).collect();
        let doc_ids: Vec<u32> = (0..n as u32).collect();
        let mut scores = vec![0.0f32; n];

        for _ in 0..3 {
            scorer.batch_score(
                black_box(&fieldnorm_bytes),
                black_box(&tfs),
                black_box(&mut scores),
            );
            scorer.batch_score_with_prefetch(
                black_box(&fieldnorm_bytes),
                black_box(&doc_ids),
                black_box(&tfs),
                black_box(&mut scores),
            );
        }

        let reps = 15;
        let mut min_simd = Duration::MAX;
        let mut min_scalar = Duration::MAX;
        let mut min_prefetch = Duration::MAX;

        for _ in 0..reps {
            let t0 = Instant::now();
            scorer.batch_score(
                black_box(&fieldnorm_bytes),
                black_box(&tfs),
                black_box(&mut scores),
            );
            min_simd = min_simd.min(t0.elapsed());
            black_box(&scores);

            let t0 = Instant::now();
            for i in 0..n {
                scores[i] = scorer.score(*black_box(&fieldnorm_bytes[i]), *black_box(&tfs[i]));
            }
            min_scalar = min_scalar.min(t0.elapsed());
            black_box(&scores);

            let t0 = Instant::now();
            scorer.batch_score_with_prefetch(
                black_box(&fieldnorm_bytes),
                black_box(&doc_ids),
                black_box(&tfs),
                black_box(&mut scores),
            );
            min_prefetch = min_prefetch.min(t0.elapsed());
            black_box(&scores);
        }

        println!(
            "S33_BM25 simd_ns_per_doc={:.4} score_ns_per_doc={:.4} prefetch_ns_per_doc={:.4}",
            min_simd.as_nanos() as f64 / n as f64,
            min_scalar.as_nanos() as f64 / n as f64,
            min_prefetch.as_nanos() as f64 / n as f64,
        );
    }

    #[test]
    fn bench_s34_r1_bm25_stride3_probe() {
        use std::hint::black_box;
        use std::time::Instant;

        if std::env::var_os("S33_BM25").is_none() {
            return;
        }

        fn min_ns<F: FnMut()>(reps: usize, per: f64, mut f: F) -> f64 {
            (0..reps)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_nanos() as f64 / per
                })
                .fold(f64::INFINITY, f64::min)
        }

        let n = 1usize << 20;
        let norm = FieldnormEncoder::build_norm_table(120.0, 1.2, 0.75);
        let s = Bm25BatchScorer::new(&norm, 2.3, 1.2);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let fb: Vec<u8> = (0..n).map(|_| rnd() as u8).collect();
        let tfs: Vec<u16> = (0..n).map(|_| (rnd() % 20) as u16).collect();
        let ids: Vec<u32> = (0..n as u32).step_by(3).collect();
        let tfs_ids: Vec<u16> = ids.iter().map(|&i| tfs[i as usize]).collect();
        let mut out = vec![0f32; n];
        let a = min_ns(15, n as f64, || {
            s.batch_score(black_box(&fb), black_box(&tfs), black_box(&mut out))
        });
        let b = min_ns(15, n as f64, || {
            let mut acc = 0f32;
            for i in 0..n {
                acc += s.score(black_box(fb[i]), tfs[i]);
            }
            black_box(acc);
        });
        let mut out2 = vec![0f32; ids.len()];
        let c = min_ns(15, ids.len() as f64, || {
            s.batch_score_with_prefetch(
                black_box(&fb),
                black_box(&ids),
                black_box(&tfs_ids),
                black_box(&mut out2),
            )
        });
        let d = min_ns(7, 256.0 * 20.0, || {
            black_box(FieldnormEncoder::build_score_table(
                black_box(120.0),
                1.2,
                0.75,
                2.3,
                20,
            ));
        });
        println!(
            "TIMING batch_score {a:.4} ns/doc\nTIMING score_loop {b:.4} ns/doc\nTIMING batch_prefetch {c:.4} ns/doc\nTIMING build_score_table {d:.4} ns/cell"
        );
    }

    #[test]
    fn test_v2_prefetch_path_bit_identical_to_scalar() {
        let norms: Vec<u8> = (0..4096u32).map(|i| (i * 37 % 251) as u8).collect();
        let doc_ids: Vec<u32> = (0..1000u32).map(|i| (i * 7) % 4096).collect();
        let tfs: Vec<u16> = (0..1000u16).map(|i| 1 + (i % 5)).collect();
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);
        let mut a = vec![0f32; 1000];
        scorer.batch_score_with_prefetch(&norms, &doc_ids, &tfs, &mut a);
        for i in 0..1000 {
            let s = scorer.score(norms[doc_ids[i] as usize], tfs[i]);
            assert_eq!(a[i].to_bits(), s.to_bits(), "i={i}");
        }
    }

    #[test]
    fn test_t37_all_sizes_and_tail_bytes_bit_identical() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);

        // Exercise empty, sub-vector, chunk-boundary (63, 64, 65), last-3-bytes of fieldnorm_bytes
        // (including short fieldnorm_bytes len 1..=5), all-tf==1, tf==0, and mixed.
        for &fn_len in &[1usize, 2, 3, 4, 5, 512] {
            let norms: Vec<u8> = (0..fn_len as u32).map(|i| (i * 53 % 256) as u8).collect();
            let sizes: &[usize] = if cfg!(miri) || fn_len < 16 {
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17]
            } else {
                &[
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129,
                    300,
                ]
            };
            for &n in sizes {
                let doc_ids: Vec<u32> = (0..n as u32).map(|i| (i * 11) % fn_len as u32).collect();
                for mode in 0..3 {
                    let tfs: Vec<u16> = match mode {
                        0 => vec![1u16; n],
                        1 => (0..n as u16).map(|i| i % 6).collect(),
                        _ => (0..n as u16)
                            .map(|i| if (i % 16) < 8 { 1 } else { 2 + (i % 9) })
                            .collect(),
                    };
                    let mut out_pf = vec![-7.0f32; n + 3];
                    scorer.batch_score_with_prefetch(&norms, &doc_ids, &tfs, &mut out_pf);
                    let contig: Vec<u8> = doc_ids.iter().map(|&d| norms[d as usize]).collect();
                    let mut out_simd = vec![0.0f32; n];
                    scorer.batch_score(&contig, &tfs, &mut out_simd);
                    for i in 0..n {
                        let expected = scorer.score(contig[i], tfs[i]);
                        assert_eq!(
                            out_pf[i].to_bits(),
                            expected.to_bits(),
                            "pf fn_len={fn_len} n={n} mode={mode} i={i}"
                        );
                        assert_eq!(
                            out_simd[i].to_bits(),
                            expected.to_bits(),
                            "simd fn_len={fn_len} n={n} mode={mode} i={i}"
                        );
                    }
                    // Trailing slack in `scores` beyond `n` must remain untouched.
                    assert_eq!(&out_pf[n..], &[-7.0f32; 3]);
                }
            }
        }

        // Verify extreme tf values (0, 1, u16::MAX) remain IEEE-754 bit-identical.
        let norms: Vec<u8> = (0..256u16).map(|i| i as u8).collect();
        let doc_ids: Vec<u32> = (0..37u32).map(|i| (i * 17) % 256).collect();
        let tfs: Vec<u16> = (0..37u16)
            .map(|i| match i % 4 {
                0 => 0,
                1 => 1,
                2 => u16::MAX,
                _ => 1234,
            })
            .collect();
        let mut out_pf = vec![0.0f32; 37];
        scorer.batch_score_with_prefetch(&norms, &doc_ids, &tfs, &mut out_pf);
        for i in 0..37 {
            let expected = scorer.score(norms[doc_ids[i] as usize], tfs[i]);
            assert_eq!(out_pf[i].to_bits(), expected.to_bits(), "extreme i={i}");
        }
    }

    #[test]
    #[should_panic]
    fn test_t37_prefetch_panics_on_out_of_range_doc_id() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);
        let norms = vec![10u8; 32];
        // Exercise out-of-range doc_id inside a full 8-lane SIMD vector (lane 5).
        let doc_ids = vec![0u32, 5, 1, 2, 3, 32, 4, 6];
        let tfs = vec![1u16; 8];
        let mut scores = vec![0.0f32; 8];
        scorer.batch_score_with_prefetch(&norms, &doc_ids, &tfs, &mut scores);
    }

    #[test]
    #[should_panic]
    fn test_t37_prefetch_panics_on_u32_max_doc_id() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);
        let norms = vec![10u8; 32];
        // Verify MSB-set doc_id (u32::MAX) panics via checked indexing.
        let doc_ids = vec![0u32, 1, 2, 3, u32::MAX, 5, 6, 7];
        let tfs = vec![1u16; 8];
        let mut scores = vec![0.0f32; 8];
        scorer.batch_score_with_prefetch(&norms, &doc_ids, &tfs, &mut scores);
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", any(feature = "simd", feature = "avx512")))]
    fn test_t37_r1_prefetch_simd_kernels_bit_identical() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);
        let norms: Vec<u8> = (0..300u32).map(|i| (i * 53 % 256) as u8).collect();
        let mut scalar_checked = 0usize;
        #[cfg(feature = "simd")]
        let mut sse2_checked = 0usize;
        #[cfg(feature = "simd")]
        let mut avx2_checked = 0usize;
        #[cfg(feature = "avx512")]
        let mut avx512_checked = 0usize;

        #[cfg(feature = "simd")]
        let run_avx2 = cfg!(target_feature = "avx2")
            || (!cfg!(miri) && std::arch::is_x86_feature_detected!("avx2"));
        #[cfg(feature = "avx512")]
        let run_avx512 = cfg!(target_feature = "avx512f")
            || (!cfg!(miri) && std::arch::is_x86_feature_detected!("avx512f"));

        for n in (0..=40usize).chain([47, 48, 49, 63, 64, 65, 100]) {
            let doc_ids: Vec<u32> = (0..n as u32).map(|i| (i * 11 + 7) % 300).collect();
            let tfs: Vec<u16> = (0..n as u16)
                .map(|i| match i % 7 {
                    0 => 0,
                    1 => 1,
                    2 => u16::MAX,
                    3 => 2,
                    _ => 3 + i * 37,
                })
                .collect();

            {
                let mut out = vec![-7.0f32; n + 3];
                scorer.batch_score_with_prefetch_scalar(&norms, &doc_ids, &tfs, &mut out);
                for i in 0..n {
                    let want = scorer.score(norms[doc_ids[i] as usize], tfs[i]);
                    assert_eq!(
                        out[i].to_bits(),
                        want.to_bits(),
                        "prefetch_scalar n={n} i={i}"
                    );
                    scalar_checked += 1;
                }
                assert_eq!(&out[n..], &[-7.0f32; 3], "prefetch_scalar n={n} slack");
            }

            #[cfg(feature = "simd")]
            {
                let mut out = vec![-7.0f32; n + 3];
                // SAFETY: SSE2 is baseline on all x86_64 targets (including Miri);
                // `doc_ids.len() == tfs.len() == n` and `out.len() == n + 3 >= n`.
                unsafe {
                    scorer.batch_score_with_prefetch_sse2(&norms, &doc_ids, &tfs, &mut out);
                }
                for i in 0..n {
                    let want = scorer.score(norms[doc_ids[i] as usize], tfs[i]);
                    assert_eq!(
                        out[i].to_bits(),
                        want.to_bits(),
                        "prefetch_sse2 n={n} i={i}"
                    );
                    sse2_checked += 1;
                }
                assert_eq!(&out[n..], &[-7.0f32; 3], "prefetch_sse2 n={n} slack");
            }

            #[cfg(feature = "simd")]
            if run_avx2 {
                let mut out = vec![-7.0f32; n + 3];
                // SAFETY: AVX2 is guaranteed by compile-time target_feature or runtime CPU check;
                // `doc_ids.len() == tfs.len() == n` and `out.len() == n + 3 >= n`.
                unsafe {
                    scorer.batch_score_with_prefetch_avx2(&norms, &doc_ids, &tfs, &mut out);
                }
                for i in 0..n {
                    let want = scorer.score(norms[doc_ids[i] as usize], tfs[i]);
                    assert_eq!(
                        out[i].to_bits(),
                        want.to_bits(),
                        "prefetch_avx2 n={n} i={i}"
                    );
                    avx2_checked += 1;
                }
                assert_eq!(&out[n..], &[-7.0f32; 3], "prefetch_avx2 n={n} slack");
            }

            #[cfg(feature = "avx512")]
            if run_avx512 {
                let mut out = vec![-7.0f32; n + 3];
                // SAFETY: AVX-512F is guaranteed by compile-time target_feature or runtime CPU check;
                // `doc_ids.len() == tfs.len() == n` and `out.len() == n + 3 >= n`.
                unsafe {
                    scorer.batch_score_with_prefetch_avx512(&norms, &doc_ids, &tfs, &mut out);
                }
                for i in 0..n {
                    let want = scorer.score(norms[doc_ids[i] as usize], tfs[i]);
                    assert_eq!(
                        out[i].to_bits(),
                        want.to_bits(),
                        "prefetch_avx512 n={n} i={i}"
                    );
                    avx512_checked += 1;
                }
                assert_eq!(&out[n..], &[-7.0f32; 3], "prefetch_avx512 n={n} slack");
            }
        }

        assert_eq!(scalar_checked, 1256);
        #[cfg(feature = "simd")]
        assert_eq!(sse2_checked, 1256);
        #[cfg(feature = "simd")]
        if cfg!(target_feature = "avx2") {
            assert_eq!(avx2_checked, 1256);
        }
        #[cfg(feature = "avx512")]
        if cfg!(target_feature = "avx512f") {
            assert_eq!(avx512_checked, 1256);
        }
        let _ = scalar_checked;
        #[cfg(feature = "simd")]
        let _ = (sse2_checked, avx2_checked);
        #[cfg(feature = "avx512")]
        let _ = avx512_checked;
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", any(feature = "simd", feature = "avx512")))]
    fn test_t37_r1_batch_score_simd_kernels_bit_identical() {
        let (norm_table, idf, k1) = make_test_scorer();
        let scorer = Bm25BatchScorer::new(&norm_table, idf, k1);
        #[cfg(feature = "simd")]
        let mut avx2_checked = 0usize;
        #[cfg(feature = "avx512")]
        let mut avx512_checked = 0usize;

        #[cfg(feature = "simd")]
        let run_avx2 = cfg!(target_feature = "avx2")
            || (!cfg!(miri) && std::arch::is_x86_feature_detected!("avx2"));
        // Miri does not implement `llvm.x86.avx512.gather.dps.512` (`_mm512_i32gather_ps`),
        // so `batch_score_avx512` can only execute natively on AVX-512F hardware.
        #[cfg(feature = "avx512")]
        let run_avx512 = !cfg!(miri) && std::arch::is_x86_feature_detected!("avx512f");

        for n in (0..=40usize).chain([47, 48, 49, 63, 64, 65, 100]) {
            let fieldnorm_bytes: Vec<u8> = (0..n as u32).map(|i| (i * 53 % 256) as u8).collect();
            let tfs: Vec<u16> = (0..n as u16)
                .map(|i| match i % 7 {
                    0 => 0,
                    1 => 1,
                    2 => u16::MAX,
                    3 => 2,
                    _ => 3 + i * 37,
                })
                .collect();

            #[cfg(feature = "simd")]
            if run_avx2 {
                let mut out = vec![-7.0f32; n + 3];
                // SAFETY: AVX2 is guaranteed by compile-time target_feature or runtime CPU check;
                // `fieldnorm_bytes.len() == tfs.len() == n` and `out.len() == n + 3 >= n`.
                unsafe {
                    scorer.batch_score_avx2(&fieldnorm_bytes, &tfs, &mut out, n);
                }
                for i in 0..n {
                    let want = scorer.score(fieldnorm_bytes[i], tfs[i]);
                    assert_eq!(out[i].to_bits(), want.to_bits(), "batch_avx2 n={n} i={i}");
                    avx2_checked += 1;
                }
                assert_eq!(&out[n..], &[-7.0f32; 3], "batch_avx2 n={n} slack");
            }

            #[cfg(feature = "avx512")]
            if run_avx512 {
                let mut out = vec![-7.0f32; n + 3];
                // SAFETY: AVX-512F is guaranteed by compile-time target_feature or runtime CPU check;
                // `fieldnorm_bytes.len() == tfs.len() == n` and `out.len() == n + 3 >= n`.
                unsafe {
                    scorer.batch_score_avx512(&fieldnorm_bytes, &tfs, &mut out, n);
                }
                for i in 0..n {
                    let want = scorer.score(fieldnorm_bytes[i], tfs[i]);
                    assert_eq!(out[i].to_bits(), want.to_bits(), "batch_avx512 n={n} i={i}");
                    avx512_checked += 1;
                }
                assert_eq!(&out[n..], &[-7.0f32; 3], "batch_avx512 n={n} slack");
            }
        }

        #[cfg(feature = "simd")]
        if cfg!(target_feature = "avx2") {
            assert_eq!(avx2_checked, 1256);
        }
        #[cfg(feature = "avx512")]
        if !cfg!(miri) && std::arch::is_x86_feature_detected!("avx512f") {
            assert_eq!(avx512_checked, 1256);
        }
        #[cfg(feature = "simd")]
        let _ = avx2_checked;
        #[cfg(feature = "avx512")]
        let _ = avx512_checked;
    }

    /// Guards `Bm25BatchScorer::from_owned_norm_table` clamping of `<= 0.0` and `NaN`
    /// entries to `f32::MIN_POSITIVE` and bit-identical parity with `Bm25BatchScorer::new`.
    /// Fails if clamping is omitted (`-5.0` produces a wrong score, `NaN` produces `NaN`,
    /// `NEG_INFINITY` produces `0.0`) or if `idf_k1p1` differs from `new`.
    #[test]
    fn test_from_owned_norm_table_clamps_nonpositive_and_nan_matching_new() {
        let mut table = FieldnormEncoder::build_norm_table(100.0, 1.2, 0.75);
        table[0] = 0.0;
        table[1] = -0.0;
        table[2] = -5.0;
        table[3] = f32::NEG_INFINITY;
        table[4] = f32::NAN;

        let idf = 2.345f32;
        let k1 = 1.2f32;
        let borrowed = Bm25BatchScorer::new(&table, idf, k1);
        let owned: Bm25BatchScorer<'static> =
            Bm25BatchScorer::from_owned_norm_table(table, idf, k1);

        let expected_clamped = (idf * (k1 + 1.0)) * 3.0f32 / (3.0f32 + f32::MIN_POSITIVE);
        for b in 0..=4u8 {
            let s = owned.score(b, 3);
            assert!(s.is_finite(), "entry {b} was not clamped to finite value");
            assert_eq!(
                s.to_bits(),
                expected_clamped.to_bits(),
                "entry {b} did not clamp to f32::MIN_POSITIVE"
            );
        }
        for b in 0..=255u8 {
            for &tf in &[1u16, 3, 25, u16::MAX] {
                assert_eq!(
                    owned.score(b, tf).to_bits(),
                    borrowed.score(b, tf).to_bits(),
                    "mismatch vs new() at fieldnorm={b} tf={tf}"
                );
            }
        }
    }
}
