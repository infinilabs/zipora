//! Wave 2.1: Public `zipora::search::BmwIndex` vs `tantivy` 0.26.2 (BM25 top-10).

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, HashMap};
use std::hint::black_box;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{IndexRecordOption, Schema, TextFieldIndexing, TextOptions};
use tantivy::{Index, IndexReader, ReloadPolicy, TantivyDocument, Term};
use zipora::scoring::{Bm25BatchScorer, FieldnormEncoder};
use zipora::search::{Bm25Config, BmwIndex, BmwIndexBuilder, ScoredDoc, SearchScratch};

use crate::common::*;

const SEED_E2E: u64 = 0x5A17_0E11_E2E5_EA2C;
const CORPUS_TF_BLOCK: usize = 64;
const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const TOP_K: usize = 10;

struct CorpusData {
    num_docs: usize,
    avg_dl: f32,
    doc_lens: Vec<u32>,
    terms: Vec<String>,
    term_doc_ids: Vec<Vec<u32>>,
    term_tfs: Vec<Vec<u16>>,
    queries: Vec<Vec<String>>,
    queries_by_len: [Vec<Vec<String>>; 4],
}

fn generate_zipf_corpus_and_queries(
    num_docs: usize,
    vocab_size: usize,
    num_queries: usize,
    seed: u64,
) -> CorpusData {
    let mut rng = StdRng::seed_from_u64(seed);

    let mut doc_lens = Vec::with_capacity(num_docs);
    let mut total_dl = 0u64;
    for _ in 0..num_docs {
        let base = rng.random_range(32u32..=192u32);
        let tail = if rng.random_range(0u32..4) == 0 {
            rng.random_range(0u32..=320u32)
        } else {
            0
        };
        let dl = base + tail;
        doc_lens.push(dl);
        total_dl += dl as u64;
    }
    let avg_dl = (total_dl as f64 / num_docs.max(1) as f64) as f32;

    let mut terms: Vec<String> = (0..vocab_size)
        .map(|i| {
            format!(
                "term_{i:05}_{:04x}",
                (i as u64).wrapping_mul(0x9E37) & 0xFFFF
            )
        })
        .collect();
    terms.sort();

    let mut term_doc_ids = Vec::with_capacity(vocab_size);
    let mut term_tfs = Vec::with_capacity(vocab_size);

    for rank in 0..vocab_size {
        let df: usize = if rank < 8 {
            ((num_docs * 3) / 5 + (8 - rank) * 120).min(num_docs)
        } else if rank < 32 {
            (4_200 + (32 - rank) * 180).min(num_docs)
        } else if rank < 384 {
            let span = 384 - 32;
            let pos = rank - 32;
            (320 + ((span - pos) * 3_200) / span).min(num_docs)
        } else if rank < 1_408 {
            let span = 1_408 - 384;
            let pos = rank - 384;
            (68 + ((span - pos) * 180) / span).min(num_docs)
        } else {
            let span = vocab_size - 1_408;
            let pos = rank - 1_408;
            (8 + ((span - pos) * 54) / span.max(1)).min(num_docs)
        };

        let df = df.clamp(1, num_docs);
        let mut docs = Vec::with_capacity(df);
        if df * 2 >= num_docs {
            let mut d = rng.random_range(0..4usize);
            while docs.len() < df && d < num_docs {
                let run_len = rng.random_range(128..=512usize).min(df - docs.len());
                for r in 0..run_len {
                    if d + r < num_docs {
                        docs.push((d + r) as u32);
                    }
                }
                d += run_len + rng.random_range(1..=64usize);
            }
            if docs.len() < df {
                let mut present = vec![false; num_docs];
                for &doc_id in &docs {
                    present[doc_id as usize] = true;
                }
                for (doc_id, &is_set) in present.iter().enumerate() {
                    if !is_set {
                        docs.push(doc_id as u32);
                        if docs.len() == df {
                            break;
                        }
                    }
                }
                docs.sort_unstable();
            }
        } else {
            let avg_step = (num_docs / df).max(1);
            let mut cur = rng.random_range(0..avg_step.max(1));
            for i in 0..df {
                let remaining = df - i;
                let max_doc = num_docs - remaining;
                if cur > max_doc {
                    cur = max_doc;
                }
                docs.push(cur as u32);
                let step = rng.random_range(1..=(avg_step * 2).max(2));
                cur = (cur + step).min(num_docs.saturating_sub(remaining.saturating_sub(1)));
            }
        }

        let mut tfs = Vec::with_capacity(df);
        let num_blocks = df.div_ceil(CORPUS_TF_BLOCK);
        let hot_block = rng.random_range(0..num_blocks.max(1));
        for blk in 0..num_blocks {
            let start = blk * CORPUS_TF_BLOCK;
            let end = (start + CORPUS_TF_BLOCK).min(df);
            let is_topical = blk == hot_block || rng.random_range(0u32..100) < 14;
            for _ in start..end {
                let tf: u16 = if is_topical {
                    let u = rng.random_range(0u32..100);
                    if u < 50 {
                        rng.random_range(1..=2)
                    } else if u < 82 {
                        rng.random_range(3..=8)
                    } else {
                        rng.random_range(9..=25)
                    }
                } else if rng.random_range(0u32..100) < 82 {
                    1
                } else {
                    2
                };
                tfs.push(tf);
            }
        }

        term_doc_ids.push(docs);
        term_tfs.push(tfs);
    }

    let mut zipf_weights = Vec::with_capacity(vocab_size);
    let mut cum = 0.0f64;
    for rank in 0..vocab_size {
        cum += 1.0 / ((rank as f64 + 16.0).powf(1.05));
        zipf_weights.push(cum);
    }
    let total_weight = cum;

    let sample_term_idx = |rng: &mut StdRng| -> usize {
        let target = rng.random::<f64>() * total_weight;
        zipf_weights
            .binary_search_by(|w| w.partial_cmp(&target).unwrap_or(CmpOrdering::Equal))
            .unwrap_or_else(|i| i.min(vocab_size - 1))
    };

    let mut queries = Vec::with_capacity(num_queries);
    let mut queries_by_len: [Vec<Vec<String>>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    for q_idx in 0..num_queries {
        let q_len = (q_idx % 4) + 1;
        let mut q_terms = Vec::with_capacity(q_len);
        while q_terms.len() < q_len {
            let tid = sample_term_idx(&mut rng);
            let t_str = terms[tid].clone();
            if !q_terms.contains(&t_str) {
                q_terms.push(t_str);
            }
        }
        queries_by_len[q_len - 1].push(q_terms.clone());
        queries.push(q_terms);
    }

    CorpusData {
        num_docs,
        avg_dl,
        doc_lens,
        terms,
        term_doc_ids,
        term_tfs,
        queries,
        queries_by_len,
    }
}

fn verify_top10_recall(index: &BmwIndex, corpus: &CorpusData, verify_count: usize) {
    let norm_table = FieldnormEncoder::build_norm_table(corpus.avg_dl, BM25_K1, BM25_B);
    let doc_norm_ids: Vec<u8> = corpus
        .doc_lens
        .iter()
        .map(|&dl| FieldnormEncoder::encode(dl))
        .collect();
    let mut dict = HashMap::with_capacity(corpus.terms.len() * 2);
    for (tid, term) in corpus.terms.iter().enumerate() {
        dict.insert(term.as_str(), tid);
    }
    let idfs: Vec<f32> = corpus
        .term_doc_ids
        .iter()
        .map(|docs| {
            let df = docs.len() as f32;
            ((corpus.num_docs as f32 - df + 0.5) / (df + 0.5) + 1.0).ln()
        })
        .collect();

    let mut scratch = SearchScratch::with_top_k_capacity(TOP_K);
    let mut bmw_hits = Vec::with_capacity(TOP_K);
    let mut scores = vec![0.0f32; corpus.num_docs];
    let mut touched_docs = Vec::new();
    let mut matched = 0usize;
    let mut total = 0usize;

    for q in corpus.queries.iter().take(verify_count) {
        let q_refs: Vec<&[u8]> = q.iter().map(|s| s.as_bytes()).collect();
        index.search_with_scratch(&q_refs, TOP_K, &mut scratch, &mut bmw_hits);

        touched_docs.clear();
        for qt in q {
            if let Some(&tid) = dict.get(qt.as_str()) {
                let scorer = Bm25BatchScorer::new(&norm_table, idfs[tid], BM25_K1);
                for (&doc_id, &tf) in corpus.term_doc_ids[tid]
                    .iter()
                    .zip(corpus.term_tfs[tid].iter())
                {
                    let d = doc_id as usize;
                    if scores[d] == 0.0 {
                        touched_docs.push(d);
                    }
                    scores[d] += scorer.score(doc_norm_ids[d], tf);
                }
            }
        }
        let mut ex_hits: Vec<ScoredDoc> = touched_docs
            .iter()
            .map(|&d| {
                let s = scores[d];
                scores[d] = 0.0;
                ScoredDoc {
                    doc_id: d as u32,
                    score: s,
                }
            })
            .collect();
        ex_hits.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        ex_hits.truncate(TOP_K);

        assert_eq!(
            bmw_hits.len(),
            ex_hits.len(),
            "Top-10 count mismatch on query {q:?}"
        );
        for (b_hit, e_hit) in bmw_hits.iter().zip(ex_hits.iter()) {
            total += 1;
            let diff = (b_hit.score - e_hit.score).abs();
            assert!(
                diff < 1e-4,
                "BM25 Top-10 score mismatch on query {q:?}: bmw={b_hit:?} vs exhaustive={e_hit:?}"
            );
            if b_hit.doc_id == e_hit.doc_id || diff < 1e-5 {
                matched += 1;
            }
        }
    }

    let recall = if total == 0 {
        1.0
    } else {
        matched as f64 / total as f64
    };
    assert!(
        (recall - 1.0).abs() < 1e-9,
        "Expected 100% top-10 recall vs exhaustive BM25, got {recall}"
    );
}

struct TantivyEngine {
    _index: Index,
    reader: IndexReader,
    queries: Vec<BooleanQuery>,
    postings_bytes: usize,
    total_postings: usize,
}

impl TantivyEngine {
    fn build(corpus: &CorpusData) -> Self {
        let mut schema_builder = Schema::builder();
        let indexing = TextFieldIndexing::default()
            .set_tokenizer("raw")
            .set_index_option(IndexRecordOption::WithFreqs);
        let text_options = TextOptions::default().set_indexing_options(indexing);
        let body_field = schema_builder.add_text_field("body", text_options);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);

        let mut doc_postings: Vec<Vec<(u32, u16)>> = vec![Vec::new(); corpus.num_docs];
        let mut total_postings = 0usize;
        for (tid, (docs, tfs)) in corpus
            .term_doc_ids
            .iter()
            .zip(corpus.term_tfs.iter())
            .enumerate()
        {
            total_postings += docs.len();
            for (&doc_id, &tf) in docs.iter().zip(tfs.iter()) {
                doc_postings[doc_id as usize].push((tid as u32, tf));
            }
        }

        let mut writer = index.writer_with_num_threads(1, 128 * 1024 * 1024).unwrap();
        for postings in &doc_postings {
            let mut doc = TantivyDocument::default();
            for &(tid, tf) in postings {
                let term_str = &corpus.terms[tid as usize];
                for _ in 0..tf {
                    doc.add_text(body_field, term_str);
                }
            }
            writer.add_document(doc).unwrap();
        }
        writer.commit().unwrap();
        writer.wait_merging_threads().unwrap();

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .unwrap();
        let searcher = reader.searcher();
        let postings_bytes = searcher
            .space_usage()
            .map(|u| {
                u.segments()
                    .iter()
                    .map(|seg| seg.postings().total().get_bytes() as usize)
                    .sum()
            })
            .unwrap_or(0);

        let queries: Vec<BooleanQuery> = corpus
            .queries
            .iter()
            .map(|q| {
                let clauses: Vec<(Occur, Box<dyn Query>)> = q
                    .iter()
                    .map(|qt| {
                        let term = Term::from_field_text(body_field, qt);
                        (
                            Occur::Should,
                            Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
                                as Box<dyn Query>,
                        )
                    })
                    .collect();
                BooleanQuery::new(clauses)
            })
            .collect();

        Self {
            _index: index,
            reader,
            queries,
            postings_bytes,
            total_postings,
        }
    }

    fn postings_bytes_per_posting(&self) -> f64 {
        self.postings_bytes as f64 / self.total_postings.max(1) as f64
    }

    #[inline]
    fn search_query_idx(&self, query_idx: usize) -> u32 {
        let searcher = self.reader.searcher();
        let top_docs = searcher
            .search(
                &self.queries[query_idx],
                &TopDocs::with_limit(TOP_K).order_by_score(),
            )
            .unwrap();
        top_docs.first().map(|(_, addr)| addr.doc_id).unwrap_or(0)
    }
}

pub fn bench_v52_search(
    records: &mut Vec<BenchRecord>,
    space: &mut BTreeMap<String, f64>,
    sizes: SuiteSizes,
) {
    let bmw_rows = [
        "search/bmw/all_10k_queries",
        "search/bmw/1_term_queries",
        "search/bmw/2_term_queries",
        "search/bmw/3_term_queries",
        "search/bmw/4_term_queries",
    ];
    let run_bmw = should_run_any(&bmw_rows);
    let run_tantivy = should_run_any(&["search/tantivy_bm25/all_10k_queries"]);
    if !run_bmw && !run_tantivy {
        return;
    }

    let num_docs = sizes.bm25_docs;
    let smoke = num_docs < 100_000;
    let vocab_size = if smoke { 2_048 } else { 4_096 };
    let num_queries = if smoke { 1_000 } else { 10_000 };
    let verify_count = if smoke { 100 } else { 1_000 };

    let corpus = generate_zipf_corpus_and_queries(num_docs, vocab_size, num_queries, SEED_E2E);

    // 1. Zipora public BmwIndex (1 instance)
    if run_bmw {
        trim_allocator_arena();
        maybe_repin_self_within_ccd();

        let mut builder =
            BmwIndexBuilder::with_config(&corpus.doc_lens, Bm25Config { k1: BM25_K1, b: BM25_B })
                .unwrap();
        for ((term, docs), tfs) in corpus
            .terms
            .iter()
            .zip(corpus.term_doc_ids.iter())
            .zip(corpus.term_tfs.iter())
        {
            builder.add_term(term.as_bytes(), docs, tfs).unwrap();
        }
        let index = builder.build().unwrap();
        verify_top10_recall(&index, &corpus, verify_count);

        let stats = index.stats();
        record_space_metric(
            space,
            "search/bmw_postings_bytes_per_posting",
            stats.postings_bytes_per_posting(),
        );
        record_space_metric(
            space,
            "search/bmw_postings_plus_bmw_bytes_per_posting",
            stats.postings_plus_bmw_bytes_per_posting(),
        );
        record_space_metric(
            space,
            "search/bmw_total_bytes_per_posting",
            stats.total_bytes_per_posting(),
        );

        let all_q_slices: Vec<Vec<&[u8]>> = corpus
            .queries
            .iter()
            .map(|q| q.iter().map(|s| s.as_bytes()).collect())
            .collect();
        let mut scratch = SearchScratch::with_top_k_capacity(TOP_K);
        let mut out = Vec::with_capacity(TOP_K);

        let all_params = BenchParams::heavy(num_docs as u64, all_q_slices.len() as u64, 7);
        measure_bench(
            records,
            "search",
            "search/bmw/all_10k_queries",
            "ns/query",
            all_params,
            || {
                let mut hit_sum = 0u32;
                for q in &all_q_slices {
                    index.search_with_scratch(black_box(q), TOP_K, &mut scratch, &mut out);
                    if let Some(top) = out.first() {
                        hit_sum = hit_sum.wrapping_add(top.doc_id);
                    }
                }
                black_box(hit_sum);
            },
        );

        for q_len in 1..=4usize {
            let subset: Vec<Vec<&[u8]>> = corpus.queries_by_len[q_len - 1]
                .iter()
                .map(|q| q.iter().map(|s| s.as_bytes()).collect())
                .collect();
            let mut len_params = BenchParams::heavy(
                num_docs as u64,
                subset.len() as u64,
                if q_len == 1 { 11 } else { 7 },
            );
            if q_len == 1 {
                len_params.bursts_per_trial = 2;
            }
            let row_name = format!("search/bmw/{q_len}_term_queries");
            measure_bench(
                records,
                "search",
                &row_name,
                "ns/query",
                len_params,
                || {
                    let mut hit_sum = 0u32;
                    for q in &subset {
                        index.search_with_scratch(black_box(q), TOP_K, &mut scratch, &mut out);
                        if let Some(top) = out.first() {
                            hit_sum = hit_sum.wrapping_add(top.doc_id);
                        }
                    }
                    black_box(hit_sum);
                },
            );
        }
    }

    // 2. Competitor: tantivy 0.26.2 in-RAM BM25 TopDocs(10) (1 instance)
    if run_tantivy {
        trim_allocator_arena();
        let tantivy_engine = TantivyEngine::build(&corpus);
        maybe_repin_self_within_ccd();
        record_space_metric(
            space,
            "search/tantivy_postings_bytes_per_posting",
            tantivy_engine.postings_bytes_per_posting(),
        );
        let t_params = BenchParams::heavy(num_docs as u64, corpus.queries.len() as u64, 7);
        measure_bench(
            records,
            "search",
            "search/tantivy_bm25/all_10k_queries",
            "ns/query",
            t_params,
            || {
                let mut hit_sum = 0u32;
                for q_idx in 0..corpus.queries.len() {
                    hit_sum = hit_sum.wrapping_add(tantivy_engine.search_query_idx(black_box(q_idx)));
                }
                black_box(hit_sum);
            },
        );
    }
}
