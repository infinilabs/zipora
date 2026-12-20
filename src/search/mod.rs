//! In-memory Block-Max WAND (BMW) BM25 top-K search index.
//!
//! # Example
//!
//! ```rust
//! use zipora::search::{BmwIndexBuilder, SearchScratch};
//!
//! let mut builder = BmwIndexBuilder::new(&[100, 80, 120]).unwrap();
//! builder.add_term(b"rust", &[0, 2], &[3, 1]).unwrap();
//! builder.add_term(b"search", &[1, 2], &[2, 4]).unwrap();
//! let index = builder.build().unwrap();
//!
//! let mut scratch = SearchScratch::new();
//! let mut out = Vec::new();
//! index.search_with_scratch(&[b"rust", b"search"], 2, &mut scratch, &mut out);
//! assert_eq!(out.len(), 2);
//! assert_eq!(out[0].doc_id, 2);
//! ```

mod bmw;
mod compact_tf;

pub use bmw::{
    BMW_BLOCK_SIZE, Bm25Config, BmwIndex, BmwIndexBuilder, IndexStats, ScoredDoc, SearchScratch,
};
