//! Multi-way merge algorithms for combining sorted sequences
//!
//! This module provides efficient implementations for merging multiple sorted
//! sequences, which is essential for external sorting and distributed processing.

use crate::algorithms::{Algorithm, AlgorithmStats};
use crate::error::Result;
use std::cmp::Ordering;
#[cfg(test)]
use std::collections::BinaryHeap;
use std::time::Instant;

/// Configuration for multi-way merge operations
#[derive(Debug, Clone)]
pub struct MultiWayMergeConfig {
    /// Use parallel processing for large merges
    pub use_parallel: bool,
    /// Buffer size for each input source
    pub buffer_size: usize,
    /// Maximum number of sources to merge at once
    pub max_merge_ways: usize,
    /// Use tournament tree instead of heap for many sources
    pub use_tournament_tree: bool,
}

impl Default for MultiWayMergeConfig {
    fn default() -> Self {
        Self {
            use_parallel: true,
            buffer_size: 64 * 1024, // 64KB buffers
            max_merge_ways: 1024,
            use_tournament_tree: false,
        }
    }
}

/// A source of sorted data for multi-way merge
pub trait MergeSource<T> {
    /// Get the next item from this source
    fn next(&mut self) -> Option<T>;

    /// Peek at the next item without consuming it
    fn peek(&self) -> Option<&T>;

    /// Check if this source is exhausted
    fn is_empty(&self) -> bool;

    /// Get an estimate of remaining items (for optimization)
    fn remaining_hint(&self) -> Option<usize> {
        None
    }
}

/// A slice-based merge source to avoid allocations
pub struct SliceSource<'a, T> {
    data: &'a [T],
    index: usize,
}

impl<'a, T> SliceSource<'a, T> {
    pub fn new(data: &'a [T]) -> Self {
        Self { data, index: 0 }
    }
}

impl<'a, T> MergeSource<T> for SliceSource<'a, T>
where
    T: Clone,
{
    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.index < self.data.len() {
            let item = self.data[self.index].clone();
            self.index += 1;
            Some(item)
        } else {
            None
        }
    }

    fn peek(&self) -> Option<&T> {
        self.data.get(self.index)
    }

    fn is_empty(&self) -> bool {
        self.index >= self.data.len()
    }

    fn remaining_hint(&self) -> Option<usize> {
        Some(self.data.len() - self.index)
    }
}

/// A simple vector-based merge source
pub struct VectorSource<T> {
    data: Vec<T>,
    index: usize,
}

impl<T> VectorSource<T> {
    /// Create a new vector source
    pub fn new(data: Vec<T>) -> Self {
        Self { data, index: 0 }
    }

    /// Get the remaining items as a slice
    pub fn remaining(&self) -> &[T] {
        &self.data[self.index..]
    }
}

impl<T> MergeSource<T> for VectorSource<T>
where
    T: Clone,
{
    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.index < self.data.len() {
            let item = self.data[self.index].clone();
            self.index += 1;
            Some(item)
        } else {
            None
        }
    }

    fn peek(&self) -> Option<&T> {
        self.data.get(self.index)
    }

    fn is_empty(&self) -> bool {
        self.index >= self.data.len()
    }

    fn remaining_hint(&self) -> Option<usize> {
        Some(self.data.len() - self.index)
    }
}

/// Entry in the merge heap (retained for unit test coverage of HeapEntry ordering)
#[cfg(test)]
#[derive(Debug)]
struct HeapEntry<T> {
    item: T,
    source_id: usize,
}

#[cfg(test)]
impl<T> PartialEq for HeapEntry<T>
where
    T: PartialEq,
{
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.item == other.item && self.source_id == other.source_id
    }
}

#[cfg(test)]
impl<T> Eq for HeapEntry<T> where T: Eq {}

#[cfg(test)]
impl<T> PartialOrd for HeapEntry<T>
where
    T: Ord,
{
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }

    #[inline]
    fn lt(&self, other: &Self) -> bool {
        match other.item.cmp(&self.item) {
            Ordering::Less => true,
            Ordering::Equal => other.source_id < self.source_id,
            Ordering::Greater => false,
        }
    }

    #[inline]
    fn le(&self, other: &Self) -> bool {
        match other.item.cmp(&self.item) {
            Ordering::Less => true,
            Ordering::Equal => other.source_id <= self.source_id,
            Ordering::Greater => false,
        }
    }

    #[inline]
    fn gt(&self, other: &Self) -> bool {
        match other.item.cmp(&self.item) {
            Ordering::Greater => true,
            Ordering::Equal => other.source_id > self.source_id,
            Ordering::Less => false,
        }
    }

    #[inline]
    fn ge(&self, other: &Self) -> bool {
        match other.item.cmp(&self.item) {
            Ordering::Greater => true,
            Ordering::Equal => other.source_id >= self.source_id,
            Ordering::Less => false,
        }
    }
}

#[cfg(test)]
impl<T> Ord for HeapEntry<T>
where
    T: Ord,
{
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap behavior; break ties by smaller source_id first.
        other
            .item
            .cmp(&self.item)
            .then_with(|| other.source_id.cmp(&self.source_id))
    }
}

/// Multi-way merge implementation
pub struct MultiWayMerge {
    config: MultiWayMergeConfig,
    stats: AlgorithmStats,
}

impl MultiWayMerge {
    /// Create a new multi-way merge instance
    pub fn new() -> Self {
        Self::with_config(MultiWayMergeConfig::default())
    }

    /// Create a multi-way merge instance with custom configuration
    pub fn with_config(config: MultiWayMergeConfig) -> Self {
        Self {
            config,
            stats: AlgorithmStats {
                items_processed: 0,
                processing_time_us: 0,
                memory_used: 0,
                used_parallel: false,
                used_simd: false,
            },
        }
    }

    /// Merge multiple sorted sources into a single sorted output
    pub fn merge<T, S>(&mut self, sources: Vec<S>) -> Result<Vec<T>>
    where
        T: Ord + Clone,
        S: MergeSource<T>,
    {
        let start_time = Instant::now();

        if sources.is_empty() {
            return Ok(Vec::new());
        }

        if sources.len() == 1 {
            // Single source - just collect all items
            let mut result = Vec::new();
            if let Some(mut source) = sources.into_iter().next() {
                while let Some(item) = source.next() {
                    result.push(item);
                }
            }
            return Ok(result);
        }

        let result = if sources.len() > self.config.max_merge_ways {
            self.merge_hierarchical(sources)?
        } else if self.config.use_tournament_tree && sources.len() > 8 {
            self.merge_tournament(sources)?
        } else {
            self.merge_heap(sources)?
        };

        let elapsed = start_time.elapsed();
        self.stats = AlgorithmStats {
            items_processed: result.len(),
            processing_time_us: elapsed.as_micros() as u64,
            memory_used: result.len() * std::mem::size_of::<T>(),
            used_parallel: false, // Simple implementation doesn't use parallelism yet
            used_simd: false,
        };

        Ok(result)
    }

    /// Merge two non-empty active sources directly with stable tie-breaking
    /// (`left` wins ties over `right`).
    fn merge_two_sources<T, S>(
        mut left_src: S,
        mut left_head: T,
        mut right_src: S,
        mut right_head: T,
        result: &mut Vec<T>,
    ) where
        T: Ord + Clone,
        S: MergeSource<T>,
    {
        loop {
            if left_head.cmp(&right_head) != Ordering::Greater {
                loop {
                    match left_src.next() {
                        Some(next_left) => {
                            let emitted = std::mem::replace(&mut left_head, next_left);
                            result.push(emitted);
                            if left_head.cmp(&right_head) == Ordering::Greater {
                                break;
                            }
                        }
                        None => {
                            result.push(left_head);
                            result.push(right_head);
                            while let Some(item) = right_src.next() {
                                result.push(item);
                            }
                            return;
                        }
                    }
                }
            } else {
                loop {
                    match right_src.next() {
                        Some(next_right) => {
                            let emitted = std::mem::replace(&mut right_head, next_right);
                            result.push(emitted);
                            if right_head.cmp(&left_head) != Ordering::Less {
                                break;
                            }
                        }
                        None => {
                            result.push(right_head);
                            result.push(left_head);
                            while let Some(item) = left_src.next() {
                                result.push(item);
                            }
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Merge using a compact loser tree (1 comparison per tree level, branchless
    /// `u32` slot swaps, left-to-right `source_id` tie stability via `(c & 1)`,
    /// equal-key run fast path, and halving compaction as sources exhaust).
    fn merge_heap<T, S>(&self, sources: Vec<S>) -> Result<Vec<T>>
    where
        T: Ord + Clone,
        S: MergeSource<T>,
    {
        let mut result = Vec::new();
        if let Some(total_hint) = sources
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.remaining_hint()?))
            && total_hint > 0
        {
            let _ = result.try_reserve(total_hint);
        }

        // Collect all initially non-empty sources in original `source_id` order.
        let mut active_sources: Vec<S> = Vec::with_capacity(sources.len());
        let mut heads: Vec<T> = Vec::with_capacity(sources.len());
        for mut source in sources {
            if let Some(item) = source.next() {
                active_sources.push(source);
                heads.push(item);
            }
        }

        while active_sources.len() >= 3 {
            let m = active_sources.len();
            // Complete binary tree over `m` leaves at virtual indices `[m, 2m)`.
            // Mapping slots `0..bottom` to `[p2, 2m)` and `bottom..m` to `[m, p2)`
            // places leaves in exact left-to-right `source_id` order so every
            // internal node's left subtree has strictly smaller `source_id`s
            // than its right subtree.
            let p2 = m.next_power_of_two();
            let bottom = 2 * m - p2;

            let mut losers = vec![0u32; m];
            let mut winners = vec![0u32; 2 * m];
            for slot in 0..m {
                let leaf = if slot < bottom {
                    p2 + slot
                } else {
                    slot + p2 - m
                };
                winners[leaf] = slot as u32;
            }
            for p in (1..m).rev() {
                let left = winners[2 * p];
                let right = winners[2 * p + 1];
                if heads[left as usize].cmp(&heads[right as usize]) != Ordering::Greater {
                    winners[p] = left;
                    losers[p] = right;
                } else {
                    winners[p] = right;
                    losers[p] = left;
                }
            }
            let mut win_slot = winners[1] as usize;

            // Phase 1: all `m` sources live — zero `Option` overhead, 1 comparison
            // per tree level, branchless `u32` slot swap.
            loop {
                let src = &mut active_sources[win_slot];
                let head = &mut heads[win_slot];
                let exhausted = loop {
                    match src.next() {
                        Some(next_item) => {
                            let same = next_item.cmp(head) == Ordering::Equal;
                            let emitted = std::mem::replace(head, next_item);
                            result.push(emitted);
                            if !same {
                                break false;
                            }
                        }
                        None => break true,
                    }
                };
                if exhausted {
                    break;
                }

                let mut w = win_slot as u32;
                let mut c = if win_slot < bottom {
                    p2 + win_slot
                } else {
                    win_slot + p2 - m
                };
                while c > 1 {
                    let p = c >> 1;
                    let l = losers[p];
                    let ord = heads[w as usize].cmp(&heads[l as usize]);
                    let lose =
                        (ord == Ordering::Greater) | ((ord == Ordering::Equal) & ((c & 1) != 0));
                    losers[p] = if lose { w } else { l };
                    w = if lose { l } else { w };
                    c = p;
                }
                win_slot = w as usize;
            }

            // Phase 2: at least one source exhausted. Move live heads into
            // `Option<T>` and continue until half the active sources have
            // finished (or <= 2 remain), then compact back into Phase 1.
            let mut opt_heads: Vec<Option<T>> = heads.into_iter().map(Some).collect();
            if let Some(item) = opt_heads[win_slot].take() {
                result.push(item);
            }
            let mut live_count = m - 1;
            let compact_at = (m / 2).max(2);

            if live_count > compact_at {
                let replay_opt =
                    |mut w: u32, losers: &mut [u32], opt_heads: &[Option<T>]| -> usize {
                        let slot = w as usize;
                        let mut c = if slot < bottom {
                            p2 + slot
                        } else {
                            slot + p2 - m
                        };
                        while c > 1 {
                            let p = c >> 1;
                            let l = losers[p];
                            let lose = match (&opt_heads[w as usize], &opt_heads[l as usize]) {
                                (Some(wi), Some(li)) => {
                                    let ord = wi.cmp(li);
                                    (ord == Ordering::Greater)
                                        | ((ord == Ordering::Equal) & ((c & 1) != 0))
                                }
                                (None, Some(_)) => true,
                                (_, None) => false,
                            };
                            losers[p] = if lose { w } else { l };
                            w = if lose { l } else { w };
                            c = p;
                        }
                        w as usize
                    };

                win_slot = replay_opt(win_slot as u32, &mut losers, &opt_heads);
                while live_count > compact_at {
                    let src = &mut active_sources[win_slot];
                    let exhausted = loop {
                        match src.next() {
                            Some(next_item) => {
                                if let Some(head) = opt_heads[win_slot].as_mut() {
                                    let same = next_item.cmp(head) == Ordering::Equal;
                                    let emitted = std::mem::replace(head, next_item);
                                    result.push(emitted);
                                    if !same {
                                        break false;
                                    }
                                } else {
                                    break true;
                                }
                            }
                            None => {
                                if let Some(item) = opt_heads[win_slot].take() {
                                    result.push(item);
                                }
                                break true;
                            }
                        }
                    };
                    if exhausted {
                        live_count -= 1;
                        if live_count <= compact_at {
                            break;
                        }
                    }
                    win_slot = replay_opt(win_slot as u32, &mut losers, &opt_heads);
                }
            }

            let mut next_sources = Vec::with_capacity(live_count);
            let mut next_heads = Vec::with_capacity(live_count);
            for (src, head_opt) in active_sources.into_iter().zip(opt_heads) {
                if let Some(head) = head_opt {
                    next_sources.push(src);
                    next_heads.push(head);
                }
            }
            active_sources = next_sources;
            heads = next_heads;
        }

        // Handle remaining 0, 1, or 2 active sources directly.
        if active_sources.len() == 2 {
            let mut src_it = active_sources.into_iter();
            let mut head_it = heads.into_iter();
            if let (Some(ls), Some(rs), Some(lh), Some(rh)) =
                (src_it.next(), src_it.next(), head_it.next(), head_it.next())
            {
                Self::merge_two_sources(ls, lh, rs, rh, &mut result);
            }
        } else if let (Some(mut last_src), Some(last_head)) =
            (active_sources.into_iter().next(), heads.into_iter().next())
        {
            result.push(last_head);
            while let Some(item) = last_src.next() {
                result.push(item);
            }
        }

        Ok(result)
    }

    /// Merge for many sources.
    ///
    /// Delegates to the heap-based merge: the previous hand-rolled
    /// "tournament" scanned every active source per emitted item (O(N·k)),
    /// while the heap is a true O(N log k).
    fn merge_tournament<T, S>(&self, sources: Vec<S>) -> Result<Vec<T>>
    where
        T: Ord + Clone,
        S: MergeSource<T>,
    {
        self.merge_heap(sources)
    }

    /// Hierarchical merge for very large number of sources
    fn merge_hierarchical<T, S>(&self, mut sources: Vec<S>) -> Result<Vec<T>>
    where
        T: Ord + Clone,
        S: MergeSource<T>,
    {
        let max_ways = self.config.max_merge_ways.max(2);
        let mut intermediate: Vec<VectorSource<T>> = Vec::new();

        while !sources.is_empty() {
            let take = sources.len().min(max_ways);
            let batch: Vec<S> = sources.drain(..take).collect();
            let merged = self.merge_heap(batch)?;
            intermediate.push(VectorSource::new(merged));
        }

        while intermediate.len() > max_ways {
            let mut next_level = Vec::new();
            while !intermediate.is_empty() {
                let take = intermediate.len().min(max_ways);
                let batch: Vec<VectorSource<T>> = intermediate.drain(..take).collect();
                let merged = self.merge_heap(batch)?;
                next_level.push(VectorSource::new(merged));
            }
            intermediate = next_level;
        }

        self.merge_heap(intermediate)
    }

    /// Get performance statistics
    pub fn stats(&self) -> &AlgorithmStats {
        &self.stats
    }
}

impl Default for MultiWayMerge {
    fn default() -> Self {
        Self::new()
    }
}

impl Algorithm for MultiWayMerge {
    type Config = MultiWayMergeConfig;
    type Input = Vec<Vec<i32>>; // Concrete batch input type for the Algorithm trait
    type Output = Vec<i32>;

    fn execute(&self, config: &Self::Config, input: Self::Input) -> Result<Self::Output> {
        let mut merger = Self::with_config(config.clone());
        let sources: Vec<VectorSource<i32>> = input.into_iter().map(VectorSource::new).collect();
        merger.merge(sources)
    }

    fn stats(&self) -> AlgorithmStats {
        self.stats.clone()
    }

    fn estimate_memory(&self, input_size: usize) -> usize {
        // Estimate based on loser-tree buffers (heads + u32 slots) and output buffer
        let tree_size =
            self.config.max_merge_ways * (std::mem::size_of::<i32>() + std::mem::size_of::<u32>());
        let output_size = input_size * std::mem::size_of::<i32>();
        tree_size + output_size
    }

    fn supports_parallel(&self) -> bool {
        false
    }
}

/// Specialized merge operations
pub struct MergeOperations;

impl MergeOperations {
    /// Merge two sorted vectors
    pub fn merge_two<T>(left: Vec<T>, right: Vec<T>) -> Vec<T>
    where
        T: Ord,
    {
        let mut result = Vec::with_capacity(left.len() + right.len());
        let mut left_iter = left.into_iter();
        let mut right_iter = right.into_iter();

        let mut left_current = left_iter.next();
        let mut right_current = right_iter.next();

        loop {
            match (left_current.take(), right_current.take()) {
                (Some(l), Some(r)) => {
                    if l <= r {
                        result.push(l);
                        right_current = Some(r);
                        left_current = left_iter.next();
                    } else {
                        result.push(r);
                        left_current = Some(l);
                        right_current = right_iter.next();
                    }
                }
                (Some(l), None) => {
                    result.push(l);
                    result.extend(left_iter);
                    break;
                }
                (None, Some(r)) => {
                    result.push(r);
                    result.extend(right_iter);
                    break;
                }
                (None, None) => break,
            }
        }

        result
    }

    /// Merge sorted slices in-place (for external sorting)
    pub fn merge_in_place<T>(data: &mut [T], mid: usize)
    where
        T: Ord + Clone,
    {
        if mid == 0 || mid >= data.len() {
            return;
        }

        let mut temp = Vec::with_capacity(data.len());
        let (left, right) = data.split_at(mid);

        let mut left_iter = left.iter();
        let mut right_iter = right.iter();

        let mut left_current = left_iter.next();
        let mut right_current = right_iter.next();

        loop {
            match (left_current, right_current) {
                (Some(l), Some(r)) => {
                    if l <= r {
                        temp.push(l.clone());
                        left_current = left_iter.next();
                    } else {
                        temp.push(r.clone());
                        right_current = right_iter.next();
                    }
                }
                (Some(l), None) => {
                    temp.push(l.clone());
                    temp.extend(left_iter.cloned());
                    break;
                }
                (None, Some(r)) => {
                    temp.push(r.clone());
                    temp.extend(right_iter.cloned());
                    break;
                }
                (None, None) => break,
            }
        }

        // Move elements back using individual assignments to avoid Copy requirement
        for (i, item) in temp.into_iter().enumerate() {
            data[i] = item;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_source() {
        let mut source = VectorSource::new(vec![1, 2, 3, 4, 5]);

        assert_eq!(source.peek(), Some(&1));
        assert_eq!(source.next(), Some(1));
        assert_eq!(source.peek(), Some(&2));
        assert!(!source.is_empty());
        assert_eq!(source.remaining_hint(), Some(4));

        // Consume all
        source.next();
        source.next();
        source.next();
        source.next();

        assert!(source.is_empty());
        assert_eq!(source.next(), None);
    }

    #[test]
    fn test_multiway_merge_empty() {
        let mut merger = MultiWayMerge::new();
        let sources: Vec<VectorSource<i32>> = vec![];

        let result = merger.merge(sources).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_multiway_merge_single_source() {
        let mut merger = MultiWayMerge::new();
        let sources = vec![VectorSource::new(vec![1, 3, 5, 7, 9])];

        let result = merger.merge(sources).unwrap();
        assert_eq!(result, vec![1, 3, 5, 7, 9]);
    }

    #[test]
    fn test_multiway_merge_two_sources() {
        let mut merger = MultiWayMerge::new();
        let sources = vec![
            VectorSource::new(vec![1, 3, 5, 7, 9]),
            VectorSource::new(vec![2, 4, 6, 8, 10]),
        ];

        let result = merger.merge(sources).unwrap();
        assert_eq!(result, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    }

    #[test]
    fn test_multiway_merge_multiple_sources() {
        let mut merger = MultiWayMerge::new();
        let sources = vec![
            VectorSource::new(vec![1, 4, 7]),
            VectorSource::new(vec![2, 5, 8]),
            VectorSource::new(vec![3, 6, 9]),
        ];

        let result = merger.merge(sources).unwrap();
        assert_eq!(result, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_multiway_merge_uneven_sources() {
        let mut merger = MultiWayMerge::new();
        let sources = vec![
            VectorSource::new(vec![1, 2, 3, 4, 5]),
            VectorSource::new(vec![6]),
            VectorSource::new(vec![]),
            VectorSource::new(vec![7, 8]),
        ];

        let result = merger.merge(sources).unwrap();
        assert_eq!(result, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn test_multiway_merge_tournament() {
        let config = MultiWayMergeConfig {
            use_tournament_tree: true,
            ..Default::default()
        };

        let mut merger = MultiWayMerge::with_config(config);
        let sources = vec![
            VectorSource::new(vec![1, 5, 9]),
            VectorSource::new(vec![2, 6, 10]),
            VectorSource::new(vec![3, 7, 11]),
            VectorSource::new(vec![4, 8, 12]),
        ];

        let result = merger.merge(sources).unwrap();
        assert_eq!(result, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    #[test]
    fn test_merge_two_vectors() {
        let left = vec![1, 3, 5, 7];
        let right = vec![2, 4, 6, 8];

        let result = MergeOperations::merge_two(left, right);
        assert_eq!(result, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn test_merge_two_uneven() {
        let left = vec![1, 3, 5];
        let right = vec![2, 4, 6, 7, 8, 9];

        let result = MergeOperations::merge_two(left, right);
        assert_eq!(result, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_merge_in_place() {
        let mut data = vec![1, 3, 5, 7, 2, 4, 6, 8];
        MergeOperations::merge_in_place(&mut data, 4);

        assert_eq!(data, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn test_slice_source_basic() {
        let data = vec![1, 3, 5, 7, 9];
        let mut src = SliceSource::new(&data);

        assert_eq!(src.peek(), Some(&1));
        assert_eq!(src.remaining_hint(), Some(5));

        assert_eq!(src.next(), Some(1));
        assert_eq!(src.next(), Some(3));
        assert_eq!(src.remaining_hint(), Some(3));
        assert!(!src.is_empty());

        assert_eq!(src.next(), Some(5));
        assert_eq!(src.next(), Some(7));
        assert_eq!(src.next(), Some(9));
        assert!(src.is_empty());
        assert_eq!(src.next(), None);
    }

    #[test]
    fn test_multiway_merge_with_slice_sources() {
        let a = vec![1, 4, 7, 10];
        let b = vec![2, 5, 8, 11];
        let c = vec![3, 6, 9, 12];

        let mut merger = MultiWayMerge::new();
        let sources = vec![
            SliceSource::new(&a),
            SliceSource::new(&b),
            SliceSource::new(&c),
        ];

        let result = merger.merge(sources).unwrap();
        assert_eq!(result, (1..=12).collect::<Vec<i32>>());
    }

    #[test]
    fn test_slice_source_empty() {
        let data: Vec<u32> = vec![];
        let mut src = SliceSource::new(&data);
        assert!(src.is_empty());
        assert_eq!(src.next(), None);
        assert_eq!(src.peek(), None);
    }

    #[test]
    fn test_heap_entry_ordering() {
        let mut heap = BinaryHeap::new();

        heap.push(HeapEntry {
            item: 5,
            source_id: 0,
        });
        heap.push(HeapEntry {
            item: 2,
            source_id: 1,
        });
        heap.push(HeapEntry {
            item: 8,
            source_id: 2,
        });
        heap.push(HeapEntry {
            item: 1,
            source_id: 3,
        });

        // Should pop in ascending order (min-heap behavior)
        assert_eq!(heap.pop().unwrap().item, 1);
        assert_eq!(heap.pop().unwrap().item, 2);
        assert_eq!(heap.pop().unwrap().item, 5);
        assert_eq!(heap.pop().unwrap().item, 8);
    }

    #[test]
    fn test_algorithm_trait() {
        let merger = MultiWayMerge::new();

        assert!(!merger.supports_parallel());

        let memory_estimate = merger.estimate_memory(1000);
        assert!(memory_estimate > 0);

        let input = vec![vec![1, 3, 5], vec![2, 4, 6], vec![7, 8, 9]];
        let config = MultiWayMergeConfig::default();
        let result = merger.execute(&config, input);
        assert!(result.is_ok());

        let merged = result.unwrap();
        assert_eq!(merged, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_multiway_merge_performance() {
        let mut merger = MultiWayMerge::new();

        // Create many small sorted sequences
        let sources: Vec<VectorSource<i32>> = (0..10)
            .map(|i| {
                let data: Vec<i32> = (i * 10..(i + 1) * 10).collect();
                VectorSource::new(data)
            })
            .collect();

        let result = merger.merge(sources).unwrap();

        // Should be a sorted sequence of 0..99
        let expected: Vec<i32> = (0..100).collect();
        assert_eq!(result, expected);

        let stats = merger.stats();
        assert_eq!(stats.items_processed, 100);
        assert!(stats.processing_time_us > 0);
    }
}

#[cfg(test)]
mod plan_v2_tail_multiway {
    use super::*;
    use crate::algorithms::Algorithm;

    #[test]
    fn test_v2_multiway_merge_does_not_claim_parallel_support() {
        assert!(!MultiWayMerge::new().supports_parallel());
    }

    #[test]
    fn test_multiway_merge_stable_tie_breaking_by_source_id() {
        #[derive(Debug, Clone)]
        struct Keyed {
            key: i32,
            source: usize,
            seq: usize,
        }
        impl PartialEq for Keyed {
            fn eq(&self, other: &Self) -> bool {
                self.key == other.key
            }
        }
        impl Eq for Keyed {}
        impl PartialOrd for Keyed {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Keyed {
            fn cmp(&self, other: &Self) -> Ordering {
                self.key.cmp(&other.key)
            }
        }

        let make_sources = |num_sources: usize| -> Vec<VectorSource<Keyed>> {
            (0..num_sources)
                .map(|src| {
                    let items = vec![
                        Keyed {
                            key: 1,
                            source: src,
                            seq: 0,
                        },
                        Keyed {
                            key: 1,
                            source: src,
                            seq: 1,
                        },
                        Keyed {
                            key: 2,
                            source: src,
                            seq: 2,
                        },
                        Keyed {
                            key: 5,
                            source: src,
                            seq: 3,
                        },
                    ];
                    VectorSource::new(items)
                })
                .collect()
        };

        let assert_stable = |merged: &[Keyed], num_sources: usize| {
            let mut expected = Vec::new();
            for (key, seqs) in [(1, &[0usize, 1][..]), (2, &[2][..]), (5, &[3][..])] {
                for src in 0..num_sources {
                    for &seq in seqs {
                        expected.push((key, src, seq));
                    }
                }
            }
            let actual: Vec<(i32, usize, usize)> =
                merged.iter().map(|k| (k.key, k.source, k.seq)).collect();
            assert_eq!(actual, expected);
        };

        // Direct heap path (<= 8 sources)
        let mut merger = MultiWayMerge::new();
        let merged_6 = merger.merge(make_sources(6)).unwrap();
        assert_stable(&merged_6, 6);

        // Tournament/many-way path (> 8 sources)
        let merged_12 = merger.merge(make_sources(12)).unwrap();
        assert_stable(&merged_12, 12);

        // Hierarchical merge path (> max_merge_ways)
        let mut hier = MultiWayMerge::with_config(MultiWayMergeConfig {
            max_merge_ways: 3,
            ..Default::default()
        });
        let merged_10 = hier.merge(make_sources(10)).unwrap();
        assert_stable(&merged_10, 10);

        // Non-power-of-2 and large source counts with SliceSource (T310-R5 loser tree)
        for num_sources in [1usize, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 64] {
            let owned: Vec<Vec<Keyed>> = (0..num_sources)
                .map(|src| {
                    vec![
                        Keyed {
                            key: 1,
                            source: src,
                            seq: 0,
                        },
                        Keyed {
                            key: 1,
                            source: src,
                            seq: 1,
                        },
                        Keyed {
                            key: 2,
                            source: src,
                            seq: 2,
                        },
                        Keyed {
                            key: 5,
                            source: src,
                            seq: 3,
                        },
                    ]
                })
                .collect();
            let slice_srcs: Vec<SliceSource<'_, Keyed>> =
                owned.iter().map(|v| SliceSource::new(v)).collect();
            let merged = merger.merge(slice_srcs).unwrap();
            assert_stable(&merged, num_sources);
        }
    }
}
