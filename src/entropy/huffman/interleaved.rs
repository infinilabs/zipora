use super::decoder::{BitStreamReader, FastDecEntry, fill_lut_dfs};
use super::encoder::{BitStreamWriter, HuffmanEncSymbol};
use super::tree::{HuffmanNode, HuffmanTree};
use crate::error::{Result, ZiporaError};
use std::collections::HashMap;
use std::sync::OnceLock;

type DecodeEntry = (u64, u8, u8);
type DecodeTable = HashMap<u16, Vec<DecodeEntry>>;

const CTX_LUT_BITS: u8 = 10;
const CTX_LUT_SIZE: usize = 1 << CTX_LUT_BITS;
const CTX_LUT_MASK: u64 = (CTX_LUT_SIZE as u64) - 1;
/// Maximum number of trees for which dense `4 KiB` encode / `2 KiB` decode
/// tables are eagerly materialized (`1` Order-0 fallback + `1,024` Order-2
/// context trees created by `new_order2`). Deserialized models exceeding this
/// bound keep dense tables only for `trees[0]` and consult `trees[tree_idx]`
/// directly, preventing crafted models with many tiny trees from amplifying
/// memory by ~680x.
const MAX_DENSE_TREES: usize = 1025;

/// Every symbol in `ContextualHuffmanEncoder` / `ContextualHuffmanDecoder`
/// (including single-symbol leaf trees) consumes at least 1 bit in the
/// bitstream, so `output_length` cannot exceed `8 * encoded_len`.
#[inline(always)]
fn check_output_length(output_length: usize, encoded_len: usize) -> Result<()> {
    #[cold]
    #[inline(never)]
    fn implausible_len_err() -> Result<()> {
        Err(ZiporaError::invalid_data(
            "Implausible output length for encoded Huffman stream",
        ))
    }
    if output_length > encoded_len.saturating_mul(8) {
        return implausible_len_err();
    }
    Ok(())
}

#[derive(Debug)]
struct ContextualEncodeCache {
    tree_codes: Vec<[(u64, u8); 256]>,
    order1_ctx: [u32; 256],
    order2_ctx: Option<Box<[u16; 65536]>>,
    all_dense_short: bool,
}

/// Interleaving factor for parallel Huffman encoding/decoding
///
/// Interleaving splits input data into N independent streams that can be
/// processed in parallel, improving throughput on modern CPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterleavingFactor {
    /// Single stream (no interleaving) - baseline performance
    #[default]
    X1,
    /// 2-way interleaving - modest parallelism
    X2,
    /// 4-way interleaving - good parallelism with AVX2
    X4,
    /// 8-way interleaving - maximum parallelism
    X8,
}

impl InterleavingFactor {
    /// Get the number of parallel streams for this factor
    #[inline]
    pub const fn streams(&self) -> usize {
        match self {
            Self::X1 => 1,
            Self::X2 => 2,
            Self::X4 => 4,
            Self::X8 => 8,
        }
    }

    /// Check if SIMD optimizations are available for this factor
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn has_simd_support(&self) -> bool {
        match self {
            Self::X4 | Self::X8 => is_x86_feature_detected!("avx2"),
            _ => false,
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    pub fn has_simd_support(&self) -> bool {
        false
    }
}

/// Fast symbol table for O(1) lookup: syms[context][symbol]
/// - Context 0-255: previous byte value
/// - Context 256: initial context (no previous byte)
///   Total: 257 contexts × 256 symbols = 65,792 entries
///   This replaces the slow HashMap<(u16, u8), HuffmanSymbol>
type FastSymbolTable = Box<[[HuffmanEncSymbol; 256]; 257]>;

/// Context-based Huffman encoding models for improved compression
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HuffmanOrder {
    /// Order-0: Classic Huffman coding (symbols are independent)
    #[default]
    Order0,
    /// Order-1: Symbol frequencies depend on the previous symbol
    Order1,
    /// Order-2: Symbol frequencies depend on the previous two symbols  
    Order2,
}

/// Enhanced Huffman encoder with context-based models
#[derive(Debug)]
pub struct ContextualHuffmanEncoder {
    order: HuffmanOrder,
    /// For Order-0: single tree
    /// For Order-1: 256 trees (one per previous symbol)
    /// For Order-2: 65536 trees (one per previous two symbols)
    trees: Vec<HuffmanTree>,
    /// Context-to-tree index mapping
    context_map: HashMap<u32, usize>,
    /// Cached fast symbol table for O(1) lookup (built lazily on first use)
    /// 257 contexts × 256 symbols = 65,792 entries (~263KB)
    /// Uses OnceLock for thread-safe lazy initialization
    fast_symbol_table: OnceLock<FastSymbolTable>,
    /// Cached flat encode tables and context maps for O(1) non-interleaved encoding
    encode_cache: OnceLock<ContextualEncodeCache>,
}

impl ContextualHuffmanEncoder {
    /// Create encoder with specified order from training data
    pub fn new(data: &[u8], order: HuffmanOrder) -> Result<Self> {
        match order {
            HuffmanOrder::Order0 => Self::new_order0(data),
            HuffmanOrder::Order1 => Self::new_order1(data),
            HuffmanOrder::Order2 => Self::new_order2(data),
        }
    }

    /// Create Order-0 encoder (classic Huffman)
    fn new_order0(data: &[u8]) -> Result<Self> {
        let tree = HuffmanTree::from_data(data)?;
        Ok(Self {
            order: HuffmanOrder::Order0,
            trees: vec![tree],
            context_map: {
                let mut map = HashMap::new();
                map.insert(0, 0);
                map
            },
            fast_symbol_table: OnceLock::new(),
            encode_cache: OnceLock::new(),
        })
    }

    /// Create Order-1 encoder (depends on previous symbol)
    fn new_order1(data: &[u8]) -> Result<Self> {
        if data.len() < 2 {
            return Self::new_order0(data);
        }

        // Get Order-0 frequencies from training data
        let mut order0_freqs = [0u32; 256];
        for &byte in data {
            order0_freqs[byte as usize] += 1;
        }

        // Ensure ALL symbols have at least frequency 1 in Order-0 tree
        // This is critical because Order-0 is used as fallback for unseen contexts
        for freq in &mut order0_freqs {
            if *freq == 0 {
                *freq = 1;
            }
        }

        // Build universal Order-0 tree that can encode ALL symbols
        let order0_tree = HuffmanTree::from_frequencies(&order0_freqs)?;

        let mut trees = vec![order0_tree];
        let mut context_map = HashMap::new();

        // Collect context-dependent frequencies
        let mut context_frequencies: HashMap<u8, [u32; 256]> = HashMap::new();

        // D10.1: in-bounds: 1 <= i < data.len(), bounds proven by loop range
        for i in 1..data.len() {
            let context = data[i - 1]; // D10.1: in-bounds
            let symbol = data[i]; // D10.1: in-bounds

            let freqs = context_frequencies.entry(context).or_insert([0u32; 256]);
            freqs[symbol as usize] += 1;
        }

        // Build one tree per context that has data
        // IMPORTANT: Merge with Order-0 frequencies so every tree can encode ALL symbols
        for (&context, context_freqs) in &context_frequencies {
            // Merge context-specific frequencies with Order-0 baseline
            // Use context-specific when available, fall back to Order-0 scaled down
            let mut merged_freqs = [0u32; 256];
            for symbol in 0..256 {
                if context_freqs[symbol] > 0 {
                    // Use context-specific frequency (much higher weight)
                    merged_freqs[symbol] = context_freqs[symbol] * 100;
                } else if order0_freqs[symbol] > 0 {
                    // Use Order-0 frequency with minimal weight
                    merged_freqs[symbol] = order0_freqs[symbol];
                } else {
                    // Symbol never seen in data - use frequency 1 to ensure it exists in tree
                    merged_freqs[symbol] = 1;
                }
            }

            let symbol_count = merged_freqs.iter().filter(|&&f| f > 0).count();
            if symbol_count > 0 {
                let tree = HuffmanTree::from_frequencies(&merged_freqs)?;
                context_map.insert(context as u32, trees.len());
                trees.push(tree);
            }
        }

        Ok(Self {
            order: HuffmanOrder::Order1,
            trees,
            context_map,
            fast_symbol_table: OnceLock::new(),
            encode_cache: OnceLock::new(),
        })
    }

    /// Longest code length over every context tree.
    ///
    /// Test-only: lets the regression tests assert that a corpus really does
    /// produce codes wider than the packed encode word.
    #[cfg(test)]
    pub(crate) fn max_code_length_all_trees(&self) -> usize {
        self.trees
            .iter()
            .map(|t| t.max_code_length())
            .max()
            .unwrap_or(0)
    }

    /// Create Order-2 encoder (depends on previous two symbols)
    fn new_order2(data: &[u8]) -> Result<Self> {
        if data.len() < 3 {
            return Self::new_order1(data);
        }

        // Get Order-0 frequencies from training data
        let mut order0_freqs = [0u32; 256];
        for &byte in data {
            order0_freqs[byte as usize] += 1;
        }

        // Ensure ALL symbols have at least frequency 1 in Order-0 tree
        // This is critical because Order-0 is used as fallback for unseen contexts
        for freq in &mut order0_freqs {
            if *freq == 0 {
                *freq = 1;
            }
        }

        // Build universal Order-0 tree that can encode ALL symbols
        let order0_tree = HuffmanTree::from_frequencies(&order0_freqs)?;
        let mut trees = vec![order0_tree];
        let mut context_map = HashMap::new();

        // Collect context-dependent frequencies
        let mut context_frequencies: HashMap<u16, [u32; 256]> = HashMap::new();

        // D10.1: in-bounds: 2 <= i < data.len(), bounds proven by loop range
        for i in 2..data.len() {
            let context = ((data[i - 2] as u16) << 8) | (data[i - 1] as u16); // D10.1: in-bounds
            let symbol = data[i]; // D10.1: in-bounds

            let freqs = context_frequencies.entry(context).or_insert([0u32; 256]);
            freqs[symbol as usize] += 1;
        }

        // Build one tree per context that has data
        // Limit to most frequent contexts to avoid memory explosion
        let mut contexts: Vec<_> = context_frequencies.into_iter().collect();
        contexts.sort_by_key(|(_, freqs)| freqs.iter().sum::<u32>());
        contexts.reverse();

        // Take top 1024 most frequent contexts
        let max_contexts = 1024.min(contexts.len());

        for (context, context_freqs) in contexts.into_iter().take(max_contexts) {
            // Merge context-specific frequencies with Order-0 baseline
            // Use context-specific when available, fall back to Order-0 scaled down
            let mut merged_freqs = [0u32; 256];

            for symbol in 0..256 {
                if context_freqs[symbol] > 0 {
                    // Use context-specific frequency (much higher weight)
                    merged_freqs[symbol] = context_freqs[symbol] * 100;
                } else if order0_freqs[symbol] > 0 {
                    // Use Order-0 frequency with minimal weight
                    merged_freqs[symbol] = order0_freqs[symbol];
                } else {
                    // Symbol never seen in data - use frequency 1 to ensure it exists in tree
                    merged_freqs[symbol] = 1;
                }
            }

            let symbol_count = merged_freqs.iter().filter(|&&f| f > 0).count();
            if symbol_count > 0 {
                let tree = HuffmanTree::from_frequencies(&merged_freqs)?;
                context_map.insert(context as u32, trees.len());
                trees.push(tree);
            }
        }

        Ok(Self {
            order: HuffmanOrder::Order2,
            trees,
            context_map,
            fast_symbol_table: OnceLock::new(),
            encode_cache: OnceLock::new(),
        })
    }

    fn get_or_init_encode_cache(&self) -> &ContextualEncodeCache {
        self.encode_cache.get_or_init(|| {
            let dense_count = if self.trees.len() <= MAX_DENSE_TREES {
                self.trees.len()
            } else {
                self.trees.len().min(1)
            };
            let mut tree_codes = Vec::with_capacity(dense_count);
            let mut has_long_code = false;
            for tree in self.trees.iter().take(dense_count) {
                let mut codes = [(0u64, 0u8); 256];
                for symbol in 0..=255u8 {
                    if let Some(code) = tree.get_code(symbol) {
                        if !code.is_empty() && code.len() <= 64 {
                            let mut bits = 0u64;
                            for (i, &bit) in code.iter().enumerate() {
                                if bit {
                                    bits |= 1u64 << i;
                                }
                            }
                            codes[symbol as usize] = (bits, code.len() as u8);
                        } else if code.len() > 64 {
                            // Codes longer than 64 bits (reachable via deserialized models)
                            // use u8::MAX as a sentinel so `encode` emits from `tree.get_code`.
                            codes[symbol as usize] = (0, u8::MAX);
                            has_long_code = true;
                        }
                    }
                }
                tree_codes.push(codes);
            }

            let mut all_dense_short = dense_count == self.trees.len()
                && dense_count > 0
                && dense_count < (u16::MAX as usize)
                && !has_long_code
                && tree_codes.iter().enumerate().all(|(i, tc)| {
                    (i > 0 && self.trees[i].root().is_none())
                        || tc.iter().all(|&(_, len)| len > 0 && len <= 64)
                });

            let mut order1_ctx = [0u32; 256];
            if self.order == HuffmanOrder::Order1 {
                for (ctx, slot) in order1_ctx.iter_mut().enumerate() {
                    let raw_idx = self.context_map.get(&(ctx as u32)).copied().unwrap_or(0);
                    let idx = if self.trees.get(raw_idx).is_some_and(|t| t.root().is_some()) {
                        raw_idx
                    } else {
                        0
                    };
                    if idx >= dense_count {
                        all_dense_short = false;
                    }
                    *slot = idx as u32;
                }
            }

            let order2_ctx = if self.order == HuffmanOrder::Order2 {
                let mut tbl = vec![0u16; 65536].into_boxed_slice();
                for (&ctx, &raw_idx) in &self.context_map {
                    let idx = if self.trees.get(raw_idx).is_some_and(|t| t.root().is_some()) {
                        raw_idx
                    } else {
                        0
                    };
                    if let Some(slot) = tbl.get_mut(ctx as usize) {
                        if idx >= dense_count {
                            all_dense_short = false;
                        }
                        *slot = if idx < (u16::MAX as usize) {
                            idx as u16
                        } else {
                            u16::MAX
                        };
                    }
                }
                tbl.try_into().ok()
            } else {
                None
            };

            ContextualEncodeCache {
                tree_codes,
                order1_ctx,
                order2_ctx,
                all_dense_short,
            }
        })
    }

    /// Encode data using context-based Huffman coding
    pub fn encode(&self, data: &[u8]) -> Result<Vec<u8>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        if self.trees.is_empty() {
            return Err(ZiporaError::invalid_data("No Huffman trees in encoder"));
        }

        let cache = self.get_or_init_encode_cache();
        let table0 = &cache.tree_codes[0];
        let mut result = Vec::with_capacity(data.len());
        let mut acc: u128 = 0;
        let mut bit_count: u32 = 0;

        macro_rules! emit_code {
            ($bits:expr, $len:expr) => {{
                acc |= ($bits as u128) << bit_count;
                bit_count += $len as u32;
                if bit_count >= 64 {
                    let word = acc as u64;
                    result.extend_from_slice(&word.to_le_bytes());
                    acc >>= 64;
                    bit_count -= 64;
                }
            }};
        }

        macro_rules! emit_long_code {
            ($tree_idx:expr, $sym:expr, $err_msg:expr) => {{
                let code = self.trees[$tree_idx]
                    .get_code($sym)
                    .ok_or_else(|| ZiporaError::invalid_data($err_msg))?;
                for chunk in code.chunks(64) {
                    let mut chunk_bits = 0u64;
                    for (bit_idx, &bit) in chunk.iter().enumerate() {
                        if bit {
                            chunk_bits |= 1u64 << bit_idx;
                        }
                    }
                    emit_code!(chunk_bits, chunk.len() as u8);
                }
            }};
        }

        macro_rules! emit_order0_sym {
            ($sym:expr, $err_msg:expr) => {{
                let (bits, len) = table0[$sym as usize];
                if len > 0 && len <= 64 {
                    emit_code!(bits, len);
                } else if len > 64 {
                    emit_long_code!(0, $sym, $err_msg);
                } else {
                    return Err(ZiporaError::invalid_data($err_msg));
                }
            }};
        }

        macro_rules! emit_ctx_sym {
            ($tree_idx:expr, $ctx_val:expr, $sym:expr) => {{
                let tidx = $tree_idx;
                let sym = $sym;
                if let Some(table) = cache.tree_codes.get(tidx) {
                    let (bits, len) = table[sym as usize];
                    if len > 0 && len <= 64 {
                        emit_code!(bits, len);
                    } else if len > 64 {
                        emit_long_code!(tidx, sym, format!("Symbol {} not found in any tree", sym));
                    } else if self.trees[tidx].root().is_none() {
                        emit_order0_sym!(sym, format!("Symbol {} not found in any tree", sym));
                    } else {
                        return Err(ZiporaError::invalid_data(format!(
                            "Symbol {} not found in context Huffman tree {}",
                            sym, tidx
                        )));
                    }
                } else {
                    let raw_tidx = if tidx < (u16::MAX as usize) {
                        tidx
                    } else {
                        self.context_map
                            .get(&($ctx_val as u32))
                            .copied()
                            .unwrap_or(0)
                    };
                    let real_tidx = if self.trees.get(raw_tidx).is_some_and(|t| t.root().is_some())
                    {
                        raw_tidx
                    } else {
                        0
                    };
                    if let Some(code) = self.trees[real_tidx]
                        .get_code(sym)
                        .filter(|c| !c.is_empty())
                    {
                        for chunk in code.chunks(64) {
                            let mut chunk_bits = 0u64;
                            for (bit_idx, &bit) in chunk.iter().enumerate() {
                                if bit {
                                    chunk_bits |= 1u64 << bit_idx;
                                }
                            }
                            emit_code!(chunk_bits, chunk.len() as u8);
                        }
                    } else {
                        return Err(ZiporaError::invalid_data(format!(
                            "Symbol {} not found in context Huffman tree {}",
                            sym, real_tidx
                        )));
                    }
                }
            }};
        }

        match self.order {
            HuffmanOrder::Order0 => {
                for &symbol in data {
                    emit_order0_sym!(symbol, format!("Symbol {} not in Huffman tree", symbol));
                }
            }
            HuffmanOrder::Order1 => {
                // First symbol uses Order-0 tree (trees[0])
                if data.is_empty() {
                    return Err(ZiporaError::invalid_data("Data empty"));
                }
                emit_order0_sym!(
                    data[0],                                                 // D10.1: in-bounds
                    format!("First symbol {} not in Order-0 tree", data[0])  // D10.1: in-bounds
                );

                // Subsequent symbols use context-dependent trees
                // D10.1: in-bounds: 1 <= i < data.len(), bounds proven by loop range
                for i in 1..data.len() {
                    let context = data[i - 1] as usize; // D10.1: in-bounds
                    let symbol = data[i]; // D10.1: in-bounds

                    let tree_idx = cache.order1_ctx[context] as usize;
                    emit_ctx_sym!(tree_idx, context, symbol);
                }
            }
            HuffmanOrder::Order2 => {
                if data.len() < 2 {
                    for &sym in data {
                        emit_order0_sym!(sym, format!("Symbol {} not in Order-0 tree", sym));
                    }
                } else {
                    for i in 0..2 {
                        emit_order0_sym!(
                            data[i],                                           // D10.1: in-bounds
                            format!("Symbol {} not in Order-0 tree", data[i])  // D10.1: in-bounds
                        );
                    }

                    let order2_ctx = cache.order2_ctx.as_deref().unwrap_or(&[0u16; 65536]);
                    if cache.all_dense_short {
                        let tables_ptr = cache.tree_codes.as_ptr();
                        let data_ptr = data.as_ptr();
                        for i in 2..data.len() {
                            // SAFETY: `2 <= i < data.len()`, so `i - 2`, `i - 1`, and `i` are in-bounds of `data`.
                            let (context, symbol) = unsafe {
                                (
                                    ((*data_ptr.add(i - 2) as usize) << 8)
                                        | (*data_ptr.add(i - 1) as usize),
                                    *data_ptr.add(i) as usize,
                                )
                            };
                            let tree_idx = order2_ctx[context] as usize;
                            // SAFETY: `cache.all_dense_short` guarantees every `order2_ctx` entry
                            // is `< cache.tree_codes.len()`, `symbol < 256`, and `1 <= len <= 64`.
                            let (bits, len) = unsafe { (*tables_ptr.add(tree_idx))[symbol] };
                            emit_code!(bits, len);
                        }
                    } else {
                        // Subsequent symbols use 2-symbol context
                        // D10.1: in-bounds: 2 <= i < data.len(), bounds proven by loop range
                        for i in 2..data.len() {
                            let context = ((data[i - 2] as usize) << 8) | (data[i - 1] as usize); // D10.1: in-bounds
                            let symbol = data[i]; // D10.1: in-bounds

                            let tree_idx = order2_ctx[context] as usize;
                            emit_ctx_sym!(tree_idx, context, symbol);
                        }
                    }
                }
            }
        }

        while bit_count >= 8 {
            result.push(acc as u8);
            acc >>= 8;
            bit_count -= 8;
        }

        // Add remaining bits if any
        if bit_count > 0 {
            result.push(acc as u8);
        }

        Ok(result)
    }

    /// Get the order of this encoder
    pub fn order(&self) -> HuffmanOrder {
        self.order
    }

    /// Get number of context trees
    pub fn tree_count(&self) -> usize {
        self.trees.len()
    }

    #[cfg(test)]
    pub(crate) fn cached_dense_tree_count(&self) -> usize {
        self.get_or_init_encode_cache().tree_codes.len()
    }

    /// Estimate compression ratio for the given data
    pub fn estimate_compression_ratio(&self, data: &[u8]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }

        let mut total_bits = 0;

        match self.order {
            HuffmanOrder::Order0 => {
                let tree = &self.trees[0];
                for &symbol in data {
                    if let Some(code) = tree.get_code(symbol) {
                        total_bits += code.len();
                    }
                }
            }
            HuffmanOrder::Order1 => {
                // First symbol
                if let Some(tree) = self.trees.first()
                    && let Some((first, rest)) = data.split_first()
                {
                    if let Some(code) = tree.get_code(*first) {
                        total_bits += code.len();
                    }

                    // Context-dependent symbols
                    let mut context = *first as u32;
                    for &symbol in rest {
                        let tree_idx = self.context_map.get(&context).copied().unwrap_or(0);
                        let tree = &self.trees[tree_idx];

                        if let Some(code) = tree.get_code(symbol) {
                            total_bits += code.len();
                        } else if let Some(code) = self.trees[0].get_code(symbol) {
                            total_bits += code.len();
                        }
                        context = symbol as u32;
                    }
                }
            }
            HuffmanOrder::Order2 => {
                if let Some(tree) = self.trees.first()
                    && let Some(([c0, c1], rest)) = data.split_first_chunk::<2>()
                {
                    if let Some(code) = tree.get_code(*c0) {
                        total_bits += code.len();
                    }
                    if let Some(code) = tree.get_code(*c1) {
                        total_bits += code.len();
                    }

                    // Context-dependent symbols
                    let mut prev2 = *c0 as u32;
                    let mut prev1 = *c1 as u32;
                    for &symbol in rest {
                        let context = (prev2 << 8) | prev1;

                        let tree_idx = self.context_map.get(&context).copied().unwrap_or(0);
                        let tree = &self.trees[tree_idx];

                        if let Some(code) = tree.get_code(symbol) {
                            total_bits += code.len();
                        } else if let Some(code) = self.trees[0].get_code(symbol) {
                            total_bits += code.len();
                        }
                        prev2 = prev1;
                        prev1 = symbol as u32;
                    }
                } else if let Some(tree) = self.trees.first() {
                    for &sym in data {
                        if let Some(code) = tree.get_code(sym) {
                            total_bits += code.len();
                        }
                    }
                }
            }
        }

        let compressed_bytes = total_bits.div_ceil(8);
        compressed_bytes as f64 / data.len() as f64
    }

    /// Serialize the encoder for storage
    pub fn serialize(&self) -> Vec<u8> {
        let mut result = Vec::new();

        // Store order
        result.push(self.order as u8);

        // Store number of trees
        let tree_count = self.trees.len() as u32;
        result.extend_from_slice(&tree_count.to_le_bytes());

        // Store context map
        let context_count = self.context_map.len() as u32;
        result.extend_from_slice(&context_count.to_le_bytes());

        for (&context, &tree_idx) in &self.context_map {
            result.extend_from_slice(&context.to_le_bytes());
            result.extend_from_slice(&(tree_idx as u32).to_le_bytes());
        }

        // Store trees
        for tree in &self.trees {
            let tree_data = tree.serialize();
            result.extend_from_slice(&(tree_data.len() as u32).to_le_bytes());
            result.extend_from_slice(&tree_data);
        }

        result
    }

    /// Deserialize an encoder from storage  
    pub fn deserialize(data: &[u8]) -> Result<Self> {
        if data.is_empty() {
            return Err(ZiporaError::invalid_data("Empty contextual Huffman data"));
        }

        let &order_byte = data
            .first()
            .ok_or_else(|| ZiporaError::invalid_data("Empty contextual Huffman data"))?;
        let order = match order_byte {
            0 => HuffmanOrder::Order0,
            1 => HuffmanOrder::Order1,
            2 => HuffmanOrder::Order2,
            _ => return Err(ZiporaError::invalid_data("Invalid Huffman order")),
        };
        let mut offset = 1;

        // Read tree count
        let count_chunk = data
            .get(offset..)
            .and_then(|s| s.first_chunk::<4>())
            .ok_or_else(|| ZiporaError::invalid_data("Truncated tree count"))?;
        let tree_count = u32::from_le_bytes(*count_chunk) as usize;
        offset += 4;

        if tree_count == 0 || tree_count > (data.len() - offset) / 6 {
            return Err(ZiporaError::invalid_data(
                "Tree count exceeds data capacity",
            ));
        }

        // Read context map
        let context_count_chunk = data
            .get(offset..)
            .and_then(|s| s.first_chunk::<4>())
            .ok_or_else(|| ZiporaError::invalid_data("Truncated context count"))?;
        let context_count = u32::from_le_bytes(*context_count_chunk) as usize;
        offset += 4;

        if context_count > (data.len() - offset) / 8 {
            return Err(ZiporaError::invalid_data(
                "Context count exceeds remaining data",
            ));
        }

        let mut context_map = HashMap::with_capacity(context_count.min(65536));
        for _ in 0..context_count {
            let ctx_chunk = data
                .get(offset..)
                .and_then(|s| s.first_chunk::<4>())
                .ok_or_else(|| ZiporaError::invalid_data("Truncated context map"))?;
            let context = u32::from_le_bytes(*ctx_chunk);

            let tree_chunk = data
                .get(offset + 4..)
                .and_then(|s| s.first_chunk::<4>())
                .ok_or_else(|| ZiporaError::invalid_data("Truncated context map"))?;
            let tree_idx = u32::from_le_bytes(*tree_chunk) as usize;
            offset += 8;
            if tree_idx >= tree_count {
                return Err(ZiporaError::invalid_data(
                    "Context map references out-of-bounds tree index",
                ));
            }
            context_map.insert(context, tree_idx);
        }

        if tree_count > (data.len() - offset) / 6 {
            return Err(ZiporaError::invalid_data(
                "Tree count exceeds remaining data",
            ));
        }

        // Read trees
        let mut trees = Vec::with_capacity(tree_count.min(MAX_DENSE_TREES));
        for _ in 0..tree_count {
            let size_chunk = data
                .get(offset..)
                .and_then(|s| s.first_chunk::<4>())
                .ok_or_else(|| ZiporaError::invalid_data("Truncated tree size"))?;
            let tree_size = u32::from_le_bytes(*size_chunk) as usize;
            offset += 4;

            let tree_data = data
                .get(offset..offset + tree_size)
                .ok_or_else(|| ZiporaError::invalid_data("Truncated tree data"))?;
            offset += tree_size;

            let tree = HuffmanTree::deserialize(tree_data)?;
            trees.push(tree);
        }

        Ok(Self {
            order,
            trees,
            context_map,
            fast_symbol_table: OnceLock::new(),
            encode_cache: OnceLock::new(),
        })
    }

    /// Encode with specified interleaving factor (Order-1 only)
    ///
    /// This splits the input data into N independent streams for parallel processing.
    /// Only works with Order-1 encoding; returns error for other orders.
    pub fn encode_with_interleaving(
        &self,
        data: &[u8],
        factor: InterleavingFactor,
    ) -> Result<Vec<u8>> {
        if self.order != HuffmanOrder::Order1 {
            return Err(ZiporaError::invalid_operation(
                "Interleaving only supported for Order-1 Huffman encoding",
            ));
        }

        if data.is_empty() {
            return Ok(Vec::new());
        }

        match factor {
            InterleavingFactor::X1 => self.encode_xn::<1>(data),
            InterleavingFactor::X2 => self.encode_xn::<2>(data),
            InterleavingFactor::X4 => self.encode_xn::<4>(data),
            InterleavingFactor::X8 => self.encode_xn::<8>(data),
        }
    }

    /// Decode with specified interleaving factor (Order-1 only)
    pub fn decode_with_interleaving(
        &self,
        data: &[u8],
        output_size: usize,
        factor: InterleavingFactor,
    ) -> Result<Vec<u8>> {
        if self.order != HuffmanOrder::Order1 {
            return Err(ZiporaError::invalid_operation(
                "Interleaving only supported for Order-1 Huffman decoding",
            ));
        }

        match factor {
            InterleavingFactor::X1 => self.decode_xn::<1>(data, output_size),
            InterleavingFactor::X2 => self.decode_xn::<2>(data, output_size),
            InterleavingFactor::X4 => self.decode_xn::<4>(data, output_size),
            InterleavingFactor::X8 => self.decode_xn::<8>(data, output_size),
        }
    }

    /// X1 variant - single stream (no interleaving)
    pub fn encode_x1(&self, data: &[u8]) -> Result<Vec<u8>> {
        self.encode_with_interleaving(data, InterleavingFactor::X1)
    }

    /// X2 variant - 2-way interleaving
    pub fn encode_x2(&self, data: &[u8]) -> Result<Vec<u8>> {
        self.encode_with_interleaving(data, InterleavingFactor::X2)
    }

    /// X4 variant - 4-way interleaving
    pub fn encode_x4(&self, data: &[u8]) -> Result<Vec<u8>> {
        self.encode_with_interleaving(data, InterleavingFactor::X4)
    }

    /// X8 variant - 8-way interleaving
    pub fn encode_x8(&self, data: &[u8]) -> Result<Vec<u8>> {
        self.encode_with_interleaving(data, InterleavingFactor::X8)
    }

    /// X1 decode variant
    pub fn decode_x1(&self, data: &[u8], output_size: usize) -> Result<Vec<u8>> {
        self.decode_with_interleaving(data, output_size, InterleavingFactor::X1)
    }

    /// X2 decode variant
    pub fn decode_x2(&self, data: &[u8], output_size: usize) -> Result<Vec<u8>> {
        self.decode_with_interleaving(data, output_size, InterleavingFactor::X2)
    }

    /// X4 decode variant
    pub fn decode_x4(&self, data: &[u8], output_size: usize) -> Result<Vec<u8>> {
        self.decode_with_interleaving(data, output_size, InterleavingFactor::X4)
    }

    /// X8 decode variant
    pub fn decode_x8(&self, data: &[u8], output_size: usize) -> Result<Vec<u8>> {
        self.decode_with_interleaving(data, output_size, InterleavingFactor::X8)
    }

    /// Generic N-way interleaved encoding
    ///
    /// Following the C++ reference implementation algorithm:
    /// 1. Split data into N CONSECUTIVE chunks (not interleaved positions!)
    /// 2. Encode symbols from each chunk in round-robin fashion
    /// 3. Use context from previous symbol in the original data
    ///
    /// NOTE: The C++ uses backward iteration + reverse writer to get forward bitstream.
    /// We use forward iteration + forward writer to achieve the same result.
    ///
    /// ## Optimization: Fast Symbol Table
    ///
    /// Uses a 257×256 array for O(1) symbol lookup instead of HashMap.
    /// The batched loop structure enables some ILP benefits from:
    /// 1. Grouping symbol lookups (prefetchable memory accesses)
    /// 2. Grouping position updates (predictable branches)
    fn encode_xn<const N: usize>(&self, data: &[u8]) -> Result<Vec<u8>> {
        debug_assert!(N > 0 && N <= 8);

        if data.is_empty() {
            return Ok(Vec::new());
        }

        // Get cached fast symbol table for O(1) lookup (built lazily, reused across calls)
        let syms = self.get_or_init_fast_symbol_table();

        let record_size = data.len();
        let mut writer = BitStreamWriter::with_capacity(record_size);

        if N == 1 {
            let mut context = 256usize;
            for &sym_byte in data {
                let symbol = sym_byte as usize;
                let code = syms[context][symbol];
                if code.bit_count == 0 {
                    return Err(ZiporaError::invalid_data(format!(
                        "Huffman code for symbol {symbol} in context {context} exceeds \
                         {} bits and cannot be interleaved",
                        HuffmanEncSymbol::MAX_BITS
                    )));
                }
                writer.write(code.bits as u64, code.bit_count as usize);
                context = symbol;
            }
            return Ok(writer.finish());
        }

        // Calculate stream boundaries (C++ lines 682-700)
        // Each stream gets a consecutive chunk of the input
        let mut stream_starts = [0usize; 8];
        let mut stream_ends = [0usize; 8];

        for n in 0..N {
            let stream_size = record_size / N + if n < record_size % N { 1 } else { 0 };
            stream_starts[n] = if n == 0 { 0 } else { stream_ends[n - 1] };
            stream_ends[n] = stream_starts[n] + stream_size;
        }

        debug_assert_eq!(stream_ends[N - 1], record_size);

        // Track context and position for each stream
        let mut contexts = [256usize; 8]; // 256 = initial context
        let mut positions = stream_starts;

        let full_rounds = record_size / N;
        for _ in 0..full_rounds {
            for n in 0..N {
                let pos = positions[n];
                let symbol = *data
                    .get(pos)
                    .ok_or_else(|| ZiporaError::out_of_bounds(pos, record_size))?
                    as usize;
                let context = contexts[n];
                let code = syms[context][symbol];
                if code.bit_count == 0 {
                    return Err(ZiporaError::invalid_data(format!(
                        "Huffman code for symbol {symbol} in context {context} exceeds \
                         {} bits and cannot be interleaved",
                        HuffmanEncSymbol::MAX_BITS
                    )));
                }
                writer.write(code.bits as u64, code.bit_count as usize);
                contexts[n] = symbol;
                positions[n] = pos + 1;
            }
        }

        for n in 0..(record_size % N) {
            let pos = positions[n];
            let symbol = *data
                .get(pos)
                .ok_or_else(|| ZiporaError::out_of_bounds(pos, record_size))?
                as usize;
            let context = contexts[n];
            let code = syms[context][symbol];
            if code.bit_count == 0 {
                return Err(ZiporaError::invalid_data(format!(
                    "Huffman code for symbol {symbol} in context {context} exceeds \
                     {} bits and cannot be interleaved",
                    HuffmanEncSymbol::MAX_BITS
                )));
            }
            writer.write(code.bits as u64, code.bit_count as usize);
            contexts[n] = symbol;
            positions[n] = pos + 1;
        }

        Ok(writer.finish())
    }

    /// Generic N-way interleaved decoding
    fn decode_xn<const N: usize>(&self, data: &[u8], output_size: usize) -> Result<Vec<u8>> {
        debug_assert!(N > 0 && N <= 8);

        if output_size == 0 {
            return Ok(Vec::new());
        }
        if data.is_empty() {
            return Err(ZiporaError::invalid_data(
                "Empty encoded data for non-zero output_size",
            ));
        }
        check_output_length(output_size, data.len())?;

        // Build decode table (block-based lookup)
        let decode_table = self.build_decode_table()?;

        let mut reader = BitStreamReader::new(data);

        // Calculate stream boundaries (following C++ algorithm)
        let mut stream_starts = [0usize; 8];
        let mut stream_ends = [0usize; 8];

        for n in 0..N {
            let stream_size = output_size / N + if n < output_size % N { 1 } else { 0 };
            stream_starts[n] = if n == 0 { 0 } else { stream_ends[n - 1] };
            stream_ends[n] = stream_starts[n] + stream_size;
        }

        // Create output buffer with correct size
        let mut output = vec![0u8; output_size];

        // Track context and position for each stream
        let mut contexts = [256u16; 8]; // 256 = initial context
        let mut stream_positions = stream_starts;

        // Decode symbols in round-robin fashion, writing to correct positions
        let mut total_decoded = 0;
        while total_decoded < output_size {
            for n in 0..N {
                if stream_positions[n] >= stream_ends[n] {
                    continue;
                }

                let pos = stream_positions[n];
                let context = contexts[n];

                // Decode one symbol from this stream
                let symbol = self.decode_one_symbol(&mut reader, context, &decode_table)?;

                // Write directly to the correct output position
                output[pos] = symbol;

                // Update context to the decoded symbol
                contexts[n] = symbol as u16;
                stream_positions[n] += 1;
                total_decoded += 1;

                if total_decoded >= output_size {
                    break;
                }
            }
        }

        Ok(output)
    }

    /// Get or initialize the cached fast symbol table
    ///
    /// The table is built lazily on first access and cached for subsequent calls.
    /// This amortizes the ~526KB allocation cost across multiple encode calls.
    fn get_or_init_fast_symbol_table(&self) -> &FastSymbolTable {
        self.fast_symbol_table
            .get_or_init(|| self.build_fast_symbol_table_inner())
    }

    /// Build fast symbol table for ILP-optimized encoding
    ///
    /// Creates a 257×256 array for O(1) lookup: table[context][symbol]
    /// - Context 0-255: previous byte value
    /// - Context 256: initial context (no previous byte)
    ///
    /// This replaces the slow HashMap<(u16, u8), HuffmanSymbol> lookup with
    /// direct array indexing, enabling better ILP when batching operations.
    fn build_fast_symbol_table_inner(&self) -> FastSymbolTable {
        // Allocate 257 * 256 * 8 = ~526KB table directly on the heap (avoiding a
        // ~526KB stack temporary in unoptimized builds).
        let mut table: FastSymbolTable = match vec![[HuffmanEncSymbol::default(); 256]; 257]
            .into_boxed_slice()
            .try_into()
        {
            Ok(t) => t,
            Err(_) => unreachable!("exactly 257 rows"),
        };

        // For each context, build codes for all symbols
        for context in 0..=256usize {
            // Get the tree for this context (falling back to tree 0 if empty)
            let raw_idx = if context == 256 {
                0 // Initial context uses Order-0 tree
            } else {
                *self.context_map.get(&(context as u32)).unwrap_or(&0)
            };
            let tree_idx = if self.trees.get(raw_idx).is_some_and(|t| t.root().is_some()) {
                raw_idx
            } else {
                0
            };

            let tree = &self.trees[tree_idx];

            // Build codes for all symbols in this tree
            for symbol in 0..=255u8 {
                if let Some(code) = tree.get_code(symbol) {
                    let bit_count = code.len();

                    // A code wider than the packed word cannot be written
                    // here. Truncating it would emit a prefix of the real
                    // code, which is no longer prefix-free against the
                    // decoder's (untruncated) tree and silently corrupts the
                    // stream. Mark it instead; `encode_xn` reports an error if
                    // such a symbol is actually encountered.
                    if bit_count == 0 || bit_count > HuffmanEncSymbol::MAX_BITS {
                        table[context][symbol as usize] = HuffmanEncSymbol::new(0, 0);
                        continue;
                    }

                    // Convert Vec<bool> to packed bits (LSB-first)
                    let mut bits = 0u32;
                    for (i, &bit) in code.iter().enumerate() {
                        if bit {
                            bits |= 1u32 << i;
                        }
                    }

                    table[context][symbol as usize] = HuffmanEncSymbol::new(bits, bit_count as u16);
                } else {
                    // Symbol not in this tree: there is no code to emit. The
                    // old implementation wrote a bogus 1-bit code, which the
                    // decoder would read as some other symbol. Use the same
                    // "unrepresentable" sentinel so `encode_xn` fails loudly.
                    table[context][symbol as usize] = HuffmanEncSymbol::new(0, 0);
                }
            }
        }

        table
    }

    /// Build decode table for fast symbol lookup
    /// Uses tree-walking to populate ALL 4096 entries for each context
    ///
    /// IMPORTANT: Mirrors the encoding logic - uses context-specific tree where available,
    /// falls back to Order-0 tree for codes not in context-specific tree
    fn build_decode_table(&self) -> Result<DecodeTable> {
        const BLOCK_BITS: usize = 12;
        let mut table: DecodeTable = HashMap::new();

        // Helper function to build table for a single tree
        let build_tree_table = |tree: &HuffmanTree| -> Vec<DecodeEntry> {
            let mut tree_table = vec![(0u64, 0u8, 0u8); 1 << BLOCK_BITS];

            // Single-symbol (Leaf root) trees leave `tree_table` with `bits_used = 0`
            // so `decode_one_symbol` delegates to `decode_one_symbol_tree`, which
            // consumes and verifies the single symbol's exact code bits.
            if let Some(root @ HuffmanNode::Internal { .. }) = tree.root() {
                for peek_value in 0..(1 << BLOCK_BITS) {
                    let mut current = root;
                    let mut bits_used = 0;
                    let mut code_bits = 0u64;

                    // Walk the tree following the bits in peek_value
                    for bit_pos in 0..BLOCK_BITS {
                        match current {
                            HuffmanNode::Leaf {
                                symbol, frequency, ..
                            } => {
                                if *frequency > 0 {
                                    tree_table[peek_value] = (code_bits, *symbol, bits_used);
                                }
                                break;
                            }
                            HuffmanNode::Internal { left, right, .. } => {
                                let bit = (peek_value >> bit_pos) & 1;
                                if bit == 1 {
                                    code_bits |= 1u64 << bit_pos;
                                    current = right;
                                } else {
                                    current = left;
                                }
                                bits_used += 1;
                            }
                        }
                    }

                    // If we ended on a leaf after using all BLOCK_BITS, record it
                    if let HuffmanNode::Leaf {
                        symbol, frequency, ..
                    } = current
                        && *frequency > 0
                        && tree_table[peek_value].2 == 0
                    {
                        tree_table[peek_value] = (code_bits, *symbol, bits_used);
                    }
                }
            }

            tree_table
        };

        for context in 0..=256u16 {
            let raw_idx = if context == 256 {
                0
            } else {
                *self.context_map.get(&(context as u32)).unwrap_or(&0)
            };
            let tree_idx = if self.trees.get(raw_idx).is_some_and(|t| t.root().is_some()) {
                raw_idx
            } else {
                0
            };

            // Build table using the tree for this context
            let context_table = build_tree_table(&self.trees[tree_idx]);
            table.insert(context, context_table);
        }

        Ok(table)
    }

    /// Decode a single symbol from the bit stream
    fn decode_one_symbol(
        &self,
        reader: &mut BitStreamReader,
        context: u16,
        decode_table: &HashMap<u16, Vec<(u64, u8, u8)>>,
    ) -> Result<u8> {
        const BLOCK_BITS: usize = 12;

        // Ensure we have enough bits for table lookup
        if reader.bit_count < BLOCK_BITS {
            reader.refill();
        }

        // If we still don't have enough bits for table lookup, use tree-based decoding
        if reader.bit_count < BLOCK_BITS {
            return self.decode_one_symbol_tree(reader, context);
        }

        let context_table = decode_table.get(&context).ok_or_else(|| {
            ZiporaError::invalid_data(format!("Context {} not found in decode table", context))
        })?;

        // Peek at BLOCK_BITS
        let peek_bits = reader.peek(BLOCK_BITS);
        let (_, symbol, bit_count) = context_table[peek_bits as usize];

        if bit_count == 0 {
            // Code is longer than BLOCK_BITS, use tree-based decoding
            return self.decode_one_symbol_tree(reader, context);
        }

        // Check if we have enough bits for the symbol found in the table
        // This handles cases where zero-padding at end of stream matches wrong code
        if reader.bit_count < bit_count as usize {
            // Not enough bits for table result, use tree-based decoding instead
            return self.decode_one_symbol_tree(reader, context);
        }

        reader.consume(bit_count as usize);
        reader.refill();

        Ok(symbol)
    }

    /// Decode a single symbol using tree-based decoding (fallback for end-of-stream)
    fn decode_one_symbol_tree(&self, reader: &mut BitStreamReader, context: u16) -> Result<u8> {
        // Get the tree for this context (falling back to tree 0 if empty)
        let raw_idx = if context == 256 {
            0
        } else {
            *self.context_map.get(&(context as u32)).unwrap_or(&0)
        };
        let tree_idx = if self.trees.get(raw_idx).is_some_and(|t| t.root().is_some()) {
            raw_idx
        } else {
            0
        };

        let tree = &self.trees[tree_idx];
        let root = tree
            .root()
            .ok_or_else(|| ZiporaError::invalid_data("Empty tree"))?;

        if let HuffmanNode::Leaf { symbol, .. } = root {
            let code = tree
                .get_code(*symbol)
                .ok_or_else(|| ZiporaError::invalid_data("Missing leaf code"))?;
            if code.is_empty() {
                return Err(ZiporaError::invalid_data(
                    "Empty code for single-symbol Huffman tree",
                ));
            }
            for &expected_bit in code {
                if reader.bit_count == 0 {
                    reader.refill();
                    if reader.bit_count == 0 {
                        return Err(ZiporaError::invalid_data("Unexpected end of stream"));
                    }
                }
                let bit = (reader.peek(1) & 1) != 0;
                reader.consume(1);
                if bit != expected_bit {
                    return Err(ZiporaError::invalid_data(
                        "Invalid bit for single-symbol Huffman tree",
                    ));
                }
            }
            return Ok(*symbol);
        }

        let mut current = root;

        loop {
            match current {
                HuffmanNode::Leaf {
                    symbol, frequency, ..
                } => {
                    if *frequency == 0 {
                        return Err(ZiporaError::invalid_data(
                            "Unassigned Huffman codeword in stream",
                        ));
                    }
                    return Ok(*symbol);
                }
                HuffmanNode::Internal { left, right, .. } => {
                    // Need at least 1 bit
                    if reader.bit_count == 0 {
                        reader.refill();
                        if reader.bit_count == 0 {
                            return Err(ZiporaError::invalid_data("Unexpected end of stream"));
                        }
                    }

                    let bit = reader.peek(1) & 1;
                    reader.consume(1);

                    current = if bit == 1 { right } else { left };
                }
            }
        }
    }
}

/// Context-aware Huffman decoder
#[derive(Debug)]
pub struct ContextualHuffmanDecoder {
    encoder: ContextualHuffmanEncoder,
    tree_luts: Vec<[FastDecEntry; CTX_LUT_SIZE]>,
    order1_ctx: [u32; 256],
    order2_ctx: Option<Box<[u16; 65536]>>,
    all_dense_valid: bool,
}

impl ContextualHuffmanDecoder {
    /// Create decoder from encoder
    pub fn new(encoder: ContextualHuffmanEncoder) -> Self {
        let dense_count = if encoder.trees.len() <= MAX_DENSE_TREES {
            encoder.trees.len()
        } else {
            encoder.trees.len().min(1)
        };
        let mut tree_luts = Vec::with_capacity(dense_count);
        for tree in encoder.trees.iter().take(dense_count) {
            let mut lut = [FastDecEntry::default(); CTX_LUT_SIZE];
            if let Some(root) = tree.root()
                && matches!(root, HuffmanNode::Internal { .. })
            {
                fill_lut_dfs(root, 0, 0, CTX_LUT_BITS, &mut lut);
            }
            tree_luts.push(lut);
        }

        let mut order1_ctx = [0u32; 256];
        if encoder.order == HuffmanOrder::Order1 {
            for (ctx, slot) in order1_ctx.iter_mut().enumerate() {
                *slot = encoder.context_map.get(&(ctx as u32)).copied().unwrap_or(0) as u32;
            }
        }

        let lut_len = tree_luts.len();
        let mut all_dense_valid =
            lut_len == encoder.trees.len() && lut_len > 0 && lut_len < (u16::MAX as usize);
        let order2_ctx = if encoder.order == HuffmanOrder::Order2 {
            let mut tbl = vec![0u16; 65536].into_boxed_slice();
            for (&ctx, &idx) in &encoder.context_map {
                if let Some(slot) = tbl.get_mut(ctx as usize) {
                    if idx < lut_len && idx < (u16::MAX as usize) {
                        *slot = idx as u16;
                    } else {
                        *slot = u16::MAX;
                        all_dense_valid = false;
                    }
                }
            }
            tbl.try_into().ok()
        } else {
            None
        };

        Self {
            encoder,
            tree_luts,
            order1_ctx,
            order2_ctx,
            all_dense_valid,
        }
    }

    #[cfg(test)]
    pub(crate) fn dense_lut_count(&self) -> usize {
        self.tree_luts.len()
    }

    /// Decode context-based Huffman data  
    pub fn decode(&self, encoded_data: &[u8], output_length: usize) -> Result<Vec<u8>> {
        if output_length == 0 {
            return Ok(Vec::new());
        }
        if encoded_data.is_empty() {
            return Err(ZiporaError::invalid_data(
                "Empty encoded data for non-zero output_length",
            ));
        }
        check_output_length(output_length, encoded_data.len())?;

        let result = match self.encoder.order {
            HuffmanOrder::Order0 => {
                let tree = &self.encoder.trees[0];
                self.decode_order0(encoded_data, tree, output_length)?
            }
            HuffmanOrder::Order1 => self.decode_order1(encoded_data, output_length)?,
            HuffmanOrder::Order2 => self.decode_order2(encoded_data, output_length)?,
        };

        if result.len() != output_length {
            return Err(ZiporaError::invalid_data(format!(
                "Decoded length {} != expected {}",
                result.len(),
                output_length
            )));
        }

        Ok(result)
    }

    /// Decode data produced by `encode_with_interleaving`.
    ///
    /// [`Self::decode`] walks the tree bit by bit over one continuous stream.
    /// It cannot read a stream that was split into N interleaved substreams,
    /// and even at x1 it is a different code path from the block decode table
    /// used by `decode_xn`. Anything encoded with an interleaving factor must
    /// be decoded with the same factor.
    pub fn decode_with_interleaving(
        &self,
        data: &[u8],
        output_size: usize,
        factor: InterleavingFactor,
    ) -> Result<Vec<u8>> {
        self.encoder
            .decode_with_interleaving(data, output_size, factor)
    }

    #[inline(always)]
    fn refill_bit_buf(
        encoded_data: &[u8],
        byte_idx: &mut usize,
        bit_buf: &mut u64,
        bits_in_buf: &mut u32,
    ) {
        if let Some(chunk) = encoded_data
            .get(*byte_idx..*byte_idx + 4)
            .and_then(|s| s.first_chunk::<4>())
        {
            *bit_buf |= (u32::from_le_bytes(*chunk) as u64) << *bits_in_buf;
            *bits_in_buf += 32;
            *byte_idx += 4;
        } else {
            while *bits_in_buf <= 56 {
                if let Some(&b) = encoded_data.get(*byte_idx) {
                    *bit_buf |= (b as u64) << *bits_in_buf;
                    *bits_in_buf += 8;
                    *byte_idx += 1;
                } else {
                    break;
                }
            }
        }
    }

    /// Decode Order-0 (classic Huffman)
    fn decode_order0(
        &self,
        encoded_data: &[u8],
        tree: &HuffmanTree,
        output_length: usize,
    ) -> Result<Vec<u8>> {
        let root = tree
            .root()
            .ok_or_else(|| ZiporaError::invalid_data("Empty tree"))?;
        if matches!(root, HuffmanNode::Leaf { .. }) {
            let mut result = Vec::with_capacity(output_length);
            let mut bit_buf: u64 = 0;
            let mut bits_in_buf: u32 = 0;
            let mut byte_idx: usize = 0;
            for _ in 0..output_length {
                let sym = self.decode_symbol_slow(
                    encoded_data,
                    &mut byte_idx,
                    &mut bit_buf,
                    &mut bits_in_buf,
                    tree,
                )?;
                result.push(sym);
            }
            return Ok(result);
        }

        let lut = &self.tree_luts[0];
        let mut result = Vec::with_capacity(output_length);
        let mut bit_buf: u64 = 0;
        let mut bits_in_buf: u32 = 0;
        let mut byte_idx: usize = 0;

        while result.len() < output_length {
            if bits_in_buf <= 32 {
                Self::refill_bit_buf(encoded_data, &mut byte_idx, &mut bit_buf, &mut bits_in_buf);
            }

            let entry = lut[(bit_buf & CTX_LUT_MASK) as usize];
            let len = entry.bit_len as u32;
            if len > 0 && bits_in_buf >= len {
                result.push(entry.symbol);
                bit_buf >>= len;
                bits_in_buf -= len;
                continue;
            }

            if let Ok(sym) = self.decode_symbol_slow(
                encoded_data,
                &mut byte_idx,
                &mut bit_buf,
                &mut bits_in_buf,
                tree,
            ) {
                result.push(sym);
            } else {
                break;
            }
        }

        Ok(result)
    }

    /// Decode Order-1 (context-based)
    fn decode_order1(&self, encoded_data: &[u8], output_length: usize) -> Result<Vec<u8>> {
        if self.encoder.trees.is_empty() {
            return Ok(Vec::new());
        }

        let mut result = Vec::with_capacity(output_length);
        let mut bit_buf: u64 = 0;
        let mut bits_in_buf: u32 = 0;
        let mut byte_idx: usize = 0;

        Self::refill_bit_buf(encoded_data, &mut byte_idx, &mut bit_buf, &mut bits_in_buf);

        // Decode first symbol with Order-0 tree
        let first_entry = self.tree_luts[0][(bit_buf & CTX_LUT_MASK) as usize];
        let first_len = first_entry.bit_len as u32;
        let mut prev_sym = if first_len > 0 && bits_in_buf >= first_len {
            bit_buf >>= first_len;
            bits_in_buf -= first_len;
            first_entry.symbol
        } else if let Ok(sym) = self.decode_symbol_slow(
            encoded_data,
            &mut byte_idx,
            &mut bit_buf,
            &mut bits_in_buf,
            &self.encoder.trees[0],
        ) {
            sym
        } else {
            return Ok(result);
        };
        result.push(prev_sym);

        // Decode remaining symbols with Order-1 context
        while result.len() < output_length {
            if bits_in_buf <= 32 {
                Self::refill_bit_buf(encoded_data, &mut byte_idx, &mut bit_buf, &mut bits_in_buf);
            }

            let tree_idx = self.order1_ctx[prev_sym as usize] as usize;
            if let Some(lut) = self.tree_luts.get(tree_idx) {
                let entry = lut[(bit_buf & CTX_LUT_MASK) as usize];
                let len = entry.bit_len as u32;
                if len > 0 && bits_in_buf >= len {
                    prev_sym = entry.symbol;
                    result.push(prev_sym);
                    bit_buf >>= len;
                    bits_in_buf -= len;
                    continue;
                }
            }

            if bits_in_buf == 0 && byte_idx >= encoded_data.len() {
                break;
            }

            let tree = match self.encoder.trees.get(tree_idx) {
                Some(t) if t.root().is_some() => t,
                _ => &self.encoder.trees[0],
            };
            if let Ok(symbol) = self.decode_symbol_slow(
                encoded_data,
                &mut byte_idx,
                &mut bit_buf,
                &mut bits_in_buf,
                tree,
            ) {
                prev_sym = symbol;
                result.push(symbol);
            } else {
                break;
            }
        }

        Ok(result)
    }

    /// Decode Order-2 (2-symbol context)
    fn decode_order2(&self, encoded_data: &[u8], output_length: usize) -> Result<Vec<u8>> {
        if self.encoder.trees.is_empty() {
            return Ok(Vec::new());
        }

        let mut result = Vec::with_capacity(output_length);
        let mut bit_buf: u64 = 0;
        let mut bits_in_buf: u32 = 0;
        let mut byte_idx: usize = 0;

        // Decode first two symbols with Order-0 tree
        for _ in 0..2.min(output_length) {
            if bits_in_buf <= 32 {
                Self::refill_bit_buf(encoded_data, &mut byte_idx, &mut bit_buf, &mut bits_in_buf);
            }
            let entry = self.tree_luts[0][(bit_buf & CTX_LUT_MASK) as usize];
            let len = entry.bit_len as u32;
            if len > 0 && bits_in_buf >= len {
                result.push(entry.symbol);
                bit_buf >>= len;
                bits_in_buf -= len;
            } else if let Ok(symbol) = self.decode_symbol_slow(
                encoded_data,
                &mut byte_idx,
                &mut bit_buf,
                &mut bits_in_buf,
                &self.encoder.trees[0],
            ) {
                result.push(symbol);
            } else {
                return Ok(result);
            }
        }

        if result.len() < 2 {
            return Ok(result);
        }

        let order2_ctx = self.order2_ctx.as_deref().unwrap_or(&[0u16; 65536]);
        let mut prev2 = result[0] as usize;
        let mut prev1 = result[1] as usize;

        if self.all_dense_valid {
            let luts_ptr = self.tree_luts.as_ptr();
            // Pre-size `result` to avoid per-byte Vec capacity checks inside the serial context loop.
            result.resize(output_length, 0);
            let mut out_idx = 2usize;
            while out_idx < output_length {
                if bits_in_buf <= 32 {
                    Self::refill_bit_buf(
                        encoded_data,
                        &mut byte_idx,
                        &mut bit_buf,
                        &mut bits_in_buf,
                    );
                }

                let context = (prev2 << 8) | prev1;
                let tree_idx = order2_ctx[context] as usize;
                // SAFETY: `self.all_dense_valid` holds iff `tree_luts.len() == encoder.trees.len()`
                // and every entry written into `order2_ctx` was verified `< self.tree_luts.len()`.
                let lut = unsafe { &*luts_ptr.add(tree_idx) };
                let entry = lut[(bit_buf & CTX_LUT_MASK) as usize];
                let len = entry.bit_len as u32;
                if len > 0 && bits_in_buf >= len {
                    let sym = entry.symbol;
                    // SAFETY: `out_idx < output_length == result.len()`.
                    unsafe { *result.get_unchecked_mut(out_idx) = sym };
                    out_idx += 1;
                    prev2 = prev1;
                    prev1 = sym as usize;
                    bit_buf >>= len;
                    bits_in_buf -= len;
                    continue;
                }

                if bits_in_buf == 0 && byte_idx >= encoded_data.len() {
                    break;
                }

                let tree = if self.encoder.trees[tree_idx].root().is_some() {
                    &self.encoder.trees[tree_idx]
                } else {
                    &self.encoder.trees[0]
                };
                if let Ok(symbol) = self.decode_symbol_slow(
                    encoded_data,
                    &mut byte_idx,
                    &mut bit_buf,
                    &mut bits_in_buf,
                    tree,
                ) {
                    // SAFETY: `out_idx < output_length == result.len()`.
                    unsafe { *result.get_unchecked_mut(out_idx) = symbol };
                    out_idx += 1;
                    prev2 = prev1;
                    prev1 = symbol as usize;
                } else {
                    break;
                }
            }
            result.truncate(out_idx);
            return Ok(result);
        }

        // Decode remaining symbols with 2-symbol context (sparse/deserialized fallback)
        while result.len() < output_length {
            if bits_in_buf <= 32 {
                Self::refill_bit_buf(encoded_data, &mut byte_idx, &mut bit_buf, &mut bits_in_buf);
            }

            let context = (prev2 << 8) | prev1;
            let tree_idx = order2_ctx[context] as usize;
            if let Some(lut) = self.tree_luts.get(tree_idx) {
                let entry = lut[(bit_buf & CTX_LUT_MASK) as usize];
                let len = entry.bit_len as u32;
                if len > 0 && bits_in_buf >= len {
                    let sym = entry.symbol;
                    result.push(sym);
                    prev2 = prev1;
                    prev1 = sym as usize;
                    bit_buf >>= len;
                    bits_in_buf -= len;
                    continue;
                }
            }

            if bits_in_buf == 0 && byte_idx >= encoded_data.len() {
                break;
            }

            let real_tree_idx = if tree_idx < (u16::MAX as usize) {
                tree_idx
            } else {
                self.encoder
                    .context_map
                    .get(&(context as u32))
                    .copied()
                    .unwrap_or(0)
            };
            let tree = match self.encoder.trees.get(real_tree_idx) {
                Some(t) if t.root().is_some() => t,
                _ => &self.encoder.trees[0],
            };
            if let Ok(symbol) = self.decode_symbol_slow(
                encoded_data,
                &mut byte_idx,
                &mut bit_buf,
                &mut bits_in_buf,
                tree,
            ) {
                result.push(symbol);
                prev2 = prev1;
                prev1 = symbol as usize;
            } else {
                break;
            }
        }

        Ok(result)
    }

    /// Fallback bit-by-bit tree walk for codes longer than `CTX_LUT_BITS` or end-of-stream tail
    fn decode_symbol_slow(
        &self,
        encoded_data: &[u8],
        byte_idx: &mut usize,
        bit_buf: &mut u64,
        bits_in_buf: &mut u32,
        tree: &HuffmanTree,
    ) -> Result<u8> {
        let root = tree
            .root()
            .ok_or_else(|| ZiporaError::invalid_data("Empty tree"))?;
        if let HuffmanNode::Leaf { symbol, .. } = root {
            let code = tree
                .get_code(*symbol)
                .ok_or_else(|| ZiporaError::invalid_data("Missing leaf code"))?;
            if code.is_empty() {
                return Err(ZiporaError::invalid_data(
                    "Empty code for single-symbol Huffman tree",
                ));
            }
            for &expected_bit in code {
                if *bits_in_buf == 0 {
                    if let Some(&b) = encoded_data.get(*byte_idx) {
                        *bit_buf = b as u64;
                        *bits_in_buf = 8;
                        *byte_idx += 1;
                    } else {
                        return Err(ZiporaError::invalid_data("Incomplete symbol"));
                    }
                }
                let bit = (*bit_buf & 1) != 0;
                *bit_buf >>= 1;
                *bits_in_buf -= 1;
                if bit != expected_bit {
                    return Err(ZiporaError::invalid_data(
                        "Invalid bit for single-symbol Huffman tree",
                    ));
                }
            }
            return Ok(*symbol);
        }
        let mut current_node = root;

        loop {
            match current_node {
                HuffmanNode::Leaf {
                    symbol, frequency, ..
                } => {
                    if *frequency == 0 {
                        return Err(ZiporaError::invalid_data(
                            "Unassigned Huffman codeword in stream",
                        ));
                    }
                    return Ok(*symbol);
                }
                HuffmanNode::Internal { left, right, .. } => {
                    if *bits_in_buf == 0 {
                        if let Some(&b) = encoded_data.get(*byte_idx) {
                            *bit_buf = b as u64;
                            *bits_in_buf = 8;
                            *byte_idx += 1;
                        } else {
                            return Err(ZiporaError::invalid_data("Incomplete symbol"));
                        }
                    }
                    let bit = (*bit_buf & 1) != 0;
                    *bit_buf >>= 1;
                    *bits_in_buf -= 1;
                    current_node = if bit { right } else { left };
                }
            }
        }
    }
}
