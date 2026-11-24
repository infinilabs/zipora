//! Finite State Entropy (FSE) compression with ZSTD optimizations
//!
//! This module provides an advanced FSE implementation incorporating optimizations
//! from ZSTD, including hardware acceleration, parallel processing, and advanced
//! entropy normalization techniques.

use crate::entropy::{EntropyStats, bit_ops::BitOps};
use crate::error::{Result, ZiporaError};
use crate::system::get_cpu_features;
use std::sync::OnceLock;

/// Stream-mode magic byte: single-frame FSE stream (plan.md 7.4).
/// Every top-level FSE stream starts with one of these mode bytes so the
/// decoder never has to sniff/guess the layout (the old heuristic misrouted
/// single streams whose size field looked like a plausible block count).
const FSE_MODE_SINGLE: u8 = 0xF5;
/// Stream-mode magic byte: parallel multi-block FSE stream.
const FSE_MODE_PARALLEL: u8 = 0xF6;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Hardware capabilities for FSE optimization
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct HardwareCapabilities {
    /// BMI2 support for PDEP/PEXT operations
    pub bmi2: bool,
    /// AVX2 support for vectorized operations
    pub avx2: bool,
    /// Hardware prefetch support
    pub prefetch: bool,
    /// POPCNT instruction support
    pub popcnt: bool,
}

impl Default for HardwareCapabilities {
    fn default() -> Self {
        let features = get_cpu_features();
        Self {
            bmi2: features.has_bmi2,
            avx2: features.has_avx2,
            prefetch: true, // Assume available on x86_64
            popcnt: features.has_popcnt,
        }
    }
}

/// Fast division helper for FSE operations
#[derive(Debug, Clone, Copy)]
pub struct FastDivision {
    divisor: u32,
    multiplier: u64,
    shift: u8,
}

impl FastDivision {
    /// Create new fast division instance
    pub fn new(divisor: u32) -> Self {
        if divisor == 0 {
            return Self {
                divisor: 1,
                multiplier: 0,
                shift: 0,
            };
        }

        let shift = (32 - divisor.leading_zeros()) as u8;
        // u128: for divisor >= 2^31, shift == 32 and `1u64 << 64` would
        // overflow (reachable from a crafted stream header's raw frequency
        // sum — fuzz_fse_decompress finding). The result still fits u64:
        // ceil(2^(32+shift) / divisor) <= 2^33 for divisor >= 2^31.
        let multiplier = ((1u128 << (32 + shift)).div_ceil(divisor as u128)) as u64;

        Self {
            divisor,
            multiplier,
            shift,
        }
    }

    /// Fast division using reciprocal multiplication
    #[inline(always)]
    pub fn divide(&self, dividend: u32) -> u32 {
        if self.divisor <= 1 {
            return dividend;
        }
        // u128: multiplier is in (2^32, 2^33] for every divisor >= 2, so the
        // u64 product overflows once dividend >= ~2^31 (wrong quotient in
        // release, panic in debug). Both operands fit in u64, so this is a
        // single 64x64->128 multiply on x86-64.
        ((dividend as u128 * self.multiplier as u128) >> (32 + self.shift)) as u32
    }

    /// Fast modulo operation
    #[inline(always)]
    pub fn modulo(&self, dividend: u32) -> u32 {
        dividend - self.divide(dividend) * self.divisor
    }
}

/// Advanced entropy normalization
#[derive(Debug, Clone)]
pub struct EntropyNormalizer {
    entropy_threshold: f64,
    adaptive_scaling: bool,
}

impl Default for EntropyNormalizer {
    fn default() -> Self {
        Self::new()
    }
}

impl EntropyNormalizer {
    pub fn new() -> Self {
        Self {
            entropy_threshold: 1.0,
            adaptive_scaling: true,
        }
    }

    /// Calculate entropy of frequency distribution
    pub fn calculate_entropy(&self, frequencies: &[u32]) -> f64 {
        let total = frequencies.iter().sum::<u32>() as f64;
        if total == 0.0 {
            return 0.0;
        }

        frequencies
            .iter()
            .filter(|&&f| f > 0)
            .map(|&f| {
                let p = f as f64 / total;
                -p * p.log2()
            })
            .sum()
    }

    /// Normalize frequencies with entropy preservation
    pub fn normalize_frequencies_entropy_preserving(
        &self,
        frequencies: &[u32],
        target_total: u32,
    ) -> Result<Vec<u32>> {
        let total_freq = frequencies.iter().sum::<u32>() as f64;
        if total_freq == 0.0 {
            return Err(ZiporaError::invalid_data("No frequencies to normalize"));
        }

        let entropy = self.calculate_entropy(frequencies);
        let mut normalized = vec![0u32; frequencies.len()];
        let mut remaining = target_total;

        // First pass: allocate based on entropy contribution
        if self.adaptive_scaling && entropy > self.entropy_threshold {
            for (i, &freq) in frequencies.iter().enumerate() {
                if freq > 0 {
                    let probability = freq as f64 / total_freq;
                    let entropy_weight = -probability * probability.log2();
                    let allocation = if entropy > 0.0 {
                        ((entropy_weight * target_total as f64) / entropy).round() as u32
                    } else {
                        ((freq as f64 * target_total as f64) / total_freq).round() as u32
                    };

                    normalized[i] = allocation.max(1).min(remaining);
                    remaining = remaining.saturating_sub(normalized[i]);
                }
            }
        } else {
            // Simple proportional allocation
            for (i, &freq) in frequencies.iter().enumerate() {
                if freq > 0 {
                    let allocation =
                        ((freq as f64 * target_total as f64) / total_freq).round() as u32;
                    normalized[i] = allocation.max(1).min(remaining);
                    remaining = remaining.saturating_sub(normalized[i]);
                }
            }
        }

        // Distribute remaining frequency to most frequent symbols
        while remaining > 0 {
            let mut max_original_freq = 0;
            let mut max_idx = 0;

            for (i, &original_freq) in frequencies.iter().enumerate() {
                if original_freq > max_original_freq && normalized[i] < target_total / 4 {
                    max_original_freq = original_freq;
                    max_idx = i;
                }
            }

            if max_original_freq == 0 {
                break; // No more symbols to allocate to
            }

            normalized[max_idx] += 1;
            remaining -= 1;
        }

        Ok(normalized)
    }
}

/// FSE configuration with ZSTD optimizations
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FseConfig {
    /// Maximum symbol value for FSE tables (typically 255 for bytes)
    pub max_symbol: u32,

    /// Table log size (power of 2) - determines table size = 2^table_log
    pub table_log: u8,

    /// Enable adaptive mode for dynamic frequency adjustment
    pub adaptive: bool,

    /// Minimum symbol frequency threshold for inclusion in tables
    pub min_frequency: u32,

    /// Maximum compression table size in bytes
    pub max_table_size: usize,

    /// Enable fast decompression mode (may reduce compression ratio)
    pub fast_decode: bool,

    /// Dictionary size for improved compression on similar data
    pub dict_size: usize,

    /// Compression level (1-22, where higher = better compression but slower)
    pub compression_level: i32,

    /// Hardware acceleration configuration
    pub hardware: HardwareCapabilities,

    /// Enable parallel block processing for large data
    pub parallel_blocks: Option<usize>,

    /// Enable entropy-preserving normalization
    pub entropy_optimization: bool,

    /// Block size for parallel processing (bytes)
    pub block_size: usize,

    /// Enable advanced state management
    pub advanced_states: bool,

    /// Upper bound on the size of a single uncompressed payload, in bytes.
    ///
    /// This is a safety limit, not a tuning parameter. The stream header
    /// stores the original size as an untrusted `u32`, and the decoder has no
    /// way to derive an upper bound for it from the payload: a symbol whose
    /// normalized frequency rounds to the whole table costs zero bytes, so a
    /// 26-byte stream can legitimately describe gigabytes of output. Without
    /// a cap, a hostile header claiming `u32::MAX` makes the decoder allocate
    /// 4 GiB and spin for tens of seconds before returning garbage.
    ///
    /// The same limit is enforced on the compression side so that anything
    /// this encoder produces can be decoded by a decoder using the same
    /// configuration, and so that the `u32` size field can never silently
    /// truncate.
    #[cfg_attr(feature = "serde", serde(default = "default_max_uncompressed_size"))]
    pub max_uncompressed_size: usize,
}

/// Default value of [`FseConfig::max_uncompressed_size`]: 1 GiB.
#[inline]
fn default_max_uncompressed_size() -> usize {
    1024 * 1024 * 1024
}

impl Default for FseConfig {
    fn default() -> Self {
        Self {
            max_symbol: 255,
            table_log: 12, // 4KB table size (2^12)
            adaptive: true,
            min_frequency: 1,
            max_table_size: 64 * 1024, // 64KB max
            fast_decode: false,
            dict_size: 0,         // No dictionary by default
            compression_level: 3, // Balanced speed/ratio
            hardware: HardwareCapabilities::default(),
            parallel_blocks: None, // Auto-detect based on data size
            entropy_optimization: true,
            block_size: 64 * 1024, // 64KB blocks
            advanced_states: false,
            max_uncompressed_size: default_max_uncompressed_size(),
        }
    }
}

impl FseConfig {
    /// Configuration optimized for fast compression
    pub fn fast_compression() -> Self {
        Self {
            table_log: 10, // Smaller tables = faster
            compression_level: 1,
            fast_decode: true,
            max_table_size: 4 * 1024,    // 4KB max
            entropy_optimization: false, // Skip complex optimizations
            advanced_states: false,
            ..Default::default()
        }
    }

    /// Configuration optimized for high compression ratio
    pub fn high_compression() -> Self {
        Self {
            table_log: 15, // Larger tables = better compression
            compression_level: 19,
            adaptive: true,
            max_table_size: 256 * 1024, // 256KB max
            dict_size: 32 * 1024,       // 32KB dictionary
            entropy_optimization: true,
            advanced_states: true,
            parallel_blocks: Some(4), // Use parallel processing
            block_size: 128 * 1024,   // Larger blocks for better compression
            ..Default::default()
        }
    }

    /// Configuration optimized for real-time compression
    pub fn realtime() -> Self {
        Self {
            table_log: 8, // Very small tables
            compression_level: 1,
            adaptive: false, // No adaptation overhead
            fast_decode: true,
            max_table_size: 1024, // 1KB max
            entropy_optimization: false,
            advanced_states: false,
            parallel_blocks: None, // Single-threaded for predictable latency
            block_size: 8 * 1024,  // Small blocks for low latency
            ..Default::default()
        }
    }

    /// Configuration optimized for balanced performance
    pub fn balanced() -> Self {
        Self::default()
    }

    /// Validate configuration parameters
    pub fn validate(&self) -> Result<()> {
        if self.table_log < 5 || self.table_log > 15 {
            return Err(ZiporaError::invalid_parameter(format!(
                "Table log must be 5-15, got {}",
                self.table_log
            )));
        }

        if self.max_symbol > 65535 {
            return Err(ZiporaError::invalid_parameter(format!(
                "Max symbol too large: {}",
                self.max_symbol
            )));
        }

        if self.compression_level < 1 || self.compression_level > 22 {
            return Err(ZiporaError::invalid_parameter(format!(
                "Compression level must be 1-22, got {}",
                self.compression_level
            )));
        }

        let table_size = 1usize << self.table_log;
        if table_size > self.max_table_size {
            return Err(ZiporaError::invalid_parameter(format!(
                "Table size {} exceeds max {}",
                table_size, self.max_table_size
            )));
        }

        // The stream header stores the original size in a u32, so a limit
        // beyond that range could never be honoured on the decode side.
        if self.max_uncompressed_size == 0 || self.max_uncompressed_size > u32::MAX as usize {
            return Err(ZiporaError::invalid_parameter(format!(
                "Max uncompressed size must be 1..={}, got {}",
                u32::MAX,
                self.max_uncompressed_size
            )));
        }

        Ok(())
    }
}

/// FSE encoding symbol (based on advanced rANS approach)
#[derive(Debug, Clone, Copy, Default)]
pub struct FseEncSymbol {
    pub rcp_freq: u64,  // Fixed-point reciprocal frequency
    pub freq: u16,      // Symbol frequency
    pub bias: u16,      // Bias
    pub cmpl_freq: u16, // Complement of frequency: (1 << scale_bits) - freq
    pub rcp_shift: u8,  // Reciprocal shift
}

/// FSE decoding symbol (based on advanced rANS approach)
#[derive(Debug, Clone, Copy, Default)]
pub struct FseDecSymbol {
    pub start: u16, // Start of range
    pub freq: u16,  // Symbol frequency
}

/// Cache-friendly FSE table optimized for performance
#[repr(align(64))] // Cache line alignment
#[derive(Debug, Clone)]
pub struct FseTable {
    /// State transition table (direct indexing by state)
    pub states: Box<[u8]>,

    /// Number of bits for each state transition
    pub nb_bits_table: Box<[u8]>,

    /// Base new state for each symbol
    pub new_state_base: Box<[u16; 256]>,

    /// State deltas for precise calculation
    pub state_deltas: Box<[u16]>,

    /// Encoding symbols (advanced style)
    pub enc_symbols: [FseEncSymbol; 256],

    /// Decoding symbols (advanced style)
    pub dec_symbols: [FseDecSymbol; 256],

    /// Alias table for fast decoding
    pub alias_table: Box<[u8]>,

    /// Fast division helper for frequency operations
    pub fast_div: FastDivision,

    /// Table log size
    pub table_log: u8,

    /// Maximum symbol value
    pub max_symbol: u8,

    /// Symbol frequencies
    pub frequencies: [u32; 256],

    /// Hardware capabilities for this table
    pub hardware: HardwareCapabilities,
}

impl FseTable {
    /// Create a new optimized FSE table from symbol frequencies
    pub fn new(frequencies: &[u32; 256], config: &FseConfig) -> Result<Self> {
        config.validate()?;

        // Find maximum used symbol (may legitimately be 0 for all-zero-byte data)
        let max_symbol = match frequencies.iter().rposition(|&freq| freq > 0) {
            Some(symbol) => symbol as u8,
            None => {
                return Err(ZiporaError::invalid_data(
                    "No symbols found in frequency table",
                ));
            }
        };

        // Use fixed TF_SHIFT constant for optimal performance, regardless of table_log
        const TF_SHIFT: u8 = 12;
        let table_size = 1usize << TF_SHIFT; // Always use TF_SHIFT for table size
        let total_freq: u64 = frequencies.iter().map(|&f| f as u64).sum();

        if total_freq == 0 {
            return Err(ZiporaError::invalid_data("Total frequency is zero"));
        }

        // Exact normalization: every present symbol gets freq >= 1 and the sum
        // is exactly `table_size`. This is required for the rANS state math
        // (cmpl_freq = table_size - freq) and a fully populated alias table;
        // it is also deterministic so encoder and decoder always agree.
        let normalized_freqs = Self::normalize_frequencies_exact(frequencies, table_size as u32)?;

        // Initialize cache-friendly arrays
        let states = vec![0u8; table_size].into_boxed_slice();
        let nb_bits_table = vec![0u8; table_size].into_boxed_slice();
        let new_state_base = Box::new([0u16; 256]);
        let state_deltas = vec![0u16; table_size].into_boxed_slice();

        // Build FSE tables using advanced approach
        let mut enc_symbols = [FseEncSymbol::default(); 256];
        let mut dec_symbols = [FseDecSymbol::default(); 256];
        let mut alias_table = vec![0u8; table_size].into_boxed_slice();

        let mut position = 0u32;
        for symbol in 0..=max_symbol as usize {
            let freq = normalized_freqs[symbol];
            if freq == 0 {
                continue;
            }

            // Initialize encoding symbol (based on Rans64EncSymbolInit)
            Self::init_enc_symbol(&mut enc_symbols[symbol], position, freq, TF_SHIFT);

            // Initialize decoding symbol
            dec_symbols[symbol] = FseDecSymbol {
                start: position as u16,
                freq: freq as u16,
            };

            // Fill alias table (like memset(&ari[x], j, F) in reference).
            // normalize_frequencies_exact guarantees position + freq <= table_size.
            let pos = position as usize;
            alias_table[pos..pos + freq as usize].fill(symbol as u8);

            position += freq;
        }
        debug_assert_eq!(position as usize, table_size);

        // Note: states and nb_bits_table are now used for compatibility but main logic uses enc/dec_symbols

        // Create fast division helper
        let fast_div = FastDivision::new(u32::try_from(total_freq).unwrap_or(u32::MAX));

        Ok(Self {
            states,
            nb_bits_table,
            new_state_base,
            state_deltas,
            enc_symbols,
            dec_symbols,
            alias_table,
            fast_div,
            table_log: TF_SHIFT,
            max_symbol,
            // Store the NORMALIZED frequencies: these are what the enc/dec
            // symbol tables are built from, and what gets serialized into the
            // stream header, so any decoder rebuilds the exact same table
            // regardless of its own configuration.
            frequencies: normalized_freqs,
            hardware: config.hardware,
        })
    }

    /// Create an encoder-only FSE table without allocating unused decoder buffers
    /// (`states`, `nb_bits_table`, `state_deltas`, `alias_table`, `dec_symbols`).
    pub(crate) fn new_for_encoder(
        frequencies: &[u32; 256],
        total_freq: u64,
        config: &FseConfig,
    ) -> Result<Self> {
        let mut table = Self {
            states: Box::default(),
            nb_bits_table: Box::default(),
            new_state_base: Box::new([0u16; 256]),
            state_deltas: Box::default(),
            enc_symbols: [FseEncSymbol::default(); 256],
            dec_symbols: [FseDecSymbol::default(); 256],
            alias_table: Box::default(),
            fast_div: FastDivision::new(1),
            table_log: 12,
            max_symbol: 0,
            frequencies: [0u32; 256],
            hardware: config.hardware,
        };
        table.refill_for_encoder(frequencies, total_freq, config)?;
        Ok(table)
    }

    /// Refill encoder-only tables (`enc_symbols`, `frequencies`, `max_symbol`) in place
    /// without reallocating or touching unused decoder-only scratch buffers.
    pub(crate) fn refill_for_encoder(
        &mut self,
        frequencies: &[u32; 256],
        total_freq: u64,
        config: &FseConfig,
    ) -> Result<()> {
        config.validate()?;

        if total_freq == 0 {
            return Err(ZiporaError::invalid_data(
                "No symbols found in frequency table",
            ));
        }
        let max_symbol = match frequencies.iter().rposition(|&freq| freq > 0) {
            Some(symbol) => symbol as u8,
            None => {
                return Err(ZiporaError::invalid_data(
                    "No symbols found in frequency table",
                ));
            }
        };

        const TF_SHIFT: u8 = 12;
        let table_size = 1usize << TF_SHIFT;
        debug_assert_eq!(
            frequencies.iter().map(|&f| f as u64).sum::<u64>(),
            total_freq
        );

        let normalized_freqs = Self::normalize_frequencies_exact_with_total(
            frequencies,
            table_size as u32,
            total_freq,
        )?;

        self.enc_symbols.fill(FseEncSymbol::default());
        let mut position = 0u32;
        for symbol in 0..=max_symbol as usize {
            let freq = normalized_freqs[symbol];
            if freq == 0 {
                continue;
            }
            Self::init_enc_symbol(&mut self.enc_symbols[symbol], position, freq, TF_SHIFT);
            position += freq;
        }
        debug_assert_eq!(position as usize, table_size);

        self.table_log = TF_SHIFT;
        self.max_symbol = max_symbol;
        self.frequencies = normalized_freqs;
        self.hardware = config.hardware;
        Ok(())
    }

    /// Exact frequency normalization for the rANS state tables.
    ///
    /// Guarantees (required for lossless coding):
    /// - every symbol with a non-zero input frequency gets a normalized
    ///   frequency of at least 1 (so it can always be encoded),
    /// - the normalized frequencies sum to exactly `table_size`,
    /// - the result is fully deterministic, so encoder and decoder derive
    ///   identical tables from the same input frequencies. In particular,
    ///   feeding an already-normalized distribution back through this
    ///   function is the identity, which lets the decoder rebuild the table
    ///   from the normalized frequencies stored in the stream header.
    fn normalize_frequencies_exact(
        frequencies: &[u32; 256],
        table_size: u32,
    ) -> Result<[u32; 256]> {
        let total: u64 = frequencies.iter().map(|&f| f as u64).sum();
        Self::normalize_frequencies_exact_with_total(frequencies, table_size, total)
    }

    fn normalize_frequencies_exact_with_total(
        frequencies: &[u32; 256],
        table_size: u32,
        total: u64,
    ) -> Result<[u32; 256]> {
        if total == 0 {
            return Err(ZiporaError::invalid_data("No frequencies to normalize"));
        }

        let symbol_count = frequencies.iter().filter(|&&f| f > 0).count() as u32;
        if symbol_count > table_size {
            return Err(ZiporaError::invalid_data(format!(
                "{} distinct symbols exceed table size {}",
                symbol_count, table_size
            )));
        }

        // Proportional floor allocation, with a minimum of 1 per present symbol.
        let mut normalized = [0u32; 256];
        let mut assigned: u64 = 0;
        let ts = table_size as u64;
        if total.is_power_of_two() {
            let shift = total.trailing_zeros();
            for (i, &freq) in frequencies.iter().enumerate() {
                if freq > 0 {
                    let scaled = ((freq as u64 * ts) >> shift) as u32;
                    normalized[i] = scaled.max(1);
                    assigned += normalized[i] as u64;
                }
            }
        } else {
            for (i, &freq) in frequencies.iter().enumerate() {
                if freq > 0 {
                    let scaled = ((freq as u64 * ts) / total) as u32;
                    normalized[i] = scaled.max(1);
                    assigned += normalized[i] as u64;
                }
            }
        }

        // Fix up rounding so the total is exactly table_size.
        if assigned > table_size as u64 {
            // The minimum-of-1 bumps overshot: repeatedly shrink the currently
            // largest normalized frequency (never below 1). Terminates because
            // assigned > table_size >= symbol_count implies some freq > 1.
            let mut excess = assigned - table_size as u64;
            while excess > 0 {
                let mut max_idx = 0;
                let mut max_val = 0u32;
                for (i, &f) in normalized.iter().enumerate() {
                    if f > max_val {
                        max_val = f;
                        max_idx = i;
                    }
                }
                let take = excess.min((max_val - 1) as u64) as u32;
                debug_assert!(take > 0);
                normalized[max_idx] -= take;
                excess -= take as u64;
            }
        } else if assigned < table_size as u64 {
            // Floors undershot: give the whole deficit to the most frequent
            // symbol (lowest index on ties, deterministic).
            let mut max_idx = 0;
            let mut max_val = 0u32;
            for (i, &f) in frequencies.iter().enumerate() {
                if f > max_val {
                    max_val = f;
                    max_idx = i;
                }
            }
            normalized[max_idx] += (table_size as u64 - assigned) as u32;
        }

        debug_assert_eq!(
            normalized.iter().map(|&f| f as u64).sum::<u64>(),
            table_size as u64
        );
        Ok(normalized)
    }

    /// Compute Alverson's 64-bit reciprocal `(rcp_freq, rcp_shift)` for `freq >= 2`.
    const fn compute_rcp_freq(freq: u32) -> (u64, u8) {
        let shift = 1u32 + (freq - 1).ilog2();
        let x0 = (freq - 1) as u64;
        let x1 = 1u64 << (shift + 31);
        let f = freq as u64;
        let t1 = x1 / f;
        let x0_extended = x0 + ((x1 % f) << 32);
        let t0 = x0_extended / f;
        (t0 + (t1 << 32), (shift - 1) as u8)
    }

    /// Compile-time reciprocal LUT for `freq <= 512` (4 KiB `.rodata`), eliminating
    /// per-symbol 64-bit hardware divisions during adaptive FSE table refill.
    const RCP_LUT_MAX: usize = 512;
    const RCP_FREQ_LUT: [u64; Self::RCP_LUT_MAX + 1] = {
        let mut lut = [0u64; Self::RCP_LUT_MAX + 1];
        lut[1] = !0u64;
        let mut f = 2usize;
        while f <= Self::RCP_LUT_MAX {
            lut[f] = Self::compute_rcp_freq(f as u32).0;
            f += 1;
        }
        lut
    };

    /// Initialize encoding symbol (based on advanced Rans64EncSymbolInit)
    fn init_enc_symbol(sym: &mut FseEncSymbol, start: u32, freq: u32, scale_bits: u8) {
        assert!(scale_bits <= 31);
        assert!(start <= (1u32 << scale_bits));
        assert!(freq <= (1u32 << scale_bits) - start);

        sym.freq = freq as u16;
        sym.cmpl_freq = ((1u32 << scale_bits) - freq) as u16;

        if freq < 2 {
            // Handle freq=1 case with optimal approach
            sym.rcp_freq = !0u64; // ~0
            sym.rcp_shift = 0;
            sym.bias = (start + (1u32 << scale_bits) - 1) as u16;
        } else if (freq as usize) <= Self::RCP_LUT_MAX {
            sym.rcp_freq = Self::RCP_FREQ_LUT[freq as usize];
            sym.rcp_shift = (freq - 1).ilog2() as u8;
            sym.bias = start as u16;
        } else {
            let (rcp_freq, rcp_shift) = Self::compute_rcp_freq(freq);
            sym.rcp_freq = rcp_freq;
            sym.rcp_shift = rcp_shift;
            sym.bias = start as u16;
        }
    }

    /// High 64 bits of 128-bit multiplication (single hardware `mul` on x86_64/AArch64)
    #[inline(always)]
    fn mul_hi(a: u64, b: u64) -> u64 {
        ((a as u128 * b as u128) >> 64) as u64
    }

    /// Encode symbol using rANS approach
    #[inline(always)]
    pub fn encode_symbol(&self, symbol: u8, state: u64) -> Option<(u64, u8)> {
        let sym = &self.enc_symbols[symbol as usize];
        if sym.freq == 0 {
            return None;
        }

        // Calculate quotient using reciprocal
        let q = Self::mul_hi(state, sym.rcp_freq) >> sym.rcp_shift;

        // New state calculation: bias + state + q*cmpl_freq
        let new_state = state + sym.bias as u64 + q * sym.cmpl_freq as u64;

        // Calculate bits to output (will be handled by renormalization)
        let bits_needed = if new_state >= (1u64 << 32) { 4 } else { 0 };

        Some((new_state, bits_needed))
    }

    /// Get encoding with hardware acceleration (when available)
    #[inline(always)]
    pub fn encode_symbol_accelerated(&self, symbol: u8, state: u64) -> Option<(u64, u8)> {
        // Prefetch support can be added here for cache optimization
        self.encode_symbol(symbol, state)
    }

    /// Decode symbol at given state (rANS decode step)
    ///
    /// The alias table is fully populated (normalized frequencies sum to
    /// exactly the table size), so every masked `state_low` maps to a symbol
    /// whose range `[start, start + freq)` contains it — the state transition
    /// below is the exact inverse of `encode_symbol`.
    #[inline(always)]
    pub fn decode_symbol(&self, state: u64) -> (u8, u64) {
        const TF_SHIFT: u8 = 12; // Fixed constant from FSE
        const TOTFREQ: u64 = 1u64 << TF_SHIFT; // 4096

        let state_low = (state & (TOTFREQ - 1)) as usize;
        let symbol = self.alias_table[state_low];
        let sym = &self.dec_symbols[symbol as usize];

        // rANS state transition: state = freq * (state / TOTFREQ) + state_low - start.
        // state_low >= start by alias-table construction, so no underflow.
        let new_state =
            (sym.freq as u64) * (state >> TF_SHIFT) + state_low as u64 - sym.start as u64;
        (symbol, new_state)
    }

    /// Renormalize state for encoding (advanced approach)
    #[inline(always)]
    pub fn renormalize_encode(&self, state: u64, output: &mut Vec<u8>, freq: u32) -> u64 {
        let mut x = state;

        // Advanced constants and logic
        const RANS_L_BITS: u8 = 16;
        const RANS_L: u64 = 1u64 << RANS_L_BITS; // 65536
        const BLOCK_SIZE: u8 = 4; // bytes per write
        const TF_SHIFT: u8 = 12; // Fixed scale_bits for optimal performance

        // Calculate x_max = ((RANS_L >> scale_bits) << (BLOCK_SIZE * 8)) * freq
        let x_max = ((RANS_L >> TF_SHIFT) << (BLOCK_SIZE * 8)) * freq as u64;

        if x >= x_max {
            // Write BLOCK_SIZE bytes to output (like Rans64EncWrite)
            let bytes = (x as u32).to_le_bytes();
            output.extend_from_slice(&bytes);
            x >>= BLOCK_SIZE * 8;
        }

        x
    }

    /// Renormalize state for decoding
    ///
    /// Returns `None` when the stream cannot be well-formed: a partial
    /// trailing block (the encoder emits only whole 4-byte blocks) or a zero
    /// state (the encoder starts at 1 and its state only grows between
    /// emissions). `x < RANS_L` with the input exhausted is *not* an error:
    /// it is the encoder's warm-up from state 1, seen in reverse.
    #[inline(always)]
    pub fn renormalize_decode(&self, state: u64, input: &[u8], pos: &mut usize) -> Option<u64> {
        let mut x = state;

        // FSE constants
        const RANS_L_BITS: u8 = 16;
        const RANS_L: u64 = 1u64 << RANS_L_BITS; // 65536
        const BLOCK_SIZE: usize = 4; // bytes per read

        // Renormalize when x < RANS_L and input bytes remain
        if x < RANS_L && *pos > 0 {
            if *pos < BLOCK_SIZE {
                // Fewer than BLOCK_SIZE bytes remain. `renormalize_encode`
                // never writes a partial block, so the payload was truncated
                // or corrupted; reading it byte-wise would just hand the
                // caller an unnormalized state and `original_size` bytes of
                // garbage. Fail instead.
                return None;
            }

            // Move backward by BLOCK_SIZE
            *pos -= BLOCK_SIZE;

            // Shift left by BLOCK_SIZE * 8 bits
            x <<= BLOCK_SIZE * 8;

            // Read backward from current position
            if let Some(bytes) = input
                .get(*pos..)
                .and_then(|s| s.first_chunk::<BLOCK_SIZE>())
            {
                let new_bytes = u32::from_le_bytes(*bytes);
                x |= new_bytes as u64;
            }
        }

        if x == 0 {
            return None;
        }
        Some(x)
    }

    /// Get table size
    #[inline(always)]
    pub fn table_size(&self) -> usize {
        1usize << self.table_log
    }
}

/// Pending inputs for lazy `FseEncoder::stats()` computation.
#[derive(Debug, Clone, Copy)]
enum PendingFseStats {
    Empty,
    /// Exact frequencies of the last compressed input live in `FseEncoder::frequency_stats`.
    FromFrequencyStats {
        input_size: usize,
        output_size: usize,
    },
    /// Exact frequencies of the last compressed input live in `FseEncoder::stats_histogram`.
    FromStatsHistogram {
        input_size: usize,
        output_size: usize,
    },
}

/// FSE encoder with ZSTD optimizations
pub struct FseEncoder {
    /// Encoder configuration
    config: FseConfig,

    /// Current compression table
    table: Option<FseTable>,

    /// Symbol frequency statistics for adaptive mode
    frequency_stats: [u32; 256],

    /// Reusable exact-input histogram for lazy `stats()` in non-adaptive / dictionary modes
    stats_histogram: [u32; 256],

    /// Pending inputs for lazy `EntropyStats` computation
    pending_stats: PendingFseStats,

    /// Lazily materialized compression statistics (`OnceLock` preserves `Send + Sync`)
    stats_cache: OnceLock<EntropyStats>,

    /// Dictionary for improved compression (optional)
    dictionary: Option<Vec<u8>>,

    /// Current encoder state(s)
    states: [u64; 4], // Multiple states for advanced encoding (64-bit for optimal compatibility)

    /// Bit operations helper
    _bit_ops: BitOps,

    /// State selector for advanced state management
    state_selector: u8,
}

impl FseEncoder {
    /// Create a new FSE encoder with the given configuration
    pub fn new(config: FseConfig) -> Result<Self> {
        config.validate()?;

        Ok(Self {
            config,
            table: None,
            frequency_stats: [0; 256],
            stats_histogram: [0; 256],
            pending_stats: PendingFseStats::Empty,
            stats_cache: OnceLock::new(),
            dictionary: None,
            states: [1, 1, 1, 1], // Initial states for advanced encoding
            _bit_ops: BitOps::new(),
            state_selector: 0,
        })
    }

    /// Create an encoder with a pre-built dictionary
    pub fn with_dictionary(config: FseConfig, dictionary: Vec<u8>) -> Result<Self> {
        let mut encoder = Self::new(config)?;
        encoder.dictionary = Some(dictionary);
        Ok(encoder)
    }

    /// Analyze symbol frequencies with hardware acceleration
    pub fn analyze_frequencies(&mut self, data: &[u8]) -> Result<()> {
        // Materialize any pending stats that reference `self.frequency_stats`
        // before overwriting it on a direct caller invocation.
        if matches!(
            self.pending_stats,
            PendingFseStats::FromFrequencyStats { .. }
        ) {
            let _ = self.stats();
        }
        self.analyze_frequencies_internal(data)
    }

    fn count_frequencies_into(data: &[u8], dst: &mut [u32; 256]) {
        if data.len() >= 2048 {
            // 8-lane unrolled histogram gives an 8-byte separation between hits to
            // the same lane, minimizing store-to-load forwarding stalls on skewed text.
            let mut lanes = [[0u32; 256]; 8];
            let (chunks, remainder) = data.as_chunks::<8>();
            for &[b0, b1, b2, b3, b4, b5, b6, b7] in chunks {
                lanes[0][b0 as usize] += 1;
                lanes[1][b1 as usize] += 1;
                lanes[2][b2 as usize] += 1;
                lanes[3][b3 as usize] += 1;
                lanes[4][b4 as usize] += 1;
                lanes[5][b5 as usize] += 1;
                lanes[6][b6 as usize] += 1;
                lanes[7][b7 as usize] += 1;
            }
            for &byte in remainder {
                lanes[0][byte as usize] += 1;
            }
            for i in 0..256 {
                dst[i] = lanes[0][i]
                    + lanes[1][i]
                    + lanes[2][i]
                    + lanes[3][i]
                    + lanes[4][i]
                    + lanes[5][i]
                    + lanes[6][i]
                    + lanes[7][i];
            }
        } else if data.len() >= 64 {
            // 4-lane unrolled histogram breaks store-to-load forwarding stalls on
            // runs of repeated bytes and overwrites `dst` directly (avoiding a
            // separate 1 KiB memset of `dst`).
            let mut lanes = [[0u32; 256]; 4];
            let (chunks, remainder) = data.as_chunks::<8>();
            for &[b0, b1, b2, b3, b4, b5, b6, b7] in chunks {
                lanes[0][b0 as usize] += 1;
                lanes[1][b1 as usize] += 1;
                lanes[2][b2 as usize] += 1;
                lanes[3][b3 as usize] += 1;
                lanes[0][b4 as usize] += 1;
                lanes[1][b5 as usize] += 1;
                lanes[2][b6 as usize] += 1;
                lanes[3][b7 as usize] += 1;
            }
            for &byte in remainder {
                lanes[0][byte as usize] += 1;
            }
            for i in 0..256 {
                dst[i] = lanes[0][i] + lanes[1][i] + lanes[2][i] + lanes[3][i];
            }
        } else {
            dst.fill(0);
            for &byte in data {
                dst[byte as usize] += 1;
            }
        }
    }

    fn count_data_into_frequency_stats(&mut self, data: &[u8]) {
        Self::count_frequencies_into(data, &mut self.frequency_stats);
    }

    fn analyze_frequencies_internal(&mut self, data: &[u8]) -> Result<()> {
        self.count_data_into_frequency_stats(data);
        let mut total_freq = data.len() as u64;

        // If we have a dictionary, incorporate its frequencies
        if let Some(ref dict) = self.dictionary {
            for &byte in dict {
                self.frequency_stats[byte as usize] += 1;
            }
            total_freq += dict.len() as u64;
        }

        // Refill encoder-only table in place without allocating unused decode buffers
        if let Some(table) = self.table.as_mut() {
            table.refill_for_encoder(&self.frequency_stats, total_freq, &self.config)?;
        } else {
            self.table = Some(FseTable::new_for_encoder(
                &self.frequency_stats,
                total_freq,
                &self.config,
            )?);
        }

        Ok(())
    }

    /// Compress data using FSE algorithm
    pub fn compress(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }

        // The header stores the original size in a u32; refuse anything the
        // configured limit (and therefore the header) cannot represent
        // instead of silently truncating the length field.
        if data.len() > self.config.max_uncompressed_size {
            return Err(ZiporaError::invalid_parameter(format!(
                "input of {} bytes exceeds max_uncompressed_size {}",
                data.len(),
                self.config.max_uncompressed_size
            )));
        }

        // Fast uncompressed fallback for very small adaptive inputs (< 100 bytes)
        // avoids allocating or refilling a 20.5 KiB FSE table that is never read.
        if data.len() < 100 && self.config.adaptive {
            let mut output = Vec::with_capacity(data.len() + 6);
            output.push(FSE_MODE_SINGLE);
            output.extend_from_slice(&(data.len() as u32).to_le_bytes());
            output.push(0xFF);
            output.extend_from_slice(data);
            self.count_data_into_frequency_stats(data);
            self.pending_stats = PendingFseStats::FromFrequencyStats {
                input_size: data.len(),
                output_size: output.len(),
            };
            self.stats_cache = OnceLock::new();
            return Ok(output);
        }

        // Analyze frequencies if in adaptive mode or no table exists
        let analyzed_this_call = self.config.adaptive || self.table.is_none();
        if analyzed_this_call {
            self.analyze_frequencies_internal(data)?;
        }

        if self.table.is_none() {
            return Err(ZiporaError::invalid_data("No compression table available"));
        }

        let frequencies_match_data = analyzed_this_call && self.dictionary.is_none();

        // Use parallel processing for large data
        if let Some(num_blocks) = self.config.parallel_blocks
            && self.config.block_size > 0
            && data.len() > self.config.block_size.saturating_mul(2)
        {
            // merge_compressed_blocks writes the FSE_MODE_PARALLEL byte
            return self.compress_parallel(data, num_blocks, frequencies_match_data);
        }

        // Single-threaded compression, framed with the single-mode byte in a single allocation
        self.compress_single_with_mode(data, true, frequencies_match_data, true)
    }

    /// Single-threaded compression (internal, ZSTD-compatible)
    fn compress_single_internal(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        self.compress_single_with_mode(data, false, false, false)
    }

    fn record_lazy_stats(&mut self, data: &[u8], output_size: usize, frequencies_match_data: bool) {
        if frequencies_match_data {
            self.pending_stats = PendingFseStats::FromFrequencyStats {
                input_size: data.len(),
                output_size,
            };
        } else {
            Self::count_frequencies_into(data, &mut self.stats_histogram);
            self.pending_stats = PendingFseStats::FromStatsHistogram {
                input_size: data.len(),
                output_size,
            };
        }
        self.stats_cache = OnceLock::new();
    }

    /// Encode `data` in reverse rANS order in 4,096-symbol chunks using branchless
    /// renormalization directly into `output`'s spare capacity.
    ///
    /// In any multi-symbol table (`1 <= freq <= 4095`, `bias + freq <= 4096`), every
    /// encoded state satisfies `state < 2^48`, so after any renorm (`state >>= 32`,
    /// yielding `state < 2^16`) encoding the next symbol produces `state < 2^28 < 2^36`,
    /// which cannot trigger a renorm. Thus at most `ceil(m / 2)` symbols in an
    /// `m`-symbol chunk can emit a 4-byte word, bounding chunk output to `<= 2 * m + 4`
    /// bytes (plus 4 bytes for the trailing speculative write = `<= 2 * m + 8`).
    fn encode_rans_chunks<const CHECK_MISSING: bool>(
        data: &[u8],
        enc_syms: &[FseEncSymbol; 256],
        output: &mut Vec<u8>,
        current_state: &mut u64,
    ) -> Result<()> {
        const CHUNK_SYMS: usize = 4096;
        const CHUNK_HEADROOM: usize = CHUNK_SYMS * 2 + 8;

        let mut state = *current_state;
        let mut remaining = data;
        while !remaining.is_empty() {
            let chunk_len = remaining.len().min(CHUNK_SYMS);
            let split = remaining.len() - chunk_len;
            let (head, tail) = remaining.split_at(split);
            remaining = head;

            output.reserve(CHUNK_HEADROOM);
            let dst = output.spare_capacity_mut().as_mut_ptr().cast::<u8>();
            let mut local_pos = 0usize;
            for &symbol in tail.iter().rev() {
                let sym = &enc_syms[symbol as usize];
                if CHECK_MISSING && sym.freq == 0 {
                    return Err(ZiporaError::invalid_data(format!(
                        "symbol {} not present in FSE table (was the table built from different data?)",
                        symbol
                    )));
                }
                // Renormalize before encoding: x_max = ((65536 >> 12) << 32) * freq = freq << 36.
                // Keeping the ~12.5% renorm branch lets the 87.5% not-taken path issue `mulx`
                // without waiting on a `cmp + cmov` dependency, while writing directly into
                // pre-reserved spare capacity avoids `Vec::extend_from_slice` overhead.
                let x_max = (sym.freq as u64) << 36;
                if state >= x_max {
                    let word = (state as u32).to_le();
                    debug_assert!(local_pos + 4 <= CHUNK_HEADROOM); // PROVEN: <= 2048 renorms per 4096-symbol chunk (local_pos + 4 <= 8192 < 8200)
                    // SAFETY: `output.reserve(CHUNK_HEADROOM)` ensures at least `CHUNK_HEADROOM`
                    // (8200) writable spare bytes at `dst`. `tail.len() <= CHUNK_SYMS` (4096) and
                    // no two consecutive symbols in a multi-symbol table can both renorm, so at
                    // most 2048 writes occur per chunk (`local_pos + 4 <= 8192 < 8200`).
                    unsafe {
                        dst.add(local_pos).cast::<u32>().write_unaligned(word);
                    }
                    local_pos += 4;
                    state >>= 32;
                }

                let q = FseTable::mul_hi(state, sym.rcp_freq) >> sym.rcp_shift;
                state = state + (sym.bias as u64) + q * (sym.cmpl_freq as u64);
            }
            let new_len = output.len() + local_pos;
            // SAFETY: `output.reserve(CHUNK_HEADROOM)` guarantees `new_len <= output.capacity()`
            // (`local_pos <= 8192 < 8200`), and every 4-byte increment of `local_pos` was
            // preceded by initializing those 4 bytes via `write_unaligned`.
            unsafe {
                output.set_len(new_len);
            }
        }
        *current_state = state;
        Ok(())
    }

    fn compress_single_with_mode(
        &mut self,
        data: &[u8],
        with_mode_byte: bool,
        frequencies_match_data: bool,
        record_stats: bool,
    ) -> Result<Vec<u8>> {
        // SAFETY: This is called from compress() which creates self.table if None
        let table = self.table.as_ref().expect("FSE table must be initialized");
        let mode_len = usize::from(with_mode_byte);

        // For very small data, skip FSE compression to avoid expansion
        if data.len() < 100 {
            // Return data with a simple "uncompressed" marker
            let mut output = Vec::with_capacity(data.len() + 5 + mode_len);
            if with_mode_byte {
                output.push(FSE_MODE_SINGLE);
            }
            output.extend_from_slice(&(data.len() as u32).to_le_bytes());
            output.push(0xFF); // Special marker for uncompressed data
            output.extend_from_slice(data);

            if record_stats {
                self.record_lazy_stats(data, output.len(), frequencies_match_data);
            }

            return Ok(output);
        }

        // Prepare output with compact header (max header is 1 + 4 + 1 + 2 + 256*5 = 1288 bytes)
        // plus one chunk's headroom so compressible blocks up to ~64 KiB need one allocation
        // while staying below glibc's 128 KiB mmap threshold.
        const INITIAL_HEADROOM: usize = 4096 * 2 + 8;
        let mut output = Vec::with_capacity(data.len() + 1296 + INITIAL_HEADROOM + mode_len);
        if with_mode_byte {
            output.push(FSE_MODE_SINGLE);
        }

        // Write header: original size + table log + compact frequency table
        output.extend_from_slice(&(data.len() as u32).to_le_bytes());
        output.push(table.table_log);

        // Write compact frequency table (only non-zero frequencies) on the stack (no heap alloc)
        let mut non_zero_symbols = [(0u8, 0u32); 256];
        let mut non_zero_len = 0usize;
        for (symbol, &freq) in table.frequencies.iter().enumerate() {
            if freq > 0 && symbol <= table.max_symbol as usize {
                non_zero_symbols[non_zero_len] = (symbol as u8, freq);
                non_zero_len += 1;
            }
        }
        let non_zero_slice = &non_zero_symbols[..non_zero_len];

        const INITIAL_STATE: u64 = 1u64 << 12; // 4096 (TOTFREQ)

        // Write number of non-zero symbols (use u16 to handle up to 256 symbols)
        output.extend_from_slice(&(non_zero_len as u16).to_le_bytes());

        // Write symbol-frequency pairs
        for &(symbol, freq) in non_zero_slice {
            output.push(symbol);
            let header_freq = if non_zero_len == 1 {
                data.len() as u32
            } else {
                freq
            };
            output.extend_from_slice(&header_freq.to_le_bytes());
        }

        // Initialize FSE encoder state at TOTFREQ so every symbol in a multi-symbol
        // table strictly increases state (eliminating zero-bit fixed points).
        let mut current_state = INITIAL_STATE;

        if non_zero_len == 1 {
            let only_symbol = non_zero_slice[0].0;
            if let Some(&bad_sym) = data.iter().find(|&&s| s != only_symbol) {
                return Err(ZiporaError::invalid_data(format!(
                    "symbol {} not present in FSE table (was the table built from different data?)",
                    bad_sym
                )));
            }
        } else if frequencies_match_data {
            Self::encode_rans_chunks::<false>(
                data,
                &table.enc_symbols,
                &mut output,
                &mut current_state,
            )?;
        } else {
            Self::encode_rans_chunks::<true>(
                data,
                &table.enc_symbols,
                &mut output,
                &mut current_state,
            )?;
        }

        // Write final state at the END of output (rANS style)
        let state_bytes = current_state.to_le_bytes();
        output.extend_from_slice(&state_bytes);

        if record_stats {
            self.record_lazy_stats(data, output.len(), frequencies_match_data);
        }

        self.states[0] = current_state;
        Ok(output)
    }

    /// Parallel compression for large data (real implementation)
    fn compress_parallel(
        &mut self,
        data: &[u8],
        num_blocks: usize,
        frequencies_match_data: bool,
    ) -> Result<Vec<u8>> {
        let block_size = self.config.block_size;
        if block_size == 0 || num_blocks <= 1 || data.len() <= block_size {
            return self.compress_single_with_mode(data, true, frequencies_match_data, true);
        }

        let chunks: Vec<&[u8]> = data.chunks(block_size).collect();

        // If we don't have enough chunks for parallelization, fall back to single-threaded
        if chunks.len() <= 1 {
            return self.compress_single_with_mode(data, true, frequencies_match_data, true);
        }

        // Clone the table to avoid borrowing issues
        let table = self
            .table
            .as_ref()
            .ok_or_else(|| ZiporaError::invalid_data("No compression table available"))?
            .clone();
        let config = self.config.clone();

        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let workers = num_blocks.min(chunks.len()).min(avail).max(1);
        let per_worker = chunks.len().div_ceil(workers);

        let compressed_chunks = if workers <= 1 {
            let mut inline_encoder = FseEncoder::new(config)?;
            inline_encoder.table = Some(table);
            let mut all_chunks = Vec::with_capacity(chunks.len());
            for &chunk in &chunks {
                all_chunks.push(inline_encoder.compress_single_internal(chunk)?);
            }
            all_chunks
        } else {
            // Process chunks in parallel using a bounded std::thread::scope pool,
            // falling back to inline encoding if OS thread creation fails.
            std::thread::scope(|s| -> Result<Vec<Vec<u8>>> {
                enum BatchSlot<'scope> {
                    Spawned(std::thread::ScopedJoinHandle<'scope, Result<Vec<Vec<u8>>>>),
                    Inline(Result<Vec<Vec<u8>>>),
                }

                let mut slots = Vec::with_capacity(workers);
                for worker_chunks in chunks.chunks(per_worker) {
                    let table_clone = table.clone();
                    let config_clone = config.clone();
                    let encode_batch = move || -> Result<Vec<Vec<u8>>> {
                        let mut thread_encoder = FseEncoder::new(config_clone)?;
                        thread_encoder.table = Some(table_clone);

                        let mut out = Vec::with_capacity(worker_chunks.len());
                        for &chunk in worker_chunks {
                            out.push(thread_encoder.compress_single_internal(chunk)?);
                        }
                        Ok(out)
                    };

                    match std::thread::Builder::new().spawn_scoped(s, encode_batch) {
                        Ok(handle) => slots.push(BatchSlot::Spawned(handle)),
                        Err(_) => {
                            let mut fallback_encoder = FseEncoder::new(config.clone())?;
                            fallback_encoder.table = Some(table.clone());
                            let res = (|| -> Result<Vec<Vec<u8>>> {
                                let mut out = Vec::with_capacity(worker_chunks.len());
                                for &chunk in worker_chunks {
                                    out.push(fallback_encoder.compress_single_internal(chunk)?);
                                }
                                Ok(out)
                            })();
                            slots.push(BatchSlot::Inline(res));
                        }
                    }
                }

                let mut all_chunks = Vec::with_capacity(chunks.len());
                let mut first_err: Option<ZiporaError> = None;
                for slot in slots {
                    let batch_res = match slot {
                        // Join every worker, also after a failure: returning at the
                        // first panic would let a second panicking worker turn this
                        // `Err` into a panic when the scope ends.
                        BatchSlot::Spawned(handle) => handle.join().unwrap_or_else(|_| {
                            Err(ZiporaError::compression(
                                "Parallel compression thread panicked",
                            ))
                        }),
                        BatchSlot::Inline(res) => res,
                    };
                    match batch_res {
                        Ok(batch) if first_err.is_none() => all_chunks.extend(batch),
                        Ok(_) => {}
                        Err(e) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(all_chunks)
            })?
        };

        // Merge compressed chunks with metadata and record lazy statistics
        let output = self.merge_compressed_blocks(compressed_chunks)?;
        self.record_lazy_stats(data, output.len(), frequencies_match_data);
        Ok(output)
    }

    /// Merge compressed blocks into final output
    fn merge_compressed_blocks(&self, chunks: Vec<Vec<u8>>) -> Result<Vec<u8>> {
        let mut output = Vec::new();

        // Stream-mode byte, then header with number of blocks
        output.push(FSE_MODE_PARALLEL);
        output.extend_from_slice(&(chunks.len() as u32).to_le_bytes());

        // Write block sizes
        for chunk in &chunks {
            output.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        }

        // Write compressed data
        for chunk in chunks {
            output.extend_from_slice(&chunk);
        }

        Ok(output)
    }

    /// Get compression statistics (computed lazily on first access after `compress`).
    pub fn stats(&self) -> &EntropyStats {
        self.stats_cache.get_or_init(|| match self.pending_stats {
            PendingFseStats::Empty => EntropyStats::new(0, 0, 0.0),
            PendingFseStats::FromFrequencyStats {
                input_size,
                output_size,
            } => {
                let entropy = EntropyStats::calculate_entropy_from_frequencies(
                    &self.frequency_stats,
                    input_size,
                );
                EntropyStats::new(input_size, output_size, entropy)
            }
            PendingFseStats::FromStatsHistogram {
                input_size,
                output_size,
            } => {
                let entropy = EntropyStats::calculate_entropy_from_frequencies(
                    &self.stats_histogram,
                    input_size,
                );
                EntropyStats::new(input_size, output_size, entropy)
            }
        })
    }

    /// Reset encoder state
    pub fn reset(&mut self) {
        self.table = None;
        self.frequency_stats.fill(0);
        self.stats_histogram.fill(0);
        self.pending_stats = PendingFseStats::Empty;
        self.stats_cache = OnceLock::new();
        self.states = [1, 1, 1, 1];
        self.state_selector = 0;
    }

    /// Get current configuration
    pub fn config(&self) -> &FseConfig {
        &self.config
    }
}

/// FSE decoder with ZSTD optimizations
pub struct FseDecoder {
    /// Decoder configuration
    config: FseConfig,

    /// Current decompression table
    table: Option<FseTable>,

    /// Dictionary for improved decompression (optional)  
    _dictionary: Option<Vec<u8>>,

    /// Current decoder state
    state: u64,
}

impl FseDecoder {
    /// Create a new FSE decoder
    pub fn new() -> Self {
        Self {
            config: FseConfig::default(),
            table: None,
            _dictionary: None,
            state: 1,
        }
    }

    /// Create a decoder with configuration
    pub fn with_config(config: FseConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            table: None,
            _dictionary: None,
            state: 1,
        })
    }

    /// Decompress FSE-compressed data
    pub fn decompress(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }

        // Explicit stream-mode byte: no sniffing (plan.md 7.4). The old
        // heuristic misrouted single streams whose original-size field
        // parsed as a plausible parallel block count, and silently failed
        // on parallel streams with more than 64 blocks.
        let (&mode, body) = data
            .split_first()
            .ok_or_else(|| ZiporaError::invalid_data("Empty FSE stream"))?;
        match mode {
            FSE_MODE_SINGLE => self.decompress_single(body),
            FSE_MODE_PARALLEL => {
                let count_chunk = body.first_chunk::<4>().ok_or_else(|| {
                    ZiporaError::invalid_data("FSE parallel stream truncated before block count")
                })?;
                let num_blocks = u32::from_le_bytes(*count_chunk) as usize;
                if num_blocks == 0 {
                    return Err(ZiporaError::invalid_data(
                        "FSE parallel stream with zero blocks",
                    ));
                }
                // Every block needs a 4-byte size entry after the count; bound
                // num_blocks by the physical input before any allocation
                // (fuzz_fse_decompress OOM finding).
                if num_blocks > body.len().saturating_sub(4) / 4 {
                    return Err(ZiporaError::invalid_data(format!(
                        "FSE parallel stream claims {} blocks but only {} bytes remain",
                        num_blocks,
                        body.len()
                    )));
                }
                self.decompress_parallel(body, num_blocks)
            }
            other => Err(ZiporaError::invalid_data(format!(
                "unknown FSE stream mode byte: {:#04x}",
                other
            ))),
        }
    }

    /// Single-threaded decompression (ZSTD-compatible FSE algorithm)
    fn decompress_single(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }

        // Read header to get original size and table info
        let mut pos = 0;
        let size_chunk = data
            .get(pos..)
            .and_then(|s| s.first_chunk::<4>())
            .ok_or_else(|| ZiporaError::invalid_data("Data too short for FSE header"))?;
        let original_size = u32::from_le_bytes(*size_chunk) as usize;
        pos += 4;

        // The size field is attacker-controlled and cannot be cross-checked
        // against the payload: a symbol whose normalized frequency fills the
        // whole table costs zero bytes to code, so no ratio bound holds for
        // well-formed streams either. Reject implausible claims up front
        // rather than allocating and decoding gigabytes of garbage.
        if original_size > self.config.max_uncompressed_size {
            return Err(ZiporaError::invalid_data(format!(
                "FSE stream claims {} bytes, above max_uncompressed_size {}",
                original_size, self.config.max_uncompressed_size
            )));
        }

        if original_size == 0 {
            return Ok(Vec::new());
        }

        // Read table log (or uncompressed marker)
        let &table_log = data
            .get(pos)
            .ok_or_else(|| ZiporaError::invalid_data("Missing table log"))?;
        pos += 1;

        // Check for uncompressed data marker
        if table_log == 0xFF {
            let uncompressed_slice = data
                .get(pos..pos + original_size)
                .ok_or_else(|| ZiporaError::invalid_data("Incomplete uncompressed data"))?;
            return Ok(uncompressed_slice.to_vec());
        }

        if !(5..=15).contains(&table_log) {
            return Err(ZiporaError::invalid_data(format!(
                "Invalid table log: {}",
                table_log
            )));
        }

        const INITIAL_STATE: u64 = 1u64 << 12; // 4096 (TOTFREQ)

        // Read compact frequency table
        let count_chunk = data
            .get(pos..)
            .and_then(|s| s.first_chunk::<2>())
            .ok_or_else(|| ZiporaError::invalid_data("Missing frequency table size"))?;
        let num_symbols = u16::from_le_bytes(*count_chunk) as usize;
        pos += 2;

        if num_symbols == 0 || num_symbols > 256 {
            return Err(ZiporaError::invalid_data(format!(
                "Invalid FSE symbol count: {}",
                num_symbols
            )));
        }

        let mut frequencies = [0u32; 256];
        let mut single_symbol_entry: Option<(u8, u32)> = None;
        for _ in 0..num_symbols {
            let &symbol_byte = data
                .get(pos)
                .ok_or_else(|| ZiporaError::invalid_data("Incomplete frequency table"))?;
            let symbol = symbol_byte as usize;
            pos += 1;

            let freq_chunk = data
                .get(pos..)
                .and_then(|s| s.first_chunk::<4>())
                .ok_or_else(|| ZiporaError::invalid_data("Incomplete frequency table"))?;
            let freq = u32::from_le_bytes(*freq_chunk);
            pos += 4;

            if freq == 0 || frequencies[symbol] != 0 {
                return Err(ZiporaError::invalid_data(
                    "Invalid or duplicate frequency entry in FSE header",
                ));
            }
            frequencies[symbol] = freq;
            if num_symbols == 1 {
                single_symbol_entry = Some((symbol_byte, freq));
            }
        }

        // Read initial state from the END of the data (rANS reads backward)
        if data.len() < pos + 8 {
            return Err(ZiporaError::invalid_data("Missing final state"));
        }

        // State is stored at the end of the compressed data
        let state_start = data.len() - 8;
        let state_chunk = data
            .get(state_start..)
            .and_then(|s| s.first_chunk::<8>())
            .ok_or_else(|| ZiporaError::invalid_data("Missing final state"))?;
        let mut state = u64::from_le_bytes(*state_chunk);

        // Initialize for decoding - compressed data excludes the state
        let compressed_data = data
            .get(pos..state_start)
            .ok_or_else(|| ZiporaError::invalid_data("Invalid compressed data range"))?;

        // Encoder only writes whole 4-byte blocks during renormalization
        if compressed_data.len() % 4 != 0 {
            return Err(ZiporaError::invalid_data(
                "FSE compressed payload length must be a multiple of 4 bytes",
            ));
        }

        // Single-symbol fast path & validation (S2-F1):
        // A 1-symbol table consumes 0 bits per symbol in rANS. Validate header
        // consistency in O(1) time and avoid running the per-symbol rANS loop.
        if let Some((only_symbol, header_freq)) = single_symbol_entry {
            if !compressed_data.is_empty()
                || state != INITIAL_STATE
                || header_freq as usize != original_size
            {
                return Err(ZiporaError::invalid_data(
                    "Malformed single-symbol FSE stream header or payload",
                ));
            }
            return Ok(vec![only_symbol; original_size]);
        }

        // Multi-symbol stream validation (num_symbols >= 2):
        // In a multi-symbol table, every symbol has normalized frequency <= 4095,
        // so each symbol consumes at least log2(4096/4095) bits (~1/2839 bits).
        // Total state bits available is 8 * compressed_data.len() + 64.
        let max_possible_symbols =
            (compressed_data.len().saturating_mul(8).saturating_add(64)).saturating_mul(2840);
        if original_size > max_possible_symbols {
            return Err(ZiporaError::invalid_data(
                "FSE declared original_size exceeds maximum possible symbols for payload length",
            ));
        }

        if state <= INITIAL_STATE {
            return Err(ZiporaError::invalid_data(
                "Invalid initial FSE decoder state for multi-symbol stream",
            ));
        }

        // Build compact stack-resident decode LUT directly from normalized frequencies,
        // avoiding FseTable heap allocations and encoder reciprocal initialization.
        #[derive(Clone, Copy, Default)]
        #[repr(C)]
        struct FseDecSlot {
            freq: u16,
            bias: u16,
            symbol: u8,
            _pad: u8,
        }

        const TABLE_SIZE: usize = 4096;
        let normalized_freqs =
            FseTable::normalize_frequencies_exact(&frequencies, TABLE_SIZE as u32)?;
        let mut dec_lut = [FseDecSlot::default(); TABLE_SIZE];
        let mut position = 0usize;
        for (symbol, &freq_u32) in normalized_freqs.iter().enumerate() {
            let freq = freq_u32 as usize;
            if freq == 0 {
                continue;
            }
            let freq16 = freq as u16;
            let sym_u8 = symbol as u8;
            for i in 0..freq {
                dec_lut[position + i] = FseDecSlot {
                    freq: freq16,
                    bias: i as u16,
                    symbol: sym_u8,
                    _pad: 0,
                };
            }
            position += freq;
        }
        debug_assert_eq!(position, TABLE_SIZE);

        let mut byte_pos = compressed_data.len(); // Start from the end for rANS

        // Decode symbols using advanced approach. Reserve incrementally: the
        // declared size is still only a claim at this point, so let the
        // buffer grow with the output actually produced instead of
        // committing the full amount for a stream that may fail early.
        const MAX_EAGER_RESERVE: usize = 1 << 20;
        if original_size <= MAX_EAGER_RESERVE {
            let mut output = vec![0u8; original_size];
            for out_slot in &mut output {
                if byte_pos >= 4 {
                    let slot = dec_lut[(state & 4095) as usize];
                    *out_slot = slot.symbol;
                    state = (slot.freq as u64) * (state >> 12) + (slot.bias as u64);
                    if state < 65536 {
                        byte_pos -= 4;
                        if let Some(chunk) = compressed_data
                            .get(byte_pos..)
                            .and_then(|s| s.first_chunk::<4>())
                        {
                            state = (state << 32) | (u32::from_le_bytes(*chunk) as u64);
                        }
                    }
                } else {
                    if state <= INITIAL_STATE && byte_pos == 0 {
                        return Err(ZiporaError::invalid_data(
                            "FSE decoder state exhausted before reaching declared original_size",
                        ));
                    }
                    let slot = dec_lut[(state & 4095) as usize];
                    *out_slot = slot.symbol;
                    state = (slot.freq as u64) * (state >> 12) + (slot.bias as u64);
                    if state < 65536 && byte_pos > 0 {
                        return Err(ZiporaError::invalid_data(
                            "Failed to renormalize during decoding",
                        ));
                    }
                    if state == 0 {
                        return Err(ZiporaError::invalid_data(
                            "Failed to renormalize during decoding",
                        ));
                    }
                }
            }

            if state != INITIAL_STATE || byte_pos != 0 {
                return Err(ZiporaError::invalid_data(
                    "FSE stream did not terminate at initial state with empty buffer",
                ));
            }
            return Ok(output);
        }

        let mut output = Vec::with_capacity(MAX_EAGER_RESERVE);

        for _i in 0..original_size {
            if state <= INITIAL_STATE && byte_pos == 0 {
                return Err(ZiporaError::invalid_data(
                    "FSE decoder state exhausted before reaching declared original_size",
                ));
            }

            // Single-lookup rANS state transition (`bias = state_low - sym.start`)
            let slot = dec_lut[(state & 4095) as usize];
            output.push(slot.symbol);
            state = (slot.freq as u64) * (state >> 12) + (slot.bias as u64);

            // Renormalize AFTER decoding when state < RANS_L (65536) and input bytes remain
            if state < 65536 && byte_pos > 0 {
                if byte_pos < 4 {
                    return Err(ZiporaError::invalid_data(
                        "Failed to renormalize during decoding",
                    ));
                }
                byte_pos -= 4;
                state <<= 32;
                if let Some(chunk) = compressed_data
                    .get(byte_pos..)
                    .and_then(|s| s.first_chunk::<4>())
                {
                    state |= u32::from_le_bytes(*chunk) as u64;
                }
            }
            if state == 0 {
                return Err(ZiporaError::invalid_data(
                    "Failed to renormalize during decoding",
                ));
            }
        }

        if state != INITIAL_STATE || byte_pos != 0 {
            return Err(ZiporaError::invalid_data(
                "FSE stream did not terminate at initial state with empty buffer",
            ));
        }

        Ok(output)
    }

    /// Parallel decompression
    fn decompress_parallel(&mut self, data: &[u8], num_blocks: usize) -> Result<Vec<u8>> {
        let mut pos = 4; // Skip block count

        // Read block sizes
        let mut block_sizes = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let size_chunk = data
                .get(pos..)
                .and_then(|s| s.first_chunk::<4>())
                .ok_or_else(|| ZiporaError::invalid_data("Invalid block size data"))?;
            let size = u32::from_le_bytes(*size_chunk);
            block_sizes.push(size as usize);
            pos += 4;
        }

        // Decompress each block
        let mut output = Vec::new();
        for block_size in block_sizes {
            let block_data = data
                .get(pos..pos + block_size)
                .ok_or_else(|| ZiporaError::invalid_data("Invalid block data"))?;
            let decompressed = self.decompress_single(block_data)?;
            // The per-block check in decompress_single bounds one block; the
            // blocks are concatenated, so the total needs its own check or a
            // stream of many small blocks multiplies the limit.
            if output.len() + decompressed.len() > self.config.max_uncompressed_size {
                return Err(ZiporaError::invalid_data(format!(
                    "FSE parallel stream decodes to more than max_uncompressed_size {}",
                    self.config.max_uncompressed_size
                )));
            }
            output.extend_from_slice(&decompressed);
            pos += block_size;
        }

        Ok(output)
    }

    /// Reset decoder state
    pub fn reset(&mut self) {
        self.table = None;
        self.state = 1;
    }
}

impl Default for FseDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Convenience functions for FSE
pub fn fse_compress(data: &[u8]) -> Result<Vec<u8>> {
    let mut encoder = FseEncoder::new(FseConfig::default())?;
    encoder.compress(data)
}

pub fn fse_decompress(data: &[u8]) -> Result<Vec<u8>> {
    let mut decoder = FseDecoder::new();
    decoder.decompress(data)
}

pub fn fse_compress_with_config(data: &[u8], config: FseConfig) -> Result<Vec<u8>> {
    let mut encoder = FseEncoder::new(config)?;
    encoder.compress(data)
}

pub fn fse_decompress_with_config(data: &[u8], config: FseConfig) -> Result<Vec<u8>> {
    let mut decoder = FseDecoder::with_config(config)?;
    decoder.decompress(data)
}

// Legacy alias functions for compatibility
pub fn fse_zip(data: &[u8]) -> Result<Vec<u8>> {
    fse_compress(data)
}

pub fn fse_unzip(data: &[u8]) -> Result<Vec<u8>> {
    fse_decompress(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression (codereview.md 2026-08 #6): count_frequencies_avx2 was
    /// pseudo-SIMD — it loaded 32 bytes into a ymm register, immediately
    /// stored them back to a stack array and counted with a scalar loop
    /// (slower than plain scalar due to the store-forward round-trip).
    /// The fast path is now a genuine 4-lane unrolled histogram; this test
    /// pins its results to a naive count across the dispatch threshold,
    /// remainder lengths, runs of equal bytes and the full byte range.
    #[test]
    fn test_frequency_counting_matches_naive_count() {
        let mut data = Vec::new();
        data.extend(std::iter::repeat_n(0xABu8, 100)); // long equal-byte run
        data.extend(0..=255u8); // every symbol once
        data.extend((0..1000).map(|i| (i * 31 % 251) as u8)); // pseudo-random
        for len in [0, 1, 3, 63, 64, 65, 67, data.len()] {
            let slice = &data[..len];
            let mut expected = [0u32; 256];
            for &b in slice {
                expected[b as usize] += 1;
            }

            let mut encoder = FseEncoder::new(FseConfig::default()).unwrap();
            // Empty input has no frequencies; analyze_frequencies rejects it
            // downstream, so only compare the counting itself for len > 0.
            if len > 0 {
                encoder.analyze_frequencies(slice).unwrap();
            }
            assert_eq!(
                encoder.frequency_stats[..],
                expected[..],
                "frequency mismatch for len {}",
                len
            );
        }
    }

    #[test]
    fn test_fse_config_validation() {
        let config = FseConfig::default();
        assert!(config.validate().is_ok());

        let invalid_config = FseConfig {
            table_log: 20, // Too large
            ..Default::default()
        };
        assert!(invalid_config.validate().is_err());
    }

    #[test]
    fn test_fse_config_presets() {
        let fast = FseConfig::fast_compression();
        let high = FseConfig::high_compression();
        let realtime = FseConfig::realtime();

        assert!(fast.validate().is_ok());
        assert!(high.validate().is_ok());
        assert!(realtime.validate().is_ok());

        // Verify expected characteristics
        assert!(fast.table_log < high.table_log);
        assert!(fast.compression_level < high.compression_level);
        assert!(realtime.table_log <= fast.table_log);
        assert!(!realtime.adaptive);
    }

    #[test]
    fn test_fse_table_creation() -> Result<()> {
        let mut frequencies = [0u32; 256];
        frequencies[b'a' as usize] = 100;
        frequencies[b'b' as usize] = 50;
        frequencies[b'c' as usize] = 25;

        let config = FseConfig::default();
        let table = FseTable::new(&frequencies, &config)?;

        assert_eq!(table.table_log, config.table_log);
        assert_eq!(table.max_symbol, b'c');
        assert!(table.table_size() > 0);

        Ok(())
    }

    #[test]
    fn test_fse_encoder_creation() -> Result<()> {
        let config = FseConfig::default();
        let encoder = FseEncoder::new(config.clone())?;

        assert_eq!(encoder.config(), &config);
        assert_eq!(encoder.stats().input_size, 0);

        Ok(())
    }

    #[test]
    fn test_fse_decoder_creation() {
        let decoder = FseDecoder::new();
        assert_eq!(decoder.state, 1);

        let config = FseConfig::high_compression();
        let decoder = FseDecoder::with_config(config).unwrap();
        assert_eq!(decoder.config.compression_level, 19);
    }

    #[test]
    fn test_fast_division() {
        let fast_div = FastDivision::new(7);

        for i in 0..100 {
            let expected_div = i / 7;
            let expected_mod = i % 7;

            assert_eq!(fast_div.divide(i), expected_div);
            assert_eq!(fast_div.modulo(i), expected_mod);
        }
    }

    #[test]
    fn test_fast_division_large_dividends_do_not_overflow() {
        // The reciprocal multiplier exceeds 2^32 for every divisor >= 2, so
        // `dividend * multiplier` overflows u64 once dividend >= ~2^31.
        // A u32 division helper must be exact over the whole u32 range.
        for divisor in [2u32, 3, 7, 1000, 65537, 1 << 31, u32::MAX] {
            let fast_div = FastDivision::new(divisor);
            for dividend in [1u32 << 31, 3_000_000_000, u32::MAX - 1, u32::MAX] {
                assert_eq!(
                    fast_div.divide(dividend),
                    dividend / divisor,
                    "divide({dividend}) with divisor {divisor}"
                );
                assert_eq!(
                    fast_div.modulo(dividend),
                    dividend % divisor,
                    "modulo({dividend}) with divisor {divisor}"
                );
            }
        }
    }

    #[test]
    fn test_entropy_normalizer() -> Result<()> {
        let normalizer = EntropyNormalizer::new();
        let frequencies = [100, 50, 25, 0, 0, 0, 0, 0];

        let entropy = normalizer.calculate_entropy(&frequencies);
        assert!(entropy > 0.0);
        assert!(entropy < 8.0);

        let normalized = normalizer.normalize_frequencies_entropy_preserving(&frequencies, 256)?;
        let total: u32 = normalized.iter().sum();
        assert_eq!(total, 256);

        Ok(())
    }

    #[test]
    fn test_hardware_capabilities() {
        let caps = HardwareCapabilities::default();
        // Just ensure construction doesn't crash; prefetch defaults to enabled.
        assert!(caps.prefetch);
    }

    #[test]
    fn test_v2_fse_output_bytes_stable_across_calls() {
        // A lazily filled `stats()` must keep the encoder's auto traits (use `OnceLock`, not `OnceCell`).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FseEncoder>();
        let data = b"zipora entropy golden stability ".repeat(400);
        let mut enc = FseEncoder::new(FseConfig::default()).unwrap();
        let a = enc.compress(&data).unwrap();
        let b = enc.compress(&data).unwrap();
        assert_eq!(a, b);
        // The bytes must not depend on the detected CPU features either.
        let scalar = FseConfig {
            hardware: HardwareCapabilities {
                bmi2: false,
                avx2: false,
                prefetch: false,
                popcnt: false,
            },
            ..FseConfig::default()
        };
        assert_eq!(FseEncoder::new(scalar).unwrap().compress(&data).unwrap(), a);
        let fnv = a.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
            (h ^ x as u64).wrapping_mul(0x0100_0000_01b3)
        });
        // Pinned at v5.0.0: `format_spec_golden_tests` does not cover FSE.
        assert_eq!((a.len(), fnv), (6_280, 0x7e54_df3c_bfb8_d828));
        let mut dec = FseDecoder::with_config(FseConfig::default()).unwrap();
        assert_eq!(dec.decompress(&a).unwrap(), data);
    }

    #[test]
    fn test_t35_fse_rcp_lut_matches_reference_formula() {
        for freq in 2u32..=4096 {
            let mut shift = 0u32;
            while freq > (1u32 << shift) {
                shift += 1;
            }
            let x0 = freq - 1;
            let x1 = 1u64 << (shift + 31);
            let t1 = x1 / freq as u64;
            let x0_extended = (x0 as u64) + ((x1 % freq as u64) << 32);
            let t0 = x0_extended / freq as u64;
            let expected_rcp = t0 + (t1 << 32);
            let expected_shift = (shift - 1) as u8;

            let (got_rcp, got_shift) = FseTable::compute_rcp_freq(freq);
            assert_eq!(got_rcp, expected_rcp, "rcp mismatch for freq={freq}");
            assert_eq!(got_shift, expected_shift, "shift mismatch for freq={freq}");
            if (freq as usize) <= FseTable::RCP_LUT_MAX {
                assert_eq!(
                    FseTable::RCP_FREQ_LUT[freq as usize],
                    expected_rcp,
                    "RCP_FREQ_LUT mismatch for freq={freq}"
                );
                assert_eq!(
                    (freq - 1).ilog2() as u8,
                    expected_shift,
                    "ilog2 shift mismatch for freq={freq}"
                );
            }
        }
    }

    #[test]
    fn test_t35_fse_chunk_boundaries_lazy_stats_and_missing_symbol() -> Result<()> {
        let mut enc = FseEncoder::new(FseConfig::default())?;
        let mut dec = FseDecoder::with_config(FseConfig::default())?;

        // Cover < 100B fast path, 4-lane histogram, 8-lane histogram (>= 2048B),
        // and 4096-symbol chunk boundaries (4095, 4096, 4097, 8192).
        let sizes: &[usize] = if cfg!(miri) {
            &[1, 63, 64, 99, 100, 101, 300]
        } else {
            &[
                1, 63, 64, 99, 100, 101, 300, 1000, 2047, 2048, 2049, 4095, 4096, 4097, 8192,
            ]
        };
        for &len in sizes {
            let data: Vec<u8> = (0..len).map(|i| ((i * 7 + (i >> 3)) % 29) as u8).collect();
            let compressed = enc.compress(&data)?;
            assert_eq!(dec.decompress(&compressed)?, data, "roundtrip len={len}");
            // Verify lazy stats match freshly calculated stats and reset cleanly on each call.
            let expected_entropy = EntropyStats::calculate_entropy(&data);
            let s = enc.stats();
            assert_eq!(s.input_size, len);
            assert_eq!(s.output_size, compressed.len());
            assert!(
                (s.entropy - expected_entropy).abs() < 1e-12,
                "len={len}: got {} expected {}",
                s.entropy,
                expected_entropy
            );
        }

        // Calling analyze_frequencies after compress must materialize pending stats first.
        let p1: Vec<u8> = (0..200).map(|i| (i % 3) as u8).collect();
        let _ = enc.compress(&p1)?;
        let expected_p1 = EntropyStats::calculate_entropy(&p1);
        let p2: Vec<u8> = (0..200).map(|i| (i % 17) as u8).collect();
        enc.analyze_frequencies(&p2)?;
        assert!((enc.stats().entropy - expected_p1).abs() < 1e-12);

        // Non-adaptive missing symbol error must trigger cleanly inside CHECK_MISSING=true loop.
        let mut na = FseEncoder::new(FseConfig::realtime())?;
        na.analyze_frequencies(&p1)?;
        let bad: Vec<u8> = (0..150)
            .map(|i| if i == 75 { 250u8 } else { 0u8 })
            .collect();
        assert!(na.compress(&bad).is_err());

        Ok(())
    }
}

#[cfg(test)]
mod bench_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn bench_fse_compression_speed() -> Result<()> {
        let mut encoder = FseEncoder::new(FseConfig::default())?;

        // Create test data with realistic compression characteristics
        let test_data = "FSE compression benchmark test data. ".repeat(1000);
        let data = test_data.as_bytes();

        let start = Instant::now();
        let compressed = encoder.compress(data)?;
        let elapsed = start.elapsed();

        let speed_mbps = (data.len() as f64 / 1024.0 / 1024.0) / elapsed.as_secs_f64();
        let stats = encoder.stats();

        println!("FSE Compression Performance:");
        println!("Speed: {:.2} MB/s", speed_mbps);
        println!("Compression ratio: {:.3}", stats.compression_ratio);
        println!("Efficiency: {:.3}", stats.efficiency);
        println!("Input size: {} bytes", data.len());
        println!("Output size: {} bytes", compressed.len());

        assert!(speed_mbps > 0.5); // Should compress at reasonable speed

        Ok(())
    }

    #[test]
    fn test_fse_parallel_processing() -> Result<()> {
        let config = FseConfig {
            parallel_blocks: Some(2),
            block_size: 1024,
            ..Default::default()
        };

        let mut encoder = FseEncoder::new(config)?;
        let data = vec![42u8; 4096]; // Large enough for parallel processing

        let compressed = encoder.compress(&data)?;
        assert!(!compressed.is_empty());

        // Check that it includes block metadata
        assert!(compressed.len() >= 4); // At least block count

        Ok(())
    }

    #[test]
    fn test_fse_compression_decompression_roundtrip() -> Result<()> {
        let config = FseConfig::default();
        let mut encoder = FseEncoder::new(config.clone())?;
        let mut decoder = FseDecoder::with_config(config)?;

        // Test with various data patterns
        let test_cases = vec![
            b"Hello, world!".to_vec(),
            b"AAAAAAAAAA".to_vec(),           // High redundancy
            (0..=255u8).collect::<Vec<u8>>(), // All byte values
            b"The quick brown fox jumps over the lazy dog".repeat(10),
        ];

        for original_data in test_cases {
            // Compress
            let compressed = encoder.compress(&original_data)?;
            assert!(!compressed.is_empty());

            // Decompress
            let decompressed = decoder.decompress(&compressed)?;

            // Verify roundtrip: FSE is an entropy codec and must be lossless
            assert_eq!(original_data, decompressed);

            encoder.reset();
            decoder.reset();
        }

        Ok(())
    }

    #[test]
    fn test_fse_state_management() -> Result<()> {
        let mut frequencies = [0u32; 256];
        for i in 0..10 {
            frequencies[i] = (10 - i) as u32; // Decreasing frequencies
        }

        let config = FseConfig::default();
        let table = FseTable::new(&frequencies, &config)?;

        // Test state transitions
        let mut state = 1u16 << config.table_log;
        let mut _bit_buffer = 0u64;
        let mut _bit_count = 0u8;

        for symbol in 0..5u8 {
            if let Some((new_state, _bits_needed)) = table.encode_symbol(symbol, state as u64) {
                assert!(new_state > 0, "Invalid new state: {}", new_state);

                // Test renormalization (simplified for now)
                state = (new_state % (1u64 << 16)).max(1) as u16;
            }
        }

        Ok(())
    }

    #[test]
    fn test_fse_truncated_input_decoding() {
        let mut decoder = FseDecoder::new();

        let truncated_data = vec![0u8; 3];
        let res = decoder.decompress(&truncated_data);
        assert!(res.is_err());
    }

    #[test]
    fn test_fse_renormalize_decode_rejects_partial_trailing_block() {
        let config = FseConfig::default();
        let frequencies = [1u32; 256];
        let table = FseTable::new(&frequencies, &config).unwrap();

        // 2 bytes remain (< BLOCK_SIZE = 4). The encoder only writes whole
        // 4-byte blocks, so this payload is corrupt. The old byte-wise read
        // produced (100 << 8) | 0x34 = 25652 < RANS_L and returned it as
        // Some, so the decoder kept going on an unnormalized state.
        let input_bytes = vec![0x12, 0x34];
        let mut pos = 2;
        let res = table.renormalize_decode(100, &input_bytes, &mut pos);
        assert!(res.is_none(), "partial trailing block must be rejected");

        // Input exhausted with x < RANS_L is the encoder's warm-up from
        // state 1 seen in reverse; it must still pass through untouched.
        let mut pos = 0;
        assert_eq!(
            table.renormalize_decode(100, &input_bytes, &mut pos),
            Some(100)
        );
        assert_eq!(pos, 0);

        // A zero state is never produced by the encoder; no `.max(1)` clamp.
        let mut pos = 0;
        assert_eq!(table.renormalize_decode(0, &input_bytes, &mut pos), None);
    }

    #[test]
    fn test_fse_decompress_malformed_headers() {
        let mut decoder = FseDecoder::new();
        // Empty data returns empty vec
        assert_eq!(decoder.decompress(&[]).unwrap(), Vec::<u8>::new());
        // Single mode with truncated size (< 4 bytes body)
        assert!(decoder.decompress(&[FSE_MODE_SINGLE, 10, 0, 0]).is_err());
        // Single mode with invalid table log
        assert!(
            decoder
                .decompress(&[FSE_MODE_SINGLE, 10, 0, 0, 0, 0x02])
                .is_err()
        );
        // Parallel mode truncated before block count
        assert!(decoder.decompress(&[FSE_MODE_PARALLEL, 1, 0]).is_err());
        // Parallel mode with 0 blocks
        assert!(
            decoder
                .decompress(&[FSE_MODE_PARALLEL, 0, 0, 0, 0])
                .is_err()
        );
        // Parallel mode with truncated block sizes
        assert!(
            decoder
                .decompress(&[FSE_MODE_PARALLEL, 2, 0, 0, 0, 10, 0])
                .is_err()
        );
        // Unknown mode
        assert!(decoder.decompress(&[0xEE, 1, 2, 3]).is_err());
    }

    #[test]
    fn test_fse_malformed_zero_payload_and_fixed_point_streams_rejected_fast() {
        // S2-F1 RED test:
        // 1. 22-byte and 21-byte malformed inputs from fuzz_fse_decompress corpus
        //    that previously spent ~1s spinning in a zero-bit fixed point (412M and 278M iterations)
        //    and returned Ok(...) instead of Err.
        let corpus_22 = [
            245u8, 46, 144, 144, 24, 10, 1, 0, 0, 0, 0, 1, 35, 0, 0, 115, 0, 0, 0, 35, 0, 0,
        ];
        let corpus_21 = [
            245u8, 148, 144, 144, 16, 10, 1, 0, 0, 0, 0, 35, 0, 0, 115, 0, 0, 0, 35, 0, 0,
        ];

        let mut decoder = FseDecoder::new();
        let start = std::time::Instant::now();
        assert!(
            decoder.decompress(&corpus_22).is_err(),
            "malformed 22-byte 1-symbol stream claiming 412 MB must be rejected"
        );
        assert!(
            decoder.decompress(&corpus_21).is_err(),
            "malformed 21-byte 1-symbol stream claiming 278 MB must be rejected"
        );
        assert!(
            start.elapsed().as_millis() < 50,
            "rejection must be O(1), took {:?}",
            start.elapsed()
        );

        // 2. Multi-symbol table (num_symbols = 2) with 0 compressed payload bytes
        //    claiming 10,000,000 bytes of output. Previously hit state=1 fixed point
        //    for symbol_0 and spun 10M times returning Ok.
        let mut crafted_multi = vec![0xF5u8]; // FSE_MODE_SINGLE
        crafted_multi.extend_from_slice(&10_000_000u32.to_le_bytes());
        crafted_multi.push(12u8); // table_log
        crafted_multi.extend_from_slice(&2u16.to_le_bytes()); // 2 symbols
        crafted_multi.push(b'A');
        crafted_multi.extend_from_slice(&2048u32.to_le_bytes());
        crafted_multi.push(b'B');
        crafted_multi.extend_from_slice(&2048u32.to_le_bytes());
        crafted_multi.extend_from_slice(&1u64.to_le_bytes()); // state = 1, 0 payload bytes

        let start2 = std::time::Instant::now();
        assert!(
            decoder.decompress(&crafted_multi).is_err(),
            "multi-symbol stream claiming 10 MB with 0 payload bytes must be rejected"
        );
        assert!(
            start2.elapsed().as_millis() < 50,
            "rejection must be fast, took {:?}",
            start2.elapsed()
        );
    }

    #[test]
    fn test_fse_stats_entropy_matches_current_payload_in_non_adaptive_and_dict_modes() -> Result<()>
    {
        // Pre-train a non-adaptive encoder (`realtime()` sets `adaptive: false`)
        // on a large skewed 8,192-byte corpus.
        let mut encoder = FseEncoder::new(FseConfig::realtime())?;
        let mut training = Vec::with_capacity(8192);
        for i in 0..8192 {
            training.push((i % 16) as u8);
        }
        encoder.analyze_frequencies(&training)?;

        // 1. Compress a >= 100-byte payload with a different length and symbol distribution.
        let payload_large: Vec<u8> = (0..256).map(|i| (i % 4) as u8).collect();
        let _ = encoder.compress(&payload_large)?;
        let expected_large = EntropyStats::calculate_entropy(&payload_large);
        assert!(
            (encoder.stats().entropy - expected_large).abs() < 1e-12,
            "non-adaptive >= 100B entropy = {}, expected = {}",
            encoder.stats().entropy,
            expected_large
        );

        // 2. Compress a < 100-byte payload (uncompressed fallback path).
        let payload_small: Vec<u8> = (0..64).map(|i| (i % 4) as u8).collect();
        let _ = encoder.compress(&payload_small)?;
        let expected_small = EntropyStats::calculate_entropy(&payload_small);
        assert!(
            (encoder.stats().entropy - expected_small).abs() < 1e-12,
            "non-adaptive < 100B entropy = {}, expected = {}",
            encoder.stats().entropy,
            expected_small
        );

        // 3. Dictionary-assisted adaptive encoder must also compute entropy of `data`
        //    rather than `data + dictionary`.
        let dict = vec![0xFFu8; 4096];
        let mut dict_encoder = FseEncoder::with_dictionary(FseConfig::default(), dict)?;
        let _ = dict_encoder.compress(&payload_large)?;
        assert!(
            (dict_encoder.stats().entropy - expected_large).abs() < 1e-12,
            "dictionary encoder entropy = {}, expected = {}",
            dict_encoder.stats().entropy,
            expected_large
        );

        Ok(())
    }

    #[test]
    fn test_t35_r1_fse_worst_case_renorm_density_chunk_headroom() -> Result<()> {
        // Build a non-adaptive table where symbol `1` has the minimum normalized frequency
        // (freq = 1 out of 4096) and symbol `0` has freq = 4095. Encoding an all-`1` payload
        // gives the maximum possible 12-bit/symbol state growth and renorm density (~3/8
        // renorms/symbol, expanding output by ~1.5x across full 4096-symbol chunks).
        let cfg = FseConfig {
            adaptive: false,
            ..FseConfig::default()
        };
        let mut encoder = FseEncoder::new(cfg.clone())?;
        let mut training = vec![0u8; 4095];
        training.push(1u8);
        encoder.analyze_frequencies(&training)?;
        let table = encoder.table.as_ref().expect("table initialized");
        assert_eq!(table.frequencies[1], 1);
        assert_eq!(table.frequencies[0], 4095);

        let payload_len = if cfg!(miri) { 4096 } else { 12_289 };
        let payload = vec![1u8; payload_len];
        let compressed = encoder.compress(&payload)?;
        // Confirm worst-case renorm emission actually expanded the stream (~1.5 bytes/symbol).
        assert!(
            compressed.len() > payload_len,
            "expected freq=1 worst-case payload to expand via heavy renorms (got {} <= {})",
            compressed.len(),
            payload_len
        );
        let mut decoder = FseDecoder::new();
        let decoded = decoder.decompress(&compressed)?;
        assert_eq!(decoded, payload);

        // Also drive `encode_rans_chunks` directly from the maximum valid pre-renorm state
        // (`(1 << 48) - 1`) on a full 4096-symbol chunk of `freq = 1` symbols, exercising
        // immediate alternating 2-symbol renorms (`2^48 -> 2^16 -> 2^28 -> 2^40 -> renorm`)
        // and verifying `debug_assert!(local_pos + 4 <= CHUNK_HEADROOM)` holds throughout.
        let mut raw_out = Vec::new();
        let mut state = (1u64 << 48) - 1;
        let chunk = vec![1u8; 4096];
        let enc_syms = encoder.table.as_ref().unwrap().enc_symbols;
        FseEncoder::encode_rans_chunks::<false>(&chunk, &enc_syms, &mut raw_out, &mut state)?;
        assert!(raw_out.len() <= 4096 * 2);
        assert!(
            raw_out.len() >= 6144,
            "expected >= 1536 renorms (6144 bytes) in 4096 freq=1 symbols, got {}",
            raw_out.len()
        );

        Ok(())
    }
}
