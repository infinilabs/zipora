# Zipora Persisted Binary Format Specification (`C2.1` / `G13`)

Every persisted binary format in `zipora` obeys two mandatory invariants:

1. **Explicit Little-Endian Wire Layout**: All multi-byte integers on disk or in serialized byte slices are encoded and decoded exclusively via `to_le_bytes()` / `from_le_bytes()`. Native struct pointer casting (`*const Header as *const u8`) is forbidden on persisted bytes.
2. **Bounded Header & Payload Validation**: Every persisted container validates magic/version/range fields and bounds all lengths and counts against remaining input bytes before allocation.

---

## 1. Summary Inventory of Persisted Formats

| # | Format / Type | Source File | Magic / Signature | Version | Flags / Config Bytes | Header Length |
|---|---------------|-------------|-------------------|---------|----------------------|---------------|
| 1 | `FileHeaderBase` + `BlobStoreFileFooter` | `src/blob_store/file_header.rs` | `magic_len = 17` (`@0`), `"terark-blob-store\0\0"` (`@1..20`) | `format_version: u16` LE (`@62..64`) | `checksum_type: u8` (`@61`), `footer_length = 64u32` LE (`@60..64`) | `80 B` header + `64 B` footer |
| 2 | `SortedUintVec` (`ZSUV`) | `src/blob_store/sorted_uint_vec.rs` | `"ZSUV"` (`@0..4`, `0x5655_535A`) | `1` (`u8` `@4`) | `[log2_block_units: u8 @5][offset_width: u8 @6][sample_width: u8 @7]` | `32 B` |
| 3 | `ZipOffsetBlobStore` | `src/blob_store/zip_offset.rs` | `"zipora-blob-store\0\0\0"` (`@0..20`) | `1` (`u16` LE `@62..64`) | `[log2_block_units: u8 @80][checksum_level: u8 @81][compress_level: u8 @82]` | `128 B` header + `64 B` footer |
| 4 | `Dictionary` | `src/entropy/dictionary.rs` | `entry_count: u32` LE (`@0..4`) | `1` (stream param `min/max_match_length`) | Sorted by `sequence`; per-entry `[seq_len: u16 LE][seq][offset: u32 LE][length: u32 LE]` | `4 B` + `10 B + seq_len` per entry |
| 5 | `ZoSortedStrVec` (`ZOSV`) | `src/containers/specialized/zo_sorted_str_vec.rs` | `"ZOSV"` (`@0..4`, `0x5653_4F5A`) | `1` (`u16` LE `@4..6`) | `0x0011` (`u16` LE `@6..8`: bit 0 = LE, bit 4 = 64-bit width) | `16 B` |
| 6 | `VarInt` (`LEB128` / `ZigZag`) | `src/io/var_int.rs`, `src/io/var_int_variants.rs` | Self-delimiting (`0x80` MSB continuation bit) | `1` | Little-endian 7-bit groups (`u32`/`u64`), ZigZag `(n << 1) ^ (n >> 63)` for signed | `1–5 B` (`u32`) / `1–10 B` (`u64`) |
| 7 | `MmapVecHeader` (`MMAP_VEC`) | `src/memory/mmap_vec.rs` | `0x4D4D_4150_5F56_4543` (`u64` LE `@0..8`, bytes `b"CEV_PAMM"`) | `2` (`u16` LE `@8..10`) | `0x0011` (`u16` LE `@10..12`: bit 0 = LE, bit 4 = 64-bit header field width) | `80 B` (padded to `align_of::<T>()`) |
| 8 | `ZReorderMap` | `src/blob_store/reorder_map.rs` | `sign` validated in `{-1i64, 1i64}` (`@8..16`) | `1` | `[size: u64 LE @0..8][sign: i64 LE @8..16]` + 5-byte 40-bit `(base << 1) \| is_single` + optional unsigned `var_uint` run-length stream | `16 B` |
| 9 | `Huffman4x` (`ZH4X`) | `src/entropy/huffman_4x.rs` | `"ZH4X"` (`@0..4`) | `1` (`u8` `@4`) | `flags` (`@5`, bits `0..2`: `0`=empty, `1`=RLE, `2`=raw, `3`=4-stream Huffman; bits `2..8`=0) | `10 B` (+ mode-3 table & `3 × u32 LE` stream lengths) |
| 10 | `Tans` (`ZTNS`) | `src/entropy/tans.rs` | `"ZTNS"` (`@0..4`) | `1` (`u8` `@4`) | `flags` (`@5`, bits `0..2`: `0`=empty, `1`=RLE, `2`=raw, `3`=4-state `table_log=11` tANS; bits `2..8`=0) | `10 B` (+ mode-3 32 B bitmap, 12-bit counts, `4 × u16 LE` states) |
| 11 | `MinimalDawg` (`ZMDW`) | `src/fsa/minimal_dawg.rs` | `"ZMDW"` (`@0..4`) | `1` (`u8` `@4`) | `flags = 0` (`@5`), `reserved = 0u16 LE` (`@6..8`) | `20 B` (+ last-byte-addressed acyclic DFA state payload) |

---

## 2. Exact Byte Layouts (Verified Against Serializer Code)

### 2.1 `FileHeaderBase` (80 B) and `BlobStoreFileFooter` (64 B)
**Source**: [`src/blob_store/file_header.rs`](../src/blob_store/file_header.rs)

#### `FileHeaderBase` (80 bytes, little-endian)
| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..1` | 1 B | `u8` | `magic_len` | `17` (`MAGIC_STR_LEN`) |
| `1..20` | 19 B | `[u8; 19]` | `magic` | `b"terark-blob-store\0\0"` |
| `20..40` | 20 B | `[u8; 20]` | `class_name` | NUL-padded ASCII class name (max 19 chars + NUL) |
| `40..48` | 8 B | `u64` LE | `file_size` | `file_size.to_le_bytes()` |
| `48..56` | 8 B | `u64` LE | `unzip_size` | `unzip_size.to_le_bytes()` |
| `56..64` | 8 B | `u64` LE | `packed_records_field` | `(records & 0xFF_FFFF_FFFF) \| ((checksum_type as u64) << 40) \| ((format_version as u64) << 48)` (`56..61` = 40-bit `records`, `61` = `checksum_type`, `62..64` = `format_version: u16` LE) |
| `64..72` | 8 B | `u64` LE | `packed_dict_field` | `global_dict_size & 0xFF_FFFF_FFFF` |
| `72..80` | 8 B | `[u8; 8]` | `padding` | `[0u8; 8]` |

#### `BlobStoreFileFooter` (64 bytes, little-endian)
| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..8` | 8 B | `u64` LE | `zip_data_xxhash` | `zip_data_xxhash.to_le_bytes()` |
| `8..16` | 8 B | `u64` LE | `file_xxhash` | `file_xxhash.to_le_bytes()` |
| `16..56` | 40 B | `[u8; 40]` | `reserved` | `[0u8; 40]` |
| `56..60` | 4 B | `u32` LE | `padding` | `0u32.to_le_bytes()` |
| `60..64` | 4 B | `u32` LE | `footer_length` | `64u32.to_le_bytes()` (`[0x40, 0x00, 0x00, 0x00]`) |

---

### 2.2 `SortedUintVec` (`ZSUV`, 32 B Header)
**Source**: [`src/blob_store/sorted_uint_vec.rs`](../src/blob_store/sorted_uint_vec.rs) (`write_to` / `read_from`)

| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..4` | 4 B | `[u8; 4]` | `magic` | `b"ZSUV"` (`SERIAL_MAGIC`) |
| `4..5` | 1 B | `u8` | `version` | `1` (`SERIAL_VERSION`) |
| `5..6` | 1 B | `u8` | `log2_block_units` | `self.config.log2_block_units` (`6` or `7`) |
| `6..7` | 1 B | `u8` | `offset_width` | `self.config.offset_width` (`1..=32`) |
| `7..8` | 1 B | `u8` | `sample_width` | `self.config.sample_width` (`1..=64`) |
| `8..16` | 8 B | `u64` LE | `size` | `(self.size as u64).to_le_bytes()` |
| `16..24` | 8 B | `u64` LE | `index_len` | `(self.index.len() as u64).to_le_bytes()` |
| `24..32` | 8 B | `u64` LE | `data_len` | `(self.data.len() as u64).to_le_bytes()` |
| `32..32+index_len` | `index_len` | `[u8]` | `index` | Packed block-minimum samples (`num_blocks * sample_width` bits) |
| `32+index_len..32+index_len+data_len` | `data_len` | `[u8]` | `data` | Packed per-element block deltas (`size * offset_width` bits) |

---

### 2.3 `ZipOffsetBlobStore` (128 B Header + Content + Padding + `ZSUV` + 64 B Footer)
**Source**: [`src/blob_store/zip_offset.rs`](../src/blob_store/zip_offset.rs) (`FileHeader::to_bytes` / `from_bytes`, `save_to_writer`)

#### `FileHeader` (128 bytes, `HEADER_SIZE = 128`)
| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..20` | 20 B | `[u8; 20]` | `magic` | `*b"zipora-blob-store\0\0\0"` (`MAGIC_SIGNATURE`) |
| `20..40` | 20 B | `[u8; 20]` | `class_name` | `*b"ZipOffsetBlobStore\0\0"` (`CLASS_NAME`) |
| `40..48` | 8 B | `u64` LE | `file_size` | `file_size.to_le_bytes()` |
| `48..56` | 8 B | `u64` LE | `unzip_size` | `unzip_size.to_le_bytes()` |
| `56..64` | 8 B | `u64` LE | `records_checksum_version` | `(records & 0xFF_FFFF_FFFF) \| ((checksum_type as u64) << 40) \| ((1u64) << 48)` (`records = offsets.len()`) |
| `64..72` | 8 B | `u64` LE | `content_bytes` | `content_bytes.to_le_bytes()` |
| `72..80` | 8 B | `u64` LE | `offsets_bytes` | `offsets_bytes.to_le_bytes()` |
| `80..81` | 1 B | `u8` | `offsets_log2_block_units` | `config.offset_config.log2_block_units` |
| `81..82` | 1 B | `u8` | `checksum_level` | `config.checksum_level` (`0..=3`) |
| `82..83` | 1 B | `u8` | `compress_level` | `config.compress_level` |
| `83..128` | 45 B | `[u8; 45]` | `_padding` | `[0u8; 45]` |

#### File Body & 64 B Footer (`FOOTER_SIZE = 64`)
- `128..128 + content_bytes`: Record payload bytes (`content`).
- `128 + content_bytes..128 + content_bytes + content_padding`: `content_padding = (16 - (content_bytes % 16)) % 16` zero bytes.
- `.. + offsets_bytes`: Serialized `SortedUintVec` (`ZSUV`) section when `offsets_bytes > 0`.
- Final `64 B`: `[content_crc32c: u32 LE @0..4][reserved: [u8; 60] = 0 @4..64]`.

---

### 2.4 `Dictionary` (`src/entropy/dictionary.rs`)
**Source**: [`src/entropy/dictionary.rs`](../src/entropy/dictionary.rs) (`Dictionary::serialize` / `deserialize`)

| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..4` | 4 B | `u32` LE | `entry_count` | `(self.entries.len() as u32).to_le_bytes()` |
| Per entry (`0..2`) | 2 B | `u16` LE | `seq_len` | `(sequence.len() as u16).to_le_bytes()` |
| Per entry (`2..2+seq_len`) | `seq_len` B | `[u8]` | `sequence` | Raw sequence bytes (entries ordered lexicographically by `sequence`) |
| Per entry (`2+seq_len..6+seq_len`) | 4 B | `u32` LE | `offset` | `entry.offset.to_le_bytes()` |
| Per entry (`6+seq_len..10+seq_len`) | 4 B | `u32` LE | `length` | `entry.length.to_le_bytes()` |

---

### 2.5 `ZoSortedStrVec` (`ZOSV` v1, 16 B Header)
**Source**: [`src/containers/specialized/zo_sorted_str_vec.rs`](../src/containers/specialized/zo_sorted_str_vec.rs) (`to_bytes` / `from_bytes`)

| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..4` | 4 B | `[u8; 4]` | `magic` | `*b"ZOSV"` (`0x5653_4F5A`) |
| `4..6` | 2 B | `u16` LE | `version` | `1u16.to_le_bytes()` |
| `6..8` | 2 B | `u16` LE | `flags` | `0x0011u16.to_le_bytes()` (bit 0 = LE, bit 4 = 64-bit header field width) |
| `8..12` | 4 B | `u32` LE | `count` | `u32::try_from(self.len)?.to_le_bytes()` |
| `12..16` | 4 B | `u32` LE | `payload_len` | `u32::try_from(payload.len())?.to_le_bytes()` |
| `16..16+payload_len` | `payload_len` B | `[u32 LE, utf8]*` | `entries` | `count` entries of `[str_len: u32 LE][utf8_bytes: str_len B]` |

---

### 2.6 `VarInt` (`LEB128` / `ZigZag`)
**Source**: [`src/io/var_int.rs`](../src/io/var_int.rs), [`src/io/var_int_variants.rs`](../src/io/var_int_variants.rs)

| Variant | Wire Encoding |
|---------|---------------|
| `VarInt::encode(u64)` / `encode_u32(u32)` | 7-bit little-endian groups (`byte & 0x7F`); bit 7 (`0x80`) set on all bytes except the final byte (`1..=10 B` for `u64`, `1..=5 B` for `u32`). |
| `VarInt::encode_signed(i64)` | ZigZag mapping `((value << 1) ^ (value >> 63)) as u64` encoded as unsigned `LEB128`. |
| `encode_u32_sequence` / `encode_u64_sequence` | `[count: VarInt u64][v_0: VarInt]...[v_{count-1}: VarInt]`. |
| `encode_delta_sequence` | `[count: VarInt u64][first: VarInt u64][ZigZag(v_i - v_{i-1}): VarInt u64]...` with wrapping arithmetic. |

---

### 2.7 `MmapVecHeader` (`MMAP_VEC` v2, 80 B Header)
**Source**: [`src/memory/mmap_vec.rs`](../src/memory/mmap_vec.rs) (`MmapVecHeader`)

| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..8` | 8 B | `u64` LE | `magic` | `0x4D4D_4150_5F56_4543u64.to_le_bytes()` (wire bytes `b"CEV_PAMM"`) |
| `8..10` | 2 B | `u16` LE | `version` | `2u16.to_le_bytes()` (`MMAP_VEC_VERSION`) |
| `10..12` | 2 B | `u16` LE | `flags` | `0x0011u16.to_le_bytes()` (`MMAP_VEC_FLAGS`: bit 0 = LE, bit 4 = 64-bit header field width) |
| `12..16` | 4 B | `u32` LE | `element_size` | `(size_of::<T>() as u32).to_le_bytes()` |
| `16..24` | 8 B | `u64` LE | `length` | `length.to_le_bytes()` (`length <= capacity`) |
| `24..32` | 8 B | `u64` LE | `capacity` | `capacity.to_le_bytes()` (validated via `capacity.checked_mul(size_of::<T>())`) |
| `32..80` | 48 B | `[u8; 48]` | `reserved` | `[0u8; 48]` |

Element payload starts at `data_offset::<T>() = 80.div_ceil(align_of::<T>().max(1)) * align_of::<T>().max(1)`.

---

### 2.8 `ZReorderMap` (16 B Header + 40-Bit Tagged-Word & Unsigned `var_uint` Run Stream)
**Source**: [`src/blob_store/reorder_map.rs`](../src/blob_store/reorder_map.rs) (`ZReorderMapBuilder::write_sequence`, `ZReorderMap::read_entry`)

| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..8` | 8 B | `u64` LE | `size` | `(size as u64).to_le_bytes()` (`size <= usize::MAX / 100`, `MAX_REASONABLE_SIZE`) |
| `8..16` | 8 B | `i64` LE | `sign` | `sign.to_le_bytes()` (`1i64` for ascending runs or `-1i64` for descending runs) |
| `16..` (per entry) | 5 B | `[u8; 5]` (`u40` LE) | `encoded` | Low 5 bytes of `((base_value as u64) << 1) \| (is_single as u64)` in little-endian (`base_value <= 0x7F_FFFF_FFFF`); bit 0 (`is_single`) = `1` for `seq_length == 1`, `0` for `seq_length > 1` |
| Immediately after `encoded` when `is_single == 0` | `1..=10 B` | `var_uint` (`LEB128` `u64`) | `seq_length` | Unsigned `LEB128` (`read_var_uint` / `write_var_uint`) encoding `seq_length` (`1 <= seq_length <= remaining_elements`), yielding `seq_length` values stepping by `sign`. Stream terminates without an EOF sentinel once `size` total elements have been decoded |

---

### 2.9 `Huffman4x` (`ZH4X` v1, 10 B Common Header + 4-Stream Canonical Huffman)
**Source**: [`src/entropy/huffman_4x.rs`](../src/entropy/huffman_4x.rs) (`Huffman4xWorkspace::{compress_into, decompress_into}`)

| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..4` | 4 B | `[u8; 4]` | `magic` | `b"ZH4X"` |
| `4..5` | 1 B | `u8` | `version` | `1` |
| `5..6` | 1 B | `u8` | `flags` | Bits `0..2`: `0` = empty, `1` = RLE, `2` = raw passthrough, `3` = 4-stream Huffman; bits `2..8` must be `0` |
| `6..10` | 4 B | `u32` LE | `original_len` | Uncompressed byte length (max block size `64 MiB` on compress and default decompress) |
| `10..` (mode `1`) | 1 B | `u8` | `rle_symbol` | Repeated byte (`original_len >= 1`, no trailing bytes) |
| `10..` (mode `2`) | `original_len` B | `[u8]` | `raw_payload` | Uncompressed bytes verbatim |
| `10..12` (mode `3`) | 2 B | `[u8; 2]` | `max_bits`, `max_symbol` | `max_bits ∈ 1..=11`, `max_symbol ∈ 0..=255` (`original_len >= 4`) |
| `12..` (mode `3`) | `(max_symbol + 1).div_ceil(2)` B | nibbles | `packed_lens` | Low nibble = even symbol, high nibble = odd symbol (unused final high nibble must be `0`); Kraft sum `== 1 << max_bits` |
| Next `12 B` (mode `3`) | 12 B | `[u32 LE; 3]` | `stream_lens[0..3]` | Byte lengths of streams `0..3` (each `>= 1`; `s3_len` derived and checked `>= 1`) |
| Remaining (mode `3`) | `s0+s1+s2+s3` B | 4 bitstreams | `streams[0..4]` | 4 backward canonical bitstreams with MSB sentinel `1` bit; quarter split `q = original_len / 4` (streams `0..3` decode `q`, stream `3` decodes `original_len - 3*q`). Pre-allocation check: `original_len <= total_stream_bits`. |

---

### 2.10 `Tans` (`ZTNS` v1, 10 B Common Header + 4-State `table_log = 11` tANS)
**Source**: [`src/entropy/tans.rs`](../src/entropy/tans.rs) (`TansWorkspace::{compress_into, decompress_into}`)

| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..4` | 4 B | `[u8; 4]` | `magic` | `b"ZTNS"` |
| `4..5` | 1 B | `u8` | `version` | `1` |
| `5..6` | 1 B | `u8` | `flags` | Bits `0..2`: `0` = empty, `1` = RLE, `2` = raw passthrough, `3` = 4-state `table_log = 11` tANS; bits `2..8` must be `0` |
| `6..10` | 4 B | `u32` LE | `original_len` | Uncompressed byte length (max block size `64 MiB` on compress and default decompress) |
| `10..` (mode `1`/`2`) | `1 B` / `original_len B` | `[u8]` | `rle`/`raw` | Identical to `ZH4X` modes `1`/`2` |
| `10..42` (mode `3`) | 32 B | `[u8; 32]` | `presence_bitmap` | Bit `s & 7` of byte `s >> 3` = `1` iff symbol `s` is present (`>= 2` symbols, `original_len >= 4`) |
| Next `(k*12).div_ceil(8) B` | packed 12-bit | `[u12; k]` | `norm_counts` | Pairs `(a, b)` packed into 3 B (`[a & 0xFF, (a>>8 & 0xF) \| (b & 0xF)<<4, b>>4]`; odd tail 2 B with high nibble `0`); each `1..2048`, sum `== 2048` |
| Next `8 B` (mode `3`) | 8 B | `[u16 LE; 4]` | `initial_states` | 4 initial states, each `< 2048` |
| Remaining (mode `3`) | `>= 1 B` | bitstream | `bitstream` | Single shared backward bitstream with MSB sentinel `1` bit. Ascending-slot `DTable` (`step = 1283`) guarantees `new_state < s` on every `0`-bit step. Pre-allocation check: `original_len <= stream_bits + 4` when `max_freq <= 1024`, else `original_len <= (stream_bits + 4) * 2048`. |

---

### 2.11 `MinimalDawg` (`ZMDW` v1, 20 B Header + Last-Byte-Addressed Acyclic DFA)
**Source**: [`src/fsa/minimal_dawg.rs`](../src/fsa/minimal_dawg.rs) (`MinimalDawgBuilder::finish`, `MinimalDawg::from_bytes`)

`MinimalDawg` encodes a static sorted set of byte keys as a last-byte-addressed acyclic DFA built via online suffix-state deduplication over a bounded 4-way set-associative MRU registry (default `reg_bits = 16`, configurable `10..=24`). The emitted automaton is **minimal when the registry holds every state, otherwise near-minimal**.

#### 20-Byte Little-Endian Header & Valid `root_offset == 0` Contract

| Offset | Size | Type | Field | Exact Encoding |
|--------|------|------|-------|----------------|
| `0..4` | 4 B | `[u8; 4]` | `magic` | `b"ZMDW"` (`MINIMAL_DAWG_MAGIC`) |
| `4..5` | 1 B | `u8` | `version` | `1` (`MINIMAL_DAWG_VERSION`) |
| `5..6` | 1 B | `u8` | `flags` | `0` (non-zero rejected) |
| `6..8` | 2 B | `u16` LE | `reserved` | `0u16.to_le_bytes()` (non-zero rejected) |
| `8..16` | 8 B | `u64` LE | `num_keys` | Distinct key count (`usize::try_from(num_keys)` checked on load) |
| `16..20` | 4 B | `u32` LE | `root_offset` | Payload-relative byte offset of the last byte of the root state |

Two distinct valid images carry `root_offset == 0`:

| Case | `num_keys` | Payload (`L` bytes) | `root_offset` | Validation Rule |
|------|------------|---------------------|---------------|-----------------|
| Empty DAWG (`[]`) | `0` | `[]` (`L = 0`) | `0` | Accepted immediately (`num_states = 0`, `20 B`). Any `num_keys == 0` with `L > 0` or `root_offset != 0` is rejected. |
| Singleton empty key (`[b""]`) | `1` | `[0x00]` (`L = 1`) | `0` | `root_offset == L - 1 == 0`; passes through Pass 1 + Pass 2 (`num_states = 1`, `21 B`). |
| General non-empty (`num_keys >= 1`) | `>= 1` | `L >= 2`, `payload[0] == 0x00` | `L - 1` | `L <= u32::MAX`, `root_offset == L - 1`, validated via Pass 1 + Pass 2. |

#### Last-Byte-Addressed State Classes (5 Valid Classes)

Every state occupies a contiguous byte span `[start..=addr]` with its tag byte at the highest offset `addr`. Tag bytes are interpreted **only** at state ends (`0x00` is a valid transition label or delta byte inside multi-byte states, and is forbidden as a state-end tag at any `addr > 0`). Every transition target satisfies `target < start`, structurally enforcing acyclicity.

| Tag Range | Class | Layout (`[start..=addr]`) | Semantics & Constraints |
|-----------|-------|---------------------------|-------------------------|
| `0x00` | Singleton final leaf | `[0x00]` (`1 B`) | `is_final = true`, `0` transitions. Valid only at `addr == 0`; forbidden as a state-end tag at `addr > 0`. |
| `0x01..=0x5F` | `OneTransNext` | `[tag]` (`1 B`) | `is_final = false`, `label = tag + 0x1F` (`0x20..=0x7E`), `target = addr - 1`. Requires `addr >= 1`. |
| `0x60..=0x7F` | Reserved | — | Rejected by `from_bytes` in v1. |
| `0x80..=0xBF` | `OneTransToLeaf` | `[tag]` (`1 B`) | `is_final = false`, `label = LEAF_DECODE_LUT[tag - 0x80]`, `target = 0`. Requires `addr >= 1`. |
| `0xC0..=0xCF` | `OneTransGeneral` | `[delta: w B][label: 1 B][tag: 1 B]` | Bit `0` = `is_final`; bits `1..4` = `w_code ∈ 0..=5` (`0`: `w = 0`, `target = start - 1 == addr - 2`; `1..=4`: `w = w_code`, LE `delta ∈ 1..=start`, `target = start - delta`; `5`: `w = 0`, `target = 0`; `6..=7` reserved/rejected). Requires `start >= 1`. Any `u8` (including `0x00`) is valid for `label`. |
| `0xD0..=0xDF` | `Multi` | `[deltas: (1 or n) * w B][labels: n B][n_minus_2: 1 B][tag: 1 B]` | `n_minus_2 <= 254` (`n = n_minus_2 + 2 ∈ 2..=256`; `n_minus_2 == 255` rejected before computing `state_len`). Bit `0` = `is_final`; bits `1..3` = `w - 1` (`w ∈ 1..=4`); bit `3` = `shared_target` (`1` delta shared by all `n` labels if `1`, else `n` deltas). `labels` must be strictly ascending (`0x00` allowed first); each LE `delta ∈ 1..=start`, `target = start - delta`. Requires `start >= 1`. |
| `0xE0..=0xFF` | Reserved | — | Rejected by `from_bytes` in v1. |

#### Frozen 64-Byte `OneTransToLeaf` Bijection (`0x80..=0xBF`)

| Tag Range | Count | Decoded Label Bytes | Notes |
|-----------|-------|---------------------|-------|
| `0x80..=0x99` | 26 | `0x61..=0x7A` (`'a'..='z'`) | Lowercase ASCII letters in order |
| `0x9A..=0xA3` | 10 | `0x30..=0x39` (`'0'..='9'`) | ASCII decimal digits in order |
| `0xA4..=0xBD` | 26 | `0x41..=0x5A` (`'A'..='Z'`) | Uppercase ASCII letters in order |
| `0xBE` | 1 | `0x2F` (`'/'`) | Path separator |
| `0xBF` | 1 | `0x5F` (`'_'`) | Identifier underscore |
| All other 192 bytes | 192 | Sentinel `0x00` in encode LUT | Not representable as `OneTransToLeaf` |

#### Canonical Encoder Precedence (Deterministic Wire Output)

| State Shape | Precedence Rule |
|-------------|-----------------|
| `transitions.is_empty()` (`is_final == true`) | Reuse singleton leaf `addr = 0` without emitting bytes. |
| Unary (`transitions.len() == 1`) at `start >= 1` | 1. `!is_final && target == 0 && LEAF_ENCODE_LUT[label] != 0` → `1 B` `OneTransToLeaf`. 2. Else `!is_final && target == start - 1 && (0x20..=0x7E).contains(&label)` → `1 B` `OneTransNext` (`tag = label - 0x1F`). 3. Else `OneTransGeneral`: `target == 0` → `w_code = 5` (`[label, 0xCA \| is_final]`, chosen ahead of `w_code = 0` when `start == 1`); else `target == start - 1` → `w_code = 0` (`[label, 0xC0 \| is_final]`); else `delta = start - target >= 2` with minimal `w ∈ 1..=4`. |
| Multi (`2..=256` transitions) at `start >= 1` | `shared = all targets equal`; `max_delta = max_i (start - target_i) >= 1`; minimal `w ∈ 1..=4`; emit `1` or `n` LE deltas, strictly ascending `labels`, `(n - 2) as u8`, and `0xD0 \| (shared << 3) \| ((w - 1) << 1) \| is_final`. |

#### 2-Pass Validation & Temporary Requested Storage (`from_bytes`)

| Payload Size `L` | Pass 1 (Right-to-Left Scan) | Pass 2 (Bottom-Up Path Count) | Exact Temporary Requested Array Storage (Excl. Allocator Metadata) |
|------------------|-----------------------------|-------------------------------|--------------------------------------------------------------------|
| `L = 0` | Empty header check (`num_keys == 0`, `root_offset == 0`) | Skipped | `0 B` |
| `1 <= L <= 64` | Partitions `[0..L)` right-to-left into `S <= L` states, marking ends in a stack `u64` scalar mask (`0 B` heap, no rank table); checks opcodes, lengths, ascending labels, `delta ∈ 1..=start`, and `0x00` strictly at `addr == 0`. | Iterates a working copy of the immutable `u64` mask; resolves each target via `(valid_ends & (1u64 << target)) != 0` and `(valid_ends & ((1u64 << target) - 1)).count_ones()`; accumulates `path_counts: Vec<u64>` with `checked_mul`/`checked_add`; verifies `path_counts.last() == Some(header.num_keys)`. | `8 * S` bytes (strictly `<= 8 * S + floor(5 * L / 8)`) |
| `L > 64` | Same state partition into heap `valid_ends: Vec<u64>` (`words = ceil(L / 64)`) allocated with `try_reserve_exact`. | Builds `block_rank: Vec<u32>` (`4 * words` B) and `path_counts: Vec<u64>` (`8 * S` B) with `try_reserve_exact`; resolves each target against immutable `valid_ends` + `block_rank`; accumulates checked `u64` path counts and reconciles root count with `header.num_keys`. | `8 * S + 12 * ceil(L / 64)` bytes (`1.5 bits/byte` overhead asymptotically as `L -> ∞`; strictly `<= 8 * S + 5 * L / 8` for every `L >= 65`) |

---

## 3. Format & Stream Parameter Ledger (`S4-R5`)

The following wire/stream format updates were introduced in Stage 2–3 (pre-stable 4.2.0):

1. **FSE (`src/entropy/fse.rs`, `d6ad3e3`)**:
   - Encoder initial state changed from `1` to `INITIAL_STATE = 4096` (`TOTFREQ`) to eliminate zero-bit fixed points (`state < freq_0` with `start == 0`).
   - Single-symbol FSE headers store `original_size` in the normalized frequency slot and emit a 0-byte bitstream payload (`O(1)` decode).
2. **`MmapVecHeader` (`src/memory/mmap_vec.rs`, `62540be`)**:
   - Replaced native-struct pointer cast with explicit 80-byte little-endian byte serialization, bumped `MMAP_VEC_VERSION` from `1` to `2`, and set portable `MMAP_VEC_FLAGS = 0x0011`.
3. **Entropy Blob Stores (`src/blob_store/entropy.rs`, `53d05d2`)**:
   - `HuffmanBlobStore`, `RansBlobStore`, and `DictionaryBlobStore` wrap each stored record in a 5-byte frame `[flag: u8][uncompressed_len: u32 LE][payload]` (`flag = 0` uncompressed, `flag = 1` compressed) and reject records exceeding `u32::MAX` bytes at `put`.
4. **Dictionary & PA-Zip Stream Format Parameters (`src/entropy/dictionary.rs`, `src/compression/dict_zip/compressor.rs`)**:
   - `DictionaryCompressor` and `OptimizedDictionaryCompressor`: `min_match_length` and `max_match_length` are stream format parameters enforced on `decompress`; `OptimizedDictionaryCompressor` uses `flag = 0` (literal), `flag = 1` (local sliding-window back-reference in `data`), and `flag = 2` (dictionary offset in `self.text`).
   - `PaZipCompressor`: `local_config.max_match_length` is a stream format parameter enforced on `decompress` (`length <= local_config.max_match_length.max(256)`).
