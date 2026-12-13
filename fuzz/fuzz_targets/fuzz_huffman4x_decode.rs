//! Fuzz Huffman4x (ZH4X v1) decoder with fully arbitrary bytes.
#![no_main]
use libfuzzer_sys::fuzz_target;
use zipora::entropy::huffman4x_decompress_with_limit;

fuzz_target!(|data: &[u8]| {
    let _ = huffman4x_decompress_with_limit(data, 16 * 1024 * 1024);
});
