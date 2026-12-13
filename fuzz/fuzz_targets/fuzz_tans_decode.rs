//! Fuzz Tans (ZTNS v1) decoder with fully arbitrary bytes.
#![no_main]
use libfuzzer_sys::fuzz_target;
use zipora::entropy::tans_decompress_with_limit;

fuzz_target!(|data: &[u8]| {
    let _ = tans_decompress_with_limit(data, 16 * 1024 * 1024);
});
