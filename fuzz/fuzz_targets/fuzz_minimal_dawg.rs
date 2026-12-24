//! Fuzz MinimalDawg (ZMDW v1) decoder and sorted builder round-trip with arbitrary bytes.
#![no_main]
use libfuzzer_sys::fuzz_target;
use zipora::fsa::MinimalDawg;

fuzz_target!(|data: &[u8]| {
    // 1. Untrusted wire-image decode path
    if let Ok(dawg) = MinimalDawg::from_bytes(data) {
        assert_eq!(dawg.as_bytes(), data);
        assert_eq!(dawg.mem_size(), data.len());
        assert_eq!(dawg.is_empty(), dawg.len() == 0);

        let _ = dawg.contains(&[]);
        let _ = dawg.contains(data);
        if let Some(s) = data.get(..1) {
            let _ = dawg.contains(s);
        }
        if let Some(s) = data.get(..4) {
            let _ = dawg.contains(s);
        }
        if let Some(s) = data.get(..16) {
            let _ = dawg.contains(s);
        }

        // Bounded iteration check (at most 64 keys — diamond-DAG OOM/timeout guard)
        let mut prev: Option<Vec<u8>> = None;
        for k in dawg.iter().take(64) {
            if let Some(ref p) = prev {
                assert!(
                    p < &k,
                    "MinimalDawg::iter must yield strictly ascending keys"
                );
            }
            assert!(
                dawg.contains(&k),
                "MinimalDawg::contains must return true for iterated key"
            );
            prev = Some(k);
        }

        // Full enumeration & prefix checks only on small key counts (<= 256)
        if dawg.len() <= 256 {
            let all_keys: Vec<Vec<u8>> = dawg.iter().collect();
            assert_eq!(all_keys.len(), dawg.len());
            assert_eq!(dawg.keys_with_prefix(&[]), all_keys);

            let pfx_byte = all_keys
                .iter()
                .find_map(|k| k.first().copied())
                .or_else(|| data.first().copied())
                .unwrap_or(0);
            let pfx = [pfx_byte];
            let expected_pfx: Vec<Vec<u8>> = all_keys
                .iter()
                .filter(|k| k.starts_with(&pfx))
                .cloned()
                .collect();
            assert_eq!(dawg.keys_with_prefix(&pfx), expected_pfx);
        }
    }

    // 2. Builder round-trip path: split on 0xFF (capped at 64 keys, each <= 64 B),
    // sort while keeping duplicates to exercise Ok(false) deduplication.
    let mut keys: Vec<&[u8]> = data
        .split(|&b| b == 0xFF)
        .take(64)
        .map(|k| &k[..k.len().min(64)])
        .collect();
    keys.sort();
    let dawg = MinimalDawg::build_from_sorted(&keys).expect("valid sorted bounded keys must build");
    let parsed =
        MinimalDawg::from_bytes(dawg.as_bytes()).expect("built MinimalDawg must round-trip");
    assert_eq!(parsed, dawg);
    keys.dedup();
    let expected: Vec<Vec<u8>> = keys.iter().map(|k| k.to_vec()).collect();
    assert_eq!(dawg.len(), expected.len());
    assert_eq!(dawg.iter().collect::<Vec<_>>(), expected);
});
