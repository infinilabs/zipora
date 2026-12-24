//! Wave 2.2: `MinimalDawg` vs `fst::Set` (`0.4.7`) and
//! `CsppTrie::build_from_sorted` vs `qp_trie::Trie` (`0.8.2`), plus same-run
//! `CsppTrie::insert` internal reference (30 timing rows, 1 vs 1 fairness).
//!
//! Mirrors `benches/competitors/tries.rs`: every implementation is benchmarked
//! on **1 trie instance** alive at a time, with identical sorted datasets,
//! `lookup_batch = (n / 250).max(1_000).min(n.max(1))`, and identical
//! `BijectivePerm` query streams.

use std::collections::BTreeMap;
use std::hint::black_box;

use fst::Set as FstSet;
use qp_trie::Trie as QpTrie;
use zipora::fsa::MinimalDawg;
use zipora::fsa::cspp_trie::CsppTrie;

use crate::common::*;

fn mallinfo_used_bytes() -> Option<usize> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: `libc::mallinfo2` is thread-safe and reads glibc allocator statistics by value.
        let mi = unsafe { libc::mallinfo2() };
        Some(mi.uordblks.saturating_add(mi.hblkhd))
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        None
    }
}

struct TrieLookupCtx<'a> {
    dist_idx: usize,
    n: usize,
    lookup_batch: usize,
    warm_perm: &'a BijectivePerm,
    perm: &'a BijectivePerm,
    lookup_params: BenchParams,
}

/// Untimed runtime verification executed outside timed closures for every built
/// trie instance (both lookup instances and the final build-only instance).
fn verify_trie_lookup<F>(ctx: &TrieLookupCtx<'_>, label: &str, contains_fn: &F)
where
    F: Fn(&[u8]) -> bool,
{
    assert!(
        ctx.n > 0 && ctx.n.checked_add(256).is_some_and(|end| end <= 10_000_000),
        "{label}: trie_keys={} out of disjoint negative-probe range",
        ctx.n
    );

    let mut found = 0usize;
    ctx.perm.for_each_slice(0, ctx.lookup_batch, |id| {
        if contains_trie_key_by_id(ctx.dist_idx, id, contains_fn) {
            found += 1;
        }
    });
    assert_eq!(
        found, ctx.lookup_batch,
        "{label}: positive lookup verification failed ({found} != {})",
        ctx.lookup_batch
    );

    let mut false_positives = 0usize;
    for id in ctx.n..ctx.n + 256 {
        if contains_trie_key_by_id(ctx.dist_idx, id, contains_fn) {
            false_positives += 1;
        }
    }
    if contains_fn(b"") {
        false_positives += 1;
    }

    let mut key_buf = [0u8; 43];
    let key_len = match ctx.dist_idx {
        0 => {
            let k = make_url_path_key(0);
            key_buf[..42].copy_from_slice(&k);
            42
        }
        1 => {
            let k = make_random_16b_key(0);
            key_buf[..16].copy_from_slice(&k);
            16
        }
        _ => {
            let k = make_shared_prefix_key(0);
            key_buf[..32].copy_from_slice(&k);
            32
        }
    };
    // 1-byte-truncated member key
    if contains_fn(&key_buf[..key_len - 1]) {
        false_positives += 1;
    }
    // 1-byte-extended member key
    key_buf[key_len] = b'x';
    if contains_fn(&key_buf[..key_len + 1]) {
        false_positives += 1;
    }
    // Mutated-prefix key (`b"zzz/..."`, provably disjoint from all 3 distributions)
    key_buf[..4].copy_from_slice(b"zzz/");
    if contains_fn(&key_buf[..key_len]) {
        false_positives += 1;
    }

    assert_eq!(
        false_positives, 0,
        "{label}: negative probe verification had {false_positives} false positives"
    );
}

fn run_trie_lookup_bench<F>(
    records: &mut Vec<BenchRecord>,
    name: &str,
    ctx: &TrieLookupCtx<'_>,
    contains_fn: F,
) where
    F: Fn(&[u8]) -> bool,
{
    if !should_run_bench(name) {
        return;
    }
    maybe_repin_self_within_ccd();
    let mut warm = 0usize;
    for w_burst in 0..8usize {
        let w_start = w_burst * ctx.lookup_batch;
        ctx.warm_perm
            .for_each_slice(w_start, ctx.lookup_batch, |id| {
                if contains_trie_key_by_id(ctx.dist_idx, id, &contains_fn) {
                    warm += 1;
                }
            });
    }
    black_box(warm);

    measure_bench(records, "tries", name, "ns/op", ctx.lookup_params, || {
        let start = current_burst_index() * ctx.lookup_batch;
        let mut found = 0usize;
        ctx.perm.for_each_slice(start, ctx.lookup_batch, |id| {
            if contains_trie_key_by_id(ctx.dist_idx, id, &contains_fn) {
                found += 1;
            }
        });
        debug_assert_eq!(found, ctx.lookup_batch);
        black_box(found);
    });
}

pub fn bench_v52_tries(
    records: &mut Vec<BenchRecord>,
    space: &mut BTreeMap<String, f64>,
    sizes: SuiteSizes,
) {
    let n = sizes.trie_keys;
    let lookup_batch = (n / 250).max(1_000).min(n.max(1));
    trim_allocator_arena();

    for dist_idx in 0..3usize {
        let dist_label = match dist_idx {
            0 => "url_paths",
            1 => "random_16b",
            _ => "shared_prefix",
        };
        let dawg_build_name = format!("tries/minimal_dawg/{dist_label}/build_sorted");
        let dawg_lookup_name = format!("tries/minimal_dawg/{dist_label}/lookup");
        let fst_build_name = format!("tries/fst/{dist_label}/build_sorted");
        let fst_lookup_name = format!("tries/fst/{dist_label}/lookup");
        let cspp_sorted_build_name = format!("tries/cspp_sorted/{dist_label}/build_sorted");
        let cspp_sorted_lookup_name = format!("tries/cspp_sorted/{dist_label}/lookup");
        let cspp_insert_build_name = format!("tries/cspp_insert/{dist_label}/build");
        let cspp_insert_lookup_name = format!("tries/cspp_insert/{dist_label}/lookup");
        let qp_build_name = format!("tries/qp_trie/{dist_label}/build");
        let qp_lookup_name = format!("tries/qp_trie/{dist_label}/lookup");

        let run_dawg = should_run_any(&[&dawg_build_name, &dawg_lookup_name]);
        let run_fst = should_run_any(&[&fst_build_name, &fst_lookup_name]);
        let run_cspp_sorted = should_run_any(&[&cspp_sorted_build_name, &cspp_sorted_lookup_name]);
        let run_cspp_insert = should_run_any(&[&cspp_insert_build_name, &cspp_insert_lookup_name]);
        let run_qp = should_run_any(&[&qp_build_name, &qp_lookup_name]);
        if !run_dawg && !run_fst && !run_cspp_sorted && !run_cspp_insert && !run_qp {
            continue;
        }

        maybe_repin_self_within_ccd();
        let perm = BijectivePerm::new(n, SEED_BASE ^ 0x0500 ^ (dist_idx as u64));
        let warm_perm = BijectivePerm::new(n, SEED_BASE ^ 0x0550 ^ (dist_idx as u64));
        let num_keys = n as u64;

        let mut lookup_params =
            BenchParams::heavy(num_keys, lookup_batch as u64, 14).with_threshold(9.0);
        lookup_params.warmup_calls = 10;
        lookup_params.bursts_per_trial = 18;

        let mut build_params = BenchParams::heavy(num_keys, num_keys, 3);
        build_params.warmup_calls = 1;
        build_params.bursts_per_trial = 1;

        let lookup_ctx = TrieLookupCtx {
            dist_idx,
            n,
            lookup_batch,
            warm_perm: &warm_perm,
            perm: &perm,
            lookup_params,
        };

        // 1. Zipora MinimalDawg (1 instance)
        if run_dawg {
            let mut slot_mem = None;
            if should_run_bench(&dawg_build_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_slices = packed.slices();
                let mut dawg_slot: Option<MinimalDawg> = None;
                measure_bench_with_setup(
                    records,
                    "tries",
                    &dawg_build_name,
                    "ns/key",
                    build_params,
                    &mut dawg_slot,
                    |slot| {
                        let _ = slot.take();
                    },
                    |slot| {
                        let d =
                            MinimalDawg::build_from_sorted(black_box(&key_slices).iter().copied())
                                .expect("MinimalDawg::build_from_sorted failed");
                        black_box(d.len());
                        *slot = Some(d);
                    },
                );
                let dawg = dawg_slot
                    .as_ref()
                    .expect("minimal_dawg build_sorted produced no instance");
                assert_eq!(dawg.len(), n);
                verify_trie_lookup(&lookup_ctx, &dawg_build_name, &|k| dawg.contains(k));
                slot_mem = Some(dawg.mem_size());
                drop(dawg_slot);
                drop(key_slices);
                drop(packed);
                trim_allocator_arena();
            }
            let mem_sz = if should_run_bench(&dawg_lookup_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_slices = packed.slices();
                let dawg = MinimalDawg::build_from_sorted(key_slices.iter().copied())
                    .expect("MinimalDawg::build_from_sorted failed");
                assert_eq!(dawg.len(), n);
                drop(key_slices);
                drop(packed);
                trim_allocator_arena();
                let sz = dawg.mem_size();
                verify_trie_lookup(&lookup_ctx, &dawg_lookup_name, &|k| dawg.contains(k));
                run_trie_lookup_bench(records, &dawg_lookup_name, &lookup_ctx, |k| {
                    dawg.contains(k)
                });
                drop(dawg);
                trim_allocator_arena();
                sz
            } else {
                slot_mem.expect("minimal_dawg space metric missing")
            };
            record_space_metric(
                space,
                &format!("tries/minimal_dawg_{dist_label}_bytes_per_key"),
                mem_sz as f64 / n.max(1) as f64,
            );
            record_space_metric(
                space,
                &format!("tries/minimal_dawg_{dist_label}_total_bytes"),
                mem_sz as f64,
            );
        }

        // 2. Competitor: fst::Set 0.4.7 (1 instance)
        if run_fst {
            let mut slot_bpk = None;
            if should_run_bench(&fst_build_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_slices = packed.slices();
                let mut fst_slot: Option<FstSet<Vec<u8>>> = None;
                measure_bench_with_setup(
                    records,
                    "tries",
                    &fst_build_name,
                    "ns/key",
                    build_params,
                    &mut fst_slot,
                    |slot| {
                        let _ = slot.take();
                    },
                    |slot| {
                        let set = FstSet::from_iter(black_box(&key_slices).iter().copied())
                            .expect("fst::Set::from_iter failed");
                        black_box(set.len());
                        *slot = Some(set);
                    },
                );
                let set = fst_slot
                    .as_ref()
                    .expect("fst build_sorted produced no instance");
                assert_eq!(set.len(), n);
                verify_trie_lookup(&lookup_ctx, &fst_build_name, &|k| set.contains(k));
                slot_bpk = Some(set.as_fst().size() as f64 / n.max(1) as f64);
                drop(fst_slot);
                drop(key_slices);
                drop(packed);
                trim_allocator_arena();
            }
            let fst_bpk = if should_run_bench(&fst_lookup_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_slices = packed.slices();
                let fst_set = FstSet::from_iter(key_slices.iter().copied())
                    .expect("fst::Set::from_iter failed");
                assert_eq!(fst_set.len(), n);
                drop(key_slices);
                drop(packed);
                trim_allocator_arena();
                let bpk = fst_set.as_fst().size() as f64 / n.max(1) as f64;
                verify_trie_lookup(&lookup_ctx, &fst_lookup_name, &|k| fst_set.contains(k));
                run_trie_lookup_bench(records, &fst_lookup_name, &lookup_ctx, |k| {
                    fst_set.contains(k)
                });
                drop(fst_set);
                trim_allocator_arena();
                bpk
            } else {
                slot_bpk.expect("fst space metric missing")
            };
            record_space_metric(
                space,
                &format!("tries/fst_{dist_label}_bytes_per_key"),
                fst_bpk,
            );
        }

        // 3. Zipora CsppTrie::build_from_sorted (1 instance)
        if run_cspp_sorted {
            let mut slot_stats = None;
            if should_run_bench(&cspp_sorted_build_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_slices = packed.slices();
                let mut cspp_slot: Option<CsppTrie> = None;
                measure_bench_with_setup(
                    records,
                    "tries",
                    &cspp_sorted_build_name,
                    "ns/key",
                    build_params,
                    &mut cspp_slot,
                    |slot| {
                        let _ = slot.take();
                    },
                    |slot| {
                        let c = CsppTrie::build_from_sorted(black_box(&key_slices))
                            .expect("CsppTrie::build_from_sorted failed");
                        black_box(c.num_words());
                        *slot = Some(c);
                    },
                );
                let c = cspp_slot
                    .as_ref()
                    .expect("cspp_sorted build_sorted produced no instance");
                assert_eq!(c.num_words(), n);
                assert_eq!(c.mem_frag_size(), 0);
                verify_trie_lookup(&lookup_ctx, &cspp_sorted_build_name, &|k| c.contains(k));
                let st = c.mem_get_stat();
                let bpk =
                    st.used_size.saturating_sub(st.frag_size) as f64 / c.num_words().max(1) as f64;
                slot_stats = Some((bpk, c.mem_frag_size()));
                drop(cspp_slot);
                drop(key_slices);
                drop(packed);
                trim_allocator_arena();
            }
            let (cspp_bpk, cspp_frag) = if should_run_bench(&cspp_sorted_lookup_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_slices = packed.slices();
                let cspp = CsppTrie::build_from_sorted(&key_slices)
                    .expect("CsppTrie::build_from_sorted failed");
                assert_eq!(cspp.num_words(), n);
                assert_eq!(cspp.mem_frag_size(), 0);
                drop(key_slices);
                drop(packed);
                trim_allocator_arena();
                let st = cspp.mem_get_stat();
                let bpk = st.used_size.saturating_sub(st.frag_size) as f64
                    / cspp.num_words().max(1) as f64;
                let frag = cspp.mem_frag_size();
                verify_trie_lookup(&lookup_ctx, &cspp_sorted_lookup_name, &|k| cspp.contains(k));
                run_trie_lookup_bench(records, &cspp_sorted_lookup_name, &lookup_ctx, |k| {
                    cspp.contains(k)
                });
                drop(cspp);
                trim_allocator_arena();
                (bpk, frag)
            } else {
                slot_stats.expect("cspp_sorted space metric missing")
            };
            record_space_metric(
                space,
                &format!("tries/cspp_sorted_{dist_label}_bytes_per_key"),
                cspp_bpk,
            );
            record_space_metric(
                space,
                &format!("tries/cspp_sorted_{dist_label}_frag_bytes"),
                cspp_frag as f64,
            );
        }

        // 4. Same-run internal reference: CsppTrie::insert (1 instance)
        if run_cspp_insert {
            let mut slot_stats = None;
            if should_run_bench(&cspp_insert_build_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_len = packed.key_len;
                let mut cspp_slot: Option<CsppTrie> = None;
                measure_bench_with_setup(
                    records,
                    "tries",
                    &cspp_insert_build_name,
                    "ns/key",
                    build_params,
                    &mut cspp_slot,
                    |slot| {
                        let _ = slot.take();
                    },
                    |slot| {
                        let mut c = CsppTrie::new(0);
                        for k in packed.data.chunks_exact(key_len) {
                            c.insert(black_box(k));
                        }
                        black_box(c.num_words());
                        *slot = Some(c);
                    },
                );
                let c = cspp_slot
                    .as_ref()
                    .expect("cspp_insert build produced no instance");
                assert_eq!(c.num_words(), n);
                verify_trie_lookup(&lookup_ctx, &cspp_insert_build_name, &|k| c.contains(k));
                let st = c.mem_get_stat();
                let bpk =
                    st.used_size.saturating_sub(st.frag_size) as f64 / c.num_words().max(1) as f64;
                slot_stats = Some((bpk, c.mem_frag_size()));
                drop(cspp_slot);
                drop(packed);
                trim_allocator_arena();
            }
            let (cspp_bpk, cspp_frag) = if should_run_bench(&cspp_insert_lookup_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_len = packed.key_len;
                let mut cspp = CsppTrie::new(0);
                for k in packed.data.chunks_exact(key_len) {
                    cspp.insert(k);
                }
                assert_eq!(cspp.num_words(), n);
                drop(packed);
                trim_allocator_arena();
                let st = cspp.mem_get_stat();
                let bpk = st.used_size.saturating_sub(st.frag_size) as f64
                    / cspp.num_words().max(1) as f64;
                let frag = cspp.mem_frag_size();
                verify_trie_lookup(&lookup_ctx, &cspp_insert_lookup_name, &|k| cspp.contains(k));
                run_trie_lookup_bench(records, &cspp_insert_lookup_name, &lookup_ctx, |k| {
                    cspp.contains(k)
                });
                drop(cspp);
                trim_allocator_arena();
                (bpk, frag)
            } else {
                slot_stats.expect("cspp_insert space metric missing")
            };
            record_space_metric(
                space,
                &format!("tries/cspp_insert_{dist_label}_bytes_per_key"),
                cspp_bpk,
            );
            record_space_metric(
                space,
                &format!("tries/cspp_insert_{dist_label}_frag_bytes"),
                cspp_frag as f64,
            );
        }

        // 5. Competitor: qp_trie::Trie<&[u8], ()> 0.8.2 (1 instance)
        if run_qp {
            let mut slot_space = None;
            if should_run_bench(&qp_build_name) {
                trim_allocator_arena();
                maybe_repin_self_within_ccd();
                let (_, packed) = gen_trie_distribution(dist_idx, n);
                let key_len = packed.key_len;
                let raw_key_bytes = packed.data.len();
                trim_allocator_arena();
                let before_slot = mallinfo_used_bytes().expect("mallinfo2 unavailable for qp_trie");
                let mut qp_slot: Option<QpTrie<&[u8], ()>> = None;
                measure_bench_with_setup(
                    records,
                    "tries",
                    &qp_build_name,
                    "ns/key",
                    build_params,
                    &mut qp_slot,
                    |slot| {
                        let _ = slot.take();
                    },
                    |slot| {
                        let mut trie = QpTrie::new();
                        for k in packed.data.chunks_exact(key_len) {
                            trie.insert(black_box(k), ());
                        }
                        black_box(trie.count());
                        *slot = Some(trie);
                    },
                );
                let after_slot = mallinfo_used_bytes().expect("mallinfo2 unavailable for qp_trie");
                let heap_delta = after_slot
                    .checked_sub(before_slot)
                    .filter(|&d| d > 0)
                    .expect("qp_trie mallinfo2 heap delta must be positive");
                let trie = qp_slot
                    .as_ref()
                    .expect("qp_trie build produced no instance");
                assert_eq!(trie.count(), n);
                verify_trie_lookup(&lookup_ctx, &qp_build_name, &|k| trie.contains_key(k));
                slot_space = Some((before_slot, after_slot, raw_key_bytes, heap_delta));
                drop(qp_slot);
                drop(packed);
                trim_allocator_arena();
            }
            let (qp_before, qp_after, qp_raw_key_bytes, qp_heap_delta) =
                if should_run_bench(&qp_lookup_name) {
                    trim_allocator_arena();
                    maybe_repin_self_within_ccd();
                    let (_, packed) = gen_trie_distribution(dist_idx, n);
                    let key_len = packed.key_len;
                    let raw_key_bytes = packed.data.len();
                    trim_allocator_arena();
                    let before_build =
                        mallinfo_used_bytes().expect("mallinfo2 unavailable for qp_trie");
                    let mut qp_trie = QpTrie::new();
                    for k in packed.data.chunks_exact(key_len) {
                        qp_trie.insert(k, ());
                    }
                    let after_build =
                        mallinfo_used_bytes().expect("mallinfo2 unavailable for qp_trie");
                    let heap_delta = after_build
                        .checked_sub(before_build)
                        .filter(|&d| d > 0)
                        .expect("qp_trie mallinfo2 heap delta must be positive");
                    assert_eq!(qp_trie.count(), n);
                    verify_trie_lookup(&lookup_ctx, &qp_lookup_name, &|k| qp_trie.contains_key(k));
                    run_trie_lookup_bench(records, &qp_lookup_name, &lookup_ctx, |k| {
                        qp_trie.contains_key(k)
                    });
                    drop(qp_trie);
                    drop(packed);
                    trim_allocator_arena();
                    (before_build, after_build, raw_key_bytes, heap_delta)
                } else {
                    slot_space.expect("qp_trie space metric missing")
                };
            record_space_metric(
                space,
                &format!("tries/qp_trie_{dist_label}_mallinfo_before_bytes"),
                qp_before as f64,
            );
            record_space_metric(
                space,
                &format!("tries/qp_trie_{dist_label}_mallinfo_after_bytes"),
                qp_after as f64,
            );
            record_space_metric(
                space,
                &format!("tries/qp_trie_{dist_label}_raw_key_bytes"),
                qp_raw_key_bytes as f64,
            );
            record_space_metric(
                space,
                &format!("tries/qp_trie_{dist_label}_heap_delta_bytes"),
                qp_heap_delta as f64,
            );
            record_space_metric(
                space,
                &format!("tries/qp_trie_{dist_label}_bytes_per_key"),
                (qp_heap_delta + qp_raw_key_bytes) as f64 / n.max(1) as f64,
            );
        }
    }
}
