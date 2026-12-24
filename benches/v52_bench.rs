//! Dedicated Zipora v5.2 Head-to-Head Benchmark Suite (Option A).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

mod common;
mod v52;

use common::*;
use v52::*;

fn write_json(path: &Path, report: &CompetitorBenchReport) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let json = serde_json::to_string_pretty(report).unwrap();
    fs::write(path, json).unwrap();
    eprintln!("Wrote v52 benchmark report to {}", path.display());
}

fn main() {
    init_bench_allocator_policy();
    let args: Vec<String> = std::env::args().collect();
    let smoke_mode = args.iter().any(|a| a == "--smoke")
        || std::env::var("ZIPORA_BENCH_SMOKE").as_deref() == Ok("1");
    let save_baseline = args.iter().any(|a| a == "--save-baseline")
        || std::env::var("ZIPORA_BENCH_SAVE_BASELINE").as_deref() == Ok("1")
        || std::env::var("UPDATE_BASELINE").as_deref() == Ok("1");
    let custom_out: Option<PathBuf> = args
        .windows(2)
        .find(|w| w[0] == "--output" || w[0] == "--json")
        .map(|w| PathBuf::from(&w[1]))
        .or_else(|| std::env::var("ZIPORA_BENCH_OUT").ok().map(PathBuf::from));
    let cli_filter: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--filter" || w[0] == "--only")
        .map(|w| w[1].clone())
        .or_else(|| {
            args.iter()
                .find_map(|a| a.strip_prefix("--filter=").map(str::to_string))
        });
    init_bench_filter(cli_filter);

    let thp_on = args.iter().any(|a| a == "--thp-on")
        || matches!(
            std::env::var("ZIPORA_BENCH_THP").as_deref(),
            Ok("1") | Ok("on") | Ok("true")
        );
    if !thp_on {
        disable_transparent_hugepages_for_self();
    }
    let logical_cores = hardware_logical_cores();
    let primary_core = select_primary_core(logical_cores);
    pin_current_thread_to_core(primary_core);
    init_self_pin_tracker(primary_core, logical_cores);
    if has_active_filter() {
        wait_for_quiet_host_and_repin(12_000, true);
    }

    let mut records = Vec::with_capacity(96);
    let mut space_metrics = BTreeMap::new();
    let sizes = if smoke_mode {
        SuiteSizes::smoke()
    } else {
        SuiteSizes::spec()
    };
    let tier = if smoke_mode { "smoke" } else { "spec" };
    let cat_filter = std::env::var("ZIPORA_BENCH_CAT").ok();
    let run_cat = |cat: &str| -> bool { should_run_category(cat, cat_filter.as_deref()) };
    let suite_start = Instant::now();

    if run_cat("rank_select") {
        trim_allocator_arena();
        bench_v52_rank_select(&mut records, &mut space_metrics, sizes);
        maybe_repin_self_within_ccd();
    }
    if run_cat("int_codecs") {
        trim_allocator_arena();
        bench_v52_int_codecs(&mut records, &mut space_metrics, sizes);
        maybe_repin_self_within_ccd();
    }
    if run_cat("entropy") {
        trim_allocator_arena();
        bench_v52_entropy(&mut records, &mut space_metrics, sizes);
        maybe_repin_self_within_ccd();
    }
    if run_cat("search") {
        trim_allocator_arena();
        bench_v52_search(&mut records, &mut space_metrics, sizes);
        maybe_repin_self_within_ccd();
    }
    if run_cat("tries") {
        trim_allocator_arena();
        bench_v52_tries(&mut records, &mut space_metrics, sizes);
        maybe_repin_self_within_ccd();
    }

    flush_prealloc_space_metrics(&mut space_metrics);
    let elapsed = suite_start.elapsed();
    let mut host_metadata = collect_host_metadata(primary_core);
    host_metadata.runner_command = format!(
        "RUSTFLAGS=\"{}\" cargo bench --locked --bench v52_bench && python3 scripts/bench_compare.py --suite v52_bench --confirm-retries 5",
        host_metadata.rustflags
    );
    let same_run_comparisons = build_v52_comparisons(&records, &space_metrics);

    eprintln!(
        "=== Completed {} v52 benchmarks ({} comparisons, tier={}) in {:.2}s ===",
        records.len(),
        same_run_comparisons.len(),
        tier,
        elapsed.as_secs_f64()
    );

    let report = CompetitorBenchReport {
        suite: "v52_bench".to_string(),
        tier: tier.to_string(),
        seed: SEED_BASE,
        entropy_block_source: ENTROPY_BLOCK_SOURCE.to_string(),
        host_metadata: host_metadata.clone(),
        competitor_configs: build_competitor_configs_for(&[
            "vers-vecs",
            "bitm",
            "bitpacking",
            "zstd_huf0",
            "zstd_fse",
            "huffman-compress",
            "constriction",
            "tantivy",
            "fst",
            "qp-trie",
        ]),
        dataset_sizes: sizes.to_map(),
        space_metrics,
        same_run_comparisons,
        benchmarks: records,
    };

    let default_out = if smoke_mode {
        PathBuf::from("target/bench/v52_smoke_bench.json")
    } else if has_active_filter() || cat_filter.is_some() {
        PathBuf::from("target/bench/v52_bench_filtered.json")
    } else {
        PathBuf::from("target/bench/v52_bench.json")
    };
    let latest_out = custom_out.unwrap_or(default_out);
    write_json(&latest_out, &report);

    if save_baseline
        && !smoke_mode
        && !has_active_filter()
        && cat_filter.is_none()
        && !report.benchmarks.is_empty()
    {
        let baseline_path = PathBuf::from(format!(
            "benches/baselines/{}/v52_bench.json",
            host_metadata.host
        ));
        write_json(&baseline_path, &report);
    }
}
