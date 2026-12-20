//! `#![forbid(unsafe_code)]` zero-dependency CLI for compiling, inspecting, and querying
//! 64B-aligned zero-copy `.bby2` Babylea knowledge shards.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::process::ExitCode;

use std::time::Instant;

use babylea_core::{
    AssocEdgeKind, BibaTier, BorrowedShard, PrefillMode, ResonanceConfig, SpanStore, TurnSession,
    VocabProjection, motif_simhash_from_text,
};

/// Parses a line-oriented corpus (`.tsv` or lightweight key-value / Babelea export lines) into a `SpanStore`.
///
/// Supported line formats (ignoring blank lines and `#` comments):
/// 1. Tab-separated 6-7 columns:
///    `entity \t trigger_prefix \t active_value \t expired_pipe_list \t priming_pipe_list \t biba_tier [\t skeleton_desc]`
/// 2. Causal edge directive:
///    `@edge \t src_entity \t dst_entity \t causal|structural|stigmergy \t weight_q8`
pub fn compile_corpus_str(corpus: &str, max_hamming: u32) -> Result<SpanStore, String> {
    let mut store = SpanStore::new();
    let mut entity_to_id: Vec<(String, u32)> = Vec::new();
    let mut deferred_edges: Vec<(String, String, AssocEdgeKind, u8)> = Vec::new();

    for (lineno, raw_line) in corpus.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = raw_line.split('\t').collect();
        if cols[0].trim() == "@edge" {
            if cols.len() < 5 {
                return Err(format!("line {}: @edge requires 5 tab columns", lineno + 1));
            }
            let kind = parse_edge_kind(cols[3].trim())
                .ok_or_else(|| format!("line {}: unknown edge kind '{}'", lineno + 1, cols[3]))?;
            let weight: u8 = cols[4]
                .trim()
                .parse()
                .map_err(|_| format!("line {}: invalid weight_q8", lineno + 1))?;
            deferred_edges.push((
                cols[1].trim().to_owned(),
                cols[2].trim().to_owned(),
                kind,
                weight,
            ));
            continue;
        }

        if cols.len() < 6 {
            return Err(format!(
                "line {}: span row requires >= 6 tab columns (got {})",
                lineno + 1,
                cols.len()
            ));
        }
        let entity = cols[0].trim();
        let trigger_prefix = cols[1];
        let active_value = cols[2].trim();
        let expired = split_pipes(cols[3]);
        let priming = split_pipes(cols[4]);
        let biba = parse_biba(cols[5].trim())
            .ok_or_else(|| format!("line {}: invalid biba tier '{}'", lineno + 1, cols[5]))?;
        let motif = if cols.len() >= 7 && !cols[6].trim().is_empty() {
            motif_simhash_from_text(cols[6].trim())
        } else {
            0
        };

        let id = store.add_span(
            entity,
            trigger_prefix,
            active_value,
            expired,
            priming,
            motif,
            biba,
        );
        entity_to_id.push((entity.to_owned(), id));
    }

    for (src_name, dst_name, kind, w) in deferred_edges {
        let src = entity_to_id
            .iter()
            .find(|(k, _)| k == &src_name)
            .map(|(_, id)| *id)
            .ok_or_else(|| format!("unknown @edge source entity '{src_name}'"))?;
        let dst = entity_to_id
            .iter()
            .find(|(k, _)| k == &dst_name)
            .map(|(_, id)| *id)
            .ok_or_else(|| format!("unknown @edge target entity '{dst_name}'"))?;
        store.add_assoc_edge(src, dst, kind, w);
    }

    store.rebuild_graph(max_hamming);
    Ok(store)
}

fn split_pipes(raw: &str) -> Vec<String> {
    raw.split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "-")
        .map(ToOwned::to_owned)
        .collect()
}

fn parse_biba(s: &str) -> Option<BibaTier> {
    match s.to_ascii_lowercase().as_str() {
        "0" | "untrusted" => Some(BibaTier::Untrusted),
        "1" | "community" => Some(BibaTier::Community),
        "2" | "verified" => Some(BibaTier::Verified),
        "3" | "signed" => Some(BibaTier::Signed),
        "4" | "axiom" => Some(BibaTier::Axiom),
        _ => None,
    }
}

fn parse_edge_kind(s: &str) -> Option<AssocEdgeKind> {
    match s.to_ascii_lowercase().as_str() {
        "0" | "causal" => Some(AssocEdgeKind::Causal),
        "1" | "structural" => Some(AssocEdgeKind::StructuralIsomorphic),
        "2" | "stigmergy" => Some(AssocEdgeKind::Stigmergy),
        _ => None,
    }
}

fn print_usage() {
    eprintln!(
        "Usage:\n  babylea build <input.tsv> <output.bby2> [--max-hamming N]\n  babylea inspect <shard.bby2>\n  babylea query-sim <shard.bby2> <query>\n  babylea bench [--quick]"
    );
}

fn run_microbench(quick: bool) -> ExitCode {
    let sizes: &[usize] = &[32_000, 152_000, 256_000];
    let iters = if quick { 25usize } else { 120usize };

    let mut store = SpanStore::new();
    let n0 = store.add_span(
        "Babelea-preview",
        "version ",
        "v0.7.0-release-lts",
        vec!["v0.4.0".into()],
        vec!["uketori".into()],
        motif_simhash_from_text("latency cache stale epoch"),
        BibaTier::Signed,
    );
    let _n1 = store.add_span(
        "CDN-Edge",
        "mode ",
        "epoch-tag",
        vec![],
        vec!["surrogate".into()],
        motif_simhash_from_text("slow cdn outdated generation"),
        BibaTier::Verified,
    );
    let n2 = store.add_span(
        "Zero-Rollback",
        "fence ",
        "preventive-sieve",
        vec![],
        vec!["ssm".into()],
        0,
        BibaTier::Verified,
    );
    store.add_assoc_edge(n0, n2, AssocEdgeKind::Causal, 220);
    store.rebuild_graph(12);

    println!("=== Babylea Microbenchmark (iters={iters}) ===");
    for &v_size in sizes {
        let mut raw_vocab: Vec<Vec<u8>> = Vec::with_capacity(v_size);
        raw_vocab.push(b"Babelea-preview ".to_vec());
        raw_vocab.push(b"version ".to_vec());
        raw_vocab.push(b"v0.4.0".to_vec());
        raw_vocab.push(b"v0.7".to_vec());
        raw_vocab.push(b".0".to_vec());
        raw_vocab.push(b"-release".to_vec());
        raw_vocab.push(b"-lts".to_vec());
        raw_vocab.push(b"surrogate".to_vec());
        while raw_vocab.len() < v_size {
            raw_vocab.push(format!("t{:05x}", raw_vocab.len()).into_bytes());
        }

        let t_bind = Instant::now();
        let vp = VocabProjection::bind(&raw_vocab);
        let bind_ms = t_bind.elapsed().as_secs_f64() * 1000.0;
        let arena_kib = vp.arena_byte_len() as f64 / 1024.0;

        let mut sess = TurnSession::new(ResonanceConfig::default());
        sess.prepare_turn(&store, &vp, "Babelea-preview", PrefillMode::ZeroPrefill);
        sess.accept_raw_bytes(b"Babelea-preview is running smoothly ");

        let mut logits = vec![-2.5f32; v_size];
        logits[10] = 6.0;
        logits[11] = 1.0;

        let mut fast_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = sess.guide_logits(&mut store, &vp, &mut logits);
            fast_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        fast_us.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // Hesitation + Falsification + Speculative 4-token Splice step
        sess.accept_raw_bytes(b"Babelea-preview version ");
        let mut hes_us = Vec::with_capacity(iters);
        let mut spliced_len = 0usize;
        for _ in 0..iters {
            logits[2] = 5.1; // expired v0.4.0
            logits[3] = 5.0; // active v0.7 (margin=0.1 -> hesitation!)
            let t0 = Instant::now();
            let rep = sess.guide_logits(&mut store, &vp, &mut logits);
            hes_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            spliced_len = rep.queued_splice_tokens;
        }
        hes_us.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let p50_fast = fast_us[iters / 2];
        let p99_fast = fast_us[(iters * 99) / 100];
        let p50_hes = hes_us[iters / 2];
        let speedup = 1.0 + (spliced_len as f64) * 0.85;
        println!("vocab={v_size:7} | bind={bind_ms:6.2} ms | arena={arena_kib:7.1} KiB | ");
        println!(
            "  confident p50={p50_fast:6.1} us (p99={p99_fast:6.1} us) | hesitation+sieve p50={p50_hes:6.1} us | splice={}+1 tok (~{speedup:.2}x span tok/s)",
            spliced_len
        );
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(2);
    }

    match args[1].as_str() {
        "build" => {
            if args.len() < 4 {
                print_usage();
                return ExitCode::from(2);
            }
            let mut max_hamming = 12u32;
            let mut idx = 4;
            while idx + 1 < args.len() {
                if args[idx] == "--max-hamming"
                    && let Ok(v) = args[idx + 1].parse::<u32>()
                {
                    max_hamming = v;
                }
                idx += 2;
            }
            let text = match fs::read_to_string(&args[2]) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("failed to read '{}': {e}", args[2]);
                    return ExitCode::from(1);
                }
            };
            let store = match compile_corpus_str(&text, max_hamming) {
                Ok(st) => st,
                Err(e) => {
                    eprintln!("compile error: {e}");
                    return ExitCode::from(1);
                }
            };
            let bytes = store.to_bby2_bytes();
            if let Err(e) = fs::write(&args[3], &bytes) {
                eprintln!("failed to write '{}': {e}", args[3]);
                return ExitCode::from(1);
            }
            println!(
                "built '{}' ({} bytes, {} spans, {} edges)",
                args[3],
                bytes.len(),
                store.spans().len(),
                store.graph().edge_count()
            );
            ExitCode::SUCCESS
        }
        "inspect" => {
            if args.len() < 3 {
                print_usage();
                return ExitCode::from(2);
            }
            let raw = match fs::read(&args[2]) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to read '{}': {e}", args[2]);
                    return ExitCode::from(1);
                }
            };
            let shard = match BorrowedShard::from_bytes(&raw) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("invalid .bby2 shard: {e:?}");
                    return ExitCode::from(1);
                }
            };
            println!(
                "shard: spans={}, edges={}, bytes={}",
                shard.span_count(),
                shard.edge_count(),
                raw.len()
            );
            for id in 0..shard.span_count() {
                if let Some(sp) = shard.span(id) {
                    println!(
                        "  [{id}] {}: {}{} (biba={:?}, motif=0x{:016x})",
                        sp.entity, sp.trigger_prefix, sp.active_value, sp.biba, sp.motif_simhash
                    );
                    for e in shard.neighbors(id) {
                        println!("       -> [{}] ({:?}, w={})", e.target, e.kind, e.weight_q8);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "query-sim" => {
            if args.len() < 4 {
                print_usage();
                return ExitCode::from(2);
            }
            let raw = match fs::read(&args[2]) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to read '{}': {e}", args[2]);
                    return ExitCode::from(1);
                }
            };
            let store = match SpanStore::from_bby1_bytes(&raw, 12) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("shard error: {e:?}");
                    return ExitCode::from(1);
                }
            };
            let hits = store.search_relevant(&args[3], 6);
            println!("query '{}' -> {} direct hits", args[3], hits.len());
            for id in hits {
                if let Some(sp) = store.span(id) {
                    println!(
                        "  hit [{id}] {}: {}{}",
                        sp.entity, sp.trigger_prefix, sp.active_value
                    );
                    for e in store.graph().neighbors(id) {
                        if let Some(dst) = store.span(e.target) {
                            println!(
                                "    assoc ({:?}, w={}) -> {}: {}{}",
                                e.kind,
                                e.weight_q8,
                                dst.entity,
                                dst.trigger_prefix,
                                dst.active_value
                            );
                        }
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "bench" => {
            let quick = args.iter().any(|a| a == "--quick");
            run_microbench(quick)
        }
        _ => {
            print_usage();
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_corpus_compile_and_zero_copy_bby2_inspect_e2e() {
        let corpus = "\
# Sample Babylea corpus
Babelea-preview\tversion \tv0.7.0\tv0.4.0|v0.3.0\tuketori|biba\tsigned\tlatency cache stale epoch
CDN-Surrogate\tstrategy: \tepoch-tag\told-ttl\tsurrogate|edge\tverified\tslow cdn outdated generation
Zero-Rollback\tmode: \tpreventive-mask\t-\tssm-safe\tverified\trollback prevent sieve
@edge\tBabelea-preview\tZero-Rollback\tcausal\t210
";
        let store = compile_corpus_str(corpus, 12).expect("corpus compiles");
        assert_eq!(store.spans().len(), 3);

        let bby2 = store.to_bby2_bytes();
        let view = BorrowedShard::from_bytes(&bby2).expect("valid zero-copy .bby2");
        assert_eq!(view.span_count(), 3);

        // Cross-domain StructuralIsomorphic edge between Babelea-preview (0) and CDN-Surrogate (1)
        // must be automatically synthesized via Relational Skeleton + 4x16-bit Multi-Probe LSH!
        let edges_0: Vec<_> = view.neighbors(0).collect();
        assert!(
            edges_0
                .iter()
                .any(|e| e.target == 1 && e.kind == AssocEdgeKind::StructuralIsomorphic)
        );
        assert!(
            edges_0
                .iter()
                .any(|e| e.target == 2 && e.kind == AssocEdgeKind::Causal)
        );
    }
}
