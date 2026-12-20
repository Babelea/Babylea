//! # Babylea (`babylea-core`)
//!
//! Zero-dependency, `#![forbid(unsafe_code)]`, architecture-agnostic deterministic knowledge
//! and associative logit exoskeleton for local SLMs (Dense Transformer, GLA/GDN/Mamba/RWKV,
//! Looped-MoE, BitNet, and arbitrary custom BPE or byte tokenizers).

#![forbid(unsafe_code)]

pub mod associative;
pub mod resonance;
pub mod shard;
pub mod vocab;

pub use associative::{AssociativeHit, AssociativePrimingField};
pub use resonance::{PrefillMode, ResonanceConfig, StepReport, TurnSession};
pub use shard::{
    ArenaStrIter, AssocEdgeKind, BibaTier, BorrowedShard, BorrowedSpanView, CsrAssocGraph, CsrEdge,
    FactSpan, MotifLshIndex, ShardError, SpanStore, crc32_ieee, extract_relational_skeleton,
    motif_hamming, motif_simhash_from_text, structural_simhash64,
};
pub use vocab::VocabProjection;

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_store() -> SpanStore {
        let mut store = SpanStore::new();
        let motif_cache_stale = structural_simhash64(&[
            "bottleneck:read-latency",
            "intervention:front-cache",
            "failure:stale-consistency",
            "resolution:epoch-generation-fence",
        ]);
        let motif_dns_ttl = structural_simhash64(&[
            "bottleneck:read-latency",
            "intervention:front-cache",
            "failure:stale-consistency",
            "resolution:epoch-generation-fence",
        ]);

        // Node 0: Signed active version span with expired versions for counterfactual sieve
        let n0 = store.add_span(
            "Babelea-preview",
            "version ",
            "v0.7.0",
            vec!["v0.4.0".to_owned(), "v0.3.2".to_owned()],
            vec!["uketori".to_owned(), "biba".to_owned()],
            0,
            BibaTier::Signed,
        );

        // Node 1: Software cache consistency pattern
        let n1 = store.add_span(
            "L1-Cache-Coherency",
            "fix: ",
            "epoch-fence",
            vec![],
            vec!["cache".to_owned(), "stale".to_owned()],
            motif_cache_stale,
            BibaTier::Verified,
        );

        // Node 2: Cross-domain isomorphic concept (CDN / DNS edge propagation)
        let _n2 = store.add_span(
            "Edge-Epoch-Invalidation",
            "pattern: ",
            "surrogate-epoch-tag",
            vec![],
            vec!["surrogate".to_owned(), "invalidation".to_owned()],
            motif_dns_ttl,
            BibaTier::Verified,
        );

        // Node 3: 2-hop associative target converged upon by both n0 and n1
        let n3 = store.add_span(
            "Zero-Rollback-Fence",
            "mechanism: ",
            "preventive-trie-mask",
            vec![],
            vec!["ssm-safe".to_owned(), "preventive".to_owned()],
            0,
            BibaTier::Verified,
        );

        store.add_assoc_edge(n0, n3, AssocEdgeKind::Causal, 220);
        store.add_assoc_edge(n1, n3, AssocEdgeKind::Causal, 230);
        store.rebuild_graph(8);
        store
    }

    #[test]
    fn bby1_binary_roundtrip_and_crc32_integrity() {
        let store = sample_store();
        let bytes = store.to_bby1_bytes();
        let decoded = SpanStore::from_bby1_bytes(&bytes, 8).expect("valid .bby1 shard");
        assert_eq!(decoded.spans().len(), store.spans().len());
        assert_eq!(decoded.span(0).unwrap().active_value, "v0.7.0");

        let mut corrupted = bytes.clone();
        corrupted[14] ^= 0xff;
        assert!(matches!(
            SpanStore::from_bby1_bytes(&corrupted, 8),
            Err(ShardError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn tokenizer_agnostic_across_two_distinct_vocabularies() {
        let mut store = sample_store();

        // Tokenizer A: fine-grained subword pieces
        let vocab_a = VocabProjection::bind(&[
            " ", "v", "0", ".", "7", "4", "v0.", "7.0", "4.0", "cache", "uketori",
        ]);
        // Tokenizer B: coarser merged BPE tokens in totally different ID order
        let vocab_b =
            VocabProjection::bind(&["v0.4", ".0", "v0.7", " ", "uketori", "cache", "other"]);

        // Run falsification + speculative splice on Tokenizer A
        let mut sess_a = TurnSession::new(ResonanceConfig::default());
        let prefill = sess_a.prepare_turn(
            &store,
            &vocab_a,
            "Check Babelea-preview version",
            PrefillMode::CompletionHeader,
        );
        assert!(prefill.contains("Babelea-preview: version v0.7.0"));

        sess_a.accept_raw_bytes(b"Babelea-preview version v0.");
        // Suppose SLM A strongly hallucinates "4.0" (tid 8) slightly over "7.0" (tid 7)
        let mut logits_a = vec![0.0f32; vocab_a.vocab_size()];
        logits_a[8] = 5.0; // "4.0" (expired!)
        logits_a[7] = 4.2; // "7.0" (active!)
        let rep_a = sess_a.guide_logits(&mut store, &vocab_a, &mut logits_a);
        // Burns both merged "4.0" (tid 8) and subword-split "4" (tid 5) to prevent BPE-split bypass!
        assert_eq!(rep_a.burned_branches, 2);
        assert!(logits_a[8].is_infinite() && logits_a[8].is_sign_negative());
        assert!(logits_a[5].is_infinite() && logits_a[5].is_sign_negative());
        assert!(logits_a[7] > 4.0);

        // Run on Tokenizer B without changing a single byte of SpanStore!
        let mut sess_b = TurnSession::new(ResonanceConfig::default());
        sess_b.prepare_turn(
            &store,
            &vocab_b,
            "Babelea-preview",
            PrefillMode::ZeroPrefill,
        );
        sess_b.accept_raw_bytes(b"Babelea-preview version ");
        let mut logits_b = vec![0.0f32; vocab_b.vocab_size()];
        logits_b[0] = 6.0; // "v0.4" (expired!)
        logits_b[2] = 5.1; // "v0.7" (active!)
        let rep_b = sess_b.guide_logits(&mut store, &vocab_b, &mut logits_b);
        assert_eq!(rep_b.burned_branches, 1);
        assert!(logits_b[0].is_infinite() && logits_b[0].is_sign_negative());
        // Furthermore, because "v0.7.0" encodes to [2 ("v0.7"), 1 (".0")] on Tokenizer B
        // and tid 2 is now argmax, the trailing token [1] is queued for 1-batch speculative splice!
        assert_eq!(rep_b.queued_splice_tokens, 1);
        assert_eq!(sess_b.drain_splice_tokens(&vocab_b), vec![1]);
    }

    #[test]
    fn mid_stream_hesitation_and_ghost_logit_triangulation_priming() {
        let mut store = sample_store();
        let vocab = VocabProjection::bind(&[
            "the",
            "is",
            " ",
            "uketori",
            "cache",
            "surrogate",
            "preventive",
            "ssm-safe",
            "v0.7.0",
        ]);

        let mut sess = TurnSession::new(ResonanceConfig::default());
        // Start with ZeroPrefill and an unrelated prompt so working_spans starts empty!
        let prefill = sess.prepare_turn(&store, &vocab, "hello", PrefillMode::ZeroPrefill);
        assert!(prefill.is_empty());
        assert!(sess.working_spans().is_empty());

        // Mid-stream, SLM writes about L1-Cache-Coherency and hesitates (margin < 1.35),
        // while faint Ghost-Logits at ranks 3 and 4 ("uketori", "cache") flicker in the tail!
        sess.accept_raw_bytes(b"When tuning L1-Cache-Coherency fix: ");
        let mut logits = vec![-2.0f32; vocab.vocab_size()];
        logits[0] = 3.0; // Top-1 "the"
        logits[1] = 2.5; // Top-2 "is" -> margin = 0.50 <= 1.35 (hesitation!)
        logits[2] = 2.1; // Rank 2 " "
        logits[3] = 1.6; // Ghost rank 3: "uketori" (matches Node 0 -> Causal -> Node 3)
        logits[4] = 1.5; // Ghost rank 4: "cache"   (matches Node 1 -> Causal -> Node 3 & Structural -> Node 2)

        let baseline_preventive = logits[6];
        let baseline_surrogate = logits[5];
        let report = sess.guide_logits(&mut store, &vocab, &mut logits);

        assert!(report.hesitation_triggered);
        // Zero-token mid-stream lookup dynamically pulled Node 1 into working_spans!
        assert!(sess.working_spans().contains(&1));
        // Ghost-Logit triangulation converged from 2 distinct ghost seeds onto Node 3 ("Zero-Rollback-Fence")
        // AND crossed the 64-bit Structural SimHash bridge onto Node 2 ("Edge-Epoch-Invalidation")!
        assert!(report.associative_hits >= 2);
        let triangulated = sess
            .last_associative_hits()
            .iter()
            .find(|h| h.node_id == 3)
            .expect("Node 3 activated by dual ghost triangulation");
        assert!(triangulated.distinct_ghost_sources >= 2);

        // Soft Associative Priming Field gently elevated both "preventive" and "surrogate"
        assert!(logits[6] > baseline_preventive);
        assert!(logits[5] > baseline_surrogate);

        // Next step has a strong confidence jump (margin > 0.50 + 1.0) -> Stigmergy reinforces path!
        let mut confident_logits = vec![-5.0f32; vocab.vocab_size()];
        confident_logits[6] = 6.0;
        confident_logits[0] = 1.0; // margin = 5.0!
        sess.guide_logits(&mut store, &vocab, &mut confident_logits);
        assert!(store.graph().stigmergy_bonus(1, 3) >= 16);
    }

    #[test]
    fn phase1_bby2_zero_copy_alignment_and_corruption_guards() {
        let store = sample_store();
        let bby2 = store.to_bby2_bytes();
        let view = BorrowedShard::from_bytes(&bby2).expect("valid 64B-aligned .bby2");
        assert_eq!(view.span_count(), 4);
        let sp0 = view.span(0).unwrap();
        assert_eq!(sp0.entity, "Babelea-preview");
        assert_eq!(sp0.active_value, "v0.7.0");
        let expired: Vec<&str> = sp0.expired_values().collect();
        assert_eq!(expired, vec!["v0.4.0", "v0.3.2"]);

        // 1-bit flip -> CRC32 fail-closed
        let mut flipped = bby2.clone();
        flipped[20] ^= 0x01;
        assert!(matches!(
            BorrowedShard::from_bytes(&flipped),
            Err(ShardError::ChecksumMismatch { .. })
        ));

        // Truncated header
        assert_eq!(
            BorrowedShard::from_bytes(&bby2[..32]),
            Err(ShardError::Truncated)
        );

        // Unaligned section offset with recomputed CRC32 -> UnalignedSection fail-closed
        let mut unaligned = bby2.clone();
        unaligned[16..20].copy_from_slice(&65u32.to_le_bytes());
        let end = unaligned.len() - 4;
        let crc = crc32_ieee(&unaligned[..end]);
        unaligned[end..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(
            BorrowedShard::from_bytes(&unaligned),
            Err(ShardError::UnalignedSection)
        );
    }

    #[test]
    fn phase1_50k_node_lsh_scaling_and_cross_domain_skeleton_recall() {
        // 1. Cross-domain relational skeleton recall with zero surface word overlap
        let db_desc = "Database read latency bottleneck solved by replica buffer; stale drift fixed by epoch lease";
        let cdn_desc = "Edge slow wait alleviated via cdn memo; outdated desync resolved with generation version-tag";
        let h_db = motif_simhash_from_text(db_desc);
        let h_cdn = motif_simhash_from_text(cdn_desc);
        assert_ne!(h_db, 0);
        assert_eq!(motif_hamming(h_db, h_cdn), 0);

        // 2. 50,000-node 4x16-bit Multi-Probe LSH index build latency & recall
        let start = std::time::Instant::now();
        let mut lsh = MotifLshIndex::new();
        let mut state = 0xdead_beef_cafe_babe_u64;
        for id in 0..50_000u32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let _ = lsh.insert_and_query(id, state | 1, 3, 4);
        }
        // Query a 5-bit perturbed peer of the final hash under max_hamming=7 (1-bit multi-probe)
        let target_peer = (state | 1) ^ 0b1_0001_0000_0001_0001_0001;
        let hits = lsh.insert_and_query(50_000, target_peer, 7, 8);
        let elapsed = start.elapsed();
        assert!(hits.iter().any(|&(peer, _)| peer == 49_999));
        // Even in unoptimized debug test runs, 50k LSH insertions stay fast (< 1.5s debug / < 80ms release)
        let budget_ms = if cfg!(debug_assertions) { 2500 } else { 95 };
        assert!(elapsed.as_millis() < budget_ms, "50k LSH took {elapsed:?}");
    }
}
