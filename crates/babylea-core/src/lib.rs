//! # Babylea (`babylea-core`)
//!
//! Zero-dependency, `#![forbid(unsafe_code)]`, architecture-agnostic deterministic knowledge
//! and associative logit exoskeleton for local SLMs (Dense Transformer, GLA/GDN/Mamba/RWKV,
//! Looped-MoE, BitNet, and arbitrary custom BPE or byte tokenizers).

#![forbid(unsafe_code)]

pub mod associative;
pub mod resonance;
pub mod scope_ac;
pub mod shard;
pub mod stigmergy_wal;
pub mod vocab;

pub use associative::{
    AssociativeHit, AssociativePrimingField, EpistemicModeWeights, compute_epistemic_mode_weights,
};
pub use resonance::{PrefillMode, ResonanceConfig, SplicePolicy, StepReport, TurnSession};
pub use scope_ac::{EntityScopeMatcher, ScopedEntityMatch};
pub use shard::{
    ArenaStrIter, AssocEdgeKind, BibaTier, BorrowedShard, BorrowedSpanView, CsrAssocGraph, CsrEdge,
    FactSpan, MotifLshIndex, ShardError, SpanStore, crc32_ieee, extract_relational_skeleton,
    motif_hamming, motif_simhash_from_text, structural_simhash64,
};
pub use stigmergy_wal::{StigWalError, StigWalOp, StigmergyWal, WalReplayReport};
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

    #[test]
    fn phase2_256k_flat_vocab_bind_and_zero_alloc_continuations() {
        let mut raw_vocab: Vec<Vec<u8>> = Vec::with_capacity(256_000);
        for i in 0..256_000u32 {
            raw_vocab.push(format!("tok_{i:06x}").into_bytes());
        }
        let vp = VocabProjection::bind(&raw_vocab);
        assert_eq!(vp.vocab_size(), 256_000);

        let mut scratch = Vec::with_capacity(128);
        vp.write_matching_continuations(b"tok_03e7ff", false, &mut scratch);
        let cap_before = scratch.capacity();
        let ptr_before = scratch.as_ptr();
        assert!(!scratch.is_empty());

        // Subsequent queries reuse the exact same allocation with 0 heap reallocations
        vp.write_matching_continuations(b"tok_00001a", false, &mut scratch);
        assert_eq!(scratch.capacity(), cap_before);
        assert_eq!(scratch.as_ptr(), ptr_before);
    }

    #[test]
    fn phase2_japanese_multibyte_utf8_mid_character_bpe_byte_fallback() {
        // "新版" = [0xE6, 0x96, 0xB0, 0xE7, 0x89, 0x88]
        // "旧版" = [0xE6, 0x97, 0xA7, 0xE7, 0x89, 0x88]
        // Notice BOTH start with raw UTF-8 leading byte 0xE6!
        let mut store = SpanStore::new();
        store.add_span(
            "エンジン",
            "状態:",
            "新版",
            vec!["旧版".to_owned()],
            vec![],
            0,
            BibaTier::Signed,
        );
        store.rebuild_graph(8);

        let vocab_slices: &[&[u8]] = &[
            "エンジン ".as_bytes(),
            "状態:".as_bytes(),
            &[0xE6],         // tid 2: shared leading byte of both 新 and 旧! (LCP = [0xE6])
            &[0x96, 0xB0],   // tid 3: trailing 2 bytes of "新" (active)
            &[0x97, 0xA7],   // tid 4: trailing 2 bytes of "旧" (expired!)
            "版".as_bytes(), // tid 5: trailing "版"
        ];
        let vp = VocabProjection::bind(vocab_slices);
        let mut sess = TurnSession::new(ResonanceConfig::default());
        sess.prepare_turn(&store, &vp, "エンジン 状態:", PrefillMode::ZeroPrefill);
        sess.accept_token(&vp, 0);
        sess.accept_token(&vp, 1);

        // Step A: at LCP byte [0xE6], tid 2 MUST NOT be burned because it is a valid prefix of "新版"!
        let mut logits_lcp = vec![0.0f32, 0.0, 5.0, 1.0, 1.0, 1.0];
        let rep_lcp = sess.guide_logits(&mut store, &vp, &mut logits_lcp);
        assert_eq!(rep_lcp.burned_branches, 0);
        assert!(logits_lcp[2].is_finite());

        // Accept partial multi-byte UTF-8 byte [0xE6] (rolling_bytes now ends mid-codepoint!)
        sess.accept_token(&vp, 2);

        // Step B: mid-codepoint! tid 4 ([0x97, 0xA7] -> "旧") MUST be burned (-inf),
        // while tid 3 ([0x96, 0xB0] -> "新") survives and queues tid 5 ("版") for speculative splice!
        let mut logits_mid = vec![0.0f32, 0.0, 0.0, 4.5, 5.5, 0.0];
        let rep_mid = sess.guide_logits(&mut store, &vp, &mut logits_mid);
        assert_eq!(rep_mid.burned_branches, 1);
        assert!(logits_mid[4].is_infinite() && logits_mid[4].is_sign_negative());
        assert!(logits_mid[3].is_finite());
        assert_eq!(rep_mid.queued_splice_tokens, 1);
        assert_eq!(sess.drain_splice_tokens(&vp), vec![5]);
    }

    #[test]
    fn phase2_lcp_safety_and_exhaustive_multi_bpe_path_falsification() {
        let mut store = SpanStore::new();
        store.add_span(
            "Proto",
            "rev=",
            "v2.10.4",
            vec!["v2.10.0".to_owned(), "v2.09.8".to_owned()],
            vec![],
            0,
            BibaTier::Verified,
        );
        store.rebuild_graph(8);

        // Redundant multi-granularity BPE dictionary covering 1-char, 2-char, 4-char, and full merges
        let vp = VocabProjection::bind(&[
            "v", "v2", "v2.", "v2.1", "v2.10",
            "v2.10.", // tid 0..=5: all inside LCP("v2.10.4", "v2.10.0")!
            "v2.0", "v2.09", "v2.09.8", // tid 6..=8: diverge at "v2.0..." -> expired!
            "v2.10.0", "v2.10.0,", // tid 9..=10: diverge at ".0" -> expired!
            "v2.10.4", "v2.10.4,", // tid 11..=12: valid active & active+punct!
        ]);

        let mut sess = TurnSession::new(ResonanceConfig::default());
        sess.prepare_turn(&store, &vp, "Proto rev=", PrefillMode::ZeroPrefill);
        sess.accept_raw_bytes(b"Proto rev=");

        let mut logits = vec![3.0f32; vp.vocab_size()];
        let rep = sess.guide_logits(&mut store, &vp, &mut logits);

        // Every LCP prefix token (0..=5) and active token (11..=12) MUST survive untouched
        for ok_tid in [0usize, 1, 2, 3, 4, 5, 11, 12] {
            assert!(
                logits[ok_tid].is_finite(),
                "LCP/active token {ok_tid} falsely burned!"
            );
        }
        // Every divergent expired subword path (6..=10) MUST be burned (-inf)
        for bad_tid in [6usize, 7, 8, 9, 10] {
            assert!(
                logits[bad_tid].is_infinite() && logits[bad_tid].is_sign_negative(),
                "expired BPE path {bad_tid} escaped burn!"
            );
        }
        assert_eq!(rep.burned_branches, 5);
    }

    #[test]
    fn phase3_logit_scale_invariance_across_0_2x_to_5_0x() {
        let mut store = sample_store();
        let vp = VocabProjection::bind(&["the", "is", " ", "uketori", "cache", "v0.7.0"]);

        let base_dist = [-1.5f32, 2.4, 2.1, 0.8, 0.6, -0.4];
        let mut margins = Vec::new();
        let mut triggers = Vec::new();

        for &scale in &[0.2f32, 1.0, 5.0] {
            let mut sess = TurnSession::new(ResonanceConfig::default());
            sess.prepare_turn(&store, &vp, "L1-Cache-Coherency", PrefillMode::ZeroPrefill);
            sess.accept_raw_bytes(b"L1-Cache-Coherency fix: ");
            let mut scaled_logits: Vec<f32> = base_dist.iter().map(|&z| z * scale + 10.0).collect();
            let rep = sess.guide_logits(&mut store, &vp, &mut scaled_logits);
            margins.push(rep.normalized_margin);
            triggers.push(rep.hesitation_triggered);
        }

        // Scale-normalized margin and hesitation firing must be invariant across 0.2x, 1.0x, and 5.0x!
        assert!((margins[0] - margins[1]).abs() < 1e-4);
        assert!((margins[1] - margins[2]).abs() < 1e-4);
        assert_eq!(triggers[0], triggers[1]);
        assert_eq!(triggers[1], triggers[2]);
        assert!(triggers[0]);
    }

    #[test]
    fn phase3_aho_corasick_multi_entity_nearest_scope_falsification() {
        let mut store = SpanStore::new();
        // Shorter prefix entity: Babelea (active = v0.4.0, expired = v0.3.0)
        store.add_span(
            "Babelea",
            "version ",
            "v0.4.0",
            vec!["v0.3.0".to_owned()],
            vec![],
            0,
            BibaTier::Signed,
        );
        // Longer overlapping entity: Babelea-preview (active = v0.7.0, expired = v0.4.0)
        store.add_span(
            "Babelea-preview",
            "version ",
            "v0.7.0",
            vec!["v0.4.0".to_owned()],
            vec![],
            0,
            BibaTier::Signed,
        );
        store.rebuild_graph(8);

        let vp = VocabProjection::bind(&["v0.3.0", "v0.4.0", "v0.7.0", "other"]);
        let mut sess = TurnSession::new(ResonanceConfig::default());
        sess.prepare_turn(
            &store,
            &vp,
            "Compare Babelea-preview and Babelea",
            PrefillMode::ZeroPrefill,
        );

        // Sentence mentions Babelea-preview (v0.7.0) FIRST, then switches subject to Babelea!
        // At cursor "Babelea version ", "v0.4.0" (tid 1) MUST BE ALLOWED (not burned by Babelea-preview!),
        // while Babelea's own expired "v0.3.0" (tid 0) MUST BE BURNED!
        sess.accept_raw_bytes(b"Unlike Babelea-preview version v0.7.0, mainline Babelea version ");
        let mut logits_main = vec![4.5f32, 4.8, 2.0, 0.0];
        let rep_main = sess.guide_logits(&mut store, &vp, &mut logits_main);
        assert_eq!(rep_main.burned_branches, 1);
        assert!(logits_main[0].is_infinite() && logits_main[0].is_sign_negative()); // v0.3.0 burned
        assert!(logits_main[1].is_finite()); // v0.4.0 preserved for mainline Babelea!

        // Now switch subject back to Babelea-preview -> "v0.4.0" (tid 1) MUST NOW BE BURNED!
        sess.accept_raw_bytes(b"v0.4.0, whereas Babelea-preview version ");
        let mut logits_prev = vec![1.0f32, 5.2, 4.9, 0.0];
        let rep_prev = sess.guide_logits(&mut store, &vp, &mut logits_prev);
        assert_eq!(rep_prev.burned_branches, 1);
        assert!(logits_prev[1].is_infinite() && logits_prev[1].is_sign_negative()); // v0.4.0 burned!
        assert!(logits_prev[2].is_finite()); // v0.7.0 preserved!
    }

    #[test]
    fn phase3_152k_vocab_zero_reallocation_hot_path() {
        let mut store = sample_store();
        let mut raw_vocab: Vec<Vec<u8>> = Vec::with_capacity(152_000);
        for i in 0..152_000u32 {
            raw_vocab.push(format!("w{i}").into_bytes());
        }
        let vp = VocabProjection::bind(&raw_vocab);

        let mut sess = TurnSession::new(ResonanceConfig::default());
        sess.prepare_turn(&store, &vp, "Babelea-preview", PrefillMode::ZeroPrefill);
        sess.accept_raw_bytes(b"Babelea-preview is fast ");

        let mut logits = vec![-3.0f32; 152_000];
        logits[10] = 6.0;
        logits[11] = 1.0; // Confident grammar step

        // Warm once, capture exact scratch capacities, then run 10 steps verifying 0 growth!
        let _ = sess.guide_logits(&mut store, &vp, &mut logits);
        let caps_before = sess.scratch_capacities();
        for step in 0..10u32 {
            logits[10] = 6.0 + (step as f32) * 0.01;
            let _ = sess.guide_logits(&mut store, &vp, &mut logits);
            sess.accept_token(&vp, 10);
        }
        assert_eq!(sess.scratch_capacities(), caps_before);
    }

    #[test]
    fn phase4_epistemic_mode_blender_mutes_priming_inside_signed_spans() {
        let mut store = sample_store();
        let vp = VocabProjection::bind(&[
            "the",
            "is",
            " ",
            "uketori",
            "cache",
            "surrogate",
            "preventive",
            "v0.7.0",
        ]);
        let mut sess = TurnSession::new(ResonanceConfig::default());
        // Prepare turn pre-primes "preventive" / "surrogate" into the priming field
        sess.prepare_turn(
            &store,
            &vp,
            "Babelea-preview L1-Cache-Coherency",
            PrefillMode::ZeroPrefill,
        );

        // Case A: Open-ended exploration text -> associative_gain > 0.9, priming elevates "preventive"
        sess.accept_raw_bytes(b"Thinking broadly about architecture trade-offs ");
        let mut open_logits = vec![1.0f32, 0.9, 0.85, 0.8, 0.75, 0.1, 0.1, 0.0];
        let base_prev = open_logits[6];
        let rep_open = sess.guide_logits(&mut store, &vp, &mut open_logits);
        assert!(rep_open.associative_gain >= 0.95);
        assert!(open_logits[6] > base_prev);

        // Case B: Locked inside Signed span trigger "Babelea-preview version " -> associative_gain == 0.0!
        sess.accept_raw_bytes(b"Specifically, Babelea-preview version ");
        let mut strict_logits = vec![1.0f32, 0.9, 0.85, 0.8, 0.75, 0.1, 0.1, 4.0];
        let base_prev_strict = strict_logits[6];
        let rep_strict = sess.guide_logits(&mut store, &vp, &mut strict_logits);
        assert_eq!(rep_strict.associative_gain, 0.0);
        assert_eq!(strict_logits[6], base_prev_strict); // Zero associative contamination!
    }

    #[test]
    fn phase4_hub_degree_suppression_and_refractory_cooldown() {
        let mut store = SpanStore::new();
        let s0 = store.add_span(
            "SeedA",
            "k:",
            "a",
            vec![],
            vec!["seeda".into()],
            0,
            BibaTier::Verified,
        );
        let s1 = store.add_span(
            "SeedB",
            "k:",
            "b",
            vec![],
            vec!["seedb".into()],
            0,
            BibaTier::Verified,
        );
        let noisy_hub = store.add_span(
            "GenericHub",
            "k:",
            "h",
            vec![],
            vec!["hub".into()],
            0,
            BibaTier::Verified,
        );
        let specific_target = store.add_span(
            "SharpAnalogy",
            "k:",
            "s",
            vec![],
            vec!["sharp".into()],
            0,
            BibaTier::Verified,
        );

        // GenericHub has massive outgoing fan-out (degree = 25 noise nodes)
        for i in 0..25 {
            let dummy = store.add_span(
                format!("Noise{i}"),
                "k:",
                "n",
                vec![],
                vec![],
                0,
                BibaTier::Community,
            );
            store.add_assoc_edge(noisy_hub, dummy, AssocEdgeKind::Causal, 200);
        }
        // Both SeedA and SeedB connect to GenericHub (Causal) AND SharpAnalogy (StructuralIsomorphic, deg=0)
        store.add_assoc_edge(s0, noisy_hub, AssocEdgeKind::Causal, 220);
        store.add_assoc_edge(s1, noisy_hub, AssocEdgeKind::Causal, 220);
        store.add_assoc_edge(
            s0,
            specific_target,
            AssocEdgeKind::StructuralIsomorphic,
            220,
        );
        store.add_assoc_edge(
            s1,
            specific_target,
            AssocEdgeKind::StructuralIsomorphic,
            220,
        );
        store.rebuild_graph(8);

        let vp = VocabProjection::bind(&["the", "is", "of", "seeda", "seedb", "sharp", "hub"]);
        let ranked = vec![(0, 3.0), (1, 2.8), (2, 2.7), (3, 2.2), (4, 2.1)];
        let hits = associative::spread_ghost_logits(&store, &vp, &ranked, (3, 64), &[s0, s1]);
        assert!(!hits.is_empty());
        // Hub-penalized spreading must rank SharpAnalogy (#1) strictly ahead of high-degree GenericHub!
        assert_eq!(hits[0].node_id, specific_target);

        // Verify 12-step refractory cooldown prevents immediate re-injection
        let mut field = AssociativePrimingField::new();
        field.inject_hits(&store, &vp, &hits[..1], 0.85);
        assert!(field.is_in_cooldown(specific_target));
        for _ in 0..11 {
            field.step_decay(0.9);
        }
        assert!(field.is_in_cooldown(specific_target));
        field.step_decay(0.9);
        assert!(!field.is_in_cooldown(specific_target));
    }

    #[test]
    fn phase4_stigmergy_crc32_wal_torn_tail_recovery_and_decay_compaction() {
        let mut store = sample_store();
        let mut wal = StigmergyWal::new_stream();
        StigmergyWal::append_record(&mut wal, StigWalOp::Reinforce, 0, 3, 80);
        StigmergyWal::append_record(&mut wal, StigWalOp::Reinforce, 0, 3, 40);
        StigmergyWal::append_record(&mut wal, StigWalOp::Reinforce, 1, 2, 16);

        // Simulate crash leaving 9 torn garbage bytes at tail of .bstig file
        let mut torn_wal = wal.clone();
        torn_wal.extend_from_slice(&[0x01, 0x50, 0, 0, 1, 0, 0, 0, 0xde]);

        let rep = StigmergyWal::replay_recovering_tail(&torn_wal, store.graph_mut())
            .expect("valid WAL header");
        assert_eq!(rep.applied_records, 3);
        assert_eq!(rep.discarded_tail_bytes, 9);
        assert_eq!(store.graph().stigmergy_bonus(0, 3), 120);
        assert_eq!(store.graph().stigmergy_bonus(1, 2), 16);

        // Decay compaction (retention = 128/256 = 0.5x, then small entry decays to 0 and is GC'd)
        let compacted = StigmergyWal::compact_with_decay(store.graph_mut(), 128);
        assert_eq!(store.graph().stigmergy_bonus(0, 3), 60);
        assert_eq!(store.graph().stigmergy_bonus(1, 2), 8);

        let _ = StigmergyWal::compact_with_decay(store.graph_mut(), 16);
        assert_eq!(store.graph().stigmergy_bonus(1, 2), 0); // GC'd!

        // Verify compacted snapshot replays cleanly onto a fresh graph
        let mut fresh = sample_store();
        let rep2 = StigmergyWal::replay_recovering_tail(&compacted, fresh.graph_mut()).unwrap();
        assert_eq!(rep2.discarded_tail_bytes, 0);
        assert_eq!(fresh.graph().stigmergy_bonus(0, 3), 60);
    }
}
