//! Phase 6 (#23): 10,000-iteration deterministic binary corruption fuzzer and
//! pathological SLM logit / vocabulary adversarial falsification suite.

#![forbid(unsafe_code)]

use babylea_core::{
    AssocEdgeKind, BibaTier, BorrowedShard, PrefillMode, ResonanceConfig, SpanStore, SplicePolicy,
    StigWalOp, StigmergyWal, TurnSession, VocabProjection, crc32_ieee, motif_simhash_from_text,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn build_reference_store() -> SpanStore {
    let mut store = SpanStore::new();
    let n0 = store.add_span(
        "Babelea-preview",
        "version ",
        "v0.7.0",
        vec!["v0.4.0".into(), "v0.3.2".into()],
        vec!["uketori".into(), "biba".into()],
        motif_simhash_from_text("latency cache stale epoch"),
        BibaTier::Signed,
    );
    let n1 = store.add_span(
        "CDN-Surrogate",
        "mode=",
        "epoch-tag",
        vec!["fixed-ttl".into()],
        vec!["edge".into(), "surrogate".into()],
        motif_simhash_from_text("slow cdn outdated generation"),
        BibaTier::Verified,
    );
    let n2 = store.add_span(
        "日本語ノード",
        "版:",
        "新版安定",
        vec!["旧版試作".into()],
        vec!["マルチバイト".into()],
        0,
        BibaTier::Axiom,
    );
    store.add_assoc_edge(n0, n1, AssocEdgeKind::Causal, 200);
    store.add_assoc_edge(n1, n2, AssocEdgeKind::Stigmergy, 180);
    store.rebuild_graph(12);
    store
}

#[test]
fn fuzz_10000_iterations_bby2_bby1_and_bstig_never_panic() {
    let store = build_reference_store();
    let valid_bby2 = store.to_bby2_bytes();
    let valid_bby1 = store.to_bby1_bytes();

    let mut valid_wal = StigmergyWal::new_stream();
    StigmergyWal::append_record(&mut valid_wal, StigWalOp::Reinforce, 0, 1, 64);
    StigmergyWal::append_record(&mut valid_wal, StigWalOp::Set, 1, 2, 128);
    StigmergyWal::append_record(&mut valid_wal, StigWalOp::DecayAll, 0, 0, 200);

    let mut rng = XorShift64(0x2026_1220_babe_1ea1);

    for iter in 0..10_000usize {
        // 1. Mutate .bby2 (half raw bit flips, half structural mutations with re-signed CRC32!)
        let mut buf2 = valid_bby2.clone();
        let mode = iter % 4;
        if mode == 0 {
            // Random truncation
            let cut = rng.next_usize(buf2.len());
            buf2.truncate(cut);
        } else if mode == 1 {
            // Raw multi-byte corruption
            for _ in 0..3 {
                let idx = rng.next_usize(buf2.len());
                buf2[idx] ^= (rng.next_u64() as u8) | 1;
            }
        } else {
            // Adversarial CRC32-valid payload corruption (tests descriptor/CSR/UTF-8 bounds checks!)
            let payload_end = buf2.len() - 4;
            if payload_end > 12 {
                let idx = 8 + rng.next_usize(payload_end - 8);
                buf2[idx] ^= (rng.next_u64() as u8) | 1;
                let forged_crc = crc32_ieee(&buf2[..payload_end]);
                buf2[payload_end..].copy_from_slice(&forged_crc.to_le_bytes());
            }
        }
        if let Ok(view) = BorrowedShard::from_bytes(&buf2) {
            for id in 0..view.span_count().min(16) {
                if let Some(sp) = view.span(id) {
                    let _ = sp.expired_values().count();
                    let _ = sp.priming_terms().count();
                }
                let _ = view.neighbors(id).count();
            }
        }

        // 2. Mutate .bby1 (including CRC-forged payload corruption)
        let mut buf1 = valid_bby1.clone();
        if iter % 3 == 0 {
            let cut = rng.next_usize(buf1.len());
            buf1.truncate(cut);
        } else {
            let payload_end = buf1.len() - 4;
            let idx = 8 + rng.next_usize(payload_end - 8);
            buf1[idx] ^= (rng.next_u64() as u8) | 1;
            if iter % 2 == 0 {
                let forged = crc32_ieee(&buf1[..payload_end]);
                buf1[payload_end..].copy_from_slice(&forged.to_le_bytes());
            }
        }
        let _ = SpanStore::from_bby1_bytes(&buf1, 8);

        // 3. Mutate .bstig WAL
        let mut wbuf = valid_wal.clone();
        if iter % 2 == 0 {
            let cut = rng.next_usize(wbuf.len());
            wbuf.truncate(cut);
        } else {
            let idx = rng.next_usize(wbuf.len());
            wbuf[idx] ^= (rng.next_u64() as u8) | 1;
        }
        let mut tmp_graph = store.graph().clone();
        let _ = StigmergyWal::replay_recovering_tail(&wbuf, &mut tmp_graph);
    }
}

#[test]
fn pathological_logits_nan_inf_uniform_and_extreme_vocabularies() {
    let mut store = build_reference_store();

    // Case 1: Empty & 1-token vocabularies
    let empty_vp = VocabProjection::bind(&([] as [&[u8]; 0]));
    assert_eq!(empty_vp.vocab_size(), 0);

    let single_vp = VocabProjection::bind(&[b"only"]);
    let mut sess = TurnSession::new(ResonanceConfig::default());
    sess.prepare_turn(
        &store,
        &single_vp,
        "Babelea-preview",
        PrefillMode::CompletionHeader,
    );
    let mut one_logit = [f32::NAN];
    let rep1 = sess.guide_logits(&mut store, &single_vp, &mut one_logit);
    assert_eq!(rep1.burned_branches, 0);

    // Case 2: Extreme tokens (empty bytes, invalid UTF-8 bytes, 64 KiB mega-token)
    let mega = vec![b'x'; 65_536];
    let weird_vocab: Vec<&[u8]> = vec![
        b"",
        &[0xff, 0xfe, 0xfd],
        b"v0.4.0",
        b"v0.7.0",
        mega.as_slice(),
    ];
    let weird_vp = VocabProjection::bind(&weird_vocab);
    sess.prepare_turn(
        &store,
        &weird_vp,
        "Babelea-preview",
        PrefillMode::TaggedCompact,
    );
    sess.accept_raw_bytes(b"Babelea-preview version ");
    sess.accept_token(&weird_vp, u32::MAX); // Out-of-bounds token ID must be ignored safely

    // All-NaN logits
    let mut all_nan = [f32::NAN; 5];
    let _ = sess.guide_logits(&mut store, &weird_vp, &mut all_nan);

    // All-+Inf and All--Inf logits
    let mut all_pinf = [f32::INFINITY; 5];
    let _ = sess.guide_logits(&mut store, &weird_vp, &mut all_pinf);

    let mut all_ninf = [f32::NEG_INFINITY; 5];
    let _ = sess.guide_logits(&mut store, &weird_vp, &mut all_ninf);

    // Mixed NaN / Inf / identical 0.0 logits
    let mut flat_zero = [0.0f32; 5];
    let rep_flat = sess.guide_logits(&mut store, &weird_vp, &mut flat_zero);
    assert!(rep_flat.normalized_margin.is_finite());
    assert!(rep_flat.top_k_entropy.is_finite());

    // SplicePolicy::Disabled check
    sess.set_splice_policy(SplicePolicy::Disabled);
    let mut valid_logits = [0.0f32, 0.0, 5.0, 4.5, 0.0];
    let rep_dis = sess.guide_logits(&mut store, &weird_vp, &mut valid_logits);
    assert_eq!(rep_dis.burned_branches, 1);
    assert_eq!(rep_dis.queued_splice_tokens, 0);
}
