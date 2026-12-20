//! Bidirectional Epistemic Logit Resonance (`TurnSession` v3):
//! 1. EMA Scale-Self-Calibrated Hesitation Sensor (`normalized_margin` & scale-normalized `top_k_entropy`)
//! 2. Aho-Corasick Nearest-Entity Scoped Top-K Counterfactual Falsification Sieve + Tiered Biba Penalty
//! 3. Zero-Allocation Per-Step Hot-Path Pipeline (`< 10 us` / step on 152k vocab)
//! 4. Deterministic Speculative Span Splice (`k-token` chunk fast-forward)
//! 5. Ghost-Logit Spreading Activation + Soft Associative Priming Field

use crate::associative::{
    AssociativeHit, AssociativePrimingField, compute_epistemic_mode_weights, spread_ghost_logits,
};
use crate::scope_ac::{EntityScopeMatcher, ScopedEntityMatch};
use crate::shard::{BibaTier, SpanStore};
use crate::vocab::{VocabProjection, trim_leading_ascii_space};

/// Two-stage Speculative Span Splice policy designed for both SSM/GLA (zero-rollback)
/// and Transformer (parallel batch-verify) local SLM runtimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SplicePolicy {
    /// Disable speculative token queuing (`0` extra tokens queued).
    Disabled = 0,
    /// Queue auto-pinned `k-token` continuations ONLY for `Signed` / `Axiom` spans (zero rollback).
    SignedExactPin = 1,
    /// Also propose speculative draft continuations for `Verified` spans (`peek` + `commit_draft_prefix`).
    VerifiedBatchDraft = 2,
}

impl SplicePolicy {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Disabled),
            1 => Some(Self::SignedExactPin),
            2 => Some(Self::VerifiedBatchDraft),
            _ => None,
        }
    }
}

/// Prefill formatting strategy tailored for diverse / experimental SLMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PrefillMode {
    /// Zero-prefill: injects 0 prompt tokens upfront, relying purely on mid-stream logit resonance.
    ZeroPrefill = 0,
    /// Completion-compatible plain natural key-value lines (safe for base / weak-instruct SLMs).
    CompletionHeader = 1,
    /// Compact bracketed `[FACTS]` header for instruct-tuned SLMs.
    TaggedCompact = 2,
}

impl PrefillMode {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::ZeroPrefill),
            1 => Some(Self::CompletionHeader),
            2 => Some(Self::TaggedCompact),
            _ => None,
        }
    }
}

/// Action applied by the Counterfactual Falsification Sieve depending on the span's Biba tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FalsificationOutcome {
    Allowed,
    SoftPenalty,
    HardBurn,
}

/// Tunable thresholds for Bidirectional Epistemic Logit Resonance.
#[derive(Debug, Clone)]
pub struct ResonanceConfig {
    /// Maximum UTF-8 byte budget for micro-prefill output (`default: 512`).
    pub max_prefill_bytes: usize,
    /// Rolling generated raw byte window used for mid-stream lookup & prefix matching (`default: 96`).
    pub rolling_window_bytes: usize,
    /// Scale-normalized Top-1/Top-2 margin threshold (`(z1 - z2) / ema_top_k_std`) below which
    /// SLM hesitation triggers on-demand lookup & Ghost-Logit spreading (`default: 0.95`).
    pub normalized_hesitation_margin: f32,
    /// EMA smoothing factor (`0.0..=1.0`) for online Top-K logit spread self-calibration (`default: 0.25`).
    pub scale_ema_alpha: f32,
    /// Number of top candidate branches checked by the Counterfactual Falsification Sieve (`default: 16`).
    pub falsification_top_k: usize,
    /// Soft logit penalty applied when a `BibaTier::Community` span flags an expired value (`default: 3.5`).
    pub community_soft_penalty: f32,
    /// Rank window `(start, end)` used for Ghost-Logit spreading activation (`default: (3, 64)`).
    pub ghost_rank_range: (usize, usize),
    /// Additive logit boost for active verified span continuations during hesitation (`default: 2.2`).
    pub active_span_boost: f32,
    /// Maximum additive boost applied by the soft associative priming field (`default: 0.85`).
    pub max_priming_boost: f32,
    /// Exponential retention per decode step for soft associative priming (`default: 0.88`).
    pub priming_retention: f32,
    /// Speculative span splice policy (`default: SplicePolicy::SignedExactPin`).
    pub splice_policy: SplicePolicy,
}

impl Default for ResonanceConfig {
    fn default() -> Self {
        Self {
            max_prefill_bytes: 512,
            rolling_window_bytes: 96,
            normalized_hesitation_margin: 0.95,
            scale_ema_alpha: 0.25,
            falsification_top_k: 16,
            community_soft_penalty: 3.5,
            ghost_rank_range: (3, 64),
            active_span_boost: 2.2,
            max_priming_boost: 0.85,
            priming_retention: 0.88,
            splice_policy: SplicePolicy::SignedExactPin,
        }
    }
}

/// Telemetry returned by a single `guide_logits` step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepReport {
    /// Raw Top-1 minus Top-2 logit margin prior to guidance.
    pub top12_margin: f32,
    /// Scale-self-calibrated normalized margin `(z1 - z2) / ema_logit_std` (invariant to `alpha * logits`).
    pub normalized_margin: f32,
    /// Scale-normalized Top-K Shannon entropy `H_K` (nats).
    pub top_k_entropy: f32,
    /// True if SLM hesitation (`normalized_margin <= normalized_hesitation_margin`) triggered resonance.
    pub hesitation_triggered: bool,
    /// Number of Top-K counterfactual branches hard-burned (`-inf`) at this step.
    pub burned_branches: usize,
    /// Number of Top-K counterfactual branches soft-penalized (`Community` tier) at this step.
    pub penalized_branches: usize,
    /// Number of associative concepts activated via Ghost-Logit triangulation.
    pub associative_hits: usize,
    /// Number of deterministic speculative splice tokens queued for single-batch fast-forward.
    pub queued_splice_tokens: usize,
    /// Dynamically arbitrated associative priming gain (`0.0` when muted inside Signed spans).
    pub associative_gain: f32,
}

/// Per-turn stateful session with pre-allocated scratch buffers for zero-allocation decode steps.
#[derive(Debug, Clone)]
pub struct TurnSession {
    config: ResonanceConfig,
    rolling_bytes: Vec<u8>,
    working_spans: Vec<u32>,
    priming: AssociativePrimingField,
    splice_queue: Vec<u32>,
    ema_logit_std: Option<f32>,
    last_associative_source: Option<(u32, f32)>,
    last_hits: Vec<AssociativeHit>,
    scratch_ranked: Vec<(u32, f32)>,
    scratch_tids: Vec<u32>,
    scratch_projected: Vec<u8>,
    scratch_ac_matches: Vec<ScopedEntityMatch>,
    scratch_lookup_hits: Vec<u32>,
}

impl TurnSession {
    #[must_use]
    pub fn new(config: ResonanceConfig) -> Self {
        let cap = config.rolling_window_bytes.max(128);
        Self {
            config,
            rolling_bytes: Vec::with_capacity(cap),
            working_spans: Vec::with_capacity(32),
            priming: AssociativePrimingField::new(),
            splice_queue: Vec::with_capacity(32),
            ema_logit_std: None,
            last_associative_source: None,
            last_hits: Vec::new(),
            scratch_ranked: Vec::with_capacity(65),
            scratch_tids: Vec::with_capacity(64),
            scratch_projected: Vec::with_capacity(128),
            scratch_ac_matches: Vec::with_capacity(16),
            scratch_lookup_hits: Vec::with_capacity(16),
        }
    }

    /// Inspects pre-allocated scratch capacities (used by zero-allocation verification tests).
    #[must_use]
    pub fn scratch_capacities(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.scratch_ranked.capacity(),
            self.scratch_tids.capacity(),
            self.scratch_projected.capacity(),
            self.scratch_ac_matches.capacity(),
            self.working_spans.capacity(),
        )
    }

    /// Prepares a new turn: retrieves relevant spans into the working set, primes 1-hop
    /// structural analogies, and formats an architecture-safe micro-prefill header.
    pub fn prepare_turn(
        &mut self,
        store: &SpanStore,
        vocab: &VocabProjection,
        prompt: &str,
        mode: PrefillMode,
    ) -> String {
        self.rolling_bytes.clear();
        self.splice_queue.clear();
        self.priming = AssociativePrimingField::new();
        self.ema_logit_std = None;
        self.last_associative_source = None;
        self.last_hits.clear();

        self.working_spans.clear();
        for id in store.search_relevant(prompt, 6) {
            self.working_spans.push(id);
        }

        let mut init_hits = Vec::new();
        for &nid in &self.working_spans {
            for edge in store.graph().neighbors(nid) {
                if !self.working_spans.contains(&edge.target) {
                    init_hits.push(AssociativeHit {
                        node_id: edge.target,
                        energy: (f32::from(edge.weight_q8) / 255.0) * 1.2,
                        distinct_ghost_sources: 1,
                        crossed_structural_bridge: edge.kind
                            == crate::shard::AssocEdgeKind::StructuralIsomorphic,
                    });
                }
            }
        }
        self.priming
            .inject_hits(store, vocab, &init_hits, self.config.max_priming_boost);

        if mode == PrefillMode::ZeroPrefill || self.working_spans.is_empty() {
            return String::new();
        }

        let mut out = String::new();
        if mode == PrefillMode::TaggedCompact {
            out.push_str("[FACTS]\n");
        }
        for &nid in &self.working_spans {
            let Some(sp) = store.span(nid) else {
                continue;
            };
            if sp.biba < BibaTier::Community {
                continue;
            }
            let line = format!("{}: {}{}\n", sp.entity, sp.trigger_prefix, sp.active_value);
            if out.len() + line.len() > self.config.max_prefill_bytes {
                break;
            }
            out.push_str(&line);
        }
        if mode == PrefillMode::TaggedCompact {
            out.push_str("[/FACTS]\n");
        } else if !out.is_empty() {
            out.push('\n');
        }
        out
    }

    /// Core universal decode hook: EMA scale-calibrated hesitation sensor, Aho-Corasick scoped
    /// Top-K counterfactual sieve, zero-allocation hot path, and speculative span splice.
    pub fn guide_logits(
        &mut self,
        store: &mut SpanStore,
        vocab: &VocabProjection,
        logits: &mut [f32],
    ) -> StepReport {
        let mut report = StepReport::default();
        let k_scan = self
            .config
            .ghost_rank_range
            .1
            .max(self.config.falsification_top_k)
            .max(2)
            .min(logits.len());
        if k_scan < 2 {
            return report;
        }

        extract_top_k_into(logits, k_scan, &mut self.scratch_ranked);
        if self.scratch_ranked.len() < 2 {
            return report;
        }

        let top12_margin = (self.scratch_ranked[0].1 - self.scratch_ranked[1].1).max(0.0);
        let step_std = compute_top_k_std(&self.scratch_ranked);
        let calibrated_std = match self.ema_logit_std {
            Some(prev) if step_std > 1e-6 => {
                let a = self.config.scale_ema_alpha.clamp(0.01, 1.0);
                let next = (1.0 - a) * prev + a * step_std;
                self.ema_logit_std = Some(next);
                next
            }
            None if step_std > 1e-6 => {
                self.ema_logit_std = Some(step_std);
                step_std
            }
            Some(prev) => prev.max(1e-6),
            None => 1.0,
        };

        let normalized_margin = if step_std <= 1e-6 {
            0.0
        } else {
            top12_margin / calibrated_std.max(1e-6)
        };
        let top_k_entropy = compute_normalized_entropy(&self.scratch_ranked, calibrated_std);

        report.top12_margin = top12_margin;
        report.normalized_margin = normalized_margin;
        report.top_k_entropy = top_k_entropy;

        // Stigmergy reinforcement on strong normalized confidence recovery
        if let Some((src_node, prev_norm_margin)) = self.last_associative_source.take()
            && normalized_margin > prev_norm_margin + 0.75
        {
            for hit in &self.last_hits {
                store
                    .graph_mut()
                    .reinforce_stigmergy(src_node, hit.node_id, 16);
            }
        }

        // Scan rolling window once in O(W) with Aho-Corasick EntityScopeMatcher (zero heap alloc!)
        store
            .scope_matcher()
            .scan_into(&self.rolling_bytes, &mut self.scratch_ac_matches);

        // 1. Scale-Calibrated Hesitation Sensor -> Zero-Token Mid-Stream Lookup + Ghost Spreading
        if normalized_margin <= self.config.normalized_hesitation_margin {
            report.hesitation_triggered = true;
            // Pull Aho-Corasick entity matches & byte-level trigger matches without String allocation!
            for m in &self.scratch_ac_matches {
                if !self.working_spans.contains(&m.span_id) && self.working_spans.len() < 32 {
                    self.working_spans.push(m.span_id);
                }
            }
            store.search_relevant_bytes_into(&self.rolling_bytes, 4, &mut self.scratch_lookup_hits);
            for &nid in &self.scratch_lookup_hits {
                if !self.working_spans.contains(&nid) && self.working_spans.len() < 32 {
                    self.working_spans.push(nid);
                }
            }

            let ghost_hits = spread_ghost_logits(
                store,
                vocab,
                &self.scratch_ranked,
                self.config.ghost_rank_range,
                &self.working_spans,
            );
            report.associative_hits = ghost_hits.len();
            if !ghost_hits.is_empty() {
                if let Some(&anchor) = self.working_spans.last() {
                    self.last_associative_source = Some((anchor, normalized_margin));
                }
                self.priming
                    .inject_hits(store, vocab, &ghost_hits, self.config.max_priming_boost);
                self.last_hits = ghost_hits;
            }
        } else {
            // Even when confident, ensure any entity explicitly matched by Aho-Corasick in rolling_bytes
            // is present in working_spans so immediate counterfactual protection applies!
            for m in &self.scratch_ac_matches {
                if !self.working_spans.contains(&m.span_id) && self.working_spans.len() < 32 {
                    self.working_spans.push(m.span_id);
                }
            }
        }

        // 2. Scoped Top-K Counterfactual Falsification Sieve (Aho-Corasick nearest-entity resolution)
        let check_k = self
            .config
            .falsification_top_k
            .min(self.scratch_ranked.len());
        let mut burned = 0usize;
        let mut penalized = 0usize;
        for idx in 0..check_k {
            let cand_tid = self.scratch_ranked[idx].0;
            match evaluate_scoped_counterfactual(
                store,
                vocab,
                &self.working_spans,
                &self.rolling_bytes,
                &self.scratch_ac_matches,
                cand_tid,
                &mut self.scratch_projected,
            ) {
                FalsificationOutcome::Allowed => {}
                FalsificationOutcome::SoftPenalty => {
                    if let Some(slot) = logits.get_mut(cand_tid as usize)
                        && slot.is_finite()
                    {
                        *slot -= self.config.community_soft_penalty;
                        penalized += 1;
                    }
                }
                FalsificationOutcome::HardBurn => {
                    logits[cand_tid as usize] = f32::NEG_INFINITY;
                    burned += 1;
                }
            }
        }
        report.burned_branches = burned;
        report.penalized_branches = penalized;

        // 3. Scoped Active Verified Span Continuation Guidance
        let mut locked_span_id_and_offset: Option<(u32, usize)> = None;
        let mut any_verified_trigger = false;
        for &nid in &self.working_spans {
            let Some(sp) = store.span(nid) else {
                continue;
            };
            if sp.biba < BibaTier::Verified {
                continue;
            }
            if let Some((rem_bytes, emitted_empty)) = match_scoped_active_remainder_bytes(
                &self.rolling_bytes,
                &self.scratch_ac_matches,
                sp.entity.as_bytes(),
                sp.trigger_prefix.as_bytes(),
                sp.active_value.as_bytes(),
            ) {
                any_verified_trigger = true;
                vocab.write_matching_continuations(
                    rem_bytes,
                    emitted_empty,
                    &mut self.scratch_tids,
                );
                let scaled_boost = self.config.active_span_boost * calibrated_std.max(0.5);
                if report.hesitation_triggered || burned > 0 {
                    for &tid in &self.scratch_tids {
                        if let Some(slot) = logits.get_mut(tid as usize)
                            && slot.is_finite()
                        {
                            *slot += scaled_boost;
                        }
                    }
                }
                let eligible_for_splice = match self.config.splice_policy {
                    SplicePolicy::Disabled => false,
                    SplicePolicy::SignedExactPin => sp.biba >= BibaTier::Signed,
                    SplicePolicy::VerifiedBatchDraft => sp.biba >= BibaTier::Verified,
                };
                if eligible_for_splice && locked_span_id_and_offset.is_none() {
                    let offset = sp.active_value.len() - rem_bytes.len();
                    locked_span_id_and_offset = Some((nid, offset));
                }
            }
        }

        // 4. Epistemic Mode Blender + Soft Associative Priming Field
        let tail_mass = compute_tail_mass_ratio(&self.scratch_ranked, calibrated_std);
        let mode_w = compute_epistemic_mode_weights(
            locked_span_id_and_offset
                .is_some_and(|(id, _)| store.span(id).is_some_and(|s| s.biba >= BibaTier::Signed)),
            any_verified_trigger,
            top_k_entropy,
            tail_mass,
        );
        report.associative_gain = mode_w.associative_gain;
        self.priming
            .apply_to_logits_scaled(logits, mode_w.associative_gain);
        self.priming.step_decay(self.config.priming_retention);

        // 5. Deterministic Speculative Span Splice (`k-token` chunk fast-forward)
        self.splice_queue.clear();
        if let Some((nid, offset)) = locked_span_id_and_offset
            && let Some(sp) = store.span(nid)
        {
            let rem = &sp.active_value.as_bytes()[offset..];
            if let Some(full_tids) = vocab.encode_exact_bytes(rem)
                && full_tids.len() >= 2
                && let Some(best_tid) = argmax_token(logits)
                && best_tid == full_tids[0]
            {
                self.splice_queue.extend_from_slice(&full_tids[1..]);
                report.queued_splice_tokens = self.splice_queue.len();
            }
        }

        report
    }

    /// Advances the rolling raw byte window when the runtime accepts `token_id`.
    pub fn accept_token(&mut self, vocab: &VocabProjection, token_id: u32) {
        if let Some(bytes) = vocab.token_bytes(token_id) {
            self.accept_raw_bytes(bytes);
        }
    }

    /// Advances the rolling raw byte window without reallocating beyond `rolling_window_bytes`.
    pub fn accept_raw_bytes(&mut self, bytes: &[u8]) {
        let cap = self.config.rolling_window_bytes;
        if bytes.len() >= cap {
            self.rolling_bytes.clear();
            self.rolling_bytes
                .extend_from_slice(&bytes[bytes.len() - cap..]);
            return;
        }
        let needed_drop = (self.rolling_bytes.len() + bytes.len()).saturating_sub(cap);
        if needed_drop > 0 {
            self.rolling_bytes.drain(..needed_drop);
        }
        self.rolling_bytes.extend_from_slice(bytes);
    }

    /// Updates the session's speculative splice policy dynamically.
    pub fn set_splice_policy(&mut self, policy: SplicePolicy) {
        self.config.splice_policy = policy;
        if policy == SplicePolicy::Disabled {
            self.splice_queue.clear();
        }
    }

    #[must_use]
    pub fn splice_policy(&self) -> SplicePolicy {
        self.config.splice_policy
    }

    /// Peeks currently queued draft/splice tokens without mutating the rolling window.
    #[must_use]
    pub fn peek_draft_tokens(&self) -> &[u32] {
        &self.splice_queue
    }

    /// Commits the first `accepted_count` draft tokens after host batch verification
    /// and discards any unaccepted tail tokens without requiring recurrent state rollback.
    pub fn commit_draft_prefix(&mut self, vocab: &VocabProjection, accepted_count: usize) -> usize {
        let take_n = accepted_count.min(self.splice_queue.len());
        let accepted: Vec<u32> = self.splice_queue[..take_n].to_vec();
        self.splice_queue.clear();
        for tid in accepted {
            self.accept_token(vocab, tid);
        }
        take_n
    }

    /// Encodes a pending sentence-boundary cross-domain whisper directly into SLM token IDs
    /// and advances the rolling window when encodable.
    pub fn poll_sentence_whisper_tokens(
        &mut self,
        store: &SpanStore,
        vocab: &VocabProjection,
    ) -> Vec<u32> {
        let Some(text) = self.poll_sentence_whisper(store) else {
            return Vec::new();
        };
        if let Some(tids) = vocab.encode_exact_bytes(text.as_bytes()) {
            for &tid in &tids {
                self.accept_token(vocab, tid);
            }
            tids
        } else {
            self.accept_raw_bytes(text.as_bytes());
            Vec::new()
        }
    }

    /// Pops any queued deterministic speculative splice tokens (`k-token` burst) for batch evaluation.
    pub fn drain_splice_tokens(&mut self, vocab: &VocabProjection) -> Vec<u32> {
        let out: Vec<u32> = self.splice_queue.clone();
        self.splice_queue.clear();
        for &tid in &out {
            self.accept_token(vocab, tid);
        }
        out
    }

    /// Emits an optional 10-15 token associative micro-whisper when at a sentence boundary.
    pub fn poll_sentence_whisper(&mut self, store: &SpanStore) -> Option<String> {
        if self.rolling_bytes.ends_with(b".\n")
            || self.rolling_bytes.ends_with("。\n".as_bytes())
            || self.rolling_bytes.ends_with("。".as_bytes())
        {
            return self.priming.take_sentence_whisper(store);
        }
        None
    }

    #[must_use]
    pub fn rolling_window_lossy(&self) -> String {
        String::from_utf8_lossy(&self.rolling_bytes).into_owned()
    }

    #[must_use]
    pub fn working_spans(&self) -> &[u32] {
        &self.working_spans
    }

    #[must_use]
    pub fn last_associative_hits(&self) -> &[AssociativeHit] {
        &self.last_hits
    }
}

/// Fast single-pass 4-lane unrolled Top-K selector with zero heap allocations.
pub(crate) fn extract_top_k_into(logits: &[f32], k: usize, top: &mut Vec<(u32, f32)>) {
    top.clear();
    let mut min_in_top = f32::NEG_INFINITY;

    let chunks = logits.len() / 4;
    for c in 0..chunks {
        let base = c * 4;
        let v0 = logits[base];
        let v1 = logits[base + 1];
        let v2 = logits[base + 2];
        let v3 = logits[base + 3];

        // Fast 4-lane skip when top buffer is full and all 4 lanes fall below current threshold!
        if top.len() == k
            && v0 <= min_in_top
            && v1 <= min_in_top
            && v2 <= min_in_top
            && v3 <= min_in_top
        {
            continue;
        }
        for off in 0..4 {
            let val = logits[base + off];
            if val.is_finite() && (top.len() < k || val > min_in_top) {
                insert_top_k(top, k, (base + off) as u32, val, &mut min_in_top);
            }
        }
    }
    for (idx, &val) in logits.iter().enumerate().skip(chunks * 4) {
        if val.is_finite() && (top.len() < k || val > min_in_top) {
            insert_top_k(top, k, idx as u32, val, &mut min_in_top);
        }
    }
}

#[inline]
fn insert_top_k(top: &mut Vec<(u32, f32)>, k: usize, tid: u32, val: f32, min_in_top: &mut f32) {
    let pos = top.partition_point(|&(_, v)| v > val);
    if top.len() < k {
        top.insert(pos, (tid, val));
    } else if pos < k {
        top.pop();
        top.insert(pos, (tid, val));
    }
    if top.len() == k {
        *min_in_top = top[k - 1].1;
    }
}

fn compute_top_k_std(ranked: &[(u32, f32)]) -> f32 {
    if ranked.len() < 2 {
        return 0.0;
    }
    let n = ranked.len() as f32;
    let mean: f32 = ranked.iter().map(|&(_, v)| v).sum::<f32>() / n;
    let var: f32 = ranked
        .iter()
        .map(|&(_, v)| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    var.sqrt()
}

fn compute_normalized_entropy(ranked: &[(u32, f32)], scale_std: f32) -> f32 {
    if ranked.len() < 2 {
        return 0.0;
    }
    let inv_s = if scale_std > 1e-6 {
        1.0 / scale_std
    } else {
        1.0
    };
    let max_z = ranked[0].1;
    let mut sum_exp = 0.0f32;
    for &(_, z) in ranked {
        sum_exp += ((z - max_z) * inv_s).exp();
    }
    if sum_exp <= 0.0 {
        return 0.0;
    }
    let mut h = 0.0f32;
    for &(_, z) in ranked {
        let p = ((z - max_z) * inv_s).exp() / sum_exp;
        if p > 1e-9 {
            h -= p * p.ln();
        }
    }
    h
}

fn argmax_token(logits: &[f32]) -> Option<u32> {
    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = Some(i as u32);
        }
    }
    best_idx
}

/// Evaluates whether `cand_tid` enters a counterfactual branch for the **nearest scoped entity**
/// preceding the active trigger cursor in `window_bytes`.
fn evaluate_scoped_counterfactual(
    store: &SpanStore,
    vocab: &VocabProjection,
    working_spans: &[u32],
    window_bytes: &[u8],
    ac_matches: &[ScopedEntityMatch],
    cand_tid: u32,
    projected: &mut Vec<u8>,
) -> FalsificationOutcome {
    let Some(raw_cand) = vocab.token_bytes(cand_tid) else {
        return FalsificationOutcome::Allowed;
    };
    if trim_leading_ascii_space(raw_cand).is_empty() {
        return FalsificationOutcome::Allowed;
    }

    let mut worst = FalsificationOutcome::Allowed;

    for &nid in working_spans {
        let Some(sp) = store.span(nid) else {
            continue;
        };
        if sp.biba < BibaTier::Community || sp.expired_values.is_empty() {
            continue;
        }
        let ent_b = sp.entity.as_bytes();
        let trig_trimmed = trim_ascii_spaces_both(sp.trigger_prefix.as_bytes());

        // Determine trigger position and verify Aho-Corasick nearest-entity scope!
        if !is_span_in_nearest_entity_scope(window_bytes, ac_matches, ent_b, trig_trimmed) {
            continue;
        }

        let partial = extract_value_prefix_after_trigger_bytes(window_bytes, trig_trimmed);
        let cand_effective = if partial.is_empty() {
            trim_leading_ascii_space(raw_cand)
        } else {
            raw_cand
        };
        if cand_effective.is_empty() {
            continue;
        }

        projected.clear();
        projected.extend_from_slice(partial);
        projected.extend_from_slice(cand_effective);

        let active_b = sp.active_value.as_bytes();
        if active_b.starts_with(projected) || projected.starts_with(active_b) {
            continue;
        }

        for expired in &sp.expired_values {
            let exp_b = expired.as_bytes();
            if !exp_b.is_empty() && (exp_b.starts_with(projected) || projected.starts_with(exp_b)) {
                if sp.biba >= BibaTier::Verified {
                    return FalsificationOutcome::HardBurn;
                }
                worst = FalsificationOutcome::SoftPenalty;
            }
        }
    }
    worst
}

/// Checks if `(ent_b, trig_trimmed)` owns the current generation cursor according to
/// Aho-Corasick nearest-entity scoping:
/// - If `trig_trimmed` occurs at `trig_pos` and there are Aho-Corasick entity matches before `trig_pos`,
///   the nearest entity range `[ns..ne]` before `trig_pos` MUST equal `ent_b` (case-insensitive)!
/// - This prevents `"Comparing Babelea-preview v0.7.0 with Babelea version "` from falsely applying
///   `Babelea-preview`'s expired rules to `Babelea`'s `"version "` cursor!
fn is_span_in_nearest_entity_scope(
    window_bytes: &[u8],
    ac_matches: &[ScopedEntityMatch],
    ent_b: &[u8],
    trig_trimmed: &[u8],
) -> bool {
    if let Some(trig_pos) = rfind_bytes_ascii_ci(window_bytes, trig_trimmed) {
        if ent_b.is_empty() {
            return true;
        }
        if let Some((ns, ne)) = EntityScopeMatcher::nearest_entity_span_before(ac_matches, trig_pos)
        {
            return window_bytes[ns..ne].eq_ignore_ascii_case(ent_b);
        }
        return bytes_contains_ascii_ci(window_bytes, ent_b);
    }
    // No trigger prefix yet in window: only active if ent_b is the most recent entity in window
    if ent_b.is_empty() {
        return false;
    }
    if let Some((ns, ne)) =
        EntityScopeMatcher::nearest_entity_span_before(ac_matches, window_bytes.len())
    {
        window_bytes[ns..ne].eq_ignore_ascii_case(ent_b)
    } else {
        false
    }
}

fn trim_ascii_spaces_both(mut b: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = b.split_first() {
        if first == b' ' {
            b = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = b.split_last() {
        if last == b' ' {
            b = rest;
        } else {
            break;
        }
    }
    b
}

#[must_use]
pub(crate) fn bytes_contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

#[must_use]
pub(crate) fn rfind_bytes_ascii_ci(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    (0..=(haystack.len() - needle.len()))
        .rev()
        .find(|&i| haystack[i..i + needle.len()].eq_ignore_ascii_case(needle))
}

fn extract_value_prefix_after_trigger_bytes<'a>(
    window_bytes: &'a [u8],
    trig_trimmed: &[u8],
) -> &'a [u8] {
    if trig_trimmed.is_empty() {
        return &[];
    }
    if let Some(pos) = rfind_bytes_ascii_ci(window_bytes, trig_trimmed) {
        trim_leading_ascii_space(&window_bytes[pos + trig_trimmed.len()..])
    } else {
        &[]
    }
}

fn match_scoped_active_remainder_bytes<'a>(
    window_bytes: &[u8],
    ac_matches: &[ScopedEntityMatch],
    entity_bytes: &[u8],
    trigger_bytes: &[u8],
    active_bytes: &'a [u8],
) -> Option<(&'a [u8], bool)> {
    let trig = trim_ascii_spaces_both(trigger_bytes);
    if trig.is_empty() {
        return None;
    }
    if !is_span_in_nearest_entity_scope(window_bytes, ac_matches, entity_bytes, trig) {
        return None;
    }
    let pos = rfind_bytes_ascii_ci(window_bytes, trig)?;
    let emitted = trim_leading_ascii_space(&window_bytes[pos + trig.len()..]);
    if emitted.len() < active_bytes.len() && active_bytes.starts_with(emitted) {
        Some((&active_bytes[emitted.len()..], emitted.is_empty()))
    } else {
        None
    }
}

fn compute_tail_mass_ratio(ranked: &[(u32, f32)], scale_std: f32) -> f32 {
    if ranked.len() <= 4 {
        return 0.0;
    }
    let inv_s = if scale_std > 1e-6 {
        1.0 / scale_std
    } else {
        1.0
    };
    let max_z = ranked[0].1;
    let mut head = 0.0f32;
    let mut tail = 0.0f32;
    for (i, &(_, z)) in ranked.iter().enumerate() {
        let w = ((z - max_z) * inv_s).exp();
        if i < 3 {
            head += w;
        } else {
            tail += w;
        }
    }
    let tot = head + tail;
    if tot > 0.0 { tail / tot } else { 0.0 }
}
