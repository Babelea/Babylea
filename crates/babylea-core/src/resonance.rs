//! Bidirectional Epistemic Logit Resonance (`TurnSession`):
//! 1. Template-Free / Minimal-Tag Micro-Prefill (`<= 128-256` tokens)
//! 2. Entropy / Top-K Margin Collapse Sensor -> Zero-Token Mid-Stream Lookup
//! 3. Top-16 Counterfactual Falsification Sieve (`-inf` burn on expired/contradictory branches)
//! 4. Deterministic Speculative Span Splice (`k-token` chunk fast-forward)
//! 5. Ghost-Logit Spreading Activation + Soft Associative Priming Field

use crate::associative::{AssociativeHit, AssociativePrimingField, spread_ghost_logits};
use crate::shard::{BibaTier, SpanStore};
use crate::vocab::VocabProjection;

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

/// Tunable thresholds for Bidirectional Epistemic Logit Resonance.
#[derive(Debug, Clone)]
pub struct ResonanceConfig {
    /// Maximum UTF-8 byte budget for micro-prefill output (`default: 512`).
    pub max_prefill_bytes: usize,
    /// Rolling generated UTF-8 byte window used for mid-stream lookup & prefix matching (`default: 96`).
    pub rolling_window_bytes: usize,
    /// Top-1 minus Top-2 logit margin threshold below which SLM hesitation triggers
    /// on-demand `.bshard` lookup & Ghost-Logit spreading activation (`default: 1.35`).
    pub hesitation_margin: f32,
    /// Number of top candidate branches checked by the Counterfactual Falsification Sieve (`default: 16`).
    pub falsification_top_k: usize,
    /// Rank window `(start, end)` used for Ghost-Logit spreading activation (`default: (3, 64)`).
    pub ghost_rank_range: (usize, usize),
    /// Additive logit boost for active verified span continuations during hesitation (`default: 2.2`).
    pub active_span_boost: f32,
    /// Maximum additive boost applied by the soft associative priming field (`default: 0.85`).
    pub max_priming_boost: f32,
    /// Exponential retention per decode step for soft associative priming (`default: 0.88`).
    pub priming_retention: f32,
}

impl Default for ResonanceConfig {
    fn default() -> Self {
        Self {
            max_prefill_bytes: 512,
            rolling_window_bytes: 96,
            hesitation_margin: 1.35,
            falsification_top_k: 16,
            ghost_rank_range: (3, 64),
            active_span_boost: 2.2,
            max_priming_boost: 0.85,
            priming_retention: 0.88,
        }
    }
}

/// Telemetry returned by a single `guide_logits` step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepReport {
    /// Observed Top-1 minus Top-2 logit margin prior to guidance.
    pub top12_margin: f32,
    /// True if SLM hesitation (`top12_margin <= hesitation_margin`) triggered mid-stream resonance.
    pub hesitation_triggered: bool,
    /// Number of Top-K counterfactual branches burned (`-inf`) at this step.
    pub burned_branches: usize,
    /// Number of associative concepts activated via Ghost-Logit triangulation.
    pub associative_hits: usize,
    /// Number of deterministic speculative splice tokens queued for single-batch fast-forward.
    pub queued_splice_tokens: usize,
}

/// Per-turn stateful session tracking rolling UTF-8 output, active working spans,
/// associative priming field, Stigmergy entropy trajectory, and speculative splice queue.
#[derive(Debug, Clone)]
pub struct TurnSession {
    config: ResonanceConfig,
    rolling_utf8: Vec<u8>,
    working_spans: Vec<u32>,
    priming: AssociativePrimingField,
    splice_queue: Vec<u32>,
    last_associative_source: Option<(u32, f32)>,
    last_hits: Vec<AssociativeHit>,
}

impl TurnSession {
    #[must_use]
    pub fn new(config: ResonanceConfig) -> Self {
        Self {
            config,
            rolling_utf8: Vec::with_capacity(128),
            working_spans: Vec::new(),
            priming: AssociativePrimingField::new(),
            splice_queue: Vec::new(),
            last_associative_source: None,
            last_hits: Vec::new(),
        }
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
        self.rolling_utf8.clear();
        self.splice_queue.clear();
        self.priming = AssociativePrimingField::new();
        self.last_associative_source = None;
        self.last_hits.clear();

        self.working_spans = store.search_relevant(prompt, 6);

        // Pre-prime immediate structural analogies (`A ~= C`) connected to prompt hits.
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

    /// Core universal decode hook: reads `logits[0..V]` for epistemic hesitation & Ghost-Logits,
    /// burns counterfactual Top-K branches, applies soft associative priming, and queues
    /// deterministic `k-token` speculative splices when uniquely locked.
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

        let ranked = extract_top_k(logits, k_scan);
        if ranked.len() < 2 {
            return report;
        }

        let top12_margin = (ranked[0].1 - ranked[1].1).max(0.0);
        report.top12_margin = top12_margin;

        // Stigmergy reinforcement: if a prior associative bridge caused downstream margin to
        // stabilize strongly (high confidence / entropy drop), reinforce that CSR path.
        if let Some((src_node, prev_margin)) = self.last_associative_source.take()
            && top12_margin > prev_margin + 1.0
        {
            for hit in &self.last_hits {
                store
                    .graph_mut()
                    .reinforce_stigmergy(src_node, hit.node_id, 16);
            }
        }

        // 1. Entropy / Margin Collapse Sensor -> Zero-Token Mid-Stream Lookup + Ghost Spreading
        let window_str = String::from_utf8_lossy(&self.rolling_utf8).into_owned();
        if top12_margin <= self.config.hesitation_margin {
            report.hesitation_triggered = true;
            for nid in store.search_relevant(&window_str, 4) {
                if !self.working_spans.contains(&nid) {
                    self.working_spans.push(nid);
                }
            }

            let ghost_hits = spread_ghost_logits(
                store,
                vocab,
                &ranked,
                self.config.ghost_rank_range,
                &self.working_spans,
            );
            report.associative_hits = ghost_hits.len();
            if !ghost_hits.is_empty() {
                if let Some(&anchor) = self.working_spans.last() {
                    self.last_associative_source = Some((anchor, top12_margin));
                }
                self.priming
                    .inject_hits(store, vocab, &ghost_hits, self.config.max_priming_boost);
                self.last_hits = ghost_hits;
            }
        }

        // 2. Top-K Counterfactual Falsification Sieve (`O(K)` burn of expired / contradictory branches)
        let check_k = self.config.falsification_top_k.min(ranked.len());
        let mut burned = 0usize;
        for &(cand_tid, _) in &ranked[..check_k] {
            if is_counterfactual_branch(store, vocab, &self.working_spans, &window_str, cand_tid) {
                logits[cand_tid as usize] = f32::NEG_INFINITY;
                burned += 1;
            }
        }
        report.burned_branches = burned;

        // 3. Active Verified Span Continuation Guidance (applied during hesitation or active prefix)
        let mut locked_continuation: Option<Vec<u8>> = None;
        for &nid in &self.working_spans {
            let Some(sp) = store.span(nid) else {
                continue;
            };
            if sp.biba < BibaTier::Verified {
                continue;
            }
            if let Some(rem_bytes) = match_active_span_remainder(
                &window_str,
                &sp.entity,
                &sp.trigger_prefix,
                &sp.active_value,
            ) {
                let matching_tids = vocab.matching_continuation_tokens(rem_bytes);
                if report.hesitation_triggered || burned > 0 {
                    for &tid in &matching_tids {
                        if let Some(slot) = logits.get_mut(tid as usize)
                            && slot.is_finite()
                        {
                            *slot += self.config.active_span_boost;
                        }
                    }
                }
                if sp.biba >= BibaTier::Signed && locked_continuation.is_none() {
                    locked_continuation = Some(rem_bytes.to_vec());
                }
            }
        }

        // 4. Soft Associative Priming Field (`+epsilon * exp(-lambda * dt)`)
        self.priming.apply_to_logits(logits);
        self.priming.step_decay(self.config.priming_retention);

        // 5. Deterministic Speculative Span Splice (`k-token` chunk fast-forward)
        // If a Signed/Axiom span continuation is uniquely determined and agrees with the post-guidance
        // argmax token, pre-queue the remaining tail tokens so the runtime can batch-evaluate in 1 pass.
        self.splice_queue.clear();
        if let Some(rem) = locked_continuation
            && let Some(full_tids) = vocab.encode_exact_bytes(&rem)
            && full_tids.len() >= 2
            && let Some(best_tid) = argmax_token(logits)
            && best_tid == full_tids[0]
        {
            self.splice_queue.extend_from_slice(&full_tids[1..]);
            report.queued_splice_tokens = self.splice_queue.len();
        }

        report
    }

    /// Advances the rolling UTF-8 byte window when the runtime accepts `token_id`.
    pub fn accept_token(&mut self, vocab: &VocabProjection, token_id: u32) {
        if let Some(bytes) = vocab.token_bytes(token_id) {
            self.accept_raw_bytes(bytes);
        }
    }

    /// Advances the rolling UTF-8 window with raw bytes.
    pub fn accept_raw_bytes(&mut self, bytes: &[u8]) {
        self.rolling_utf8.extend_from_slice(bytes);
        if self.rolling_utf8.len() > self.config.rolling_window_bytes {
            let excess = self.rolling_utf8.len() - self.config.rolling_window_bytes;
            self.rolling_utf8.drain(..excess);
        }
    }

    /// Pops any queued deterministic speculative splice tokens (`k-token` burst) for batch evaluation,
    /// advancing the rolling window for all popped tokens simultaneously.
    pub fn drain_splice_tokens(&mut self, vocab: &VocabProjection) -> Vec<u32> {
        let out = std::mem::take(&mut self.splice_queue);
        for &tid in &out {
            self.accept_token(vocab, tid);
        }
        out
    }

    /// Emits an optional 10-15 token associative micro-whisper when at a sentence boundary.
    pub fn poll_sentence_whisper(&mut self, store: &SpanStore) -> Option<String> {
        if self.rolling_utf8.ends_with(b".\n")
            || self.rolling_utf8.ends_with("。\n".as_bytes())
            || self.rolling_utf8.ends_with("。".as_bytes())
        {
            return self.priming.take_sentence_whisper(store);
        }
        None
    }

    #[must_use]
    pub fn rolling_window_lossy(&self) -> String {
        String::from_utf8_lossy(&self.rolling_utf8).into_owned()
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

/// Partial selection of top `k` finite `(token_id, logit)` pairs in `O(V * log_small)` without sorting `V`.
fn extract_top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut min_in_top = f32::NEG_INFINITY;

    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        if top.len() < k || val > min_in_top {
            let pos = top.partition_point(|&(_, v)| v > val);
            top.insert(pos, (idx as u32, val));
            if top.len() > k {
                top.pop();
            }
            if top.len() == k {
                min_in_top = top[k - 1].1;
            }
        }
    }
    top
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

/// Checks if appending `cand_tid` to `window_str` enters a known expired/superseded value
/// for an entity currently active in the rolling context.
fn is_counterfactual_branch(
    store: &SpanStore,
    vocab: &VocabProjection,
    working_spans: &[u32],
    window_str: &str,
    cand_tid: u32,
) -> bool {
    let Some(cand_bytes) = vocab.token_bytes(cand_tid) else {
        return false;
    };
    let Ok(cand_str) = std::str::from_utf8(cand_bytes) else {
        return false;
    };
    if cand_str.trim().is_empty() {
        return false;
    }

    let win_lower = window_str.to_ascii_lowercase();
    for &nid in working_spans {
        let Some(sp) = store.span(nid) else {
            continue;
        };
        if sp.biba < BibaTier::Verified || sp.expired_values.is_empty() {
            continue;
        }
        // Require either entity or trigger_prefix to appear in the recent rolling window.
        let ent_present =
            !sp.entity.is_empty() && win_lower.contains(&sp.entity.to_ascii_lowercase());
        let trig_present = !sp.trigger_prefix.trim().is_empty()
            && win_lower.contains(&sp.trigger_prefix.trim().to_ascii_lowercase());
        if !ent_present && !trig_present {
            continue;
        }

        // Determine how much of trigger_prefix/value has already been emitted at the tail of window_str.
        let partial_val = extract_value_prefix_after_trigger(window_str, &sp.trigger_prefix);
        let projected = format!("{partial_val}{}", cand_str.trim_start_matches(' '));
        if projected.is_empty() {
            continue;
        }

        // Never burn a token that is ALSO a valid prefix of the active authoritative value!
        if sp.active_value.starts_with(&projected) {
            continue;
        }
        for expired in &sp.expired_values {
            if expired.starts_with(&projected) || projected.starts_with(expired) {
                return true;
            }
        }
    }
    false
}

fn extract_value_prefix_after_trigger<'a>(window_str: &'a str, trigger_prefix: &str) -> &'a str {
    let trig = trigger_prefix.trim();
    if trig.is_empty() {
        return "";
    }
    if let Some(pos) = window_str.rfind(trig) {
        let after = &window_str[pos + trig.len()..];
        after.trim_start_matches(' ')
    } else {
        ""
    }
}

/// If `window_str` ends at `trigger_prefix` (plus 0 or more already-emitted prefix bytes of
/// `active_value`), returns the remaining unemitted UTF-8 bytes of `active_value`.
fn match_active_span_remainder<'a>(
    window_str: &str,
    entity: &str,
    trigger_prefix: &str,
    active_value: &'a str,
) -> Option<&'a [u8]> {
    let win_lower = window_str.to_ascii_lowercase();
    if !entity.is_empty() && !win_lower.contains(&entity.to_ascii_lowercase()) {
        return None;
    }
    let trig = trigger_prefix.trim();
    if trig.is_empty() {
        return None;
    }
    let pos = window_str.rfind(trig)?;
    let emitted = window_str[pos + trig.len()..].trim_start_matches(' ');
    if emitted.len() < active_value.len() && active_value.starts_with(emitted) {
        Some(&active_value.as_bytes()[emitted.len()..])
    } else {
        None
    }
}
