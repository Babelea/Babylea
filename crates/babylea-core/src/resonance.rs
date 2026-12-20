//! Bidirectional Epistemic Logit Resonance (`TurnSession`):
//! 1. Template-Free / Minimal-Tag Micro-Prefill (`<= 128-256` tokens)
//! 2. Entropy / Top-K Margin Collapse Sensor -> Zero-Token Mid-Stream Lookup
//! 3. Raw-Byte LCP-Sound Top-16 Counterfactual Falsification Sieve (handles mid-UTF-8 BPE byte-fallback)
//! 4. Deterministic Speculative Span Splice (`k-token` chunk fast-forward)
//! 5. Ghost-Logit Spreading Activation + Soft Associative Priming Field

use crate::associative::{AssociativeHit, AssociativePrimingField, spread_ghost_logits};
use crate::shard::{BibaTier, SpanStore};
use crate::vocab::{VocabProjection, trim_leading_ascii_space};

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
    /// Rolling generated raw byte window used for mid-stream lookup & prefix matching (`default: 96`).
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

/// Per-turn stateful session tracking rolling raw bytes (UTF-8 & mid-char BPE byte-fallback safe),
/// active working spans, associative priming field, Stigmergy trajectory, and reusable scratch buffers.
#[derive(Debug, Clone)]
pub struct TurnSession {
    config: ResonanceConfig,
    rolling_bytes: Vec<u8>,
    working_spans: Vec<u32>,
    priming: AssociativePrimingField,
    splice_queue: Vec<u32>,
    last_associative_source: Option<(u32, f32)>,
    last_hits: Vec<AssociativeHit>,
    scratch_ranked: Vec<(u32, f32)>,
    scratch_tids: Vec<u32>,
    scratch_projected: Vec<u8>,
}

impl TurnSession {
    #[must_use]
    pub fn new(config: ResonanceConfig) -> Self {
        let cap = config.rolling_window_bytes.max(128);
        Self {
            config,
            rolling_bytes: Vec::with_capacity(cap),
            working_spans: Vec::with_capacity(16),
            priming: AssociativePrimingField::new(),
            splice_queue: Vec::with_capacity(16),
            last_associative_source: None,
            last_hits: Vec::new(),
            scratch_ranked: Vec::with_capacity(65),
            scratch_tids: Vec::with_capacity(64),
            scratch_projected: Vec::with_capacity(128),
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
        self.rolling_bytes.clear();
        self.splice_queue.clear();
        self.priming = AssociativePrimingField::new();
        self.last_associative_source = None;
        self.last_hits.clear();

        self.working_spans = store.search_relevant(prompt, 6);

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

    /// Core universal decode hook operating purely on raw byte prefixes and `logits[0..V]`.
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
        report.top12_margin = top12_margin;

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
        if top12_margin <= self.config.hesitation_margin {
            report.hesitation_triggered = true;
            let window_lossy = String::from_utf8_lossy(&self.rolling_bytes);
            for nid in store.search_relevant(&window_lossy, 4) {
                if !self.working_spans.contains(&nid) {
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
                    self.last_associative_source = Some((anchor, top12_margin));
                }
                self.priming
                    .inject_hits(store, vocab, &ghost_hits, self.config.max_priming_boost);
                self.last_hits = ghost_hits;
            }
        }

        // 2. Raw-Byte LCP-Sound Top-K Counterfactual Falsification Sieve
        let check_k = self
            .config
            .falsification_top_k
            .min(self.scratch_ranked.len());
        let mut burned = 0usize;
        for idx in 0..check_k {
            let cand_tid = self.scratch_ranked[idx].0;
            if is_counterfactual_branch_bytes(
                store,
                vocab,
                &self.working_spans,
                &self.rolling_bytes,
                cand_tid,
                &mut self.scratch_projected,
            ) {
                logits[cand_tid as usize] = f32::NEG_INFINITY;
                burned += 1;
            }
        }
        report.burned_branches = burned;

        // 3. Raw-Byte Active Verified Span Continuation Guidance (supports mid-UTF-8 byte-fallback)
        let mut locked_span_id_and_offset: Option<(u32, usize)> = None;
        for &nid in &self.working_spans {
            let Some(sp) = store.span(nid) else {
                continue;
            };
            if sp.biba < BibaTier::Verified {
                continue;
            }
            if let Some((rem_bytes, emitted_empty)) = match_active_span_remainder_bytes(
                &self.rolling_bytes,
                sp.entity.as_bytes(),
                sp.trigger_prefix.as_bytes(),
                sp.active_value.as_bytes(),
            ) {
                vocab.write_matching_continuations(
                    rem_bytes,
                    emitted_empty,
                    &mut self.scratch_tids,
                );
                if report.hesitation_triggered || burned > 0 {
                    for &tid in &self.scratch_tids {
                        if let Some(slot) = logits.get_mut(tid as usize)
                            && slot.is_finite()
                        {
                            *slot += self.config.active_span_boost;
                        }
                    }
                }
                if sp.biba >= BibaTier::Signed && locked_span_id_and_offset.is_none() {
                    let offset = sp.active_value.len() - rem_bytes.len();
                    locked_span_id_and_offset = Some((nid, offset));
                }
            }
        }

        // 4. Soft Associative Priming Field (`+epsilon * exp(-lambda * dt)`)
        self.priming.apply_to_logits(logits);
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

    /// Advances the rolling raw byte window with arbitrary bytes (including partial multi-byte UTF-8).
    pub fn accept_raw_bytes(&mut self, bytes: &[u8]) {
        self.rolling_bytes.extend_from_slice(bytes);
        if self.rolling_bytes.len() > self.config.rolling_window_bytes {
            let excess = self.rolling_bytes.len() - self.config.rolling_window_bytes;
            self.rolling_bytes.drain(..excess);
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

/// Zero-allocation partial selection of top `k` finite `(token_id, logit)` pairs into `top`.
pub(crate) fn extract_top_k_into(logits: &[f32], k: usize, top: &mut Vec<(u32, f32)>) {
    top.clear();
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

/// Raw-byte LCP-sound counterfactual branch detector.
///
/// Guarantees:
/// 1. **LCP Safety**: Any token whose byte projection `emitted + cand` remains a valid prefix
///    of `active_value` (or extends `active_value` cleanly, e.g. with punctuation) is NEVER burned.
/// 2. **Multi-BPE & Mid-UTF-8 Exhaustiveness**: Once `projected` diverges past `LCP(active, expired)`,
///    any subword slice—including 1-byte UTF-8 fragments (`0xE6`, `0x97`, `0xA7`) or merged BPE pieces—
///    matching an `expired_value` prefix (or containing `expired_value`) is deterministically burned.
fn is_counterfactual_branch_bytes(
    store: &SpanStore,
    vocab: &VocabProjection,
    working_spans: &[u32],
    window_bytes: &[u8],
    cand_tid: u32,
    projected: &mut Vec<u8>,
) -> bool {
    let Some(raw_cand) = vocab.token_bytes(cand_tid) else {
        return false;
    };
    if trim_leading_ascii_space(raw_cand).is_empty() {
        return false;
    }

    for &nid in working_spans {
        let Some(sp) = store.span(nid) else {
            continue;
        };
        if sp.biba < BibaTier::Verified || sp.expired_values.is_empty() {
            continue;
        }
        let ent_b = sp.entity.as_bytes();
        let trig_trimmed = trim_ascii_spaces_both(sp.trigger_prefix.as_bytes());
        let ent_present = !ent_b.is_empty() && bytes_contains_ascii_ci(window_bytes, ent_b);
        let trig_present =
            !trig_trimmed.is_empty() && bytes_contains_ascii_ci(window_bytes, trig_trimmed);
        if !ent_present && !trig_present {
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
        // LCP Safety Invariant: never burn a token on the valid active_value trajectory!
        if active_b.starts_with(projected) || projected.starts_with(active_b) {
            continue;
        }

        for expired in &sp.expired_values {
            let exp_b = expired.as_bytes();
            if !exp_b.is_empty() && (exp_b.starts_with(projected) || projected.starts_with(exp_b)) {
                return true;
            }
        }
    }
    false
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

/// Returns `(unemitted_active_remainder, emitted_was_empty)` using raw byte matching
/// so mid-UTF-8 multi-byte BPE byte-fallback continuations match seamlessly.
fn match_active_span_remainder_bytes<'a>(
    window_bytes: &[u8],
    entity_bytes: &[u8],
    trigger_bytes: &[u8],
    active_bytes: &'a [u8],
) -> Option<(&'a [u8], bool)> {
    if !entity_bytes.is_empty() && !bytes_contains_ascii_ci(window_bytes, entity_bytes) {
        return None;
    }
    let trig = trim_ascii_spaces_both(trigger_bytes);
    if trig.is_empty() {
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
