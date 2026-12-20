//! Ghost-Logit (`Top-5..64`) 2-Hop CSR Spreading Activation with IDF Seed Specificity,
//! Hub-Degree Suppression, Refractory Cooldown, Epistemic Mode Blender, and Soft Priming Field.

use std::collections::HashMap;

use crate::shard::{AssocEdgeKind, SpanStore};
use crate::vocab::VocabProjection;

/// Dynamic balance between factual falsification rigor and associative priming amplitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpistemicModeWeights {
    /// Multiplier on active factual span continuation boosts (`0.8..=1.5`).
    pub strict_gain: f32,
    /// Multiplier on associative priming field boosts (`0.0` when locked inside a Signed/Axiom span!).
    pub associative_gain: f32,
}

/// Computes dynamic balance between strict factual verification and lateral associative priming.
///
/// - When decoding is actively inside a `Signed`/`Axiom` factual value (`locked_signed_span == true`),
///   `associative_gain` drops to `0.0` so priming never perturbs version numbers, hashes, or identifiers.
/// - On open-ended steps with high normalized entropy / broad probability tail (`tail_mass_ratio`),
///   `associative_gain` scales up (`1.0 ..= 1.65`) to encourage lateral analogies.
#[must_use]
pub fn compute_epistemic_mode_weights(
    locked_signed_span: bool,
    active_verified_trigger: bool,
    normalized_entropy: f32,
    tail_mass_ratio: f32,
) -> EpistemicModeWeights {
    if locked_signed_span {
        return EpistemicModeWeights {
            strict_gain: 1.30,
            associative_gain: 0.0,
        };
    }
    if active_verified_trigger {
        return EpistemicModeWeights {
            strict_gain: 1.15,
            associative_gain: 0.25,
        };
    }
    let entropy_boost = (normalized_entropy * 0.22).clamp(0.0, 0.45);
    let tail_boost = (tail_mass_ratio * 0.40).clamp(0.0, 0.25);
    EpistemicModeWeights {
        strict_gain: 1.0,
        associative_gain: (0.95 + entropy_boost + tail_boost).clamp(0.5, 1.65),
    }
}

/// An activated associative concept discovered via Ghost-Logit triangulation.
#[derive(Debug, Clone, PartialEq)]
pub struct AssociativeHit {
    pub node_id: u32,
    pub energy: f32,
    /// Number of distinct Ghost-Logit seed tokens that converged on this node.
    pub distinct_ghost_sources: u32,
    /// True if reached across a `StructuralIsomorphic` cross-domain analogy bridge.
    pub crossed_structural_bridge: bool,
}

/// Decaying soft priming field over token IDs (`+epsilon * exp(-decay * step)`) with
/// per-turn refractory cooldown preventing repetitive hub loops.
#[derive(Debug, Clone, Default)]
pub struct AssociativePrimingField {
    /// `token_id -> current additive logit boost`
    token_boosts: HashMap<u32, f32>,
    /// `node_id -> remaining refractory cooldown steps`
    refractory_cooldown: HashMap<u32, u32>,
    /// Most salient structural analogy node ready for a sentence-boundary micro-whisper.
    pending_whisper_node: Option<u32>,
}

impl AssociativePrimingField {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Steps exponential decay on all active associative boosts and ticks down refractory cooldowns.
    pub fn step_decay(&mut self, retention: f32) {
        self.token_boosts.retain(|_, v| {
            *v *= retention;
            *v >= 0.02
        });
        self.refractory_cooldown.retain(|_, steps| {
            *steps = steps.saturating_sub(1);
            *steps > 0
        });
    }

    #[must_use]
    pub fn is_in_cooldown(&self, node_id: u32) -> bool {
        self.refractory_cooldown.get(&node_id).copied().unwrap_or(0) > 0
    }

    /// Injects soft priming boosts for newly resonated associative concepts, placing fired
    /// nodes into a refractory cooldown window (`cooldown_steps = 12`).
    pub fn inject_hits(
        &mut self,
        store: &SpanStore,
        vocab: &VocabProjection,
        hits: &[AssociativeHit],
        max_boost: f32,
    ) {
        for hit in hits {
            if self.is_in_cooldown(hit.node_id) {
                continue;
            }
            let Some(span) = store.span(hit.node_id) else {
                continue;
            };
            self.refractory_cooldown.insert(hit.node_id, 12);
            let boost = (hit.energy * 0.35).clamp(0.05, max_boost);
            for term in std::iter::once(&span.entity).chain(span.priming_terms.iter()) {
                for tid in vocab.priming_entry_tokens(term) {
                    let slot = self.token_boosts.entry(tid).or_insert(0.0);
                    if boost > *slot {
                        *slot = boost;
                    }
                }
            }
            if hit.crossed_structural_bridge && self.pending_whisper_node.is_none() {
                self.pending_whisper_node = Some(hit.node_id);
            }
        }
    }

    /// Gently applies active priming boosts scaled by `associative_gain` onto `logits[0..V]`.
    pub fn apply_to_logits_scaled(&self, logits: &mut [f32], associative_gain: f32) {
        if associative_gain <= 0.0 {
            return;
        }
        for (&tid, &boost) in &self.token_boosts {
            if let Some(slot) = logits.get_mut(tid as usize)
                && slot.is_finite()
            {
                *slot += boost * associative_gain;
            }
        }
    }

    /// Applies active priming boosts with `gain = 1.0`.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        self.apply_to_logits_scaled(logits, 1.0);
    }

    #[must_use]
    pub fn active_token_count(&self) -> usize {
        self.token_boosts.len()
    }

    /// Consumes a pending cross-domain analogy whisper at a natural sentence boundary (`。\n` / `.\n`).
    pub fn take_sentence_whisper(&mut self, store: &SpanStore) -> Option<String> {
        let nid = self.pending_whisper_node.take()?;
        let sp = store.span(nid)?;
        Some(format!(
            "[連想: {} -> {}{}] ",
            sp.entity, sp.trigger_prefix, sp.active_value
        ))
    }
}

/// Runs 2-hop CSR Spreading Activation from Ghost-Logit tokens with:
/// 1. **IDF Seed Specificity** (`1 / sqrt(df)` so generic ghost tokens matching many nodes are damped)
/// 2. **Inverse-Degree Hub Suppression** (`1 / sqrt(1 + out_deg)` & target in-degree penalty so generic hubs don't dominate)
/// 3. **Multi-Source Triangulation Bonus** (nonlinear gain when 2+ distinct ghost seeds converge)
#[must_use]
pub fn spread_ghost_logits(
    store: &SpanStore,
    vocab: &VocabProjection,
    ranked_tokens: &[(u32, f32)],
    ghost_rank_range: (usize, usize),
    already_mentioned_nodes: &[u32],
) -> Vec<AssociativeHit> {
    let (start_rank, end_rank) = ghost_rank_range;
    if ranked_tokens.len() <= start_rank {
        return Vec::new();
    }
    let top_logit = ranked_tokens[0].1;
    let slice_end = end_rank.min(ranked_tokens.len());

    // Map ghost tokens to directly matching seed concept nodes with IDF specificity damping.
    let mut seed_activations: Vec<(u32, f32, u32)> = Vec::new();
    let mut matched_ids_buf: Vec<u32> = Vec::with_capacity(8);

    for (g_idx, &(tid, logit)) in ranked_tokens[start_rank..slice_end].iter().enumerate() {
        if vocab.is_trivial(tid) || !logit.is_finite() {
            continue;
        }
        let rel_prob = (logit - top_logit).exp().clamp(0.002, 0.5);
        let Some(raw) = vocab.token_bytes(tid) else {
            continue;
        };
        let Ok(piece) = std::str::from_utf8(raw) else {
            continue;
        };
        let trimmed = piece.trim();
        if trimmed.len() < 2 {
            continue;
        }
        let piece_lower = trimmed.to_ascii_lowercase();
        matched_ids_buf.clear();
        for sp in store.spans() {
            let matched = sp.entity.to_ascii_lowercase().contains(&piece_lower)
                || sp
                    .priming_terms
                    .iter()
                    .any(|t| t.to_ascii_lowercase().contains(&piece_lower));
            if matched {
                matched_ids_buf.push(sp.id);
            }
        }
        if !matched_ids_buf.is_empty() {
            let idf_specificity = 1.0 / (matched_ids_buf.len() as f32).sqrt();
            for &nid in &matched_ids_buf {
                seed_activations.push((nid, rel_prob * idf_specificity, g_idx as u32));
            }
        }
    }

    if seed_activations.is_empty() {
        return Vec::new();
    }

    let graph = store.graph();
    let mut energy_map: HashMap<u32, (f32, u64, bool)> = HashMap::new();

    for &(seed_node, seed_e, g_idx) in &seed_activations {
        let mask_bit = 1u64 << (g_idx.min(63));
        let deg1 = graph.out_degree(seed_node);
        let hub_damp1 = 1.0 / (1.0 + deg1 as f32).sqrt();

        for e1 in graph.neighbors(seed_node) {
            let w1 = f32::from(e1.weight_q8) / 255.0;
            let dst1_hub_damp = 1.0 / (1.0 + (graph.out_degree(e1.target) as f32) * 0.5).sqrt();
            let hop1_e = seed_e * w1 * hub_damp1 * dst1_hub_damp * edge_channel_gain(e1.kind);
            let is_struct1 = e1.kind == AssocEdgeKind::StructuralIsomorphic;
            update_acc(&mut energy_map, e1.target, hop1_e, mask_bit, is_struct1);

            let deg2 = graph.out_degree(e1.target);
            let hub_damp2 = 1.0 / (1.0 + deg2 as f32).sqrt();
            for e2 in graph.neighbors(e1.target) {
                if e2.target == seed_node {
                    continue;
                }
                let w2 = f32::from(e2.weight_q8) / 255.0;
                let dst2_hub_damp = 1.0 / (1.0 + (graph.out_degree(e2.target) as f32) * 0.5).sqrt();
                let hop2_e =
                    hop1_e * w2 * 0.65 * hub_damp2 * dst2_hub_damp * edge_channel_gain(e2.kind);
                let is_struct2 = is_struct1 || e2.kind == AssocEdgeKind::StructuralIsomorphic;
                update_acc(&mut energy_map, e2.target, hop2_e, mask_bit, is_struct2);
            }
        }
    }

    let mut hits: Vec<AssociativeHit> = energy_map
        .into_iter()
        .filter_map(|(node_id, (raw_e, src_mask, crossed_struct))| {
            if already_mentioned_nodes.contains(&node_id) {
                return None;
            }
            let sources = src_mask.count_ones();
            let triangulation_gain = if sources >= 3 {
                2.6
            } else if sources == 2 {
                1.9
            } else {
                1.0
            };
            let total_e = raw_e * triangulation_gain;
            if total_e >= 0.025 {
                Some(AssociativeHit {
                    node_id,
                    energy: total_e,
                    distinct_ghost_sources: sources,
                    crossed_structural_bridge: crossed_struct,
                })
            } else {
                None
            }
        })
        .collect();

    hits.sort_by(|a, b| {
        b.energy
            .partial_cmp(&a.energy)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    hits.truncate(4);
    hits
}

const fn edge_channel_gain(kind: AssocEdgeKind) -> f32 {
    match kind {
        AssocEdgeKind::Causal => 1.0,
        AssocEdgeKind::StructuralIsomorphic => 1.30,
        AssocEdgeKind::Stigmergy => 1.15,
    }
}

fn update_acc(
    map: &mut HashMap<u32, (f32, u64, bool)>,
    node: u32,
    delta_e: f32,
    mask_bit: u64,
    crossed_struct: bool,
) {
    let entry = map.entry(node).or_insert((0.0, 0, false));
    entry.0 += delta_e;
    entry.1 |= mask_bit;
    entry.2 |= crossed_struct;
}
