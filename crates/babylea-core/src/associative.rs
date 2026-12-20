//! Ghost-Logit (`Top-5..64`) 2-Hop CSR Spreading Activation, Multi-Source Triangulation,
//! and Soft Decay Associative Priming Field.

use std::collections::HashMap;

use crate::shard::{AssocEdgeKind, SpanStore};
use crate::vocab::VocabProjection;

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

/// Decaying soft priming field over token IDs (`+epsilon * exp(-decay * step)`).
#[derive(Debug, Clone, Default)]
pub struct AssociativePrimingField {
    /// `token_id -> current additive logit boost`
    token_boosts: HashMap<u32, f32>,
    /// Most salient structural analogy node ready for a sentence-boundary micro-whisper.
    pending_whisper_node: Option<u32>,
}

impl AssociativePrimingField {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Steps exponential decay on all active associative boosts, pruning sub-threshold entries.
    pub fn step_decay(&mut self, retention: f32) {
        self.token_boosts.retain(|_, v| {
            *v *= retention;
            *v >= 0.02
        });
    }

    /// Injects soft priming boosts for newly resonated associative concepts.
    pub fn inject_hits(
        &mut self,
        store: &SpanStore,
        vocab: &VocabProjection,
        hits: &[AssociativeHit],
        max_boost: f32,
    ) {
        for hit in hits {
            let Some(span) = store.span(hit.node_id) else {
                continue;
            };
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

    /// Gently applies active priming boosts onto `logits[0..V]` without hard-masking grammar.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        for (&tid, &boost) in &self.token_boosts {
            if let Some(slot) = logits.get_mut(tid as usize)
                && slot.is_finite()
            {
                *slot += boost;
            }
        }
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

/// Runs 2-hop CSR Spreading Activation from Ghost-Logit tokens (`ranks 4..64`),
/// amplifying nodes where multiple faint ghost tokens triangulate onto a shared concept.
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

    // Map ghost tokens to directly matching seed concept nodes.
    let mut seed_activations: Vec<(u32, f32, u32)> = Vec::new(); // (node_id, weight, ghost_idx)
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
        for sp in store.spans() {
            let matched = sp.entity.to_ascii_lowercase().contains(&piece_lower)
                || sp
                    .priming_terms
                    .iter()
                    .any(|t| t.to_ascii_lowercase().contains(&piece_lower));
            if matched {
                seed_activations.push((sp.id, rel_prob, g_idx as u32));
            }
        }
    }

    if seed_activations.is_empty() {
        return Vec::new();
    }

    // Accumulate 2-hop spreading activation with distinct-source triangulation bitmask (u64).
    let mut energy_map: HashMap<u32, (f32, u64, bool)> = HashMap::new();
    let graph = store.graph();

    for &(seed_node, seed_e, g_idx) in &seed_activations {
        let mask_bit = 1u64 << (g_idx.min(63));
        // Hop 1
        for e1 in graph.neighbors(seed_node) {
            let w1 = f32::from(e1.weight_q8) / 255.0;
            let hop1_e = seed_e * w1 * edge_channel_gain(e1.kind);
            let is_struct1 = e1.kind == AssocEdgeKind::StructuralIsomorphic;
            update_acc(&mut energy_map, e1.target, hop1_e, mask_bit, is_struct1);

            // Hop 2 (decayed)
            for e2 in graph.neighbors(e1.target) {
                if e2.target == seed_node {
                    continue;
                }
                let w2 = f32::from(e2.weight_q8) / 255.0;
                let hop2_e = hop1_e * w2 * 0.55 * edge_channel_gain(e2.kind);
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
            // Multi-source triangulation multiplier: 2+ independent ghost tokens converging
            // onto the same 1-2 hop target earn a strong nonlinear resonance gain.
            let triangulation_gain = if sources >= 3 {
                2.4
            } else if sources == 2 {
                1.75
            } else {
                1.0
            };
            let total_e = raw_e * triangulation_gain;
            if total_e >= 0.04 {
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
        AssocEdgeKind::StructuralIsomorphic => 1.25,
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
