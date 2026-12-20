//! UTF-8 canonical knowledge shard (`SpanStore`), 64-byte aligned zero-copy `.bby2`
//! (`BorrowedShard<'a>`), 5-tier Biba trust lattice, `chronoresonance` temporal invalidation,
//! Relational Skeleton extractor, 4x16-bit Multi-Probe LSH 64-bit Structural Motif SimHash,
//! and 3-layer CSR Associative Graph (Causal, StructuralIsomorphic, Stigmergy).

use std::collections::{HashMap, HashSet};

use crate::resonance::bytes_contains_ascii_ci;
use crate::scope_ac::EntityScopeMatcher;

/// 5-tier Biba integrity level governing factual authority and falsification power.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum BibaTier {
    Untrusted = 0,
    Community = 1,
    Verified = 2,
    Signed = 3,
    Axiom = 4,
}

impl BibaTier {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Untrusted),
            1 => Some(Self::Community),
            2 => Some(Self::Verified),
            3 => Some(Self::Signed),
            4 => Some(Self::Axiom),
            _ => None,
        }
    }
}

/// Typed associative edge channels in the 3-layer CSR associative graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AssocEdgeKind {
    /// Temporal or causal transition (`A -> B`, chronoresonance chain).
    Causal = 0,
    /// Domain-independent relational skeleton isomorphism (`A ~= C`).
    StructuralIsomorphic = 1,
    /// Experience-reinforced pheromone shortcut updated on entropy drop.
    Stigmergy = 2,
}

impl AssocEdgeKind {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Causal),
            1 => Some(Self::StructuralIsomorphic),
            2 => Some(Self::Stigmergy),
            _ => None,
        }
    }
}

/// A deterministic, tokenizer-agnostic UTF-8 fact & concept node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactSpan {
    /// Node index inside the store.
    pub id: u32,
    /// Canonical entity or concept trigger (e.g. `"Babelea-preview"`, `"cache-aside"`).
    pub entity: String,
    /// Context / attribute cue preceding the value (e.g. `"version "`, `"port "`).
    pub trigger_prefix: String,
    /// Active authoritative UTF-8 continuation value (e.g. `"v0.7.0"`).
    pub active_value: String,
    /// Superseded / invalidated values tracked for Top-K counterfactual falsification.
    pub expired_values: Vec<String>,
    /// Keywords / surface cues associated with this concept for associative priming.
    pub priming_terms: Vec<String>,
    /// 64-bit Structural Motif SimHash representing domain-independent relational skeleton.
    pub motif_simhash: u64,
    /// Biba trust level of this span.
    pub biba: BibaTier,
}

/// Computes a deterministic 64-bit SimHash over abstract relational motif roles.
#[must_use]
pub fn structural_simhash64(motif_features: &[&str]) -> u64 {
    if motif_features.is_empty() {
        return 0;
    }
    let mut accum = [0i32; 64];
    for feat in motif_features {
        accumulate_simhash_token(&mut accum, feat.as_bytes());
    }
    finalize_simhash(&accum)
}

fn accumulate_simhash_token(accum: &mut [i32; 64], token: &[u8]) {
    let h = splitmix64(fnv1a64(token));
    for (bit, slot) in accum.iter_mut().enumerate() {
        if (h >> bit) & 1 == 1 {
            *slot += 1;
        } else {
            *slot -= 1;
        }
    }
}

fn finalize_simhash(accum: &[i32; 64]) -> u64 {
    let mut out = 0u64;
    for (bit, &score) in accum.iter().enumerate() {
        if score > 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

/// Extracts domain-independent relational skeleton roles from free text or structured
/// `role:pattern` descriptions by stripping proper nouns, numbers, and version literals
/// and mapping causal/mechanistic cues into canonical structural slots.
#[must_use]
pub fn extract_relational_skeleton(description: &str) -> Vec<String> {
    const ROLE_LEXICON: &[(&[&str], &str)] = &[
        (
            &[
                "latency",
                "slow",
                "bottleneck",
                "stall",
                "wait",
                "遅延",
                "律速",
            ],
            "bottleneck:latency",
        ),
        (
            &[
                "cache",
                "buffer",
                "memo",
                "replica",
                "cdn",
                "キャッシュ",
                "複製",
            ],
            "intervention:front-cache",
        ),
        (
            &[
                "stale",
                "inconsistent",
                "drift",
                "desync",
                "outdated",
                "不整合",
                "陳腐化",
            ],
            "failure:stale-state",
        ),
        (
            &[
                "epoch",
                "generation",
                "fence",
                "lease",
                "version-tag",
                "世代",
                "エポック",
            ],
            "resolution:epoch-fence",
        ),
        (
            &[
                "burst",
                "spike",
                "flood",
                "thundering",
                "overload",
                "スパイク",
                "輻輳",
            ],
            "bottleneck:load-burst",
        ),
        (
            &[
                "backoff",
                "jitter",
                "token-bucket",
                "shed",
                "throttle",
                "バックオフ",
                "間引き",
            ],
            "resolution:rate-damping",
        ),
        (
            &["rollback", "undo", "rewind", "truncate", "巻き戻し"],
            "cost:state-rollback",
        ),
        (
            &["prevent", "mask", "prefilter", "sieve", "事前", "焼却"],
            "resolution:preventive-filter",
        ),
    ];

    let lower = description.to_ascii_lowercase();
    let mut roles: Vec<String> = Vec::new();

    // Preserve explicit canonical `slot:role` tokens if provided directly.
    for raw_tok in lower.split(|c: char| c.is_whitespace() || c == ',' || c == ';' || c == '|') {
        let tok = raw_tok.trim_matches(|c: char| c == '(' || c == ')' || c == '[' || c == ']');
        if let Some((lhs, rhs)) = tok.split_once(':')
            && is_abstract_role_slot(lhs)
            && !rhs.is_empty()
            && !rhs.chars().any(|c| c.is_ascii_digit())
        {
            let norm = format!("{lhs}:{rhs}");
            if !roles.contains(&norm) {
                roles.push(norm);
            }
        }
    }

    for &(cues, canonical) in ROLE_LEXICON {
        if cues.iter().any(|cue| lower.contains(cue)) {
            let s = canonical.to_owned();
            if !roles.contains(&s) {
                roles.push(s);
            }
        }
    }

    // Encode ordered role transitions (`role_i => role_{i+1}`) to capture causal topology!
    let base_len = roles.len();
    if base_len >= 2 {
        for i in 0..(base_len - 1) {
            roles.push(format!("chain:{}=>{}", roles[i], roles[i + 1]));
        }
    }
    roles
}

/// Computes a 64-bit Structural Motif SimHash directly from a free-text or role-annotated description.
#[must_use]
pub fn motif_simhash_from_text(description: &str) -> u64 {
    let roles = extract_relational_skeleton(description);
    if roles.is_empty() {
        return 0;
    }
    let mut accum = [0i32; 64];
    for r in &roles {
        accumulate_simhash_token(&mut accum, r.as_bytes());
    }
    finalize_simhash(&accum)
}

fn is_abstract_role_slot(slot: &str) -> bool {
    matches!(
        slot,
        "cause"
            | "bottleneck"
            | "intervention"
            | "action"
            | "failure"
            | "side_effect"
            | "resolution"
            | "fix"
            | "cost"
            | "flow"
    )
}

/// Hamming distance between two 64-bit structural motif SimHashes.
#[must_use]
pub const fn motif_hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// 4-Band x 16-bit Multi-Probe LSH index over 64-bit Structural Motif SimHashes.
///
/// By the pigeonhole principle:
/// - Exact band match across 4x16-bit bands guarantees 100% recall for Hamming distance `<= 3`.
/// - 1-bit flip multi-probe across 4x16-bit bands (`4 * 17 = 68` bucket lookups/node) guarantees
///   100% deterministic recall for Hamming distance `<= 7` and high recall up to `12..=16`,
///   scaling linearly `O(N)` to `50,000+` nodes in milliseconds instead of `O(N^2)`.
#[derive(Debug, Default)]
pub struct MotifLshIndex {
    bands: [HashMap<u16, Vec<(u32, u64)>>; 4],
}

impl MotifLshIndex {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `(node_id, simhash)` and returns matching existing `(peer_id, hamming_dist)` pairs
    /// within `max_hamming` (capped at `max_neighbors_per_node` closest structural peers).
    pub fn insert_and_query(
        &mut self,
        node_id: u32,
        simhash: u64,
        max_hamming: u32,
        max_neighbors_per_node: usize,
    ) -> Vec<(u32, u32)> {
        if simhash == 0 {
            return Vec::new();
        }
        let parts = [
            (simhash & 0xffff) as u16,
            ((simhash >> 16) & 0xffff) as u16,
            ((simhash >> 32) & 0xffff) as u16,
            ((simhash >> 48) & 0xffff) as u16,
        ];
        let use_one_bit_probes = max_hamming >= 4;
        let mut seen = HashSet::new();
        let mut matches = Vec::new();

        for (b_idx, &band_val) in parts.iter().enumerate() {
            self.collect_bucket(
                b_idx,
                band_val,
                simhash,
                max_hamming,
                &mut seen,
                &mut matches,
            );
            if use_one_bit_probes {
                for bit in 0..16u16 {
                    let probed = band_val ^ (1u16 << bit);
                    self.collect_bucket(
                        b_idx,
                        probed,
                        simhash,
                        max_hamming,
                        &mut seen,
                        &mut matches,
                    );
                }
            }
        }

        for (b_idx, &band_val) in parts.iter().enumerate() {
            self.bands[b_idx]
                .entry(band_val)
                .or_default()
                .push((node_id, simhash));
        }

        matches.sort_by_key(|&(peer, dist)| (dist, peer));
        matches.truncate(max_neighbors_per_node);
        matches
    }

    fn collect_bucket(
        &self,
        band_idx: usize,
        key: u16,
        simhash: u64,
        max_hamming: u32,
        seen: &mut HashSet<u32>,
        matches: &mut Vec<(u32, u32)>,
    ) {
        if let Some(bucket) = self.bands[band_idx].get(&key) {
            for &(peer_id, peer_hash) in bucket {
                let dist = motif_hamming(simhash, peer_hash);
                if dist <= max_hamming && seen.insert(peer_id) {
                    matches.push((peer_id, dist));
                }
            }
        }
    }
}

#[must_use]
const fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    hash
}

#[must_use]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Pure-Rust IEEE CRC32 checksum for `.bby1` / `.bby2` binary shard integrity verification.
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Outgoing CSR edge view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsrEdge {
    pub target: u32,
    pub kind: AssocEdgeKind,
    /// Quantized base weight (`1..=255` maps to `1/255 ..= 1.0`).
    pub weight_q8: u8,
}

/// Static Compressed Sparse Row (CSR) associative graph paired with a lightweight
/// dynamic Stigmergy pheromone delta map.
#[derive(Debug, Clone, Default)]
pub struct CsrAssocGraph {
    pub row_offsets: Vec<u32>,
    pub targets: Vec<u32>,
    pub kinds: Vec<AssocEdgeKind>,
    pub weights_q8: Vec<u8>,
    /// Dynamic Stigmergy delta (`(src, dst) -> bonus_q8`) reinforced on entropy drop.
    stigmergy_delta: HashMap<(u32, u32), u8>,
}

impl CsrAssocGraph {
    #[must_use]
    pub fn build(num_nodes: usize, mut edges: Vec<(u32, u32, AssocEdgeKind, u8)>) -> Self {
        edges.sort_by_key(|e| (e.0, e.1, e.2 as u8));
        edges.dedup_by(|a, b| {
            if a.0 == b.0 && a.1 == b.1 && a.2 == b.2 {
                b.3 = b.3.max(a.3);
                true
            } else {
                false
            }
        });
        let mut row_offsets = vec![0u32; num_nodes + 1];
        let mut targets = Vec::with_capacity(edges.len());
        let mut kinds = Vec::with_capacity(edges.len());
        let mut weights_q8 = Vec::with_capacity(edges.len());

        for (src, dst, kind, w) in edges {
            if (src as usize) < num_nodes && (dst as usize) < num_nodes {
                row_offsets[src as usize + 1] += 1;
                targets.push(dst);
                kinds.push(kind);
                weights_q8.push(w.max(1));
            }
        }
        for i in 0..num_nodes {
            row_offsets[i + 1] += row_offsets[i];
        }
        Self {
            row_offsets,
            targets,
            kinds,
            weights_q8,
            stigmergy_delta: HashMap::new(),
        }
    }

    /// Iterates outgoing CSR edges from `node`.
    pub fn neighbors(&self, node: u32) -> impl Iterator<Item = CsrEdge> + '_ {
        let idx = node as usize;
        let (start, end) = if idx + 1 < self.row_offsets.len() {
            (
                self.row_offsets[idx] as usize,
                self.row_offsets[idx + 1] as usize,
            )
        } else {
            (0, 0)
        };
        (start..end).map(move |i| {
            let dst = self.targets[i];
            let base = self.weights_q8[i];
            let bonus = self.stigmergy_delta.get(&(node, dst)).copied().unwrap_or(0);
            CsrEdge {
                target: dst,
                kind: self.kinds[i],
                weight_q8: base.saturating_add(bonus),
            }
        })
    }

    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.targets.len()
    }

    #[must_use]
    pub fn out_degree(&self, node: u32) -> usize {
        let idx = node as usize;
        if idx + 1 < self.row_offsets.len() {
            (self.row_offsets[idx + 1] - self.row_offsets[idx]) as usize
        } else {
            0
        }
    }

    /// Reinforces an associative transition `(src -> dst)` when downstream SLM entropy drops.
    pub fn reinforce_stigmergy(&mut self, src: u32, dst: u32, delta_q8: u8) {
        let entry = self.stigmergy_delta.entry((src, dst)).or_insert(0);
        *entry = entry.saturating_add(delta_q8);
    }

    #[must_use]
    pub fn stigmergy_bonus(&self, src: u32, dst: u32) -> u8 {
        self.stigmergy_delta.get(&(src, dst)).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn stigmergy_entries(&self) -> &HashMap<(u32, u32), u8> {
        &self.stigmergy_delta
    }

    pub fn set_stigmergy_bonus(&mut self, src: u32, dst: u32, weight_q8: u8) {
        if weight_q8 == 0 {
            self.stigmergy_delta.remove(&(src, dst));
        } else {
            self.stigmergy_delta.insert((src, dst), weight_q8);
        }
    }
}

/// Binary magics for `.bby1` (`BABYLEA\x01`) and 64B-aligned zero-copy `.bby2` (`BABYLEA\x02`).
const BBY1_MAGIC: &[u8; 8] = b"BABYLEA\x01";
const BBY2_MAGIC: &[u8; 8] = b"BABYLEA\x02";
const BBY2_HEADER_LEN: usize = 64;
const BBY2_SPAN_REC_LEN: usize = 48;

/// Error returned when decoding a `.bby1` or `.bby2` binary knowledge shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardError {
    InvalidMagic,
    Truncated,
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidUtf8,
    InvalidEnumTag,
    OutOfBoundsOffset,
    UnalignedSection,
}

/// Zero-allocation borrowed view of a span inside a 64B-aligned `.bby2` shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BorrowedSpanView<'a> {
    pub id: u32,
    pub entity: &'a str,
    pub trigger_prefix: &'a str,
    pub active_value: &'a str,
    pub motif_simhash: u64,
    pub biba: BibaTier,
    expired_slice: &'a [u8],
    expired_count: u32,
    priming_slice: &'a [u8],
    priming_count: u32,
}

impl<'a> BorrowedSpanView<'a> {
    /// Zero-allocation iterator over expired/superseded UTF-8 values.
    pub fn expired_values(&self) -> ArenaStrIter<'a> {
        ArenaStrIter {
            buf: self.expired_slice,
            rem: self.expired_count,
        }
    }

    /// Zero-allocation iterator over associative priming terms.
    pub fn priming_terms(&self) -> ArenaStrIter<'a> {
        ArenaStrIter {
            buf: self.priming_slice,
            rem: self.priming_count,
        }
    }
}

/// Zero-allocation iterator over length-prefixed verified UTF-8 strings in `.bby2` arena.
#[derive(Debug, Clone, Copy)]
pub struct ArenaStrIter<'a> {
    buf: &'a [u8],
    rem: u32,
}

impl<'a> Iterator for ArenaStrIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rem == 0 || self.buf.len() < 4 {
            return None;
        }
        let len = u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]) as usize;
        if 4 + len > self.buf.len() {
            self.rem = 0;
            return None;
        }
        let s = std::str::from_utf8(&self.buf[4..4 + len]).ok()?;
        self.buf = &self.buf[4 + len..];
        self.rem -= 1;
        Some(s)
    }
}

/// Zero-copy, heap-allocation-free view over an in-memory or `mmap`'d 64B-aligned `.bby2` shard.
///
/// Layout (all major sections padded to 64-byte boundaries, `#![forbid(unsafe_code)]`):
/// - `[0..64)`: Fixed 64B header (`BABYLEA\x02`, span_count, edge_count, section offsets & sizes)
/// - `[span_table_off .. +span_count * 48)`: Fixed 48B span descriptors (`O(1)` random access)
/// - `[csr_offsets_off .. +(span_count + 1) * 4)`: CSR `row_offsets` (`u32` LE)
/// - `[csr_edges_off .. +edge_count * 8)`: CSR packed edges (`target: u32`, `kind: u8`, `weight: u8`, `pad: u16`)
/// - `[arena_off .. arena_off + arena_len)`: UTF-8 string & list arena
/// - `[file_len - 4 .. file_len)`: Trailing IEEE CRC32 over `[0 .. file_len - 4)`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BorrowedShard<'a> {
    raw: &'a [u8],
    span_count: u32,
    edge_count: u32,
    span_table_off: usize,
    csr_offsets_off: usize,
    csr_edges_off: usize,
    arena_off: usize,
    arena_len: usize,
}

impl<'a> BorrowedShard<'a> {
    /// Validates CRC32, 64B section alignment, descriptor bounds, and UTF-8 arena slices
    /// without allocating a single `String` or `Vec`.
    pub fn from_bytes(raw: &'a [u8]) -> Result<Self, ShardError> {
        if raw.len() < BBY2_HEADER_LEN + 4 {
            return Err(ShardError::Truncated);
        }
        if &raw[..8] != BBY2_MAGIC {
            return Err(ShardError::InvalidMagic);
        }
        let payload_end = raw.len() - 4;
        let expected_crc = le_u32(raw, payload_end)?;
        let actual_crc = crc32_ieee(&raw[..payload_end]);
        if expected_crc != actual_crc {
            return Err(ShardError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let span_count = le_u32(raw, 8)?;
        let edge_count = le_u32(raw, 12)?;
        let span_table_off = le_u32(raw, 16)? as usize;
        let csr_offsets_off = le_u32(raw, 20)? as usize;
        let csr_edges_off = le_u32(raw, 24)? as usize;
        let arena_off = le_u32(raw, 28)? as usize;
        let arena_len = le_u32(raw, 32)? as usize;

        for &off in &[span_table_off, csr_offsets_off, csr_edges_off, arena_off] {
            if off % 64 != 0 {
                return Err(ShardError::UnalignedSection);
            }
        }

        let span_bytes = (span_count as usize)
            .checked_mul(BBY2_SPAN_REC_LEN)
            .ok_or(ShardError::OutOfBoundsOffset)?;
        let csr_off_bytes = (span_count as usize + 1)
            .checked_mul(4)
            .ok_or(ShardError::OutOfBoundsOffset)?;
        let csr_edge_bytes = (edge_count as usize)
            .checked_mul(8)
            .ok_or(ShardError::OutOfBoundsOffset)?;

        check_range(span_table_off, span_bytes, payload_end)?;
        check_range(csr_offsets_off, csr_off_bytes, payload_end)?;
        check_range(csr_edges_off, csr_edge_bytes, payload_end)?;
        check_range(arena_off, arena_len, payload_end)?;

        let shard = Self {
            raw,
            span_count,
            edge_count,
            span_table_off,
            csr_offsets_off,
            csr_edges_off,
            arena_off,
            arena_len,
        };

        // Fail-closed eager validation of descriptor arena slices, enums, and CSR monotonicity.
        for id in 0..span_count {
            let view = shard.span_checked(id)?;
            let mut exp_it = view.expired_values();
            for _ in 0..view.expired_count {
                if exp_it.next().is_none() {
                    return Err(ShardError::OutOfBoundsOffset);
                }
            }
            let mut prm_it = view.priming_terms();
            for _ in 0..view.priming_count {
                if prm_it.next().is_none() {
                    return Err(ShardError::OutOfBoundsOffset);
                }
            }
        }

        let mut prev_row = 0u32;
        for i in 0..=(span_count as usize) {
            let r = le_u32(raw, csr_offsets_off + i * 4)?;
            if r < prev_row || r > edge_count {
                return Err(ShardError::OutOfBoundsOffset);
            }
            prev_row = r;
        }
        for e in 0..(edge_count as usize) {
            let base = csr_edges_off + e * 8;
            let dst = le_u32(raw, base)?;
            if dst >= span_count {
                return Err(ShardError::OutOfBoundsOffset);
            }
            if AssocEdgeKind::from_u8(raw[base + 4]).is_none() {
                return Err(ShardError::InvalidEnumTag);
            }
        }

        Ok(shard)
    }

    #[must_use]
    pub const fn span_count(&self) -> u32 {
        self.span_count
    }

    #[must_use]
    pub const fn edge_count(&self) -> u32 {
        self.edge_count
    }

    /// `O(1)` zero-copy span lookup by `id`.
    #[must_use]
    pub fn span(&self, id: u32) -> Option<BorrowedSpanView<'a>> {
        self.span_checked(id).ok()
    }

    /// `O(deg)` zero-copy CSR neighbor iterator for `node`.
    pub fn neighbors(&self, node: u32) -> impl Iterator<Item = CsrEdge> + 'a {
        let (start, end) = if node < self.span_count {
            let base = self.csr_offsets_off + (node as usize) * 4;
            let s = le_u32(self.raw, base).unwrap_or(0) as usize;
            let e = le_u32(self.raw, base + 4).unwrap_or(0) as usize;
            (s, e)
        } else {
            (0, 0)
        };
        let raw = self.raw;
        let edges_off = self.csr_edges_off;
        (start..end).filter_map(move |idx| {
            let pos = edges_off + idx * 8;
            let target = le_u32(raw, pos).ok()?;
            let kind = AssocEdgeKind::from_u8(raw[pos + 4])?;
            let weight_q8 = raw[pos + 5];
            Some(CsrEdge {
                target,
                kind,
                weight_q8,
            })
        })
    }

    /// Materializes an owned `SpanStore` when dynamic mutation or Stigmergy updates are desired.
    #[must_use]
    pub fn to_owned_store(&self) -> SpanStore {
        let mut store = SpanStore::new();
        for id in 0..self.span_count {
            if let Some(v) = self.span(id) {
                store.add_span(
                    v.entity,
                    v.trigger_prefix,
                    v.active_value,
                    v.expired_values().map(ToOwned::to_owned).collect(),
                    v.priming_terms().map(ToOwned::to_owned).collect(),
                    v.motif_simhash,
                    v.biba,
                );
            }
        }
        let mut edges = Vec::with_capacity(self.edge_count as usize);
        for src in 0..self.span_count {
            for e in self.neighbors(src) {
                edges.push((src, e.target, e.kind, e.weight_q8));
            }
        }
        store.pending_edges = edges.clone();
        store.graph = CsrAssocGraph::build(self.span_count as usize, edges);
        store.scope_matcher = EntityScopeMatcher::build(&store.spans);
        store.graph_dirty = false;
        store
    }

    fn span_checked(&self, id: u32) -> Result<BorrowedSpanView<'a>, ShardError> {
        if id >= self.span_count {
            return Err(ShardError::OutOfBoundsOffset);
        }
        let rec = self.span_table_off + (id as usize) * BBY2_SPAN_REC_LEN;
        let ent_off = le_u32(self.raw, rec)? as usize;
        let ent_len = le_u32(self.raw, rec + 4)? as usize;
        let trg_off = le_u32(self.raw, rec + 8)? as usize;
        let trg_len = le_u32(self.raw, rec + 12)? as usize;
        let act_off = le_u32(self.raw, rec + 16)? as usize;
        let act_len = le_u32(self.raw, rec + 20)? as usize;
        let exp_off = le_u32(self.raw, rec + 24)? as usize;
        let prm_off = le_u32(self.raw, rec + 28)? as usize;
        let exp_cnt = u32::from(le_u16(self.raw, rec + 32)?);
        let prm_cnt = u32::from(le_u16(self.raw, rec + 34)?);
        let biba = BibaTier::from_u8(self.raw[rec + 36]).ok_or(ShardError::InvalidEnumTag)?;
        let motif_simhash = le_u64(self.raw, rec + 40)?;

        Ok(BorrowedSpanView {
            id,
            entity: self.arena_str(ent_off, ent_len)?,
            trigger_prefix: self.arena_str(trg_off, trg_len)?,
            active_value: self.arena_str(act_off, act_len)?,
            motif_simhash,
            biba,
            expired_slice: self.arena_tail(exp_off)?,
            expired_count: exp_cnt,
            priming_slice: self.arena_tail(prm_off)?,
            priming_count: prm_cnt,
        })
    }
}

/// Tokenizer-agnostic UTF-8 knowledge & associative store.
#[derive(Debug, Clone, Default)]
pub struct SpanStore {
    spans: Vec<FactSpan>,
    pending_edges: Vec<(u32, u32, AssocEdgeKind, u8)>,
    graph: CsrAssocGraph,
    scope_matcher: EntityScopeMatcher,
    graph_dirty: bool,
}

impl SpanStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a `FactSpan` and returns its assigned `NodeId` (`u32`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_span(
        &mut self,
        entity: impl Into<String>,
        trigger_prefix: impl Into<String>,
        active_value: impl Into<String>,
        expired_values: Vec<String>,
        priming_terms: Vec<String>,
        motif_simhash: u64,
        biba: BibaTier,
    ) -> u32 {
        let id = self.spans.len() as u32;
        self.spans.push(FactSpan {
            id,
            entity: entity.into(),
            trigger_prefix: trigger_prefix.into(),
            active_value: active_value.into(),
            expired_values,
            priming_terms,
            motif_simhash,
            biba,
        });
        self.graph_dirty = true;
        id
    }

    /// Registers a typed directed associative edge `(src -> dst)`.
    pub fn add_assoc_edge(&mut self, src: u32, dst: u32, kind: AssocEdgeKind, weight_q8: u8) {
        self.pending_edges.push((src, dst, kind, weight_q8));
        self.graph_dirty = true;
    }

    /// Automatically links cross-domain nodes whose `motif_simhash` Hamming distance
    /// is within `max_hamming` (`<= 64`) using the 4x16-bit Multi-Probe LSH index.
    pub fn seal_or_rebuild(&mut self, max_hamming: u32) {
        self.rebuild_graph(max_hamming);
    }

    /// Rebuilds the CSR associative graph using `MotifLshIndex` (`O(N)` scaling to 50k+ nodes).
    pub fn rebuild_graph(&mut self, max_hamming: u32) {
        let mut all_edges = self.pending_edges.clone();
        let n = self.spans.len();
        let mut lsh = MotifLshIndex::new();

        for (i, sp) in self.spans.iter().enumerate() {
            if sp.motif_simhash == 0 {
                continue;
            }
            let peers = lsh.insert_and_query(i as u32, sp.motif_simhash, max_hamming, 16);
            for (peer_id, dist) in peers {
                let similarity_q8 = ((64u32.saturating_sub(dist) * 255) / 64).clamp(32, 255) as u8;
                all_edges.push((
                    i as u32,
                    peer_id,
                    AssocEdgeKind::StructuralIsomorphic,
                    similarity_q8,
                ));
                all_edges.push((
                    peer_id,
                    i as u32,
                    AssocEdgeKind::StructuralIsomorphic,
                    similarity_q8,
                ));
            }
        }

        self.graph = CsrAssocGraph::build(n, all_edges);
        self.scope_matcher = EntityScopeMatcher::build(&self.spans);
        self.graph_dirty = false;
    }

    #[must_use]
    pub fn spans(&self) -> &[FactSpan] {
        &self.spans
    }

    #[must_use]
    pub fn span(&self, id: u32) -> Option<&FactSpan> {
        self.spans.get(id as usize)
    }

    #[must_use]
    pub fn graph(&self) -> &CsrAssocGraph {
        &self.graph
    }

    pub fn graph_mut(&mut self) -> &mut CsrAssocGraph {
        &mut self.graph
    }

    #[must_use]
    pub fn scope_matcher(&self) -> &EntityScopeMatcher {
        &self.scope_matcher
    }

    /// Zero-String-allocation byte-window lookup writing up to `limit` matching span IDs into `out`.
    pub fn search_relevant_bytes_into(&self, window: &[u8], limit: usize, out: &mut Vec<u32>) {
        out.clear();
        if window.is_empty() || limit == 0 {
            return;
        }
        let mut best: [(u32, u32); 8] = [(0, u32::MAX); 8];
        let cap = limit.min(8);
        for sp in &self.spans {
            let mut score = 0u32;
            let eb = sp.entity.as_bytes();
            if !eb.is_empty() && bytes_contains_ascii_ci(window, eb) {
                score += 100 + (eb.len().min(64) as u32);
            }
            let tb = sp.trigger_prefix.trim().as_bytes();
            if !tb.is_empty() && bytes_contains_ascii_ci(window, tb) {
                score += 45;
            }
            if score > 0 {
                score += (sp.biba as u32) * 10;
                for slot in best.iter_mut().take(cap) {
                    if score > slot.0 {
                        *slot = (score, sp.id);
                        break;
                    }
                }
            }
        }
        for &(sc, id) in best.iter().take(cap) {
            if sc > 0 && id != u32::MAX && !out.contains(&id) {
                out.push(id);
            }
        }
    }

    /// Deterministic UTF-8 substring & token match against `text`, ranked by Biba tier
    /// and match specificity.
    #[must_use]
    pub fn search_relevant(&self, text: &str, limit: usize) -> Vec<u32> {
        let lower = text.to_ascii_lowercase();
        let mut scored: Vec<(u32, u32)> = Vec::new();
        for sp in &self.spans {
            let mut score = 0u32;
            let ent_lower = sp.entity.to_ascii_lowercase();
            if !ent_lower.is_empty() && lower.contains(&ent_lower) {
                score += 100 + (sp.entity.len().min(64) as u32);
            }
            let trig_lower = sp.trigger_prefix.trim().to_ascii_lowercase();
            if !trig_lower.is_empty() && lower.contains(&trig_lower) {
                score += 45;
            }
            for term in &sp.priming_terms {
                let tl = term.to_ascii_lowercase();
                if tl.len() >= 2 && lower.contains(&tl) {
                    score += 25;
                }
            }
            if score > 0 {
                score += (sp.biba as u32) * 10;
                scored.push((score, sp.id));
            }
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.into_iter().take(limit).map(|(_, id)| id).collect()
    }

    /// Serializes into a 64-byte aligned zero-copy `.bby2` binary shard with trailing IEEE CRC32.
    #[must_use]
    pub fn to_bby2_bytes(&self) -> Vec<u8> {
        let n = self.spans.len();
        let csr = if self.graph_dirty || self.graph.row_offsets.len() != n + 1 {
            let mut tmp = self.clone();
            tmp.rebuild_graph(8);
            tmp.graph
        } else {
            self.graph.clone()
        };
        let edge_count = csr.targets.len();

        // Build UTF-8 arena & fixed 48-byte span descriptors:
        // [0..4] ent_off, [4..8] ent_len, [8..12] trg_off, [12..16] trg_len,
        // [16..20] act_off, [20..24] act_len, [24..28] exp_off, [28..32] prm_off,
        // [32..34] exp_cnt (u16), [34..36] prm_cnt (u16), [36] biba (u8), [37..40] reserved,
        // [40..48] motif_simhash (u64)
        let mut arena: Vec<u8> = Vec::new();
        let mut span_recs: Vec<u8> = Vec::with_capacity(n * BBY2_SPAN_REC_LEN);

        for sp in &self.spans {
            let (ent_off, ent_len) = arena_push_str(&mut arena, &sp.entity);
            let (trg_off, trg_len) = arena_push_str(&mut arena, &sp.trigger_prefix);
            let (act_off, act_len) = arena_push_str(&mut arena, &sp.active_value);

            let exp_off = arena.len() as u32;
            let exp_cnt = sp.expired_values.len().min(u16::MAX as usize) as u16;
            for ex in sp.expired_values.iter().take(exp_cnt as usize) {
                put_str(&mut arena, ex);
            }

            let prm_off = arena.len() as u32;
            let prm_cnt = sp.priming_terms.len().min(u16::MAX as usize) as u16;
            for pt in sp.priming_terms.iter().take(prm_cnt as usize) {
                put_str(&mut arena, pt);
            }

            put_u32(&mut span_recs, ent_off);
            put_u32(&mut span_recs, ent_len);
            put_u32(&mut span_recs, trg_off);
            put_u32(&mut span_recs, trg_len);
            put_u32(&mut span_recs, act_off);
            put_u32(&mut span_recs, act_len);
            put_u32(&mut span_recs, exp_off);
            put_u32(&mut span_recs, prm_off);
            span_recs.extend_from_slice(&exp_cnt.to_le_bytes());
            span_recs.extend_from_slice(&prm_cnt.to_le_bytes());
            span_recs.push(sp.biba as u8);
            span_recs.extend_from_slice(&[0u8; 3]);
            span_recs.extend_from_slice(&sp.motif_simhash.to_le_bytes());
        }

        let span_table_off = BBY2_HEADER_LEN;
        let csr_offsets_off = align64(span_table_off + span_recs.len());
        let csr_edges_off = align64(csr_offsets_off + (n + 1) * 4);
        let arena_off = align64(csr_edges_off + edge_count * 8);
        let arena_len = arena.len();
        let payload_end = arena_off + arena_len;

        let mut buf = vec![0u8; payload_end];
        buf[..8].copy_from_slice(BBY2_MAGIC);
        buf[8..12].copy_from_slice(&(n as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(edge_count as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&(span_table_off as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&(csr_offsets_off as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&(csr_edges_off as u32).to_le_bytes());
        buf[28..32].copy_from_slice(&(arena_off as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&(arena_len as u32).to_le_bytes());

        buf[span_table_off..span_table_off + span_recs.len()].copy_from_slice(&span_recs);
        for (i, &ro) in csr.row_offsets.iter().enumerate() {
            let pos = csr_offsets_off + i * 4;
            buf[pos..pos + 4].copy_from_slice(&ro.to_le_bytes());
        }
        for i in 0..edge_count {
            let pos = csr_edges_off + i * 8;
            buf[pos..pos + 4].copy_from_slice(&csr.targets[i].to_le_bytes());
            buf[pos + 4] = csr.kinds[i] as u8;
            buf[pos + 5] = csr.weights_q8[i];
        }
        buf[arena_off..arena_off + arena_len].copy_from_slice(&arena);

        let crc = crc32_ieee(&buf);
        put_u32(&mut buf, crc);
        buf
    }

    /// Serializes the store into a `.bby1` binary shard with trailing IEEE CRC32.
    #[must_use]
    pub fn to_bby1_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(BBY1_MAGIC);
        put_u32(&mut buf, self.spans.len() as u32);
        for sp in &self.spans {
            put_str(&mut buf, &sp.entity);
            put_str(&mut buf, &sp.trigger_prefix);
            put_str(&mut buf, &sp.active_value);
            put_u32(&mut buf, sp.expired_values.len() as u32);
            for ex in &sp.expired_values {
                put_str(&mut buf, ex);
            }
            put_u32(&mut buf, sp.priming_terms.len() as u32);
            for pt in &sp.priming_terms {
                put_str(&mut buf, pt);
            }
            buf.extend_from_slice(&sp.motif_simhash.to_le_bytes());
            buf.push(sp.biba as u8);
        }
        put_u32(&mut buf, self.pending_edges.len() as u32);
        for &(src, dst, kind, w) in &self.pending_edges {
            put_u32(&mut buf, src);
            put_u32(&mut buf, dst);
            buf.push(kind as u8);
            buf.push(w);
        }
        let crc = crc32_ieee(&buf);
        put_u32(&mut buf, crc);
        buf
    }

    /// Auto-detects and loads either a `.bby2` zero-copy shard or a legacy `.bby1` shard.
    pub fn from_bby1_bytes(bytes: &[u8], auto_motif_hamming: u32) -> Result<Self, ShardError> {
        if bytes.len() >= 8 && &bytes[..8] == BBY2_MAGIC {
            return Ok(BorrowedShard::from_bytes(bytes)?.to_owned_store());
        }
        if bytes.len() < 16 {
            return Err(ShardError::Truncated);
        }
        if &bytes[..8] != BBY1_MAGIC {
            return Err(ShardError::InvalidMagic);
        }
        let payload_end = bytes.len() - 4;
        let expected = u32::from_le_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]);
        let actual = crc32_ieee(&bytes[..payload_end]);
        if expected != actual {
            return Err(ShardError::ChecksumMismatch { expected, actual });
        }

        let mut cur = 8usize;
        let span_count = read_u32(bytes, &mut cur)? as usize;
        // Minimum wire size of 1 span in .bby1 is 3*4 + 4 + 4 + 8 + 1 = 29 bytes:
        // reject untrusted count headers before allocating!
        if span_count > (payload_end.saturating_sub(cur)) / 29 {
            return Err(ShardError::Truncated);
        }
        let mut store = Self::new();
        for _ in 0..span_count {
            let entity = read_str(bytes, &mut cur)?;
            let trigger_prefix = read_str(bytes, &mut cur)?;
            let active_value = read_str(bytes, &mut cur)?;
            let exp_len = read_u32(bytes, &mut cur)? as usize;
            if exp_len > (payload_end.saturating_sub(cur)) / 4 {
                return Err(ShardError::Truncated);
            }
            let mut expired_values = Vec::with_capacity(exp_len);
            for _ in 0..exp_len {
                expired_values.push(read_str(bytes, &mut cur)?);
            }
            let pt_len = read_u32(bytes, &mut cur)? as usize;
            if pt_len > (payload_end.saturating_sub(cur)) / 4 {
                return Err(ShardError::Truncated);
            }
            let mut priming_terms = Vec::with_capacity(pt_len);
            for _ in 0..pt_len {
                priming_terms.push(read_str(bytes, &mut cur)?);
            }
            let motif_simhash = read_u64(bytes, &mut cur)?;
            let biba_raw = read_u8(bytes, &mut cur)?;
            let biba = BibaTier::from_u8(biba_raw).ok_or(ShardError::InvalidEnumTag)?;
            store.add_span(
                entity,
                trigger_prefix,
                active_value,
                expired_values,
                priming_terms,
                motif_simhash,
                biba,
            );
        }
        let edge_count = read_u32(bytes, &mut cur)? as usize;
        if edge_count > (payload_end.saturating_sub(cur)) / 10 {
            return Err(ShardError::Truncated);
        }
        for _ in 0..edge_count {
            let src = read_u32(bytes, &mut cur)?;
            let dst = read_u32(bytes, &mut cur)?;
            let kind_raw = read_u8(bytes, &mut cur)?;
            let kind = AssocEdgeKind::from_u8(kind_raw).ok_or(ShardError::InvalidEnumTag)?;
            let w = read_u8(bytes, &mut cur)?;
            store.add_assoc_edge(src, dst, kind, w);
        }
        store.rebuild_graph(auto_motif_hamming);
        Ok(store)
    }
}

const fn align64(x: usize) -> usize {
    (x + 63) & !63
}

fn check_range(off: usize, len: usize, limit: usize) -> Result<(), ShardError> {
    let end = off.checked_add(len).ok_or(ShardError::OutOfBoundsOffset)?;
    if end > limit {
        return Err(ShardError::OutOfBoundsOffset);
    }
    Ok(())
}

fn arena_push_str(arena: &mut Vec<u8>, s: &str) -> (u32, u32) {
    let off = arena.len() as u32;
    let len = s.len() as u32;
    arena.extend_from_slice(s.as_bytes());
    (off, len)
}

fn le_u16(bytes: &[u8], off: usize) -> Result<u16, ShardError> {
    if off + 2 > bytes.len() {
        return Err(ShardError::Truncated);
    }
    Ok(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
}

fn le_u32(bytes: &[u8], off: usize) -> Result<u32, ShardError> {
    if off + 4 > bytes.len() {
        return Err(ShardError::Truncated);
    }
    Ok(u32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ]))
}

fn le_u64(bytes: &[u8], off: usize) -> Result<u64, ShardError> {
    if off + 8 > bytes.len() {
        return Err(ShardError::Truncated);
    }
    Ok(u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ]))
}

impl<'a> BorrowedShard<'a> {
    fn arena_str(&self, rel_off: usize, len: usize) -> Result<&'a str, ShardError> {
        check_range(rel_off, len, self.arena_len)?;
        let abs = self.arena_off + rel_off;
        std::str::from_utf8(&self.raw[abs..abs + len]).map_err(|_| ShardError::InvalidUtf8)
    }

    fn arena_tail(&self, rel_off: usize) -> Result<&'a [u8], ShardError> {
        if rel_off > self.arena_len {
            return Err(ShardError::OutOfBoundsOffset);
        }
        Ok(&self.raw[self.arena_off + rel_off..self.arena_off + self.arena_len])
    }
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

fn read_u8(bytes: &[u8], cur: &mut usize) -> Result<u8, ShardError> {
    if *cur >= bytes.len() - 4 {
        return Err(ShardError::Truncated);
    }
    let v = bytes[*cur];
    *cur += 1;
    Ok(v)
}

fn read_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, ShardError> {
    if *cur + 4 > bytes.len() - 4 {
        return Err(ShardError::Truncated);
    }
    let v = u32::from_le_bytes([
        bytes[*cur],
        bytes[*cur + 1],
        bytes[*cur + 2],
        bytes[*cur + 3],
    ]);
    *cur += 4;
    Ok(v)
}

fn read_u64(bytes: &[u8], cur: &mut usize) -> Result<u64, ShardError> {
    if *cur + 8 > bytes.len() - 4 {
        return Err(ShardError::Truncated);
    }
    let v = u64::from_le_bytes([
        bytes[*cur],
        bytes[*cur + 1],
        bytes[*cur + 2],
        bytes[*cur + 3],
        bytes[*cur + 4],
        bytes[*cur + 5],
        bytes[*cur + 6],
        bytes[*cur + 7],
    ]);
    *cur += 8;
    Ok(v)
}

fn read_str(bytes: &[u8], cur: &mut usize) -> Result<String, ShardError> {
    let len = read_u32(bytes, cur)? as usize;
    if *cur + len > bytes.len() - 4 {
        return Err(ShardError::Truncated);
    }
    let s = std::str::from_utf8(&bytes[*cur..*cur + len]).map_err(|_| ShardError::InvalidUtf8)?;
    *cur += len;
    Ok(s.to_owned())
}
