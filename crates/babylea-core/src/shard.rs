//! UTF-8 canonical knowledge shard (`SpanStore`), 5-tier Biba trust lattice,
//! `chronoresonance` temporal invalidation, 64-bit Structural Motif SimHash,
//! and 3-layer CSR Associative Graph (Causal, StructuralIsomorphic, Stigmergy).

use std::collections::HashMap;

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

/// Computes a deterministic 64-bit SimHash over abstract relational motif roles
/// (e.g. `&["bottleneck:latency", "action:front-cache", "side_effect:stale-read", "fix:epoch-fence"]`).
///
/// Two concepts from completely different domains sharing structural roles produce
/// small Hamming distance (`<= 12` bits), enabling `O(1)` cross-domain analogy edges.
#[must_use]
pub fn structural_simhash64(motif_features: &[&str]) -> u64 {
    if motif_features.is_empty() {
        return 0;
    }
    let mut accum = [0i32; 64];
    for feat in motif_features {
        let h = splitmix64(fnv1a64(feat.as_bytes()));
        for (bit, slot) in accum.iter_mut().enumerate() {
            if (h >> bit) & 1 == 1 {
                *slot += 1;
            } else {
                *slot -= 1;
            }
        }
    }
    let mut out = 0u64;
    for (bit, &score) in accum.iter().enumerate() {
        if score > 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

/// Hamming distance between two 64-bit structural motif SimHashes.
#[must_use]
pub const fn motif_hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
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

/// Pure-Rust IEEE CRC32 checksum for `.bby1` binary shard integrity verification.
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

    /// Reinforces an associative transition `(src -> dst)` when downstream SLM entropy drops.
    pub fn reinforce_stigmergy(&mut self, src: u32, dst: u32, delta_q8: u8) {
        let entry = self.stigmergy_delta.entry((src, dst)).or_insert(0);
        *entry = entry.saturating_add(delta_q8);
    }

    #[must_use]
    pub fn stigmergy_bonus(&self, src: u32, dst: u32) -> u8 {
        self.stigmergy_delta.get(&(src, dst)).copied().unwrap_or(0)
    }
}

/// Binary magic for `.bby1` (`BABYLEA\x01`).
const BBY1_MAGIC: &[u8; 8] = b"BABYLEA\x01";

/// Error returned when decoding a `.bby1` binary knowledge shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardError {
    InvalidMagic,
    Truncated,
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidUtf8,
    InvalidEnumTag,
}

/// Tokenizer-agnostic UTF-8 knowledge & associative store.
#[derive(Debug, Clone, Default)]
pub struct SpanStore {
    spans: Vec<FactSpan>,
    pending_edges: Vec<(u32, u32, AssocEdgeKind, u8)>,
    graph: CsrAssocGraph,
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
    /// is within `max_hamming` (`<= 64`) and builds the CSR associative graph.
    pub fn seal_or_rebuild(&mut self, max_hamming: u32) {
        self.rebuild_graph(max_hamming);
    }

    /// Rebuilds the CSR associative graph and synthesizes `StructuralIsomorphic` edges
    /// for node pairs with non-zero motif hashes within `max_hamming` bits.
    pub fn rebuild_graph(&mut self, max_hamming: u32) {
        let mut all_edges = self.pending_edges.clone();
        let n = self.spans.len();
        for i in 0..n {
            let hi = self.spans[i].motif_simhash;
            if hi == 0 {
                continue;
            }
            for (j, span_j) in self.spans.iter().enumerate().skip(i + 1) {
                let hj = span_j.motif_simhash;
                if hj == 0 {
                    continue;
                }
                let dist = motif_hamming(hi, hj);
                if dist <= max_hamming {
                    let similarity_q8 =
                        ((64u32.saturating_sub(dist) * 255) / 64).clamp(32, 255) as u8;
                    all_edges.push((
                        i as u32,
                        j as u32,
                        AssocEdgeKind::StructuralIsomorphic,
                        similarity_q8,
                    ));
                    all_edges.push((
                        j as u32,
                        i as u32,
                        AssocEdgeKind::StructuralIsomorphic,
                        similarity_q8,
                    ));
                }
            }
        }
        self.graph = CsrAssocGraph::build(n, all_edges);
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

    /// Serializes the store into a compact `.bby1` binary shard with trailing IEEE CRC32.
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

    /// Deserializes and CRC32-verifies a `.bby1` binary shard.
    pub fn from_bby1_bytes(bytes: &[u8], auto_motif_hamming: u32) -> Result<Self, ShardError> {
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
        let mut store = Self::new();
        for _ in 0..span_count {
            let entity = read_str(bytes, &mut cur)?;
            let trigger_prefix = read_str(bytes, &mut cur)?;
            let active_value = read_str(bytes, &mut cur)?;
            let exp_len = read_u32(bytes, &mut cur)? as usize;
            let mut expired_values = Vec::with_capacity(exp_len);
            for _ in 0..exp_len {
                expired_values.push(read_str(bytes, &mut cur)?);
            }
            let pt_len = read_u32(bytes, &mut cur)? as usize;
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
