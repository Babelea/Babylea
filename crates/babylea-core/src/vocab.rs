//! Tokenizer-agnostic Flat-Arena Dynamic Byte-to-Token Projection (`VocabProjection` v2).
//!
//! Stores up to `256,000+` vocabulary entries in a single contiguous byte arena + CSR
//! first-byte lookup table, enabling zero-allocation decode-time continuation queries
//! and arbitrary mid-UTF-8 multi-byte BPE byte-fallback matching.

/// Contiguous, cache-friendly projection table for an arbitrary SLM tokenizer vocabulary.
#[derive(Debug, Clone)]
pub struct VocabProjection {
    /// Flattened raw token bytes (`byte_arena[token_offsets[id] .. token_offsets[id + 1]]`).
    byte_arena: Vec<u8>,
    /// Length `V + 1` CSR offsets into `byte_arena`.
    token_offsets: Vec<u32>,
    /// CSR offsets (`0..=256`) into `bucket_tids` indexed by leading byte `0..=255`.
    bucket_offsets: [u32; 257],
    /// Token IDs grouped by first byte, sorted longest-first within each bucket.
    bucket_tids: Vec<u32>,
    /// Bitset (`1` bit per token in `u64` words) marking trivial whitespace/punctuation tokens.
    trivial_bits: Vec<u64>,
    vocab_len: usize,
}

impl VocabProjection {
    /// Builds a flat-arena dynamic byte-projection table from raw token byte slices `vocab[0..V]`.
    #[must_use]
    pub fn bind<B: AsRef<[u8]>>(vocab: &[B]) -> Self {
        let v = vocab.len();
        let total_bytes: usize = vocab.iter().map(|b| b.as_ref().len()).sum();
        let mut byte_arena = Vec::with_capacity(total_bytes);
        let mut token_offsets = Vec::with_capacity(v + 1);
        token_offsets.push(0);

        let mut counts = [0u32; 256];
        let mut trivial_bits = vec![0u64; v.div_ceil(64)];

        for (tid, raw) in vocab.iter().enumerate() {
            let b = raw.as_ref();
            byte_arena.extend_from_slice(b);
            token_offsets.push(byte_arena.len() as u32);
            if let Some(&first) = b.first() {
                counts[first as usize] += 1;
            }
            if classify_trivial(b) {
                trivial_bits[tid / 64] |= 1u64 << (tid % 64);
            }
        }

        let mut bucket_offsets = [0u32; 257];
        for i in 0..256 {
            bucket_offsets[i + 1] = bucket_offsets[i] + counts[i];
        }
        let mut cursor = bucket_offsets;
        let mut bucket_tids = vec![0u32; bucket_offsets[256] as usize];

        for (tid, raw) in vocab.iter().enumerate() {
            if let Some(&first) = raw.as_ref().first() {
                let slot = cursor[first as usize] as usize;
                bucket_tids[slot] = tid as u32;
                cursor[first as usize] += 1;
            }
        }

        // Sort each first-byte slice longest-token-first for greedy deterministic span encoding.
        for b_idx in 0..256 {
            let s = bucket_offsets[b_idx] as usize;
            let e = bucket_offsets[b_idx + 1] as usize;
            bucket_tids[s..e].sort_by(|&a, &b| {
                let len_a = (token_offsets[a as usize + 1] - token_offsets[a as usize]) as usize;
                let len_b = (token_offsets[b as usize + 1] - token_offsets[b as usize]) as usize;
                len_b.cmp(&len_a).then_with(|| a.cmp(&b))
            });
        }

        Self {
            byte_arena,
            token_offsets,
            bucket_offsets,
            bucket_tids,
            trivial_bits,
            vocab_len: v,
        }
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_len
    }

    #[must_use]
    pub fn arena_byte_len(&self) -> usize {
        self.byte_arena.len()
    }

    #[must_use]
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        let idx = token_id as usize;
        if idx >= self.vocab_len {
            return None;
        }
        let s = self.token_offsets[idx] as usize;
        let e = self.token_offsets[idx + 1] as usize;
        Some(&self.byte_arena[s..e])
    }

    #[must_use]
    pub fn is_trivial(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab_len {
            return true;
        }
        (self.trivial_bits[idx / 64] >> (idx % 64)) & 1 == 1
    }

    #[must_use]
    pub fn bucket_slice(&self, first_byte: u8) -> &[u32] {
        let s = self.bucket_offsets[first_byte as usize] as usize;
        let e = self.bucket_offsets[first_byte as usize + 1] as usize;
        &self.bucket_tids[s..e]
    }

    /// Zero-allocation write of all valid prefix-continuation token IDs for `target_rem` into `out`
    /// (also checking leading-space BPE tokens `" ..."` when `allow_leading_space` is true).
    pub fn write_matching_continuations(
        &self,
        target_rem: &[u8],
        allow_leading_space: bool,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let Some(&first) = target_rem.first() else {
            return;
        };
        for &tid in self.bucket_slice(first) {
            if let Some(tb) = self.token_bytes(tid) {
                let common = tb.len().min(target_rem.len());
                if tb[..common] == target_rem[..common] {
                    out.push(tid);
                }
            }
        }
        if allow_leading_space && first != b' ' {
            for &tid in self.bucket_slice(b' ') {
                if let Some(tb) = self.token_bytes(tid) {
                    let stripped = trim_leading_ascii_space(tb);
                    if !stripped.is_empty() {
                        let common = stripped.len().min(target_rem.len());
                        if stripped[..common] == target_rem[..common] {
                            out.push(tid);
                        }
                    }
                }
            }
        }
    }

    /// Allocating convenience wrapper around `write_matching_continuations`.
    #[must_use]
    pub fn matching_continuation_tokens(&self, target_rem: &[u8]) -> Vec<u32> {
        let mut out = Vec::new();
        self.write_matching_continuations(target_rem, false, &mut out);
        out
    }

    /// Greedily encodes an exact deterministic byte span (including arbitrary UTF-8 or partial
    /// multi-byte continuations) into SLM token IDs for Speculative Span Splice.
    #[must_use]
    pub fn encode_exact_bytes(&self, mut rem: &[u8]) -> Option<Vec<u32>> {
        let mut ids = Vec::new();
        while !rem.is_empty() {
            let first = rem[0];
            let mut matched = None;
            for &tid in self.bucket_slice(first) {
                if let Some(tb) = self.token_bytes(tid)
                    && !tb.is_empty()
                    && rem.starts_with(tb)
                {
                    matched = Some((tid, tb.len()));
                    break;
                }
            }
            let (tid, step) = matched?;
            ids.push(tid);
            rem = &rem[step..];
        }
        Some(ids)
    }

    /// Finds substantive tokens matching the leading bytes of a priming term
    /// (both raw `"term"` and space-prefixed `" term"` for SentencePiece/GPT-2 BPEs).
    #[must_use]
    pub fn priming_entry_tokens(&self, term: &str) -> Vec<u32> {
        let term_bytes = term.as_bytes();
        if term_bytes.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &first in &[term_bytes[0], b' '] {
            for &tid in self.bucket_slice(first) {
                if self.is_trivial(tid) {
                    continue;
                }
                if let Some(tb) = self.token_bytes(tid) {
                    let trimmed = trim_leading_ascii_space(tb);
                    if trimmed.len() >= 2
                        && (term_bytes.starts_with(trimmed) || trimmed.starts_with(term_bytes))
                        && !out.contains(&tid)
                    {
                        out.push(tid);
                    }
                }
            }
        }
        out
    }
}

#[must_use]
pub(crate) fn trim_leading_ascii_space(mut b: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = b.split_first() {
        if first == b' ' {
            b = rest;
        } else {
            break;
        }
    }
    b
}

fn classify_trivial(b: &[u8]) -> bool {
    let trimmed = trim_leading_ascii_space(b);
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.len() == 1 && trimmed[0].is_ascii_punctuation() {
        return true;
    }
    trimmed
        .iter()
        .all(|c| c.is_ascii_whitespace() || c.is_ascii_punctuation())
}
