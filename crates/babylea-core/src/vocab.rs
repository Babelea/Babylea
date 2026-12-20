//! Tokenizer-agnostic Dynamic Byte-to-Token Prefix Trie (`VocabProjection`).
//!
//! Projects canonical UTF-8 knowledge spans onto any local SLM vocabulary
//! (Qwen, Llama, Gemma, RWKV-World, byte-level, or custom BPE) at model bind time.

/// Pre-indexed projection table for an arbitrary SLM tokenizer vocabulary.
#[derive(Debug, Clone)]
pub struct VocabProjection {
    token_bytes: Vec<Vec<u8>>,
    /// First-byte bucket (`0..=255`) listing all non-empty token IDs starting with that byte.
    first_byte_buckets: Vec<Vec<u32>>,
    /// True if a token is pure whitespace, punctuation, or single-byte control/trivial filler
    /// that should be ignored during Ghost-Logit associative concept extraction.
    is_trivial_token: Vec<bool>,
}

impl VocabProjection {
    /// Builds a dynamic byte-projection table from raw token byte slices `vocab[0..V]`.
    #[must_use]
    pub fn bind<B: AsRef<[u8]>>(vocab: &[B]) -> Self {
        let mut token_bytes = Vec::with_capacity(vocab.len());
        let mut first_byte_buckets = vec![Vec::new(); 256];
        let mut is_trivial_token = Vec::with_capacity(vocab.len());

        for (tid, raw) in vocab.iter().enumerate() {
            let b = raw.as_ref().to_vec();
            if let Some(&first) = b.first() {
                first_byte_buckets[first as usize].push(tid as u32);
            }
            is_trivial_token.push(classify_trivial(&b));
            token_bytes.push(b);
        }

        // Sort buckets longest-first for greedy deterministic span encoding (`k-token` splice).
        for bucket in &mut first_byte_buckets {
            bucket.sort_by(|&a, &b| {
                token_bytes[b as usize]
                    .len()
                    .cmp(&token_bytes[a as usize].len())
                    .then_with(|| a.cmp(&b))
            });
        }

        Self {
            token_bytes,
            first_byte_buckets,
            is_trivial_token,
        }
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    #[must_use]
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.token_bytes.get(token_id as usize).map(Vec::as_slice)
    }

    #[must_use]
    pub fn is_trivial(&self, token_id: u32) -> bool {
        self.is_trivial_token
            .get(token_id as usize)
            .copied()
            .unwrap_or(true)
    }

    /// Returns all token IDs that are valid prefix continuations of `target_rem`:
    /// either the token bytes are a prefix of `target_rem`, or `target_rem` is a prefix
    /// of the token bytes (multi-character BPE merge crossing the boundary).
    #[must_use]
    pub fn matching_continuation_tokens(&self, target_rem: &[u8]) -> Vec<u32> {
        let Some(&first) = target_rem.first() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for &tid in &self.first_byte_buckets[first as usize] {
            let tb = &self.token_bytes[tid as usize];
            let common = tb.len().min(target_rem.len());
            if tb[..common] == target_rem[..common] {
                out.push(tid);
            }
        }
        out
    }

    /// Greedily encodes an exact deterministic UTF-8 span into SLM token IDs for
    /// Zero-Decode Speculative Span Splice (`k-token` chunk fast-forward).
    #[must_use]
    pub fn encode_exact_bytes(&self, mut rem: &[u8]) -> Option<Vec<u32>> {
        let mut ids = Vec::new();
        while !rem.is_empty() {
            let first = rem[0] as usize;
            let mut matched = None;
            for &tid in &self.first_byte_buckets[first] {
                let tb = &self.token_bytes[tid as usize];
                if !tb.is_empty() && rem.starts_with(tb) {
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
        if term.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for prefix in [term.as_bytes(), format!(" {term}").as_bytes()] {
            if let Some(&first) = prefix.first() {
                for &tid in &self.first_byte_buckets[first as usize] {
                    if self.is_trivial(tid) {
                        continue;
                    }
                    let tb = &self.token_bytes[tid as usize];
                    let trimmed = trim_leading_ascii_space(tb);
                    if trimmed.len() >= 2
                        && (term.as_bytes().starts_with(trimmed)
                            || trimmed.starts_with(term.as_bytes()))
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

fn trim_leading_ascii_space(mut b: &[u8]) -> &[u8] {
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
