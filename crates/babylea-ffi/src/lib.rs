//! C11 FFI boundary (`babylea.h`) exposing Babylea's universal `UTF-8 bytes <-> logits[0..V]`
//! contract to `llama.cpp`, C/C++ SSM/GLA/RWKV runtimes, and Python `ctypes`.

use std::slice;

use babylea_core::{
    AssocEdgeKind, BibaTier, PrefillMode, ResonanceConfig, SpanStore, SplicePolicy, TurnSession,
    VocabProjection,
};

/// Opaque handle to a `SpanStore`.
pub struct BabyleaStore {
    inner: SpanStore,
}

/// Opaque handle to a dynamically bound SLM `VocabProjection`.
pub struct BabyleaVocab {
    inner: VocabProjection,
}

/// Opaque handle to a per-stream `TurnSession`.
pub struct BabyleaSession {
    inner: TurnSession,
}

/// C-compatible per-step telemetry struct returned by `babylea_guide_logits`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BabyleaStepReport {
    pub top12_margin: f32,
    pub normalized_margin: f32,
    pub top_k_entropy: f32,
    pub associative_gain: f32,
    pub hesitation_triggered: u8,
    pub burned_branches: u32,
    pub penalized_branches: u32,
    pub associative_hits: u32,
    pub queued_splice_tokens: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn babylea_store_new() -> *mut BabyleaStore {
    Box::into_raw(Box::new(BabyleaStore {
        inner: SpanStore::new(),
    }))
}

/// Deserializes a `.bby1` or `.bby2` CRC32-verified binary shard from memory.
///
/// # Safety
/// `data` must point to `len` readable bytes if `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_store_from_bby1(
    data: *const u8,
    len: usize,
    auto_motif_hamming: u32,
) -> *mut BabyleaStore {
    if data.is_null() || len == 0 {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { slice::from_raw_parts(data, len) };
    match SpanStore::from_bby1_bytes(bytes, auto_motif_hamming) {
        Ok(inner) => Box::into_raw(Box::new(BabyleaStore { inner })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Adds a UTF-8 span to `store` and returns its `node_id` (or `u32::MAX` on invalid args).
///
/// # Safety
/// All non-null byte pointers must be valid for their corresponding lengths.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_store_add_span(
    store: *mut BabyleaStore,
    entity_ptr: *const u8,
    entity_len: usize,
    trigger_ptr: *const u8,
    trigger_len: usize,
    active_ptr: *const u8,
    active_len: usize,
    expired_ptr: *const u8,
    expired_len: usize,
    priming_ptr: *const u8,
    priming_len: usize,
    motif_simhash: u64,
    biba_tier: u8,
) -> u32 {
    let Some(st) = (unsafe { store.as_mut() }) else {
        return u32::MAX;
    };
    let Some(biba) = BibaTier::from_u8(biba_tier) else {
        return u32::MAX;
    };
    let Some(entity) = (unsafe { opt_utf8(entity_ptr, entity_len) }) else {
        return u32::MAX;
    };
    let Some(trigger) = (unsafe { opt_utf8(trigger_ptr, trigger_len) }) else {
        return u32::MAX;
    };
    let Some(active) = (unsafe { opt_utf8(active_ptr, active_len) }) else {
        return u32::MAX;
    };
    let expired_csv = unsafe { opt_utf8(expired_ptr, expired_len) }.unwrap_or("");
    let priming_csv = unsafe { opt_utf8(priming_ptr, priming_len) }.unwrap_or("");

    let expired_values = split_non_empty(expired_csv);
    let priming_terms = split_non_empty(priming_csv);

    st.inner.add_span(
        entity,
        trigger,
        active,
        expired_values,
        priming_terms,
        motif_simhash,
        biba,
    )
}

/// Adds a directed associative edge `(src -> dst)` and returns `0` on success.
///
/// # Safety
/// `store` must be a valid `BabyleaStore` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_store_add_assoc_edge(
    store: *mut BabyleaStore,
    src: u32,
    dst: u32,
    edge_kind: u8,
    weight_q8: u8,
) -> i32 {
    let Some(st) = (unsafe { store.as_mut() }) else {
        return -1;
    };
    let Some(kind) = AssocEdgeKind::from_u8(edge_kind) else {
        return -2;
    };
    st.inner.add_assoc_edge(src, dst, kind, weight_q8);
    0
}

/// Finalizes / rebuilds the 3-layer CSR associative graph + structural SimHash bridges.
///
/// # Safety
/// `store` must be a valid `BabyleaStore` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_store_rebuild_graph(
    store: *mut BabyleaStore,
    max_hamming: u32,
) -> i32 {
    let Some(st) = (unsafe { store.as_mut() }) else {
        return -1;
    };
    st.inner.rebuild_graph(max_hamming);
    0
}

/// Frees a `BabyleaStore`.
///
/// # Safety
/// `store` must be either null or a pointer returned by `babylea_store_*` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_store_free(store: *mut BabyleaStore) {
    if !store.is_null() {
        drop(unsafe { Box::from_raw(store) });
    }
}

/// Dynamically binds an arbitrary SLM tokenizer vocabulary (`token_ptrs[0..n_vocab]`, `token_lens[0..n_vocab]`).
///
/// # Safety
/// `token_ptrs` and `token_lens` must point to `n_vocab` elements, and each non-empty `token_ptrs[i]`
/// must point to `token_lens[i]` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_vocab_bind(
    token_ptrs: *const *const u8,
    token_lens: *const usize,
    n_vocab: usize,
) -> *mut BabyleaVocab {
    if n_vocab == 0 || token_ptrs.is_null() || token_lens.is_null() {
        return std::ptr::null_mut();
    }
    let ptrs = unsafe { slice::from_raw_parts(token_ptrs, n_vocab) };
    let lens = unsafe { slice::from_raw_parts(token_lens, n_vocab) };
    let mut slices: Vec<&[u8]> = Vec::with_capacity(n_vocab);
    for i in 0..n_vocab {
        if lens[i] == 0 || ptrs[i].is_null() {
            slices.push(&[]);
        } else {
            slices.push(unsafe { slice::from_raw_parts(ptrs[i], lens[i]) });
        }
    }
    Box::into_raw(Box::new(BabyleaVocab {
        inner: VocabProjection::bind(&slices),
    }))
}

/// Frees a `BabyleaVocab`.
///
/// # Safety
/// `vocab` must be either null or returned by `babylea_vocab_bind` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_vocab_free(vocab: *mut BabyleaVocab) {
    if !vocab.is_null() {
        drop(unsafe { Box::from_raw(vocab) });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn babylea_session_new() -> *mut BabyleaSession {
    Box::into_raw(Box::new(BabyleaSession {
        inner: TurnSession::new(ResonanceConfig::default()),
    }))
}

/// Configures the session's 2-stage `SplicePolicy` (`0=Disabled`, `1=SignedExactPin`, `2=VerifiedBatchDraft`).
///
/// # Safety
/// `session` must be a valid `BabyleaSession` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_session_set_splice_policy(
    session: *mut BabyleaSession,
    splice_policy: u8,
) -> i32 {
    let Some(sess) = (unsafe { session.as_mut() }) else {
        return -1;
    };
    let Some(policy) = SplicePolicy::from_u8(splice_policy) else {
        return -2;
    };
    sess.inner.set_splice_policy(policy);
    0
}

/// Prepares a new turn and writes up to `out_cap` UTF-8 prefill bytes into `out_buf`,
/// returning the number of bytes written (or negative error code).
///
/// # Safety
/// `session`, `store`, `vocab`, `prompt_ptr`, and `out_buf` (when `out_cap > 0`) must be valid.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_prepare_turn(
    session: *mut BabyleaSession,
    store: *const BabyleaStore,
    vocab: *const BabyleaVocab,
    prompt_ptr: *const u8,
    prompt_len: usize,
    prefill_mode: u8,
    out_buf: *mut u8,
    out_cap: usize,
) -> isize {
    let Some(sess) = (unsafe { session.as_mut() }) else {
        return -1;
    };
    let Some(st) = (unsafe { store.as_ref() }) else {
        return -2;
    };
    let Some(voc) = (unsafe { vocab.as_ref() }) else {
        return -3;
    };
    let Some(mode) = PrefillMode::from_u8(prefill_mode) else {
        return -4;
    };
    let Some(prompt) = (unsafe { opt_utf8(prompt_ptr, prompt_len) }) else {
        return -5;
    };

    let header = sess.inner.prepare_turn(&st.inner, &voc.inner, prompt, mode);
    let bytes = header.as_bytes();
    if !out_buf.is_null() && out_cap > 0 {
        let copy_len = bytes.len().min(out_cap);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, copy_len);
        }
        copy_len as isize
    } else {
        bytes.len() as isize
    }
}

/// Universal decode-time logit resonance hook (`logits[0..n_vocab]`).
///
/// # Safety
/// `session`, `store`, `vocab`, and `logits_ptr[0..n_vocab]` must be valid; `out_report` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_guide_logits(
    session: *mut BabyleaSession,
    store: *mut BabyleaStore,
    vocab: *const BabyleaVocab,
    logits_ptr: *mut f32,
    n_vocab: usize,
    out_report: *mut BabyleaStepReport,
) -> i32 {
    let Some(sess) = (unsafe { session.as_mut() }) else {
        return -1;
    };
    let Some(st) = (unsafe { store.as_mut() }) else {
        return -2;
    };
    let Some(voc) = (unsafe { vocab.as_ref() }) else {
        return -3;
    };
    if logits_ptr.is_null() || n_vocab == 0 {
        return -4;
    }
    let logits = unsafe { slice::from_raw_parts_mut(logits_ptr, n_vocab) };
    let rep = sess.inner.guide_logits(&mut st.inner, &voc.inner, logits);
    if let Some(dst) = unsafe { out_report.as_mut() } {
        *dst = BabyleaStepReport {
            top12_margin: rep.top12_margin,
            normalized_margin: rep.normalized_margin,
            top_k_entropy: rep.top_k_entropy,
            associative_gain: rep.associative_gain,
            hesitation_triggered: u8::from(rep.hesitation_triggered),
            burned_branches: rep.burned_branches as u32,
            penalized_branches: rep.penalized_branches as u32,
            associative_hits: rep.associative_hits as u32,
            queued_splice_tokens: rep.queued_splice_tokens as u32,
        };
    }
    0
}

/// Advances the session's rolling raw byte window when the SLM runtime accepts `token_id`.
///
/// # Safety
/// `session` and `vocab` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_accept_token(
    session: *mut BabyleaSession,
    vocab: *const BabyleaVocab,
    token_id: u32,
) -> i32 {
    let Some(sess) = (unsafe { session.as_mut() }) else {
        return -1;
    };
    let Some(voc) = (unsafe { vocab.as_ref() }) else {
        return -2;
    };
    sess.inner.accept_token(&voc.inner, token_id);
    0
}

/// Drains up to `out_cap` queued deterministic Exact-Pin splice token IDs (`k-token` fast-forward)
/// into `out_tokens`, advancing the rolling window automatically.
///
/// # Safety
/// `session`, `vocab`, and `out_tokens[0..out_cap]` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_drain_splice_tokens(
    session: *mut BabyleaSession,
    vocab: *const BabyleaVocab,
    out_tokens: *mut u32,
    out_cap: usize,
) -> usize {
    let Some(sess) = (unsafe { session.as_mut() }) else {
        return 0;
    };
    let Some(voc) = (unsafe { vocab.as_ref() }) else {
        return 0;
    };
    if out_tokens.is_null() || out_cap == 0 {
        return 0;
    }
    let drained = sess.inner.drain_splice_tokens(&voc.inner);
    let n = drained.len().min(out_cap);
    unsafe {
        std::ptr::copy_nonoverlapping(drained.as_ptr(), out_tokens, n);
    }
    n
}

/// Peeks queued speculative draft tokens without advancing rolling state (for `VerifiedBatchDraft` mode).
///
/// # Safety
/// `session` and `out_tokens[0..out_cap]` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_peek_draft_tokens(
    session: *const BabyleaSession,
    out_tokens: *mut u32,
    out_cap: usize,
) -> usize {
    let Some(sess) = (unsafe { session.as_ref() }) else {
        return 0;
    };
    if out_tokens.is_null() || out_cap == 0 {
        return 0;
    }
    let draft = sess.inner.peek_draft_tokens();
    let n = draft.len().min(out_cap);
    unsafe {
        std::ptr::copy_nonoverlapping(draft.as_ptr(), out_tokens, n);
    }
    n
}

/// Commits the first `accepted_count` speculative draft tokens after host batch verification,
/// clearing any rejected remainder without state rollback.
///
/// # Safety
/// `session` and `vocab` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_commit_draft_prefix(
    session: *mut BabyleaSession,
    vocab: *const BabyleaVocab,
    accepted_count: usize,
) -> usize {
    let Some(sess) = (unsafe { session.as_mut() }) else {
        return 0;
    };
    let Some(voc) = (unsafe { vocab.as_ref() }) else {
        return 0;
    };
    sess.inner.commit_draft_prefix(&voc.inner, accepted_count)
}

/// Polls sentence-boundary cross-domain structural analogy whisper tokens (`[連想: ...]`),
/// advancing the rolling window if emitted.
///
/// # Safety
/// `session`, `store`, `vocab`, and `out_tokens[0..out_cap]` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_poll_whisper_tokens(
    session: *mut BabyleaSession,
    store: *const BabyleaStore,
    vocab: *const BabyleaVocab,
    out_tokens: *mut u32,
    out_cap: usize,
) -> usize {
    let Some(sess) = (unsafe { session.as_mut() }) else {
        return 0;
    };
    let Some(st) = (unsafe { store.as_ref() }) else {
        return 0;
    };
    let Some(voc) = (unsafe { vocab.as_ref() }) else {
        return 0;
    };
    if out_tokens.is_null() || out_cap == 0 {
        return 0;
    }
    let tids = sess
        .inner
        .poll_sentence_whisper_tokens(&st.inner, &voc.inner);
    let n = tids.len().min(out_cap);
    unsafe {
        std::ptr::copy_nonoverlapping(tids.as_ptr(), out_tokens, n);
    }
    n
}

/// Frees a `BabyleaSession`.
///
/// # Safety
/// `session` must be either null or returned by `babylea_session_new` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn babylea_session_free(session: *mut BabyleaSession) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

unsafe fn opt_utf8<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if len == 0 {
        return Some("");
    }
    if ptr.is_null() {
        return None;
    }
    let raw = unsafe { slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(raw).ok()
}

fn split_non_empty(csv: &str) -> Vec<String> {
    csv.split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn ffi_null_and_invalid_enum_boundaries_fail_closed() {
        unsafe {
            assert!(babylea_store_from_bby1(ptr::null(), 0, 8).is_null());
            assert!(babylea_vocab_bind(ptr::null(), ptr::null(), 0).is_null());
            assert_eq!(babylea_session_set_splice_policy(ptr::null_mut(), 1), -1);

            let sess = babylea_session_new();
            assert_eq!(babylea_session_set_splice_policy(sess, 99), -2);
            assert_eq!(
                babylea_guide_logits(
                    sess,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut()
                ),
                -2
            );
            assert_eq!(
                babylea_drain_splice_tokens(sess, ptr::null(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                babylea_peek_draft_tokens(ptr::null(), ptr::null_mut(), 0),
                0
            );
            babylea_session_free(sess);
            babylea_session_free(ptr::null_mut());
            babylea_vocab_free(ptr::null_mut());
            babylea_store_free(ptr::null_mut());
        }
    }
}
