#ifndef BABYLEA_H
#define BABYLEA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Biba 5-tier trust levels */
#define BABYLEA_BIBA_UNTRUSTED 0
#define BABYLEA_BIBA_COMMUNITY 1
#define BABYLEA_BIBA_VERIFIED  2
#define BABYLEA_BIBA_SIGNED    3
#define BABYLEA_BIBA_AXIOM     4

/* Associative CSR edge channels */
#define BABYLEA_ASSOC_CAUSAL     0
#define BABYLEA_ASSOC_STRUCTURAL 1
#define BABYLEA_ASSOC_STIGMERGY  2

/* Prefill modes */
#define BABYLEA_PREFILL_ZERO       0
#define BABYLEA_PREFILL_COMPLETION 1
#define BABYLEA_PREFILL_TAGGED     2

/* 2-stage Speculative Span Splice policies */
#define BABYLEA_SPLICE_DISABLED             0
#define BABYLEA_SPLICE_SIGNED_EXACT_PIN     1
#define BABYLEA_SPLICE_VERIFIED_BATCH_DRAFT 2

typedef struct BabyleaStore BabyleaStore;
typedef struct BabyleaVocab BabyleaVocab;
typedef struct BabyleaSession BabyleaSession;

typedef struct BabyleaStepReport {
    float    top12_margin;
    float    normalized_margin;
    float    top_k_entropy;
    float    associative_gain;
    uint8_t  hesitation_triggered;
    uint32_t burned_branches;
    uint32_t penalized_branches;
    uint32_t associative_hits;
    uint32_t queued_splice_tokens;
} BabyleaStepReport;

BabyleaStore *babylea_store_new(void);
BabyleaStore *babylea_store_from_bby1(const uint8_t *data, size_t len, uint32_t auto_motif_hamming);

/* Pipe-delimited ('|') lists for expired_ptr and priming_ptr */
uint32_t babylea_store_add_span(
    BabyleaStore  *store,
    const uint8_t *entity_ptr,  size_t entity_len,
    const uint8_t *trigger_ptr, size_t trigger_len,
    const uint8_t *active_ptr,  size_t active_len,
    const uint8_t *expired_ptr, size_t expired_len,
    const uint8_t *priming_ptr, size_t priming_len,
    uint64_t       motif_simhash,
    uint8_t        biba_tier
);

int32_t babylea_store_add_assoc_edge(
    BabyleaStore *store,
    uint32_t      src,
    uint32_t      dst,
    uint8_t       edge_kind,
    uint8_t       weight_q8
);

int32_t babylea_store_rebuild_graph(BabyleaStore *store, uint32_t max_hamming);
void    babylea_store_free(BabyleaStore *store);

BabyleaVocab *babylea_vocab_bind(
    const uint8_t *const *token_ptrs,
    const size_t         *token_lens,
    size_t                n_vocab
);
void babylea_vocab_free(BabyleaVocab *vocab);

BabyleaSession *babylea_session_new(void);
int32_t         babylea_session_set_splice_policy(BabyleaSession *session, uint8_t splice_policy);

ptrdiff_t babylea_prepare_turn(
    BabyleaSession       *session,
    const BabyleaStore   *store,
    const BabyleaVocab   *vocab,
    const uint8_t        *prompt_ptr,
    size_t                prompt_len,
    uint8_t               prefill_mode,
    uint8_t              *out_buf,
    size_t                out_cap
);

int32_t babylea_guide_logits(
    BabyleaSession     *session,
    BabyleaStore       *store,
    const BabyleaVocab *vocab,
    float              *logits_ptr,
    size_t              n_vocab,
    BabyleaStepReport  *out_report
);

int32_t babylea_accept_token(
    BabyleaSession     *session,
    const BabyleaVocab *vocab,
    uint32_t            token_id
);

size_t babylea_drain_splice_tokens(
    BabyleaSession     *session,
    const BabyleaVocab *vocab,
    uint32_t           *out_tokens,
    size_t              out_cap
);

size_t babylea_peek_draft_tokens(
    const BabyleaSession *session,
    uint32_t             *out_tokens,
    size_t                out_cap
);

size_t babylea_commit_draft_prefix(
    BabyleaSession     *session,
    const BabyleaVocab *vocab,
    size_t              accepted_count
);

size_t babylea_poll_whisper_tokens(
    BabyleaSession     *session,
    const BabyleaStore *store,
    const BabyleaVocab *vocab,
    uint32_t           *out_tokens,
    size_t              out_cap
);

void babylea_session_free(BabyleaSession *session);

#ifdef __cplusplus
}
#endif

#endif /* BABYLEA_H */
