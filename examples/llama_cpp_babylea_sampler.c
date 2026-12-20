/*
 * examples/llama_cpp_babylea_sampler.c
 *
 * Reference C11 custom sampler & k-token chunk-splice loop for llama.cpp
 * using Babylea's universal UTF-8 bytes <-> logits[0..V] ABI.
 *
 * Compiles standalone under both debug and `-O2 -DNDEBUG` with:
 *   gcc -std=c11 -Wall -Wextra -Werror -pedantic -Iinclude ...
 */

#include "babylea.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal ABI-compatible subset of llama.cpp's sampler types for standalone build/CI */
typedef int32_t llama_token;

typedef struct llama_token_data {
    llama_token id;
    float       logit;
    float       p;
} llama_token_data;

typedef struct llama_token_data_array {
    llama_token_data *data;
    size_t            size;
    int64_t           selected;
    bool              sorted;
} llama_token_data_array;

typedef struct babylea_llama_sampler_ctx {
    BabyleaStore      *store;
    const BabyleaVocab *vocab;
    BabyleaSession    *session;
    float             *dense_scratch;
    size_t             n_vocab;
    BabyleaStepReport  last_report;
} babylea_llama_sampler_ctx;

static int babylea_sampler_init(
    babylea_llama_sampler_ctx *ctx,
    BabyleaStore              *store,
    const BabyleaVocab        *vocab,
    size_t                     n_vocab,
    uint8_t                    splice_policy
) {
    if (ctx == NULL || store == NULL || vocab == NULL || n_vocab == 0) {
        return -1;
    }
    ctx->store = store;
    ctx->vocab = vocab;
    ctx->n_vocab = n_vocab;
    ctx->session = babylea_session_new();
    if (ctx->session == NULL) {
        return -2;
    }
    if (babylea_session_set_splice_policy(ctx->session, splice_policy) != 0) {
        babylea_session_free(ctx->session);
        ctx->session = NULL;
        return -3;
    }
    ctx->dense_scratch = (float *)malloc(n_vocab * sizeof(float));
    if (ctx->dense_scratch == NULL) {
        babylea_session_free(ctx->session);
        ctx->session = NULL;
        return -4;
    }
    memset(&ctx->last_report, 0, sizeof(ctx->last_report));
    return 0;
}

static void babylea_sampler_apply(
    babylea_llama_sampler_ctx *ctx,
    llama_token_data_array    *cur_p
) {
    size_t i;
    if (ctx == NULL || cur_p == NULL || cur_p->data == NULL) {
        return;
    }
    for (i = 0; i < ctx->n_vocab; ++i) {
        ctx->dense_scratch[i] = -INFINITY;
    }
    for (i = 0; i < cur_p->size; ++i) {
        llama_token tid = cur_p->data[i].id;
        if (tid >= 0 && (size_t)tid < ctx->n_vocab) {
            ctx->dense_scratch[(size_t)tid] = cur_p->data[i].logit;
        }
    }

    if (babylea_guide_logits(
            ctx->session,
            ctx->store,
            ctx->vocab,
            ctx->dense_scratch,
            ctx->n_vocab,
            &ctx->last_report) != 0) {
        return;
    }

    for (i = 0; i < cur_p->size; ++i) {
        llama_token tid = cur_p->data[i].id;
        if (tid >= 0 && (size_t)tid < ctx->n_vocab) {
            cur_p->data[i].logit = ctx->dense_scratch[(size_t)tid];
        }
    }
    cur_p->sorted = false;
}

static void babylea_sampler_accept(
    babylea_llama_sampler_ctx *ctx,
    llama_token                token
) {
    if (ctx != NULL && token >= 0) {
        (void)babylea_accept_token(ctx->session, ctx->vocab, (uint32_t)token);
    }
}

static void babylea_sampler_free(babylea_llama_sampler_ctx *ctx) {
    if (ctx != NULL) {
        free(ctx->dense_scratch);
        ctx->dense_scratch = NULL;
        babylea_session_free(ctx->session);
        ctx->session = NULL;
    }
}

static llama_token greedy_pick(const llama_token_data_array *cur_p) {
    size_t i;
    llama_token best_id = -1;
    float best_logit = -INFINITY;
    for (i = 0; i < cur_p->size; ++i) {
        if (cur_p->data[i].logit > best_logit) {
            best_logit = cur_p->data[i].logit;
            best_id = cur_p->data[i].id;
        }
    }
    return best_id;
}

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int main(void) {
    BabyleaStore *store = babylea_store_new();
    CHECK(store != NULL, "store alloc");

    const char *ent0 = "Qwen-GDN-SLM";
    const char *trg0 = "checkpoint ";
    const char *act0 = "r2-signed-fp8";
    const char *exp0 = "r1-draft-fp16";
    const char *prm0 = "gdn|recurrent";

    const char *ent1 = "Zero-Rollback-Guard";
    const char *trg1 = "strategy: ";
    const char *act1 = "exact-pin";

    uint32_t id0 = babylea_store_add_span(
        store,
        (const uint8_t *)ent0, strlen(ent0),
        (const uint8_t *)trg0, strlen(trg0),
        (const uint8_t *)act0, strlen(act0),
        (const uint8_t *)exp0, strlen(exp0),
        (const uint8_t *)prm0, strlen(prm0),
        0x55aa55aa55aa55aaULL,
        BABYLEA_BIBA_SIGNED
    );
    uint32_t id1 = babylea_store_add_span(
        store,
        (const uint8_t *)ent1, strlen(ent1),
        (const uint8_t *)trg1, strlen(trg1),
        (const uint8_t *)act1, strlen(act1),
        NULL, 0,
        NULL, 0,
        0x55aa55aa55aa55abULL, /* 1-bit Hamming structural match! */
        BABYLEA_BIBA_VERIFIED
    );
    CHECK(id0 == 0 && id1 == 1, "add spans");
    CHECK(babylea_store_rebuild_graph(store, 8) == 0, "rebuild graph");

    const char *vocab_strs[] = {
        "Qwen-GDN-SLM ",
        "checkpoint ",
        "r1-draft",
        "-fp16",
        "r2",
        "-signed",
        "-fp8",
        ".\n",
        "[連想: ",
        "Zero-Rollback-Guard",
        " -> ",
        "strategy: ",
        "exact-pin",
        "] "
    };
    const size_t n_vocab = sizeof(vocab_strs) / sizeof(vocab_strs[0]);
    const uint8_t *ptrs[14];
    size_t lens[14];
    for (size_t i = 0; i < n_vocab; ++i) {
        ptrs[i] = (const uint8_t *)vocab_strs[i];
        lens[i] = strlen(vocab_strs[i]);
    }

    BabyleaVocab *vocab = babylea_vocab_bind(ptrs, lens, n_vocab);
    CHECK(vocab != NULL, "vocab bind");

    babylea_llama_sampler_ctx sctx;
    CHECK(
        babylea_sampler_init(&sctx, store, vocab, n_vocab, BABYLEA_SPLICE_SIGNED_EXACT_PIN) == 0,
        "sampler init"
    );

    const char *prompt = "Inspect Qwen-GDN-SLM checkpoint";
    uint8_t prefill_buf[256];
    ptrdiff_t prefill_len = babylea_prepare_turn(
        sctx.session,
        store,
        vocab,
        (const uint8_t *)prompt,
        strlen(prompt),
        BABYLEA_PREFILL_TAGGED,
        prefill_buf,
        sizeof(prefill_buf)
    );
    CHECK(prefill_len > 0, "prepare turn");

    /* Emit "Qwen-GDN-SLM " + "checkpoint " */
    babylea_sampler_accept(&sctx, 0);
    babylea_sampler_accept(&sctx, 1);

    /* Model proposes expired "r1-draft" (tid 2, logit 6.1) above active "r2" (tid 4, logit 5.4) */
    llama_token_data candidates[14];
    for (size_t i = 0; i < n_vocab; ++i) {
        candidates[i].id = (llama_token)i;
        candidates[i].logit = 0.0f;
        candidates[i].p = 0.0f;
    }
    candidates[2].logit = 6.1f; /* expired r1-draft */
    candidates[4].logit = 5.4f; /* active r2 */

    llama_token_data_array cur_p = {candidates, n_vocab, -1, false};
    babylea_sampler_apply(&sctx, &cur_p);

    CHECK(sctx.last_report.burned_branches == 1, "expired branch burned");
    CHECK(isinf(candidates[2].logit) && candidates[2].logit < 0.0f, "r1-draft is -inf");

    llama_token picked = greedy_pick(&cur_p);
    CHECK(picked == 4, "picked active token r2");
    babylea_sampler_accept(&sctx, picked);

    /* Drain Exact-Pin 2-token tail ["-signed" (5), "-fp8" (6)] for 1-pass llama_batch! */
    uint32_t batch_spliced[8];
    size_t n_spliced = babylea_drain_splice_tokens(sctx.session, vocab, batch_spliced, 8);
    CHECK(n_spliced == 2, "2 trailing tokens spliced");
    CHECK(batch_spliced[0] == 5 && batch_spliced[1] == 6, "exact tail token IDs");

    /* Sentence boundary ".\n" unlocks structural analogy whisper tokens! */
    babylea_sampler_accept(&sctx, 7);
    uint32_t whisper_tids[16];
    size_t n_whisper = babylea_poll_whisper_tokens(sctx.session, store, vocab, whisper_tids, 16);
    CHECK(n_whisper > 0, "sentence-boundary structural whisper emitted");

    babylea_sampler_free(&sctx);
    babylea_vocab_free(vocab);
    babylea_store_free(store);

    printf("llama_cpp_babylea_sampler: OK (spliced=%zu, whisper_tokens=%zu)\n",
           n_spliced, n_whisper);
    return 0;
}
