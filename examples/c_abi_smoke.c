#include "babylea.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    BabyleaStore *store = babylea_store_new();
    assert(store != NULL);

    const char *ent = "Babylea-Engine";
    const char *trg = "abi ";
    const char *act = "c11-v1";
    const char *exp = "c99-v0|legacy-v0";
    const char *prm = "logit|associative";

    uint32_t n0 = babylea_store_add_span(
        store,
        (const uint8_t *)ent, strlen(ent),
        (const uint8_t *)trg, strlen(trg),
        (const uint8_t *)act, strlen(act),
        (const uint8_t *)exp, strlen(exp),
        (const uint8_t *)prm, strlen(prm),
        0x123456789abcdef0ULL,
        BABYLEA_BIBA_SIGNED
    );
    assert(n0 == 0);
    assert(babylea_store_rebuild_graph(store, 8) == 0);

    const char *raw_vocab[] = {
        "Babylea-Engine ",
        "abi ",
        "c99",
        "-v0",
        "c11",
        "-v1",
        "other"
    };
    const uint8_t *ptrs[7];
    size_t lens[7];
    for (size_t i = 0; i < 7; ++i) {
        ptrs[i] = (const uint8_t *)raw_vocab[i];
        lens[i] = strlen(raw_vocab[i]);
    }

    BabyleaVocab *vocab = babylea_vocab_bind(ptrs, lens, 7);
    assert(vocab != NULL);

    BabyleaSession *sess = babylea_session_new();
    assert(sess != NULL);

    const char *prompt = "Check Babylea-Engine abi";
    uint8_t prefill[256];
    ptrdiff_t n_prefill = babylea_prepare_turn(
        sess, store, vocab,
        (const uint8_t *)prompt, strlen(prompt),
        BABYLEA_PREFILL_COMPLETION,
        prefill, sizeof(prefill) - 1
    );
    assert(n_prefill > 0);
    prefill[n_prefill] = '\0';

    /* Advance context to "Babylea-Engine abi " */
    assert(babylea_accept_token(sess, vocab, 0) == 0);
    assert(babylea_accept_token(sess, vocab, 1) == 0);

    /* SLM hallucinates expired "c99" (tid 2) slightly above active "c11" (tid 4) */
    float logits[7] = {0.0f, 0.0f, 5.2f, 0.0f, 4.8f, 0.0f, 0.1f};
    BabyleaStepReport report;
    assert(babylea_guide_logits(sess, store, vocab, logits, 7, &report) == 0);

    /* Expired "c99" branch must be burned (-inf), and deterministic tail "-v1" (tid 5) queued! */
    assert(report.burned_branches == 1);
    assert(isinf(logits[2]) && logits[2] < 0.0f);
    assert(report.queued_splice_tokens == 1);

    assert(babylea_accept_token(sess, vocab, 4) == 0);
    uint32_t spliced[4] = {0};
    size_t n_spliced = babylea_drain_splice_tokens(sess, vocab, spliced, 4);
    assert(n_spliced == 1 && spliced[0] == 5);

    babylea_session_free(sess);
    babylea_vocab_free(vocab);
    babylea_store_free(store);

    printf("c_abi_smoke: OK (prefill=%td bytes, burned=%u, spliced=%zu)\n",
           n_prefill, report.burned_branches, n_spliced);
    return 0;
}
