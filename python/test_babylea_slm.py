import math
import unittest

import babylea_slm as bby


class TestBabyleaPythonBindings(unittest.TestCase):
    def test_counterfactual_burn_exact_pin_and_batch_draft_verify(self) -> None:
        store = bby.BabyleaStore()
        n0 = store.add_span(
            entity="Mini-Mamba-1B",
            trigger_prefix="kernel ",
            active_value="chunk-scan-v3",
            expired_values=["chunk-scan-v1", "naive-rnn-v0"],
            priming_terms=["ssm", "linear"],
            motif_simhash=0xCAFEBABE11223344,
            biba_tier=bby.BIBA_SIGNED,
        )
        n1 = store.add_span(
            entity="CDN-Edge-Cache",
            trigger_prefix="mode ",
            active_value="epoch-purge",
            expired_values=[],
            priming_terms=["surrogate"],
            motif_simhash=0xCAFEBABE11223345,  # 1-bit Hamming structural bridge!
            biba_tier=bby.BIBA_VERIFIED,
        )
        self.assertEqual((n0, n1), (0, 1))
        store.rebuild_graph(max_hamming=8)

        vocab = bby.BabyleaVocab(
            [
                "Mini-Mamba-1B ",
                "kernel ",
                "chunk-scan-v1",
                "chunk-scan",
                "-v3",
                ".\n",
                "CDN-Edge-Cache ",
                "mode ",
                "epoch",
                "-purge",
            ]
        )

        # 1. Exact-Pin mode on Signed span
        sess = bby.BabyleaSession(store, vocab, splice_policy=bby.SPLICE_SIGNED_EXACT_PIN)
        prefill = sess.prepare_turn("Mini-Mamba-1B kernel", bby.PREFILL_COMPLETION)
        self.assertIn("Mini-Mamba-1B: kernel chunk-scan-v3", prefill)

        sess.accept_token(0)
        sess.accept_token(1)

        logits = [0.0] * vocab.size
        logits[2] = 7.0  # expired "chunk-scan-v1"
        logits[3] = 6.2  # active prefix "chunk-scan"

        rep = sess.guide_logits_inplace(logits)
        self.assertEqual(rep.burned_branches, 1)
        self.assertTrue(math.isinf(logits[2]) and logits[2] < 0.0)
        self.assertEqual(rep.associative_gain, 0.0)  # Auto-muted inside Signed span!
        self.assertEqual(rep.queued_splice_tokens, 1)

        sess.accept_token(3)
        spliced = sess.drain_splice_tokens()
        self.assertEqual(spliced, [4])  # "-v3" fast-forwarded in 1 batch!

        # 2. Batch-Draft Verify mode on Verified span (CDN-Edge-Cache mode epoch-purge)
        sess.set_splice_policy(bby.SPLICE_VERIFIED_BATCH_DRAFT)
        sess.accept_token(5)
        sess.accept_token(6)
        sess.accept_token(7)

        logits2 = [0.0] * vocab.size
        logits2[8] = 5.0  # "epoch"
        rep2 = sess.guide_logits_inplace(logits2)
        self.assertEqual(rep2.queued_splice_tokens, 1)
        sess.accept_token(8)
        draft = sess.peek_draft_tokens()
        self.assertEqual(draft, [9])  # "-purge" proposed for batch verification
        committed = sess.commit_draft_prefix(1)
        self.assertEqual(committed, 1)


if __name__ == "__main__":
    unittest.main()
