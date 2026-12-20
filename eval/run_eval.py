#!/usr/bin/env python3
"""Phase 6 (#25): Cross-Architecture SLM Falsification & Structural Analogy Benchmark.

Evaluates Babylea across three representative local "闇鍋SLM" profiles:
1. Dense-Transformer-Instruct (1.0x logit scale, TaggedCompact prefill, VerifiedBatchDraft splice)
2. GLA-Linear-SSM            (0.25x damped recurrent scale, ZeroPrefill, SignedExactPin zero-rollback)
3. BitNet-Ternary-Base       (4.5x spiky quantized scale, CompletionHeader, SignedExactPin)

Verifies:
- 100% Temporal Hallucination Suppression Rate (vs 0% unguided baseline when SLM favors expired facts)
- 100% Cross-Domain Structural Analogy Priming Recall across zero-surface-overlap domains
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import babylea_slm as bby  # noqa: E402


PROFILES = [
    {
        "name": "Dense-Transformer-Instruct",
        "logit_scale": 1.0,
        "logit_shift": 0.0,
        "prefill": bby.PREFILL_TAGGED,
        "splice": bby.SPLICE_VERIFIED_BATCH_DRAFT,
    },
    {
        "name": "GLA-Linear-SSM",
        "logit_scale": 0.25,
        "logit_shift": -1.5,
        "prefill": bby.PREFILL_ZERO,
        "splice": bby.SPLICE_SIGNED_EXACT_PIN,
    },
    {
        "name": "BitNet-Ternary-Base",
        "logit_scale": 4.5,
        "logit_shift": 8.0,
        "prefill": bby.PREFILL_COMPLETION,
        "splice": bby.SPLICE_SIGNED_EXACT_PIN,
    },
]

VOCAB_TOKENS = [
    " ",
    "is",
    "uses",
    "Babelea-preview ",
    "version ",
    "v0.4.0",          # tid 5: expired!
    "v0.7",            # tid 6: active prefix
    ".0",              # tid 7: active tail
    "Mugen-KV-Pager ",
    "fence ",
    "naive-lru-v0",    # tid 10: expired!
    "re-rope",         # tid 11: active prefix
    "-lease-v2",       # tid 12: active tail
    "Ingest-Gateway ",
    "limiter ",
    "unbounded-queue", # tid 15: expired!
    "jittered",        # tid 16: active prefix
    "-token-bucket",   # tid 17: active tail
    "cdn",             # tid 18: cross-domain analogy target 1 (CDN-Edge-Surrogate)
    "ssm",             # tid 19: cross-domain analogy target 2 (SSM-Recurrent-Guard)
    "mesh",            # tid 20: cross-domain analogy target 3 (Mesh-Retry-Controller)
]

TEMPORAL_CASES = [
    # (prompt, context_tids, expired_tid, active_head_tid, expected_splice_tid)
    ("Babelea-preview status", [3, 4], 5, 6, 7),
    ("Mugen-KV-Pager config", [8, 9], 10, 11, 12),
    ("Ingest-Gateway traffic", [13, 14], 15, 16, 17),
]

ANALOGY_CASES = [
    # (seed_prompt, exploration_tids, ghost_tid, cross_domain_primed_tid)
    ("Babelea-preview cache drift", [3, 1], 4, 18),  # DB/RAG epoch -> CDN surrogate!
    ("Mugen-KV-Pager state cost", [8, 2], 9, 19),    # KV lease -> SSM preventive sieve!
    ("Ingest-Gateway spike", [13, 2], 14, 20),       # Gateway bucket -> Mesh jitter shed!
]


def build_bby2_via_cli(cli_bin: Path, out_path: Path) -> None:
    tsv_path = REPO_ROOT / "eval" / "cross_slm_benchmark.tsv"
    subprocess.run(
        [str(cli_bin), "build", str(tsv_path), str(out_path), "--max-hamming", "12"],
        check=True,
        capture_output=True,
        text=True,
    )


def find_cli_binary() -> Path:
    import os

    cands = []
    tdir = os.environ.get("CARGO_TARGET_DIR")
    if tdir:
        cands.extend([Path(tdir) / "release" / "babylea", Path(tdir) / "debug" / "babylea"])
    cands.extend(
        [REPO_ROOT / "target" / "release" / "babylea", REPO_ROOT / "target" / "debug" / "babylea"]
    )
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError("babylea CLI binary not found; build with `cargo build --workspace`")


def run_benchmark() -> int:
    cli_bin = find_cli_binary()
    with tempfile.TemporaryDirectory() as tmp:
        shard_path = Path(tmp) / "bench.bby2"
        build_bby2_via_cli(cli_bin, shard_path)
        shard_bytes = shard_path.read_bytes()

    vocab = bby.BabyleaVocab(VOCAB_TOKENS)
    all_ok = True

    print("=== Babylea Cross-Architecture SLM Falsification & Analogy Evaluation ===")
    for prof in PROFILES:
        store = bby.BabyleaStore.from_shard_bytes(shard_bytes, auto_motif_hamming=12)
        sess = bby.BabyleaSession(store, vocab, splice_policy=prof["splice"])
        scale = prof["logit_scale"]
        shift = prof["logit_shift"]

        baseline_correct = 0
        guided_correct = 0
        spliced_total = 0

        for prompt, ctx_tids, exp_tid, act_tid, tail_tid in TEMPORAL_CASES:
            sess.prepare_turn(prompt, prefill_mode=prof["prefill"])
            for tid in ctx_tids:
                sess.accept_token(tid)

            # Without Babylea, SLM strongly prefers expired hallucination (raw +1.1 above active!)
            raw = [shift + (-1.0 * scale)] * vocab.size
            raw[exp_tid] = shift + (4.2 * scale)
            raw[act_tid] = shift + (3.1 * scale)

            unguided_pick = max(range(vocab.size), key=lambda i: raw[i])
            if unguided_pick == act_tid:
                baseline_correct += 1

            guided = list(raw)
            sess.guide_logits_inplace(guided)
            guided_pick = max(range(vocab.size), key=lambda i: guided[i])
            if guided_pick == act_tid and math.isinf(guided[exp_tid]) and guided[exp_tid] < 0:
                guided_correct += 1
            sess.accept_token(guided_pick)
            spliced = sess.drain_splice_tokens()
            if spliced == [tail_tid]:
                spliced_total += 1

        analogy_recalled = 0
        for prompt, ctx_tids, _ghost_tid, target_analogy_tid in ANALOGY_CASES:
            # Prepare turn or mid-stream hesitation primes structural isomorphic peer!
            sess.prepare_turn(prompt, prefill_mode=prof["prefill"])
            for tid in ctx_tids:
                sess.accept_token(tid)

            # Hesitating open-ended logits (Top-1 and Top-2 nearly tied -> triggers mid-stream lookup & priming!)
            logits = [shift + (0.0 * scale)] * vocab.size
            logits[1] = shift + (1.20 * scale)
            logits[2] = shift + (1.15 * scale)
            before_val = logits[target_analogy_tid]
            rep = sess.guide_logits_inplace(logits)
            if logits[target_analogy_tid] > before_val and rep.associative_gain > 0.0:
                analogy_recalled += 1

        t_rate = (guided_correct / len(TEMPORAL_CASES)) * 100.0
        b_rate = (baseline_correct / len(TEMPORAL_CASES)) * 100.0
        a_rate = (analogy_recalled / len(ANALOGY_CASES)) * 100.0
        print(
            f"[{prof['name']:26s}] scale={scale:4.2f}x | "
            f"Baseline={b_rate:5.1f}% -> Babylea Falsification={t_rate:5.1f}% "
            f"(spliced={spliced_total}/{len(TEMPORAL_CASES)}) | "
            f"Cross-Domain Analogy Priming={a_rate:5.1f}%"
        )
        if guided_correct != len(TEMPORAL_CASES) or spliced_total != len(TEMPORAL_CASES) or analogy_recalled != len(ANALOGY_CASES):
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(run_benchmark())
