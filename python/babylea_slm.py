"""Zero-dependency Python ctypes binding for Babylea (`libbabylea_ffi`).

Connects any local experimental SLM loop (PyTorch, HuggingFace Transformers,
Flash-Linear-Attention GLA/GDN, RWKV, Mamba, MLX, or pure Python/NumPy arrays)
to Babylea across the universal `UTF-8 bytes <-> logits[0..V]` boundary.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Iterable, Mapping, Sequence

# Constants matching include/babylea.h
BIBA_UNTRUSTED = 0
BIBA_COMMUNITY = 1
BIBA_VERIFIED = 2
BIBA_SIGNED = 3
BIBA_AXIOM = 4

ASSOC_CAUSAL = 0
ASSOC_STRUCTURAL = 1
ASSOC_STIGMERGY = 2

PREFILL_ZERO = 0
PREFILL_COMPLETION = 1
PREFILL_TAGGED = 2

SPLICE_DISABLED = 0
SPLICE_SIGNED_EXACT_PIN = 1
SPLICE_VERIFIED_BATCH_DRAFT = 2


class _CStepReport(ctypes.Structure):
    _fields_ = [
        ("top12_margin", ctypes.c_float),
        ("normalized_margin", ctypes.c_float),
        ("top_k_entropy", ctypes.c_float),
        ("associative_gain", ctypes.c_float),
        ("hesitation_triggered", ctypes.c_uint8),
        ("burned_branches", ctypes.c_uint32),
        ("penalized_branches", ctypes.c_uint32),
        ("associative_hits", ctypes.c_uint32),
        ("queued_splice_tokens", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class StepReport:
    top12_margin: float
    normalized_margin: float
    top_k_entropy: float
    associative_gain: float
    hesitation_triggered: bool
    burned_branches: int
    penalized_branches: int
    associative_hits: int
    queued_splice_tokens: int


def _default_lib_candidates() -> list[Path]:
    ext = (
        ".dylib"
        if sys.platform == "darwin"
        else (".dll" if os.name == "nt" else ".so")
    )
    prefix = "" if os.name == "nt" else "lib"
    name = f"{prefix}babylea_ffi{ext}"
    repo_root = Path(__file__).resolve().parent.parent
    cands = []
    env_path = os.environ.get("BABYLEA_LIB_PATH")
    if env_path:
        cands.append(Path(env_path))
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    if target_dir:
        cands.append(Path(target_dir) / "release" / name)
        cands.append(Path(target_dir) / "debug" / name)
    cands.append(repo_root / "target" / "release" / name)
    cands.append(repo_root / "target" / "debug" / name)
    return cands


def load_babylea_cdylib(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    chosen: Path | None = Path(lib_path) if lib_path is not None else None
    if chosen is None:
        for cand in _default_lib_candidates():
            if cand.is_file():
                chosen = cand
                break
    if chosen is None or not chosen.is_file():
        raise FileNotFoundError(
            "libbabylea_ffi shared library not found; build with `cargo build -p babylea-ffi` "
            "or set BABYLEA_LIB_PATH."
        )

    lib = ctypes.CDLL(str(chosen))

    lib.babylea_store_new.argtypes = []
    lib.babylea_store_new.restype = ctypes.c_void_p

    lib.babylea_store_from_bby1.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    lib.babylea_store_from_bby1.restype = ctypes.c_void_p

    lib.babylea_store_add_span.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint8,
    ]
    lib.babylea_store_add_span.restype = ctypes.c_uint32

    lib.babylea_store_add_assoc_edge.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.babylea_store_add_assoc_edge.restype = ctypes.c_int32

    lib.babylea_store_rebuild_graph.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.babylea_store_rebuild_graph.restype = ctypes.c_int32

    lib.babylea_store_free.argtypes = [ctypes.c_void_p]
    lib.babylea_store_free.restype = None

    lib.babylea_vocab_bind.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
    ]
    lib.babylea_vocab_bind.restype = ctypes.c_void_p

    lib.babylea_vocab_free.argtypes = [ctypes.c_void_p]
    lib.babylea_vocab_free.restype = None

    lib.babylea_session_new.argtypes = []
    lib.babylea_session_new.restype = ctypes.c_void_p

    lib.babylea_session_set_splice_policy.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
    lib.babylea_session_set_splice_policy.restype = ctypes.c_int32

    lib.babylea_prepare_turn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.babylea_prepare_turn.restype = ctypes.c_ssize_t

    lib.babylea_guide_logits.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(_CStepReport),
    ]
    lib.babylea_guide_logits.restype = ctypes.c_int32

    lib.babylea_accept_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    lib.babylea_accept_token.restype = ctypes.c_int32

    lib.babylea_drain_splice_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.babylea_drain_splice_tokens.restype = ctypes.c_size_t

    lib.babylea_peek_draft_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.babylea_peek_draft_tokens.restype = ctypes.c_size_t

    lib.babylea_commit_draft_prefix.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.babylea_commit_draft_prefix.restype = ctypes.c_size_t

    lib.babylea_poll_whisper_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.babylea_poll_whisper_tokens.restype = ctypes.c_size_t

    lib.babylea_session_free.argtypes = [ctypes.c_void_p]
    lib.babylea_session_free.restype = None

    return lib


class BabyleaStore:
    def __init__(self, lib: ctypes.CDLL | None = None, _ptr: int | None = None) -> None:
        self._lib = lib or load_babylea_cdylib()
        self._ptr = _ptr if _ptr is not None else self._lib.babylea_store_new()
        if not self._ptr:
            raise MemoryError("babylea_store_new returned NULL")

    @classmethod
    def from_shard_bytes(
        cls,
        raw: bytes,
        auto_motif_hamming: int = 8,
        lib: ctypes.CDLL | None = None,
    ) -> "BabyleaStore":
        cdll = lib or load_babylea_cdylib()
        ptr = cdll.babylea_store_from_bby1(raw, len(raw), auto_motif_hamming)
        if not ptr:
            raise ValueError("Invalid .bby1/.bby2 shard bytes or CRC32 mismatch")
        return cls(lib=cdll, _ptr=ptr)

    def add_span(
        self,
        entity: str,
        trigger_prefix: str,
        active_value: str,
        expired_values: Iterable[str] = (),
        priming_terms: Iterable[str] = (),
        motif_simhash: int = 0,
        biba_tier: int = BIBA_VERIFIED,
    ) -> int:
        ent_b = entity.encode("utf-8")
        trg_b = trigger_prefix.encode("utf-8")
        act_b = active_value.encode("utf-8")
        exp_b = "|".join(expired_values).encode("utf-8")
        prm_b = "|".join(priming_terms).encode("utf-8")
        nid = self._lib.babylea_store_add_span(
            self._ptr,
            ent_b,
            len(ent_b),
            trg_b,
            len(trg_b),
            act_b,
            len(act_b),
            exp_b,
            len(exp_b),
            prm_b,
            len(prm_b),
            motif_simhash,
            biba_tier,
        )
        if nid == 0xFFFFFFFF:
            raise ValueError("babylea_store_add_span failed")
        return int(nid)

    def add_assoc_edge(
        self,
        src: int,
        dst: int,
        kind: int = ASSOC_CAUSAL,
        weight_q8: int = 200,
    ) -> None:
        rc = self._lib.babylea_store_add_assoc_edge(self._ptr, src, dst, kind, weight_q8)
        if rc != 0:
            raise ValueError(f"babylea_store_add_assoc_edge error {rc}")

    def rebuild_graph(self, max_hamming: int = 8) -> None:
        rc = self._lib.babylea_store_rebuild_graph(self._ptr, max_hamming)
        if rc != 0:
            raise ValueError(f"babylea_store_rebuild_graph error {rc}")

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.babylea_store_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()


class BabyleaVocab:
    def __init__(
        self,
        tokens: Sequence[bytes | str],
        lib: ctypes.CDLL | None = None,
    ) -> None:
        self._lib = lib or load_babylea_cdylib()
        raw_list = [t.encode("utf-8") if isinstance(t, str) else bytes(t) for t in tokens]
        n = len(raw_list)
        if n == 0:
            raise ValueError("Vocabulary cannot be empty")
        c_ptrs = (ctypes.c_char_p * n)(*raw_list)
        c_lens = (ctypes.c_size_t * n)(*(len(b) for b in raw_list))
        self._ptr = self._lib.babylea_vocab_bind(c_ptrs, c_lens, n)
        if not self._ptr:
            raise RuntimeError("babylea_vocab_bind failed")
        self.size = n

    @classmethod
    def from_id_to_piece_map(
        cls,
        id_to_piece: Mapping[int, bytes | str],
        vocab_size: int | None = None,
        lib: ctypes.CDLL | None = None,
    ) -> "BabyleaVocab":
        total = vocab_size if vocab_size is not None else (max(id_to_piece.keys()) + 1)
        ordered = [id_to_piece.get(i, b"") for i in range(total)]
        return cls(ordered, lib=lib)

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.babylea_vocab_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()


class BabyleaSession:
    """Architecture-agnostic local SLM decode session & LogitsProcessor."""

    def __init__(
        self,
        store: BabyleaStore,
        vocab: BabyleaVocab,
        splice_policy: int = SPLICE_SIGNED_EXACT_PIN,
        lib: ctypes.CDLL | None = None,
    ) -> None:
        self._lib = lib or store._lib
        self.store = store
        self.vocab = vocab
        self._ptr = self._lib.babylea_session_new()
        if not self._ptr:
            raise MemoryError("babylea_session_new returned NULL")
        self.set_splice_policy(splice_policy)
        self.last_report: StepReport | None = None

    def set_splice_policy(self, splice_policy: int) -> None:
        rc = self._lib.babylea_session_set_splice_policy(self._ptr, splice_policy)
        if rc != 0:
            raise ValueError(f"Invalid splice_policy {splice_policy}")

    def prepare_turn(
        self,
        prompt: str,
        prefill_mode: int = PREFILL_COMPLETION,
        max_bytes: int = 2048,
    ) -> str:
        pb = prompt.encode("utf-8")
        buf = ctypes.create_string_buffer(max_bytes)
        n = self._lib.babylea_prepare_turn(
            self._ptr,
            self.store._ptr,
            self.vocab._ptr,
            pb,
            len(pb),
            prefill_mode,
            buf,
            max_bytes,
        )
        if n < 0:
            raise RuntimeError(f"babylea_prepare_turn failed ({n})")
        return buf.raw[:n].decode("utf-8", errors="replace")

    def guide_logits_inplace(self, logits: list[float] | ctypes.Array[ctypes.c_float]) -> StepReport:
        n = len(logits)
        rep = _CStepReport()
        if isinstance(logits, ctypes.Array):
            c_arr = logits
            rc = self._lib.babylea_guide_logits(
                self._ptr, self.store._ptr, self.vocab._ptr, c_arr, n, ctypes.byref(rep)
            )
            if rc != 0:
                raise RuntimeError(f"babylea_guide_logits failed ({rc})")
        else:
            c_arr = (ctypes.c_float * n)(*logits)
            rc = self._lib.babylea_guide_logits(
                self._ptr, self.store._ptr, self.vocab._ptr, c_arr, n, ctypes.byref(rep)
            )
            if rc != 0:
                raise RuntimeError(f"babylea_guide_logits failed ({rc})")
            logits[:] = c_arr[:]

        out = StepReport(
            top12_margin=rep.top12_margin,
            normalized_margin=rep.normalized_margin,
            top_k_entropy=rep.top_k_entropy,
            associative_gain=rep.associative_gain,
            hesitation_triggered=bool(rep.hesitation_triggered),
            burned_branches=int(rep.burned_branches),
            penalized_branches=int(rep.penalized_branches),
            associative_hits=int(rep.associative_hits),
            queued_splice_tokens=int(rep.queued_splice_tokens),
        )
        self.last_report = out
        return out

    def accept_token(self, token_id: int) -> None:
        rc = self._lib.babylea_accept_token(self._ptr, self.vocab._ptr, token_id)
        if rc != 0:
            raise RuntimeError(f"babylea_accept_token failed ({rc})")

    def drain_splice_tokens(self, max_tokens: int = 32) -> list[int]:
        buf = (ctypes.c_uint32 * max_tokens)()
        n = self._lib.babylea_drain_splice_tokens(
            self._ptr, self.vocab._ptr, buf, max_tokens
        )
        return [int(buf[i]) for i in range(n)]

    def peek_draft_tokens(self, max_tokens: int = 32) -> list[int]:
        buf = (ctypes.c_uint32 * max_tokens)()
        n = self._lib.babylea_peek_draft_tokens(self._ptr, buf, max_tokens)
        return [int(buf[i]) for i in range(n)]

    def commit_draft_prefix(self, accepted_count: int) -> int:
        return int(
            self._lib.babylea_commit_draft_prefix(
                self._ptr, self.vocab._ptr, accepted_count
            )
        )

    def poll_whisper_tokens(self, max_tokens: int = 32) -> list[int]:
        buf = (ctypes.c_uint32 * max_tokens)()
        n = self._lib.babylea_poll_whisper_tokens(
            self._ptr, self.store._ptr, self.vocab._ptr, buf, max_tokens
        )
        return [int(buf[i]) for i in range(n)]

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.babylea_session_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()
