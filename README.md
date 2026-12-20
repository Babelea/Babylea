# Babylea

**Architecture-Agnostic Deterministic Knowledge & Associative Logit Exoskeleton for Local SLMs**

`Babylea` (**Baby** SLM + **Babelea**) is a zero-dependency Pure Rust (`#![forbid(unsafe_code)]` in `babylea-core`) deterministic knowledge, falsification, and associative priming engine purpose-built for **0.5B–3B local Small Language Models**.

Instead of exposing 20+ heavy MCP JSON-RPC tool schemas that exhaust small context budgets and break weakly-instructed or base models, `Babylea` couples directly across the **only universal boundary shared by every autoregressive SLM**—**`UTF-8 Bytes ↔ logits[0..V]`**—without touching KV caches, Attention masks, or hidden-state dimensions.

Works identically across **Dense Transformers, Linear/Recurrent models (GLA / GDN / Mamba-2 / RWKV), Looped-MoE, BitNet / low-bit logic runtimes, `llama.cpp`, `candle`, and Python `ctypes`**, regardless of tokenizer vocabulary.

## Core Architecture

### 1. Tokenizer-Agnostic Dynamic Vocab Projection (`VocabProjection`)
- Knowledge shards (`.bby1` / UTF-8 canonical `SpanStore` with IEEE CRC32 verification) store **zero model-specific Token IDs**.
- At runtime load, `babylea_vocab_bind` projects canonical UTF-8 spans onto the active SLM's raw token byte table (`Qwen`, `Llama`, `Gemma`, `RWKV-World`, byte-level, or custom BPE) in milliseconds.

### 2. Bidirectional Epistemic Logit Resonance (`TurnSession`)
- **Entropy / Top-K Margin Collapse Sensor (`Zero-Token Mid-Stream Lookup`)**: Monitors $\Delta L = z_{(1)} - z_{(2)}$ on `logits[0..V]`. Confident grammar steps pass untouched; when the SLM hesitates on an entity, version, number, or API signature, `Babylea` queries the rolling UTF-8 output window on demand without consuming prompt tokens.
- **Top-16 Counterfactual Falsification Sieve**: Checks only the SLM's top $K=16$ candidate branches against `chronoresonance` expired spans and the 5-tier Biba trust lattice, burning (`-inf`) contradicted or superseded branches (`v0.4.0` vs active `v0.7.0`) while leaving fluent phrasing intact.
- **Speculative Span Splice (`k-token` Deterministic Draft)**: When decoding locks onto a `Signed`/`Axiom` deterministic span continuation, `Babylea` pre-queues the remaining $k$ token IDs so the host engine can evaluate the entire span in **one parallel batch/chunk step**—avoiding expensive recurrent state rollbacks on SSM/GLA models and accelerating effective `tok/s`.

### 3. Ghost-Logit 3-Layer Associative Cortex (`associative`)
- **Ghost-Logit Spreading Activation (`Top-5..64`)**: Harvests faint sub-threshold associations flickering in the tail of the SLM's probability distribution and runs 2-hop Spreading Activation over a static CSR graph, nonlinearly amplifying concepts where **2+ distinct ghost seeds triangulate**.
- **3-Channel CSR Associative Graph**:
  1. `Causal` (`A -> B`): Temporal and causal transition chains.
  2. `StructuralIsomorphic` (`A ≅ C`): 64-bit **Structural Motif SimHash** connecting cross-domain analogies that share relational skeletons despite zero surface-word overlap.
  3. `Stigmergy`: Pheromone delta weights automatically reinforced when an associative jump leads to downstream SLM entropy collapse.
- **Soft Associative Priming Field**: Gently elevates associated concept tokens with exponential step decay ($+\epsilon \cdot e^{-\lambda \Delta t}$) plus optional sentence-boundary micro-whispers—unlocking lateral associative leaps without derailing grammar.

## Workspace Layout

- `crates/babylea-core`: Zero-dependency `#![forbid(unsafe_code)]` Rust engine (`shard`, `vocab`, `associative`, `resonance`).
- `crates/babylea-ffi`: Thin C11 FFI crate (`rlib`, `staticlib`, `cdylib`) with zero external Cargo dependencies.
- `include/babylea.h`: Header-clean C11 ABI for `llama.cpp` custom samplers, C/C++ SSM/MoE engines, and Python `ctypes`.
- `examples/c_abi_smoke.c`: Standalone C11 verification binary compiled under `-std=c11 -Wall -Wextra -Werror`.

## Quick Verification

```bash
# Pure Rust unit tests & strict Clippy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# C11 ABI static link & smoke gate
cargo build -p babylea-ffi
gcc -std=c11 -Wall -Wextra -Werror -Iinclude \
  examples/c_abi_smoke.c \
  target/debug/libbabylea_ffi.a \
  -lpthread -ldl -lm \
  -o examples/c_abi_smoke
./examples/c_abi_smoke
```

## License

MIT
