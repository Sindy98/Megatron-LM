# DeepSeek-V4.1 Multimodal + DP×CP Engram Assembly (`#7224` + `#7502` + `#9508`)

This repository (`Sindy98/Megatron-LM`) is a layered, auditable fork of `NVIDIA/Megatron-LM` assembling three upstream PRs required for **DeepSeek-V4.1-Flash-1017** multimodal SFT at 168K context length on 64× NVIDIA H200:

1. **PR `#7224`** — DeepSeek-V4.1 text backbone (CSA2, mHC / HyperConnectionHybridLayer, packed sequences, PP/VPP/CP, Muon + Sinkhorn companion optimizer, V4.1 Engram).
2. **PR `#7502`** — DeepSeek-V4.1 Vision (ViT, Aligner, `image_start`/`image_end`/`image_newline` tokens, `ModalityRouter` / `ModalityMoELayer`, `MultimodalCSA2State` PP/VPP/recompute/CUDA-graph `image_mask` transport, image-boundary Engram reset).
3. **PR `#9508`** — Shared DP×CP sharded Engram package (`megatron.core.models.engram`, `deepseek_v41` variant, contiguous CP layout, symmetric GIN/LSA transport, full Parameter Replica Domains & Optimizer sharding API).

---

## 1. Immutable Upstream Snapshots

Upstream PR heads are pinned as immutable annotated/reference tags before any integration work so every layer can be audited or re-diffed against exact upstream commits:

| Upstream Tag | Upstream PR | Exact Commit SHA | Base / Purpose |
| :--- | :--- | :--- | :--- |
| `upstream/pr-7224-5e1201e` | `NVIDIA/Megatron-LM#7224` | `5e1201e5eea11c01b974c4b35934b0ac87a679db` | Oct-19 `main` (`e8a302ac5`); V4.1 text/CSA2/mHC/Sinkhorn |
| `upstream/pr-7501-5afd3a6` | `NVIDIA/Megatron-LM#7501` | `5afd3a60be40b1fe09d2612543ac9b7f25199eaa` | Reference prerequisite snapshot (archived for audit) |
| `upstream/pr-7502-d84befc` | `NVIDIA/Megatron-LM#7502` | `d84befc2fdd836e4ace2451aa617314cb20f7743` | V4.1 Vision + Modality MoE + Engram image reset |
| `upstream/pr-9508-58b8a1e` | `NVIDIA/Megatron-LM#9508` | `58b8a1ec7759e04e7051002753f0937f4cec1e31` | Nov-20 `main` (`6bc1e73fb`); DP×CP Engram + Parameter Domains |

---

## 2. Layered Branch & Tag Architecture

Each PR lives on its own branch with a strict linear commit DAG and an annotated milestone tag. Never mix experimental SFT scripts directly into `dsv41/00-*`, `dsv41/01-*`, or `dsv41/02-*`; do daily work on `dsv41-h200-sft` (or feature branches cut from it).

```text
5e1201e5e  (dsv41/00-base-7224, tag: dsv41-v0.1-pr7224)
   │        Upstream PR #7224 verbatim
   ▼
2a017fdf6  (dsv41/01-vision-7502, tag: dsv41-v0.2-pr7224-7502)
   │        +12 files (+934 / -21): PR #7502 Vision, ModalityMoELayer, V41StateCodec image_mask, Engram reset
   ▼
89105ed19  chore(deepseek_v41): namespace #7224 V4.1 Engram runtime before #9508 integration
   │        14 files (+26 / -27): isolates #7224 V4.1 Engram modules out of shared engram namespaces
   ▼
21291bca5  (dsv41/02-engram-9508, tag: dsv41-v0.3-pr7224-7502-9508)
   │        81 files (+19597 / -300): PR #9508 DPxCP Engram, unified Parameter Replica Domains, v4.1 variant
   ▼
HEAD       (dsv41-h200-sft, tag: dsv41-v0.3.1-assembled)
            Working branch for 64× H200 168K SFT + this assembly/rollback manifest
```

| Layer | Branch | Milestone Tag | Commit SHA | Diff vs Previous Layer |
| :--- | :--- | :--- | :--- | :--- |
| Layer 0 | `dsv41/00-base-7224` | `dsv41-v0.1-pr7224` | `5e1201e5e` | Upstream `#7224` base |
| Layer 1 | `dsv41/01-vision-7502` | `dsv41-v0.2-pr7224-7502` | `2a017fdf6` | 12 files, `+934 / -21` |
| Layer 2a | `dsv41/02-engram-9508~1` | — | `89105ed19` | 14 files, `+26 / -27` (rename/namespace) |
| Layer 2b | `dsv41/02-engram-9508` | `dsv41-v0.3-pr7224-7502-9508` | `21291bca5` | 81 files, `+19597 / -300` |
| Working | `dsv41-h200-sft` | `dsv41-v0.3.1-assembled` | *(this commit)* | Assembly & rollback manifest |

---

## 3. Conflict Resolution & Coexistence Log

### 3.1 Layer 1: `#7502` ported onto `#7224` (`2a017fdf6`)
- **`ModalityRouter` & `ModalityMoELayer` (`megatron/core/models/deepseek_v41/moe.py`)**:
  - Aligned with `#7224`'s `MoELayer` signature (`hash_moe_layer_threshold`, `input_ids`, `packed_seq_params`, `router_output`, `compute_routing`).
  - Fixed `ModalityBalance` device initialization to avoid unconditional `torch.cuda.current_device()` and CPU/CUDA mismatch on `local_tokens_per_expert`.
  - Fixed `apply_module` import to `from megatron.core.typed_torch import apply_module` (matching `#7224`).
- **Multimodal state & PP/VPP/CP plumbing**:
  - Plumbed `CrossLayerState.mlp_kwargs` and `CSA2State.mlp_kwargs` through `csa2.py`, `transformer_layer.py`, and `hybrid_hyper_connection.py`.
  - Extended `deepseek_v41/{config,state,graph,hybrid_adapter,model}.py` with `VisionConfig` (`from_hf`), `MultimodalCSA2State`, `V41StateCodec` `image_mask` transport across `TensorStatePayload` / recompute / `RouterRegion` CUDA graphs, `_engram_token_mask` image-boundary reset (unpacked/packed/CP/recompute/prefetch), `deepseek_v41_multimodal_stack_spec`, and `ViT`/`Aligner` on `pre_process`.

### 3.2 Layer 2a: Namespacing `#7224` V4.1 Engram (`89105ed19`)
Both `#7224` and `#9508` defined files under `megatron/core/models/engram/` and `megatron/core/ops/engram.py` with different abstractions. To let both paths coexist cleanly with zero silent shadowing:
- `megatron/core/models/engram/distributed_embedding.py` → `megatron/core/models/deepseek_v41/v41_distributed_embedding.py`
- `megatron/core/models/engram/static_exchange.py` → `megatron/core/models/deepseek_v41/v41_static_exchange.py`
- `megatron/core/ops/engram.py` → `megatron/core/ops/engram_v41.py`
- `tests/unit_tests/ops/test_engram.py` → `tests/unit_tests/ops/test_v41_engram_ops.py`
- Updated all 12 referencing files across `deepseek_v41/` and `tests/unit_tests/`.

### 3.3 Layer 2b: `#9508` integrated onto Layer 1 (`21291bca5`)
All 14 non-merge commits of `#9508` (`6bc1e73fb..58b8a1ec7`) were ported onto `#7224`'s Oct-19 base **without** pulling in unrelated Nov-20 `main` refactors:
- **Unified Parameter Replica Domains API**:
  - Upgraded `#7224`'s early draft in `process_groups_config.py`, `finalize_model_grads.py`, `param_and_grad_buffer.py`, `distributed_data_parallel.py`, `optimizer/{__init__,distrib_optimizer,layer_wise_optimizer,optimizer}.py`, and `utils.py` to `#9508`'s mature API (`IMPLICIT_PARAMETER_DOMAINS`, `replica_group_shard`, 3-tuple `create_row_parallel_groups`, `_CompletedCollectiveHandle`, `collectives_are_identity`, `_extra_domain_optimizer_index`, `_owns_single_rank_extra_domain`, `keep_current_parallel_domain`, `get_engram_config_overrides`).
  - Updated all three `#7224` callers of `create_row_parallel_groups` (`deepseek_v41.py`, `test_v41_engram.py`) to unpack the 3-tuple `(tp_group, dp_group, replica_group)`.
  - Preserved `#7224`'s **Sinkhorn companion matrix optimizer**: `LayerWiseDistributedOptimizer.compute_full_param_layout` permits `use_sinkhorn=True` params on extra domains while rejecting non-Sinkhorn LayerWise extra-domain params as `#9508`'s `test_parameter_domains.py` requires.
- **Outer vs. Inner Layer Engram Coexistence**:
  - `#7224` `DeepSeekV41Model` binds its V4.1 Engram on the outer `HyperConnectionHybridLayer` (`layer.engram`).
  - `#9508` `apply_engram_to_hybrid_stack_spec` binds its DP×CP Engram on the inner `TransformerLayer` (`layer.inner_layer.engram`), guarded by `_inner_layer_owns_engram()`. There is zero double-application.
  - CLI flags have zero overlap (`--engram-config` / `--engram-token-map` for `#7224` vs. `--engram-vocab-sizes`, `--engram-parallel-size`, `--engram-variant`, etc. for `#9508`).
- **Oct-19 `args` vs. Nov-20 `cfg` Base Adaptation**:
  - Adapted `#9508` training/CLI/builder wiring (`arguments.py`, `argument_utils.py`, `training.py`, `pretrain_hybrid.py`, `models/{dist_utils,hybrid}.py`, `utils/{__init__,common_utils}.py`) to `#7224`'s `args.*` APIs.
  - Added `pytest.importorskip("megatron.training.models.transforms")` at `tests/unit_tests/models/engram/test_table_sharding.py:631` for Oct-19 base compatibility.
  - Intentionally omitted 4 files from `#9508` that only exist on Nov-20 `main`:
    - `docs/index.yml`
    - `megatron/training/tensor_metrics/optimizer_sources.py`
    - `tests/test_utils/recipes/gb300/mamba.yaml`
    - `tests/unit_tests/training/test_tensor_metric_sources.py`
  - Optional test-only additions in `tests/unit_tests/context_parallel/test_layout.py` and `tests/unit_tests/determinism/kernels/manifest.py` were not modified; core `context_parallel/layout.py` and `tests/unit_tests/models/engram/test_engram_transport.py` are fully integrated.

---

## 4. Version Management & Rollback Runbook

### 4.1 Inspect Any Single Layer
```bash
# View only PR #7502 changes (Vision + Modality MoE + Engram image reset)
git diff --stat dsv41-v0.1-pr7224..dsv41-v0.2-pr7224-7502

# View only PR #9508 changes (including namespace prep)
git diff --stat dsv41-v0.2-pr7224-7502..dsv41-v0.3-pr7224-7502-9508

# View complete linear assembly graph
git log --graph --oneline --decorate dsv41-v0.1-pr7224~1..dsv41-h200-sft
```

### 4.2 Roll Back PR `#9508` Only (Keep `#7224` + `#7502`)

**Option A — Spin up an isolated A/B branch (safest, non-destructive):**
```bash
git checkout -b dsv41-h200-sft-no9508 dsv41-v0.2-pr7224-7502
```

**Option B — Revert `#9508` cleanly on `dsv41-h200-sft` (preserves git history, no force-push):**
```bash
git checkout dsv41-h200-sft
git revert --no-commit dsv41-v0.2-pr7224-7502..dsv41-v0.3-pr7224-7502-9508
git commit -m "revert: temporarily roll back PR #9508 (keep #7224 + #7502)"
```

**Option C — Hard reset a local disposable branch back to Layer 1:**
```bash
git checkout -B dsv41-h200-sft-rollback dsv41-v0.2-pr7224-7502
```

### 4.3 Roll Back to Pure PR `#7224` (Drop Both `#7502` and `#9508`)
```bash
# Isolated branch at pure #7224
git checkout -b dsv41-h200-sft-base7224 dsv41-v0.1-pr7224

# Or non-destructive revert on current branch
git revert --no-commit dsv41-v0.1-pr7224..dsv41-v0.3-pr7224-7502-9508
git commit -m "revert: roll back to pure PR #7224 baseline"
```

### 4.4 Updating an Upstream PR Later
Never mutate old `upstream/pr-*` tags. Fetch the new upstream PR head into a fresh tag and rebase/cherry-pick into a new layer branch:
```bash
git fetch upstream pull/<PR_NUM>/head:refs/tags/upstream/pr-<PR_NUM>-<shortsha>
git diff upstream/pr-<PR_NUM>-<oldsha>..upstream/pr-<PR_NUM>-<shortsha>
```

---

## 5. Verification Status & H200 GPU Test Checklist

### Completed Locally (CPU / No `torch`)
- `py_compile` across all **95/95** modified/added Python files (`dsv41-v0.1-pr7224..dsv41-v0.3-pr7224-7502-9508`): **PASS (0 errors)**.
- AST cross-module import & symbol resolution audit across all 95 Python files: **PASS (0 issues)**.
- Conflict-marker and stray Nov-20 API scan: **PASS (0 hits)**.

### Required GPU Verification on Alaya NeW H200
Run on an `EXCLUSIVE` 1-card or 8-card H200 node after syncing this branch to `/mnt/sxy/code/Megatron-LM`:

```bash
# 1. Single-GPU / pure PyTorch unit tests (Layer 1 #7502 + Layer 2 #9508 core)
pytest -q \
  tests/unit_tests/models/test_v41_vision_integration.py \
  tests/unit_tests/models/engram/test_config_and_hashing.py \
  tests/unit_tests/models/engram/test_v41_variant.py \
  tests/unit_tests/ops/test_v41_engram_ops.py

# 2. Multi-GPU distributed tests (8× H200 via torchrun: V4.1 Engram, DPxCP sharding, Parameter Domains)
torchrun --nproc_per_node=8 -m pytest -q \
  tests/unit_tests/models/test_v41_engram.py \
  tests/unit_tests/models/engram/test_table_sharding.py \
  tests/unit_tests/distributed/test_parameter_domains.py \
  tests/unit_tests/models/engram/test_engram_transport.py
```
