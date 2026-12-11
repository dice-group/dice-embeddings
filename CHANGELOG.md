# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- `NegSampleMargin` scoring technique (margin-based ranking loss) and `--margin` argument, verified across all models
- Native ULTRA implementation with pretrained-checkpoint compatibility, plus Flock entity/relation foundation models (KGFM)
- Frozen-checkpoint KGFM benchmarks (ULTRA 4g/50g, KINSHIP, NELL) and comparisons against official implementations
- Configurable prediction tie strategies
- Sharded checkpoint save/resume for the `torchFSDP` trainer
- Adaptive Momentum Weight Averaging and soft-label support
- `--log_level` CLI flag; TriX model
- KG-ICL (`KGICL`): official checkpoints in pure PyTorch with seeded, batch-independent prompt graphs, deterministic fused Triton inference, five upstream defects corrected, zero-shot benchmarks, and +H and UltraQuery adapter recipes
- Complex query answering (`dicee.query_answering`): CQD beam search over KGEs and KGFMs with learned score adapters, negated query types, native UltraQuery, GNN-QE, QTO, CQD, CQD-Hybrid, ConE and CLMPT, and resumable filtered evaluation with exact expected ranks under ties
- Rule calibration for query answering (`QueryScoreAdapter.rule`): the training-free calibrations of QTO and FIT with the candidates at the cap in the order of their scores, for the beam executor and for UltraQuery's executor (float64 memberships); the forms with tied candidates at the cap stay as controls
- UltraQuery and +H benchmarks (`python -m benchmarks.cqa`): public recipes for every method, input setup, resumable evaluation of any subset, a pinned Docker runtime, and paired adapter, answer-filter and inference-graph ablations
- ProofPFN (`dicee.synthetic_kg`): ULTRA pretrained on worlds of a synthetic prior, with presets of eleven model variants (PCUltra, CountULTRA and ULTRA on the synthetic, the real and the mixed prior), resumable runs and its own checkpoint format ([guide](docs/proofpfn.md))
- `PCUltra` (`--model PCUltra`): ULTRA with count-weighted relation-graph edges and two pair edge types as a model of its own, with the relation graph and the inference of the relation model from sparse products; it loads the checkpoints of ProofPFN
- `dicee_pretrain_synthetic`: the command that pretrains a model variant and builds the real source graphs of the real and the mixed prior
- Query answering with PCUltra: the method `pcultra-adapter` reads a ProofPFN checkpoint as a frozen backbone, and the option `score_input='log_softmax'` (adapters, recipes and `python -m dicee.query_answering fit --score-input`) gives the sigmoid calibrations each row's log-softmax over all entities instead of the raw logits
- ProofPFN benchmark (`python -m benchmarks.proofpfn`): the manifests of the 54 graphs of the standard zero-shot suite and of the 44 graphs of the held-out collection, zero-shot ranks of checkpoints and of the released TRIX, ULTRA and Flock, and the evaluation on held-out worlds of the prior
- Regression pins of the ProofPFN worlds, world orders, initial weights and first training updates

### Changed
- KGFM inference accelerated (fused kernels, query reuse, Flock execution)
- Deterministic KGFM message passing splits hub nodes into balanced, order-preserving partial sums and avoids per-query host synchronization; predictions are bitwise unchanged
- `KGE.answer_multi_hop_query` uses the shared query engine and accepts score adapters
- Regression bounds updated for the new embedding initialization (AConEx, CoKE)
- DeCaL initialization delegates embedding setup to dedicated methods (part of #427)
- CI ratchets the mypy error count instead of `continue-on-error`
- ULTRA options `ultra_relation_weighting` (`binary`, `normalized`) and `ultra_pair_channels` (`off`, `on`, `self`), also flags of the `dicee` command line: count-weighted relation-graph messages, two entity-pair edge types and, with `self`, a separate self-link edge type. The defaults keep official ULTRA. `load_pretrained` refuses a checkpoint whose `model_config` records other options, and `attach_graph` a relation graph built for other options
- `GraphKGE`: `internal_graph` builds the inference graph without a model, and `attach_graph` attaches a prepared graph. `set_graph` and `load_graph` attach through `attach_graph`. `forward_query_facts` scores query facts on the whole attached graph. `load_checkpoint` loads the weights of a checkpoint dictionary; `load_pretrained` reads its file once and delegates to it
- `KGE.answer_multi_hop_query` now defaults to `use_logits=False` and combines sigmoid probabilities. The T-norms and negation norms are defined on [0, 1]; with raw logits the product T-norm misranked answers (UMLS `2i` MRR 0.009 vs ~0.63). Pass `use_logits=True` for the old behaviour.

### Fixed
- `QueryGenerator.save_queries` crashed on undefined attributes and is fixed; `QueryGenerator` reseeds before generating each query type, so queries of one type no longer depend on which types were generated earlier
- Label smoothing in `LabelSmoothingLoss.forward`, `KvsAll`, `AllvsAll` and `KvsSample` targets
- `WeightedBCELoss` wired into `loss_fn` dispatch; unreachable `adversarial_temperature` branch; `current_epoch` threading in `loss_function` (#442, #443)
- Gradient accumulation in `TorchTrainer`; batch-size finder returns the last safe size; auto batch finding rejected for FSDP
- Candidate restrictions respected in head prediction; unequal target lengths in `AllvsAll`; unsigned filter indices for CPU tie ranking
- Completed `torchFSDP` models can be loaded via `KGE`/`load_model()`; run-directory/memmap setup gated on global rank
- Dataset memory duplication in worker processes; `BytE` BPE-save crash
- Implicit-`Optional` parameter defaults; partial config validation
- Precision lookup crashed on PyTorch releases lacking `fp32_precision` on some backends (e.g. `cudnn.rnn` in 2.10)

### Known issues
- NELL-995-h25/h50/h75 splits (inherited from the MuRP authors' files) contain train/valid/test overlaps and duplicate rows (#462)

---

## [1.0.3.3] - 2026-07-20

### Added
- FSDP (Fully Sharded Data Parallel) trainer for distributed training across multiple GPUs with model sharding
- `FSDP1vsSampleDataset` for FSDP-compatible 1-vs-sample scoring technique
- New embedding models in `dicee/models/real.py`:
  - **TransH**: translation-based embedding on relation-specific hyperplanes (addresses TransE's limitations on 1-N/N-1/N-N relations)
  - **MuRE**: multi-relational embedding with relation-specific diagonal scaling, translation, and per-entity biases
- Claude Code integration: project memory, specialized subagents, and skills for model development and training workflows
- Deterministic unit test for Parquet reading regression (`test_unit_read_parquet.py`)
- Comprehensive unit test suite for KGE inference API validation (`test_unit_kge_inference.py`):
  - 32 unit tests covering input validation, device management, entity embedding extraction
  - Tests validate exact exception messages for `predict_topk()` and `predict()` methods
  - Validation tests verify conditional branching logic for missing head/relation/tail predictions
  - Addresses IMPROVEMENTS.md #3 ("Core modules lack dedicated unit tests")
- Type hint improvements and gradual mypy enforcement roadmap (IMPROVEMENTS.md #5):
  - Fixed Optional type annotations in `dicee/config.py` (11 fields now properly annotated as `Optional[T]`)
  - Created `docs/TYPING_ROADMAP.md` documenting 3-tier type hint enforcement strategy
  - CI matrix now tests Python 3.11, 3.12, and 3.13 (IMPROVEMENTS.md #6)
- TODO/FIXME backlog organization and categorization (IMPROVEMENTS.md #7):
  - Created `docs/TODO_BACKLOG.md` cataloging the 42 TODO/FIXME markers in `dicee/` by priority
  - Categorized by impact: 6 Medium-priority items (performance/design), remaining Low-priority (refactoring)

### Changed
- **Breaking change**: Converted `assert` statements guarding user input at public API boundaries to explicit exceptions (`ValueError`, `TypeError`):
  - [dicee/knowledge_graph_embeddings.py](dicee/knowledge_graph_embeddings.py) (`__init__`, `predict`, `predict_topk`, `to`, `answer_multi_hop_query`, `find_missing_triples`, `predict_literals`)
  - [dicee/read_preprocess_save_load_kg/preprocess.py](dicee/read_preprocess_save_load_kg/preprocess.py) (all preprocessing-pipeline validation)
  - User-facing validation now works in Python optimized mode (`-O`), where `assert` is stripped
  - Internal tensor-shape/invariant checks (not user input) intentionally remain as `assert` — ~246 remain across `dicee/` by design
- **Breaking change**: Migrated `print()` calls to Python's `logging` module across trainers, models, evaluation code, and core utilities:
  - Per-module `logging.getLogger(__name__)` lets consumers control verbosity, silence output, or redirect logs without monkeypatching stdout
- Improved TP (Tensor Parallel) trainer error message when insufficient GPUs are available
- Updated README with FSDP trainer documentation

### Fixed
- **#410**: `--read_only_few` now efficiently loads only the requested rows from Parquet files
  - Previously: full Parquet file was loaded into memory, then `.head(n)` was applied (~26.9 MB peak for 200k rows requesting 10 rows)
  - Now: uses `pyarrow.parquet.ParquetFile.iter_batches()` to stop loading row groups early (~0.2 MB peak, ~135x improvement)
  - CSV/text inputs already used `nrows=` and were unaffected
  - Added regression test: `test_unit_read_parquet.py` with 6 deterministic tests covering row count, content, and order validation
- Fixed TexLive latest version compatibility in FSDP trainer documentation
- Fixed trainer model type consistency and precision handling in FSDP trainer

### Deprecated
- Direct use of `print()` in dicee modules — use `logging` module instead

### Removed
- (none in this release)

### Security
- (none in this release)

---

## Known Issues (from IMPROVEMENTS.md)

The following issues are being tracked for future resolution:

### Priority: Medium
- **Core modules lack dedicated unit tests** (#3) — **Partially Resolved**
  - ✅ [dicee/knowledge_graph_embeddings.py](dicee/knowledge_graph_embeddings.py) now has comprehensive unit test suite (32 tests in `test_unit_kge_inference.py`)
  - ⏳ `executer.py`, `static_funcs.py`, `query_generator.py`, `knowledge_graph.py` still only exercised indirectly through integration tests
  - Scoring-logic bugs in `predict()` and `predict_topk()` now caught by unit tests

### Priority: Low  
- **mypy is non-blocking in CI** (#5)
  - `.github/workflows/github-actions-python-package.yml` runs with `continue-on-error: true`
  - 1358 errors currently reported (non-fatal); no mechanism yet to enforce gradual tightening — see `docs/TYPING_ROADMAP.md`

- **42 accumulated TODO/FIXME markers, cataloged but not resolved** (#7)
  - Several flag uncertainty about existing logic rather than pending work
  - Examples: `abstracts.py:721`, `knowledge_graph.py:132`, `query_generator.py:226`
  - Cataloged by priority in `docs/TODO_BACKLOG.md`; still needs original authors' input to actually resolve

---

## Migration Guide

### For users updating to this release

#### 1. Exception handling instead of asserts
If you were relying on `try/except AssertionError` to catch KGE validation errors, update to catch the specific exception type:

```python
# Old (may fail in optimized Python)
try:
    model = KGE(path="...")
except AssertionError as e:
    handle_error(e)

# New (recommended)
try:
    model = KGE(path="...")
except (ValueError, TypeError) as e:
    handle_error(e)
```

#### 2. Capturing logs from dicee
If you were suppressing dicee output via monkeypatching `print()`, use Python's logging instead:

```python
import logging

# Suppress dicee logs
logging.getLogger("dicee").setLevel(logging.WARNING)

# Or silence all dicee modules
for module in ["dicee.trainer", "dicee.models", "dicee.evaluation"]:
    logging.getLogger(module).setLevel(logging.ERROR)
```

---

## Changelog Status

✅ **Items marked DONE in IMPROVEMENTS.md**:
- [x] Item #1: `--read_only_few` Parquet loading
- [x] Item #2: Assert validation → exceptions  
- [x] Item #4: print() → logging

📋 **Items still TODO**:
- [ ] Item #3: Core user-facing modules unit test coverage
- [ ] Item #5: mypy blocking CI with ratchet
- [ ] Item #6: Multi-version Python CI matrix
- [ ] Item #7: TODO/FIXME documentation pass
