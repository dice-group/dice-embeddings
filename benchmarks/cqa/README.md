# Complex query answering benchmarks

| Suite | Coverage | Answer filters |
|---|---|---|
| `ultraquery` | 23 datasets, 14 query types including 5 with negation | Released |
| `plus_h` | FB15k237+H, NELL995+H and ICEWS18+H, with two extra types (`4p`, `4i`) | Corrected for test, with released controls |

Both suites report ranks under sort order and the expected ranks under random tie breaking.
The [protocol](PROTOCOL.md) describes the metrics, [+H](https://arxiv.org/abs/2410.12537)
filter corrections and differences from published methods.

## Quick start

Preview two methods on validation queries without downloading data.

```bash
python -m benchmarks.cqa plus_h evaluate --split valid --output results/cqd-negation \
  --methods cqd cqd-hybrid --datasets FB15k237+H --query-types negation --dry-run
```

Remove `--dry-run` to fetch missing inputs and evaluate. The default device is CUDA.
Use `--device cpu` for CPU inference and `--max-queries-per-shape 2` for a small run.
Choose `--split valid` or `--split test` explicitly.

- `--input-root DIR` sets the dataset and checkpoint directory. It defaults to the
  repository in a source checkout and the current directory after a wheel install.
- `setup` prepares inputs separately. `setup --check` reports missing files and checksum
  mismatches. `evaluate --no-setup` uses existing files and verifies pinned weights offline.
- If the +H host rejects automated downloads, pass `--models-archive iscqa-compl-models.zip`.
- Each entry writes `result.json` and `ranks.sqlite3` below `OUTPUT/ENTRY/`. Repeat the
  command to resume. Use a new output directory when changing settings or inputs.

## Recipes and selection

Each suite uses `baselines.json` and `kgfm_adapters.json` by default. See the
[+H recipes](../plus_h), [UltraQuery recipes](../ultraquery) and [shared adapters](../adapters).
A recipe fixes the model, checkpoint, dataset, query types and execution settings.

- Filter `setup` or `evaluate` with `--methods`, `--datasets` or `--entries`.
  `--query-types` accepts individual types and the groups `epfo`, `negation` and `all`.
- `--manifests FILE ...` replaces the defaults. Both suites include `kgfm_kgicl.json`
  for [KG-ICL](../../docs/kgicl.md#complex-query-answering). For a custom
  `pcultra-adapter` recipe, supply a [ProofPFN checkpoint](../../docs/proofpfn.md#query-answering)
  and its matching adapter.
- UltraQuery also provides `comparisons.json` for ULTRA link prediction, an incoming-relation
  heuristic and QTO, plus `trained_baselines.json` for locally trained baselines.

## Ablations

- For +H test queries, compare `--inference-graphs train train+valid`. The default is
  `train+valid`. Validation always uses training facts. Graph-independent methods run once.
- +H test results include `released-filters/`. Use `--answer-filter released` to run only that control.
- KGFM recipes with paired controls write `without-adapter/` from the same backbone scores.
  Use `--observed-facts all` to compare `none`, `atomic` and `both` with fixed weights.

## Hardware and parallelism

For deterministic KGFM evaluation on CUDA, run `export CUBLAS_WORKSPACE_CONFIG=:4096:8`
before starting Python. The Docker image sets this variable.

The default `bounded` profile uses batches of 32 for CQD and CQD-Hybrid.
`--profile reference` restores the released dense batching. `--hardware-profile h100` uses
KGFM batches of 16, a 512 MiB score cache and up to 24 GiB of host memory per worker
for raw scores. Override the batch size with `--kgfm-batch-size`.

Use `--gpus 0 1` to distribute entries across GPUs. `--workers-per-gpu` defaults to one.
For Docker, build one runtime for both suites from a Git checkout.

```bash
export IMAGE=dicee/cqa:local
python -m benchmarks.cqa plus_h build --image "$IMAGE"
python -m benchmarks.cqa plus_h evaluate --image "$IMAGE" --split valid --output "$PWD/results/plus-h"
```

The host prepares inputs. Containers run offline with read-only inputs and write under
`--output`, which must be inside `--input-root`. Use `--gpu cdi` for CDI or
`--gpu none --device cpu` for CPU. Each output directory is bound to one image.

## UltraQuery comparison baselines

Place the pinned QTO and InductiveQE checkouts under `Experiments/query-baselines/upstream`
in the input root. Inductive GNN-QE needs the [corrected v2.0 data](https://zenodo.org/records/7306046)
verified against the [file hashes](../ultraquery/inductive-v2-files.json).

```bash
python -m benchmarks.cqa ultraquery build --image "$IMAGE-training" --training "$IMAGE"
python -m benchmarks.cqa ultraquery train --image "$IMAGE-training" \
  --output "$PWD/checkpoints/ultraquery_benchmark-trained" --methods qto inductive-gnnqe
```

Training defaults to CPU and selects checkpoints on validation MRR. Add `--smoke` for
a single update. Each job writes `manifest.json` and `training.json`. Evaluation verifies
the recorded inputs and checkpoint before scoring.

## Tests

Run `python -m pytest benchmarks/cqa/tests` from the checkout. Author-training tests
require the pinned checkouts, their dependencies and `DICEE_INDUCTIVE_REFERENCE_ROOT`.
