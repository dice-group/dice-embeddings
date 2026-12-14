# ProofPFN in DICE

ProofPFN pretrains [ULTRA](ultra.md) variants on synthetic graphs, real subgraphs or both.
Each update samples a graph, exposes some facts as context and asks the model to predict hidden facts.
After training, the same checkpoint can rank entities on new graphs without fine-tuning.

## Pretrained checkpoints

[ProofPFN on Hugging Face](https://huggingface.co/LckyLke/ProofPFN) includes 11 variants
with seeds 42, 43 and 44. Each file contains the exponential moving average (EMA) weights
after 24,000 updates. Download [PCUltra-M (seed 42)](https://huggingface.co/LckyLke/ProofPFN/resolve/v1/PCUltra-M-42.pt)
for [zero-shot evaluation](#zero-shot-evaluation) without training.

```bash
curl -fL --create-dirs -o checkpoints/proofpfn-v1/PCUltra-M-42.pt \
  https://huggingface.co/LckyLke/ProofPFN/resolve/v1/PCUltra-M-42.pt
```

For all 33 checkpoints, extract the [v1 ZIP](https://huggingface.co/LckyLke/ProofPFN/resolve/v1/proofpfn-v1.zip)
into `checkpoints/proofpfn-v1/`. The [SHA-256 checksums](https://huggingface.co/LckyLke/ProofPFN/resolve/v1/SHA256SUMS)
cover the archive, individual checkpoints and manifest.

## Quick start

From a checkout, install DICE and run two updates on the CPU. Synthetic training needs no graph files.
The training command uses `fcntl` for run locks and supports Linux and macOS.

```bash
pip install -e .
dicee_pretrain_synthetic train --variant PCUltra-S --seed 42 --out runs/smoke \
  --device cpu --workers 0 --stop_after 2 --exports 2
```

Load the resulting checkpoint and score every possible tail for the query `(0, 1, ?)`.

```python
import torch
from dicee.synthetic_kg.checkpoint import load_model

model = load_model("runs/smoke/export-2-ema.pt")
facts = torch.tensor([[0, 0, 1], [1, 1, 2], [2, 0, 0]])
model.set_graph(facts, num_entities=3, num_relations=2)
with torch.no_grad():
    scores = model.forward_k_vs_all(torch.tensor([[0, 1]]))
print(scores.shape)  # torch.Size([1, 3])
```

## PCUltra

PCUltra weights relation edges by normalized counts and adds two channels for entity pairs
shared in the same or reverse direction. It builds the relation graph with sparse products.
For inference, `--model PCUltra` uses sparse matrix multiplication to reduce memory use.

Its [ULTRA options](ultra.md#relation-graph-options) are fixed at `normalized` and `on`.
Both implementations accept the same weights. Pretraining and benchmarking use ULTRA with
these options. To match its operation order in PCUltra, use `--graph_inference_backend torch`.
Small floating-point differences can change ranks for nearly tied scores.

## Model variants

Choose a model prefix and a training suffix, for example `PCUltra-M`.

| Prefix | Relation weighting | Pair channels |
|---|---|---|
| `ULTRA` | Binary | Off |
| `CountULTRA` | Normalized | Off |
| `PCUltra` | Normalized | Same and reverse |

| Suffix | Training graphs |
|---|---|
| `-S` | Seven synthetic families covering rules, structure, similarity, attributes, records and lists |
| `-R` | Subgraphs of the FB15k-237, WN18RR and CoDEx-M training splits |
| `-M` | Equal probability of synthetic and real graphs |

The default target gives equal weight to all true answers outside the context.
`PCUltra-HT` samples one such answer per query. `PCUltra-N` rewires four synthetic
families while preserving per-relation degrees. The experimental `PCSUltra-S`
places self-links in a separate channel. See [the presets](../dicee/synthetic_kg/variants.py)
for the exact mixtures and seeds.

## Pretraining

Start a full run on one GPU. Use a separate output directory for each variant and seed.

```bash
dicee_pretrain_synthetic train --variant PCUltra-S --seed 42 --out runs/PCUltra-S/42
```

A full run uses 24,000 AdamW updates. The learning rate stays at 0.0005 for 20,000 updates
and decays linearly to zero. The [training recipe](../dicee/synthetic_kg/recipe.py) defines the schedule.
Use `dicee_pretrain_synthetic train --help` for worker, device and export options.

### Resume and checkpoints

Repeat the command to resume from `last.pt`. The trainer saves this state every 250 updates
and after the current update on SIGINT or SIGTERM. `run.json` records the configuration and
source hashes. Changes to the code, GPU or PyTorch version require `--allow_code_change`
and may affect reproducibility. CPU results also depend on thread count and CPU kernels.

Use `export-<step>-raw.pt` or `export-<step>-ema.pt` for inference. These
`proofpfn-checkpoint-v1` files contain the weights, architecture, variant, seed, update
count and world-order digest. `load_model` validates the file and returns a frozen model.
To reproduce the [released checkpoints](#pretrained-checkpoints), train each seed separately
and use `export-24000-ema.pt`.

### Real source graphs

For `-R` and `-M`, put `train.txt`, `valid.txt` and `test.txt` under `KGs/<name>/`.
Get FB15k-237 and WN18RR from [KGs.zip](usage/main.md#download-knowledge-graphs)
and copy the [CoDEx-M splits](https://github.com/tsafavi/codex/tree/3132e426c2a6b643b70bad679905a3a6270be440/data/triples/codex-m)
to `KGs/CoDEx-M/`. Source preparation checks the expected digests. The first run may download
the GPT-2 tokenizer.

```bash
dicee_pretrain_synthetic sources --graphs KGs --out data/real-sources
dicee_pretrain_synthetic train --variant PCUltra-M --seed 42 --out runs/PCUltra-M/42 \
  --real_sources data/real-sources
```

You can also set `PROOFPFN_REAL_SOURCES` to the prepared directory.

## Zero-shot evaluation

Evaluate the [downloaded PCUltra-M checkpoint](#pretrained-checkpoints) on
[UMLS](usage/main.md#download-knowledge-graphs) or your own dataset.

```bash
python -m dicee --model PCUltra --dataset_dir KGs/UMLS \
  --ultra_checkpoint checkpoints/proofpfn-v1/PCUltra-M-42.pt --num_epochs 0 \
  --trainer torchCPUTrainer --scoring_technique NegSample --batch_size 8 \
  --eval_model test --eval_tie_policy pessimistic \
  --path_to_store_single_run Experiments/pcultra-zero-shot
```

### Benchmark

The package includes two manifests in `benchmarks/proofpfn/manifests/`.
`ultra54` covers the 54 standard zero-shot graphs. `heldout44` covers 44 held-out graphs.
Supply the split files at the paths in each manifest relative to `--data-root` (default `.`).
Use `list` to see graph names and `check` to verify hashes, counts and checkpoints on the CPU.
For a custom suite, pass a manifest path to `--set`.

```bash
python -m benchmarks.proofpfn list --set ultra54 --view trans
model='PCUltra-M=checkpoints/proofpfn-v1/PCUltra-M-42.pt'
python -m benchmarks.proofpfn check --set ultra54 --model "$model"
python -m benchmarks.proofpfn run --set ultra54 --model "$model" --out rows
```

- `run` defaults to CUDA. Use `--device cpu` for CPU scoring or `--graphs Metafam` for a single graph.
- With the full archive, use `--model 'PCUltra-M=checkpoints/proofpfn-v1/PCUltra-M-{seed}.pt'`.
  The default seeds are 42, 43 and 44. Each file must match its seed and use the same variant, step and weight type.
- Optional references require the released [TRIX](trix.md), [ULTRA](ultra.md) and [Flock](flock.md)
  weights under `--checkpoint-root` (default `checkpoints/`). Select them with `--references trix,ultra3g,flock`.
- Results in `<out>/<suite>/<label>/<graph>.json` contain ranks, MRR and Hits@1/3/10.
  Matching results are reused. Choose another output directory when changing the protocol or sampling settings.

The benchmark ranks heads and tails against all entities, filters other known answers across
all splits and breaks ties pessimistically. Average the bidirectional MRR equally across graphs,
then report the mean and sample standard deviation across seeds. See `benchmarks/proofpfn/PROTOCOL.md`
for the exact sampling and ranking rules.

### Held-out synthetic worlds

Score up to 100 worlds per family without external graph files. This example uses the quick-start checkpoint.

```bash
python -m benchmarks.proofpfn prior --model smoke=runs/smoke/export-2-ema.pt \
  --families attr2 --per-family 1 --device cpu --out prior.json
```

## Query answering

Use `pcultra-adapter` with a ProofPFN checkpoint as the frozen backbone in a
[query-answering recipe](guides/multi_hop_queries.md#training-and-evaluating-query-methods).
For sigmoid calibration, match the recipe's `score_input` to the fitting option
`--score-input raw` or `--score-input log_softmax`. Rule calibration uses raw scores.

## Testing

```bash
python -m pytest tests/test_pcultra.py tests/test_graph_attach.py tests/test_ultra_relation_options.py \
  tests/test_synthetic_*.py benchmarks/proofpfn -m "not slow"
```

Omit `-m "not slow"` to include all pinned worlds. Real-world tests need `PROOFPFN_REAL_SOURCES`.
Manifest reconstruction tests read `PROOFPFN_MANIFEST_INPUTS`. Tests skip when their inputs are unavailable.
