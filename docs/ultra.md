# ULTRA in DICE

[Official repository](https://github.com/DeepGraphLearning/ULTRA) · [Paper (ICLR 2024)](https://openreview.net/forum?id=jVEoydFOl9)

ULTRA is a graph-conditioned link predictor using PyTorch with an optional fused
Triton inference kernel. It supports
training, fine-tuning, and zero-shot inference with the official `ultra_3g.pth`,
`ultra_4g.pth`, and `ultra_50g.pth` [checkpoints](https://github.com/DeepGraphLearning/ULTRA/tree/427966ad8ed60420eef034063d44f3153addff90/ckpts).

## Evaluate a pretrained checkpoint

Download a checkpoint, then run:

```bash
python -m dicee --model ULTRA --dataset_dir KGs/WN18RR \
  --ultra_checkpoint /path/to/ultra_3g.pth --num_epochs 0 \
  --trainer torchCPUTrainer --scoring_technique NegSample \
  --batch_size 8 --eval_model test \
  --path_to_store_single_run Experiments/ultra-zero-shot
```

ULTRA uses training facts for message passing. Validation and test facts are used
only for filtered evaluation. The same pretrained weights can be used on graphs
with different entity and relation vocabularies.

## Train or fine-tune

Use ULTRA with DICE's existing training objectives:

```bash
python -m dicee --model ULTRA --dataset_dir KGs/UMLS \
  --trainer torchCPUTrainer --scoring_technique KvsAll \
  --optim AdamW --lr 0.0005 --batch_size 8 --num_epochs 10
```

Add `--ultra_checkpoint /path/to/ultra_3g.pth` to fine-tune pretrained weights.
ULTRA hides training targets and their inverse edges during entity message passing.

Official checkpoints use `ultra_dim=64` and `ultra_num_layers=6`, which are the
defaults. These settings can be changed for scratch training. The generic
`embedding_dim` option does not control ULTRA's architecture.

## Load an experiment and predict

```python
from dicee import KGE

kge = KGE(path="Experiments/ultra-zero-shot")
# Replace these names with entities and relations from your dataset.
tail_scores = kge.predict_missing_tail_entity("entity_a", "relation_r")
head_scores = kge.predict_missing_head_entity("relation_r", "entity_b")
```

Keep `ultra_graph.pt` alongside the model, configuration, and vocabulary files
when moving an experiment. ULTRA needs the graph to score queries.

See [KGFM inference speed comparison](kgfm_inference.md) for timings against the
official implementation.

## Relation-graph options

The defaults preserve the original ULTRA architecture. Checkpoints that record these options in `model_config` require matching settings.

| Option | Default | Other settings |
|---|---|---|
| `--ultra_relation_weighting` | `binary` | `normalized` scales messages by normalized incidence counts. |
| `--ultra_pair_channels` | `off` | `on` adds channels for shared entity pairs in the same and reverse directions. `self` adds a separate channel for self-links. Both require normalized weighting. |

[PCUltra](proofpfn.md#pcultra) uses `normalized` and `on` with sparse inference.
Use `--model ULTRA` to choose other settings.

For direct model use, import `ULTRA` from `dicee.models`, load weights with
`load_pretrained(path)`, and attach indexed training triples with `set_graph(...)`.
Triples follow DICE's `(head, relation, tail)` order.

Like upstream link prediction, ULTRA conditions the relation graph of a tail query
`(h, r, ?)` on the direct relation, also when `r` is an inverse relation.
`ultra_relation_conditioning="query"` conditions it on `r` itself, as UltraQuery's
projection does; with UltraQuery's weights the model then scores atoms exactly
like UltraQuery's single-source projection. It applies to tail queries
(`forward_k_vs_all`, `forward_k_vs_sample`).

## Tests

```bash
python -m pytest tests/test_ultra.py -q

# Include numerical comparisons for all three official checkpoints.
ULTRA_CHECKPOINT_DIR=/path/to/ULTRA/ckpts python -m pytest tests/test_ultra.py -q
```

Tests compare relation representations, head and tail scores, and training
behavior against upstream reference outputs. They also cover DICE training and
experiment save/reload.
