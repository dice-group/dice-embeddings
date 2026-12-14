"""
Systematic comparison of Clifford-based GNN decoders.

Research questions
------------------
Q1 – Does Clifford multiplication help in CompGCN?
     Compare: FullCliffordGNN vs CliffordCompGCN vs CompGCN
     under the same signature and embedding dimension.

Q2 – Compare against DeCaL / FullDeCaL under matched settings.
     Run the GCN-family models on exactly the same signature/dimension grids
     used in the DeCaL/FullDeCaL studies (see experiments/decal_comparison.py).
     DeCaL / FullDeCaL themselves are NOT re-run here — their numbers already
     exist in experiments/results/comparison_results.csv. Merge the two CSVs
     at analysis time for the cross-family comparison.

Q3 – Effect of GCN depth.
     Sweep --num_gcn_layers in {1,2,3,4,5} for GCN-family models.

Notes
-----
* GCN-family models currently do NOT implement auto-signature.
* DeCaL / FullDeCaL are intentionally excluded from every question — their
  results already live in experiments/results/comparison_results.csv.

Usage
-----
    python experiments/Clifford_GNN_comp.py --dry_run
    python experiments/Clifford_GNN_comp.py --q1_only --datasets WN18RR
    python experiments/Clifford_GNN_comp.py --q3_only --layers 1 2 3 4 5
    python experiments/Clifford_GNN_comp.py --skip_existing

Results are appended to experiments/results/clifford_gnn_comparison_results.csv.
"""

import argparse
import json
import logging
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


# Logging
logging.basicConfig(format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S", level=logging.WARNING)
logger = logging.getLogger("comparison")
logger.setLevel(logging.INFO)

ROOT = Path(__file__).parent.parent
RESULTS_DIR = Path(__file__).parent / "results"
RUNS_DIR = RESULTS_DIR / "runs_clifford_gnn"
RESULTS_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)
RESULTS_CSV = RESULTS_DIR / "clifford_gnn_comparison_layers_results_no_noise.csv"

DATASETS = {
    "UMLS": str(ROOT / "KGs" / "UMLS"),
    "KINSHIP": str(ROOT / "KGs" / "KINSHIP"),
    "FB15k-237": str(ROOT / "KGs" / "FB15k-237"),
    "WN18RR": str(ROOT / "KGs" / "WN18RR"),
    # "YAGO3-10": str(ROOT / "KGs" / "YAGO3-10"),
    "NELL-995-h100": str(ROOT / "KGs" / "NELL-995-h100"),
    "NELL-995-h75": str(ROOT / "KGs" / "NELL-995-h75"),
    "NELL-995-h25": str(ROOT / "KGs" / "NELL-995-h25"),
}

# Experiment-level overrides on top of get_default_arguments() defaults.
BASE_OVERRIDES = dict(
    trainer="PL",
    scoring_technique="KvsAll",
    num_epochs=300,
    batch_size=1024,
    lr=0.01,
    optim="Adam",
    random_seed=0,
    eval_model="train_val_test",
    log_level="INFO",
    eval_every_n_epochs=2,
    early_stopping=True,
    early_stopping_patience=5,
    early_stopping_monitor="MRR",
    early_stopping_min_delta=1e-6,
)

GCN_MODELS = ["CompGCN", "CliffordCompGCN", "FullCliffordGNN"]

# Q1 signatures (same as earlier DeCaL signature study, plus low-n controls).
Q1_SIGS = [
    (3, 0, 0),
    (0, 3, 0),
    (1, 1, 1),
    (2, 1, 0),
    (0, 0, 3),
    (0, 1, 0),
    (1, 0, 0),
    (0, 0, 1),
]

# Q2 settings aligned with earlier DeCaL experiments.
Q2_DIMS = [32, 64, 128, 256]
Q2_SIG = (1, 1, 1)

# Q3 layer-depth sweep defaults.
Q3_DIM = 256
Q3_SIG = (1, 1, 1)
Q3_LAYERS = [2, 3, 4, 5]


@dataclass
class Experiment:
    label: str
    question: str
    dataset: str
    model: str
    embedding_dim: int
    p: int = 0
    q: int = 0
    r: int = 0
    num_gcn_layers: int = 1
    auto_signature: bool = False

    @property
    def signature(self):
        if self.model == "CompGCN":
            return "n/a"
        return "auto" if self.auto_signature else f"Cl({self.p},{self.q},{self.r})"

    @property
    def run_id(self):
        sig = "na" if self.model == "CompGCN" else (
            "auto" if self.auto_signature else f"p{self.p}q{self.q}r{self.r}"
        )
        return (
            f"{self.question}__{self.dataset}__{self.model}__{sig}"
            f"__d{self.embedding_dim}__L{self.num_gcn_layers}"
        )

    @property
    def run_dir(self):
        return RUNS_DIR / self.run_id


def make_experiments(layers):
    exps = []

    # Q1 & Q2-A share the exact same grid: 8 signatures, dim=64, GCN models.
    # Q1 answers "does Clifford multiplication help GNN message passing"
    # (within-family comparison: CompGCN vs CliffordCompGCN vs FullCliffordGNN).
    # Q2 answers "how do these compare with DeCaL/FullDeCaL" for the *same*
    # (dataset, signature, dim=64) grid — DeCaL/FullDeCaL numbers for this
    # exact grid already exist in comparison_results.csv, so we tag these runs
    # with question="Q1_Q2" and merge at analysis time instead of duplicating.
    #
    # IMPORTANT: CompGCN.__init__ never reads p/q/r — it is not Clifford-based
    # and completely ignores those flags. Training it once per signature would
    # therefore just retrain the *identical* model 8 times per dataset for no
    # reason. Instead we train it exactly ONCE per dataset (signature="n/a")
    # and that single result is compared against every CliffordCompGCN /
    # FullCliffordGNN signature row at analysis time.
    for ds in DATASETS:
        exps.append(Experiment(
            label="CompGCN d64",
            question="Q1_Q2", dataset=ds, model="CompGCN",
            embedding_dim=64, num_gcn_layers=1, auto_signature=False,
        ))
        for (p, q, r) in Q1_SIGS:
            for model in ("CliffordCompGCN", "FullCliffordGNN"):
                exps.append(Experiment(
                    label=f"{model} Cl({p},{q},{r}) d64",
                    question="Q1_Q2", dataset=ds, model=model,
                    embedding_dim=64, p=p, q=q, r=r,
                    num_gcn_layers=1, auto_signature=False,
                ))

    # Q2-B: Match the remaining DeCaL dim-sweep points (32, 128, 256) at
    # signature Cl(1,1,1). dim=64 is skipped here since it is already covered
    # above (Cl(1,1,1) is one of the Q1_SIGS entries).
    # CompGCN is signature-agnostic but DOES depend on embedding_dim, so it
    # still needs one run per dim (no duplication issue here).
    p, q, r = Q2_SIG
    for ds in DATASETS:
        for dim in Q2_DIMS:
            if dim == 64:
                continue
            for model in GCN_MODELS:
                exps.append(Experiment(
                    label=f"{model} Cl({p},{q},{r}) d{dim}",
                    question="Q2", dataset=ds, model=model,
                    embedding_dim=dim, p=p, q=q, r=r,
                    num_gcn_layers=1, auto_signature=False,
                ))

    # Q3: Effect of GCN depth.
    # Keep signature/dim fixed and sweep L for GCN-family models only.
    # CompGCN depends on num_gcn_layers, so it still needs one run per L
    # (no duplication issue here either — layers is the varying factor).
    p, q, r = Q3_SIG
    for ds in DATASETS:
        for L in layers:
            for model in GCN_MODELS:
                exps.append(Experiment(
                    label=f"{model} Cl({p},{q},{r}) d{Q3_DIM} L{L}",
                    question="Q3", dataset=ds, model=model,
                    embedding_dim=Q3_DIM, p=p, q=q, r=r,
                    num_gcn_layers=L, auto_signature=False,
                ))

    return exps


def run_one(exp: Experiment, num_epochs: int) -> Optional[dict]:
    from dicee.executer import Execute
    from dicee.scripts.run import get_default_arguments

    if exp.run_dir.exists():
        shutil.rmtree(exp.run_dir)

    # Build a fully-populated namespace via the same argparse parser that the
    # CLI uses, so every default is identical to running dicee/scripts/run.py.
    _argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        ns = get_default_arguments()
    finally:
        sys.argv = _argv

    for k, v in BASE_OVERRIDES.items():
        setattr(ns, k, v)

    ns.dataset_dir = DATASETS[exp.dataset]
    ns.model = exp.model
    ns.embedding_dim = exp.embedding_dim
    ns.p = exp.p
    ns.q = exp.q
    ns.r = exp.r
    ns.num_gcn_layers = exp.num_gcn_layers
    ns.auto_signature = exp.auto_signature
    ns.num_epochs = num_epochs
    ns.path_to_store_single_run = str(exp.run_dir)

    t0 = time.time()
    try:
        Execute(ns).start()
    except Exception as exc:
        logger.error(f"  FAILED: {exc}")
        return None
    elapsed = time.time() - t0

    report_path = exp.run_dir / "eval_report.json"
    if not report_path.exists():
        logger.error(f"  No eval_report.json in {exp.run_dir}")
        return None

    with open(report_path) as fh:
        report = json.load(fh)

    inferred_sig = None
    if exp.auto_signature:
        config_path = exp.run_dir / "configuration.json"
        if config_path.exists():
            cfg = json.load(open(config_path))
            inferred_sig = cfg.get("learned_signature")

    row = dict(
        run_id=exp.run_id,
        question=exp.question,
        dataset=exp.dataset,
        model=exp.model,
        signature=exp.signature,
        embedding_dim=exp.embedding_dim,
        num_gcn_layers=exp.num_gcn_layers,
        label=exp.label,
        elapsed_s=round(elapsed, 1),
        inferred_signature=inferred_sig,
    )
    for split, metrics in report.items():
        if isinstance(metrics, dict):
            for metric, value in metrics.items():
                row[f"{split}_{metric}"] = round(float(value), 5)
    return row


def main():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--q1_only", action="store_true")
    cli.add_argument("--q2_only", action="store_true")
    cli.add_argument("--q3_only", action="store_true")
    cli.add_argument("--dry_run", action="store_true")
    cli.add_argument("--epochs", type=int, default=100)
    cli.add_argument("--datasets", nargs="+", choices=list(DATASETS))
    cli.add_argument("--skip_existing", action="store_true")
    cli.add_argument("--layers", nargs="+", type=int, default=Q3_LAYERS,
                     help="Layer values for Q3 depth sweep (default: 1 2 3 4 5).")
    args = cli.parse_args()

    exps = make_experiments(layers=args.layers)
    if args.q1_only:
        exps = [e for e in exps if e.question == "Q1_Q2"]
    if args.q2_only:
        exps = [e for e in exps if e.question in ("Q1_Q2", "Q2")]
    if args.q3_only:
        exps = [e for e in exps if e.question == "Q3"]
    if args.datasets:
        exps = [e for e in exps if e.dataset in args.datasets]

    done: set = set()
    if args.skip_existing and RESULTS_CSV.exists():
        done = set(pd.read_csv(RESULTS_CSV)["run_id"].tolist())

    total = len(exps)
    logger.info("=" * 72)
    logger.info(
        f"Planned: {total} | skip: {sum(1 for e in exps if e.run_id in done)} | epochs: {args.epochs}"
    )
    logger.info("=" * 72)
    for i, e in enumerate(exps, 1):
        tag = "  [skip]" if e.run_id in done else ""
        logger.info(
            f"  {i:3d}. [{e.question}] {e.dataset:12s} {e.model:17s} "
            f"d={e.embedding_dim:4d} L={e.num_gcn_layers} sig={e.signature:12s}{tag}"
        )
    logger.info("=" * 72)

    if args.dry_run:
        return

    for i, exp in enumerate(exps, 1):
        if exp.run_id in done:
            logger.info(f"[{i}/{total}] skip {exp.run_id}")
            continue
        logger.info(
            f"\n[{i}/{total}] {exp.dataset} | {exp.label} "
            f"(d={exp.embedding_dim}, L={exp.num_gcn_layers}, sig={exp.signature})"
        )
        row = run_one(exp, args.epochs)
        if row is None:
            continue
        df_row = pd.DataFrame([row])
        df_row.to_csv(RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False)
        logger.info(
            f"  ✓  Test MRR={row.get('Test_MRR', '?'):.4f} "
            f"H@1={row.get('Test_H@1', '?'):.4f} ({row['elapsed_s']:.0f}s)"
        )

    if RESULTS_CSV.exists():
        df = pd.read_csv(RESULTS_CSV)
        if "Test_MRR" in df.columns:
            summary = (
                df.groupby([
                    "question", "dataset", "model",
                    "embedding_dim", "num_gcn_layers", "signature"
                ])["Test_MRR"]
                .mean()
                .reset_index()
                .sort_values(["question", "dataset", "Test_MRR"], ascending=[True, True, False])
            )
            logger.info(f"\nTest MRR summary:\n{summary.to_string(index=False)}")
    logger.info(f"\nResults: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
