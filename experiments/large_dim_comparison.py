"""
High-dimensional scaling experiment: DeCaL vs FullDeCaL on large datasets.

Research question (Q3)
-----------------------
Does FullDeCaL (full 2^n-blade product) outperform DeCaL at very large
embedding dimensions (512 / 1024 / 2048) on WN18RR and YAGO3-10?

Three variants are compared at each (dataset, dim):
  • DeCaL          — 1+n component approximation, Cl(1,1,1) baseline signature
  • FullDeCaL-fixed — complete 2^n-blade product, signature matched to auto-n
  • FullDeCaL-auto  — learns its own signature

Auto-derived n per dim (same rule as the notebook):
  n = floor(log2(dim) // 2), decremented while 2^n does not divide dim.
    dim=512  → n=4  (2^4=16 blades, re=32)
    dim=1024 → n=5  (2^5=32 blades, re=32)
    dim=2048 → n=5  (2^5=32 blades, re=64)

Usage
-----
    # Terminal 1 — WN18RR
    CUDA_VISIBLE_DEVICES=0 python experiments/large_dim_comparison.py --datasets WN18RR

    # Terminal 2 — YAGO3-10
    CUDA_VISIBLE_DEVICES=1 python experiments/large_dim_comparison.py --datasets YAGO3-10

    # Dry-run (plan only, no training)
    python experiments/large_dim_comparison.py --dry_run

    # Resume after interruption
    python experiments/large_dim_comparison.py --skip_existing

Results are appended to  experiments/results/large_dim_results.csv
and also merged into     experiments/results/comparison_results.csv
so that the existing notebook analysis picks them up automatically.
"""

import argparse
import json
import logging
import math
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S", level=logging.WARNING)
logger = logging.getLogger("large_dim")
logger.setLevel(logging.INFO)

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent.parent
RESULTS_DIR  = Path(__file__).parent / "results"
RUNS_DIR     = RESULTS_DIR / "runs_large_dim"
RESULTS_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)
RESULTS_CSV      = RESULTS_DIR / "large_dim_results.csv"
COMPARISON_CSV   = RESULTS_DIR / "comparison_results_.csv"   # shared with main notebook

# ── Datasets ───────────────────────────────────────────────────────────────
DATASETS = {
    "WN18RR":   str(ROOT / "KGs" / "WN18RR"),
    "YAGO3-10": str(ROOT / "KGs" / "YAGO3-10"),
    "FB15k-237": str(ROOT / "KGs" / "FB15k-237"),

}

# ── Training hyper-parameters ──────────────────────────────────────────────
BASE_OVERRIDES = dict(
    trainer="PL",
    scoring_technique="KvsAll",
    num_epochs=200,
    batch_size=1024,
    lr=0.1,
    optim="Adam",
    random_seed=0,
    eval_model="train_val_test",
    log_level="INFO",
    early_stopping=True,
    early_stopping_patience=5,
    early_stopping_monitor="MRR",
    early_stopping_min_delta=1e-6,
    eval_every_n_epochs=5,
)

# ── High embedding dimensions under study ──────────────────────────────────
LARGE_DIMS = [512, 1024, 2048]


def n_from_dim(d: int) -> int:
    """Auto-derived n: floor(log2(d) / 2), decremented until 2^n divides d."""
    n = max(1, int(math.log2(d)) // 2)
    while d % (1 << n) != 0:
        n -= 1
    return n


# ── Per-dim signatures for the fair DeCaL vs FullDeCaL comparison ─────────
#
# Selection rule for FullDeCaL: dim % 2^(p+q+r) == 0
# DeCaL works with ANY signature, so no constraint applies there.
#
# Signatures are chosen to be *architecturally interesting*:
#   • varied metric type: mixed (+/−/null), purely negative, purely null, etc.
#   • different n values per dim → different blade counts & representation sizes
#   • non-trivially small n to stress-test the full Clifford product
#
#  dim=512  (2^9)  — two n=5 (32 blades, re=16) + two n=6 (64 blades, re=8)
#  dim=1024 (2^10) — two n=6 (64 blades, re=16) + two n=7 (128 blades, re=8)
#  dim=2048 (2^11) — two n=7 (128 blades, re=16) + two n=8 (256 blades, re=8)
#
SIGNATURES_PER_DIM = {
    512: [
        (3, 2, 0),   # Cl(3,2,0)  n=5  — 2 neg + 3 pos generators
        (4, 1, 0),   # Cl(4,1,0)  n=5  — mostly positive, one negative
        (2, 2, 2),   # Cl(2,2,2)  n=6  — fully balanced mixed metric
        (3, 2, 1),   # Cl(3,2,1)  n=6  — positive-heavy with null
    ],
    1024: [
        (3, 2, 1),   # Cl(3,2,1)  n=6  — mixed with one null
        (4, 2, 0),   # Cl(4,2,0)  n=6  — no null generators
        (3, 2, 2),   # Cl(3,2,2)  n=7  — rich mixed algebra
        (4, 2, 1),   # Cl(4,2,1)  n=7  — positive-dominant with null
    ],
    2048: [
        (4, 2, 1),   # Cl(4,2,1)  n=7  — positive-dominant with null
        (3, 3, 1),   # Cl(3,3,1)  n=7  — symmetric pos/neg with null
        (4, 2, 2),   # Cl(4,2,2)  n=8  — balanced with two null generators
        (4, 3, 1),   # Cl(4,3,1)  n=8  — rich algebra, all types present
    ],
}


# ── Experiment dataclass ───────────────────────────────────────────────────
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
    auto_signature: bool = False

    @property
    def signature(self):
        return "auto" if self.auto_signature else f"Cl({self.p},{self.q},{self.r})"

    @property
    def run_id(self):
        sig = "auto" if self.auto_signature else f"p{self.p}q{self.q}r{self.r}"
        return f"Q3__{self.dataset}__{self.model}__{sig}__d{self.embedding_dim}"

    @property
    def run_dir(self):
        return RUNS_DIR / self.run_id


def make_experiments(datasets: list) -> list:
    exps = []
    for ds in datasets:
        for dim in LARGE_DIMS:
            sigs = SIGNATURES_PER_DIM.get(dim, [])
            if not sigs:
                raise ValueError(
                    f"No signatures defined for dim={dim}. "
                    f"Add an entry to SIGNATURES_PER_DIM."
                )
            for (p, q, r) in sigs:
                n = p + q + r
                # FullDeCaL hard constraint: 2^n must divide dim
                assert dim % (1 << n) == 0, (
                    f"FullDeCaL constraint failed: dim={dim} not divisible by "
                    f"2^{n}={1<<n} for Cl({p},{q},{r}). Fix SIGNATURES_PER_DIM."
                )
                # DeCaL — no constraint, runs in the same Clifford space
                exps.append(Experiment(
                    label=f"DeCaL Cl({p},{q},{r}) d{dim}",
                    question="Q3", dataset=ds, model="DeCaL",
                    embedding_dim=dim, p=p, q=q, r=r,
                ))
                # FullDeCaL-fixed with the SAME signature → same Clifford space
                exps.append(Experiment(
                    label=f"FullDeCaL-fixed Cl({p},{q},{r}) d{dim}",
                    question="Q3", dataset=ds, model="FullDeCaL",
                    embedding_dim=dim, p=p, q=q, r=r, auto_signature=False,
                ))

            # FullDeCaL-auto — discovers its own signature freely
            exps.append(Experiment(
                label=f"FullDeCaL-auto d{dim}",
                question="Q3", dataset=ds, model="FullDeCaL",
                embedding_dim=dim, auto_signature=True,
            ))
    return exps


# ── Run one experiment ─────────────────────────────────────────────────────
def run_one(exp: Experiment, num_epochs: int) -> Optional[dict]:
    from dicee.executer import Execute
    from dicee.scripts.run import get_default_arguments

    if exp.run_dir.exists():
        shutil.rmtree(exp.run_dir)

    _argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        ns = get_default_arguments()
    finally:
        sys.argv = _argv

    for k, v in BASE_OVERRIDES.items():
        setattr(ns, k, v)

    ns.dataset_dir              = DATASETS[exp.dataset]
    ns.model                    = exp.model
    ns.embedding_dim            = exp.embedding_dim
    ns.p                        = exp.p
    ns.q                        = exp.q
    ns.r                        = exp.r
    ns.auto_signature           = exp.auto_signature
    ns.num_epochs               = num_epochs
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
        run_id=exp.run_id, question=exp.question, dataset=exp.dataset,
        model=exp.model, signature=exp.signature, embedding_dim=exp.embedding_dim,
        label=exp.label, elapsed_s=round(elapsed, 1),
        inferred_signature=inferred_sig,
    )
    for split, metrics in report.items():
        if isinstance(metrics, dict):
            for metric, value in metrics.items():
                row[f"{split}_{metric}"] = round(float(value), 5)
    return row


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--dry_run",       action="store_true",
                     help="Print the plan and exit without training.")
    cli.add_argument("--skip_existing", action="store_true",
                     help="Skip run_ids already present in large_dim_results.csv.")
    cli.add_argument("--epochs",        type=int, default=200,
                     help="Max training epochs (early stopping may stop earlier).")
    cli.add_argument("--datasets",      nargs="+", choices=list(DATASETS),
                     default=list(DATASETS),
                     help="Which datasets to run (default: all).")
    cli.add_argument("--dims",          nargs="+", type=int,
                     default=LARGE_DIMS,
                     help="Embedding dimensions to sweep.")
    args = cli.parse_args()

    # Override global dims if user passed --dims
    # global LARGE_DIMS
    # LARGE_DIMS = args.dims

    exps = make_experiments(args.datasets)

    done: set = set()
    if args.skip_existing and RESULTS_CSV.exists():
        done = set(pd.read_csv(RESULTS_CSV)["run_id"].tolist())

    total = len(exps)

    # Print plan
    logger.info("=" * 70)
    logger.info(f"Q3 — Large-dim scaling  |  planned: {total}  |  epochs: {args.epochs}")
    logger.info(f"Datasets : {args.datasets}")
    logger.info(f"Dims     : {LARGE_DIMS}")
    logger.info("=" * 70)
    for i, e in enumerate(exps, 1):
        tag = "  [skip]" if e.run_id in done else ""
        n      = n_from_dim(e.embedding_dim)
        blades = 1 << n if e.model == "FullDeCaL" else (1 + n)
        kind   = "blades" if e.model == "FullDeCaL" else "comps"
        re     = e.embedding_dim // blades
        logger.info(
            f"  {i:3d}. [{e.question}] {e.dataset:10s}  dim={e.embedding_dim:4d}"
            f"  {blades:2d} {kind}  re={re:>4}  sig={e.signature:12s}  {e.label}{tag}"
        )
    logger.info("=" * 70)

    if args.dry_run:
        logger.info("Dry run — exiting without training.")
        return

    for i, exp in enumerate(exps, 1):
        if exp.run_id in done:
            logger.info(f"[{i}/{total}] skip {exp.run_id}")
            continue
        logger.info(
            f"\n[{i}/{total}] {exp.dataset}  {exp.label}  (dim={exp.embedding_dim})"
        )
        row = run_one(exp, args.epochs)
        if row is None:
            continue

        df_row = pd.DataFrame([row])

        # Append to dedicated CSV
        df_row.to_csv(RESULTS_CSV,
                      mode="a", header=not RESULTS_CSV.exists(), index=False)

        # Also merge into the shared comparison_results.csv so the notebook
        # analysis cells pick it up without any extra steps.
        df_row.to_csv(COMPARISON_CSV,
                      mode="a", header=not COMPARISON_CSV.exists(), index=False)

        logger.info(
            f"  ✓  Test MRR={row.get('Test_MRR', float('nan')):.4f}"
            f"  H@1={row.get('Test_H@1', float('nan')):.4f}"
            f"  ({row['elapsed_s']:.0f}s)"
        )

    # Final summary
    if RESULTS_CSV.exists():
        df = pd.read_csv(RESULTS_CSV)
        if "Test_MRR" in df.columns:
            summary = (
                df.groupby(["dataset", "embedding_dim", "label"])["Test_MRR"]
                .mean().reset_index()
                .sort_values(["dataset", "embedding_dim", "Test_MRR"],
                             ascending=[True, True, False])
            )
            logger.info(f"\nTest MRR summary (Q3):\n{summary.to_string(index=False)}")
    logger.info(f"\nResults saved → {RESULTS_CSV}")
    logger.info(f"Also merged  → {COMPARISON_CSV}")


if __name__ == "__main__":
    main()
