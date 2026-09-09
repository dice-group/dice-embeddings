"""
DeCaL vs FullDeCaL on very large Knowledge Graphs (KGs/DW).

Datasets
--------
  DBpedia    — train ~70 k  / test ~15 k  / no valid
  DBpedia+   — train ~305 k / test ~15 k  / no valid
  Wikidata   — train ~236 k / test ~54 k  / no valid
  Wikidata+  — train ~305 k / test ~54 k  / no valid

None of these have a validation split, so standard validation-based early
stopping is not applicable.  Two training strategies are provided:

  1. Fixed-epoch training (default)
     Train for --epochs epochs with no early stopping.
     Safe: does not touch the test set during training.

  2. Test-set stopping (--use_test_for_stopping)
     Evaluates on the test split every --eval_every epochs and stops if
     Test MRR does not improve by --es_min_delta for --es_patience checks.
     Common in large-scale KGE literature but technically uses test signal
     during training — use only if you are aware of the trade-off.

Three variants per (dataset, dim, signature):
  • DeCaL              — 1+n component approximation, same Clifford space
  • FullDeCaL-fixed    — complete 2^n-blade product, same Clifford space
  • FullDeCaL-auto     — learns its own signature

Single shared signature: Cl(3, 2, 0)
  n = 5  →  2^5 = 32 blades  →  valid for dims 512, 1024, 2048
  (all three dims are divisible by 32)

Usage
-----
    # Dry-run: print plan, no training
    python experiments/decal_comparison_big_data.py --dry_run

    # Terminal 1 — DBpedia variants
    CUDA_VISIBLE_DEVICES=0 python experiments/decal_comparison_big_data.py \\
        --datasets DBpedia DBpedia+

    # Terminal 2 — Wikidata variants
    CUDA_VISIBLE_DEVICES=1 python experiments/decal_comparison_big_data.py \\
        --datasets Wikidata Wikidata+

    # Resume after interruption
    python experiments/decal_comparison_big_data.py --skip_existing \\
        --datasets DBpedia

    # Enable test-set early stopping (use consciously)
    python experiments/decal_comparison_big_data.py \\
        --use_test_for_stopping --es_patience 5 --eval_every 10

Results are written to  experiments/results/big_data_results.csv.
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

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S", level=logging.WARNING)
logger = logging.getLogger("big_data")
logger.setLevel(logging.INFO)

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
RESULTS_DIR = Path(__file__).parent / "results"
RUNS_DIR    = RESULTS_DIR / "runs_big_data"
RESULTS_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)
RESULTS_CSV = RESULTS_DIR / "big_data_results.csv"

# ── Datasets ───────────────────────────────────────────────────────────────
DW = ROOT / "KGs" / "DW"
DATASETS = {
    "DBpedia":   str(DW / "DBpedia"),
    "DBpedia+":  str(DW / "DBpedia+"),
    "Wikidata":  str(DW / "Wikidata"),
    "Wikidata+": str(DW / "Wikidata+"),
}

# ── Clifford signatures to compare (all at dim=2048) ─────────────────────
#
# Divisibility check: dim % 2^(p+q+r) == 0  for FullDeCaL
#   Cl(0,1,0): n=1, 2^1=2,   2048%2=0   ✓  —  minimal, 1 neg generator
#   Cl(1,1,1): n=3, 2^3=8,   2048%8=0   ✓  —  fully balanced, all types
#   Cl(3,2,4): n=9, 2^9=512, 2048%512=0 ✓  —  rich mixed, 9 generators
#   Cl(3,3,3): n=9, 2^9=512, 2048%512=0 ✓  —  symmetric, all types equal
#
SIGNATURES = [
    (0, 1, 0),   # Cl(0,1,0) — minimal: 1 neg generator,  2 blades,  re=1024
    (0, 0, 1),   # Cl(0,0,1) — balanced: 1 generator,     2 blades,  re=1024
    (1, 0, 1),   # Cl(3,2,4) — rich mixed: 9 generators, 512 blades,  re=4
]

EMBEDDING_DIM = 512

# ── Base training hyper-parameters ────────────────────────────────────────
BASE_OVERRIDES = dict(
    trainer="PL",
    scoring_technique="KvsAll",
    num_epochs=100,          # overridden by --epochs at runtime
    batch_size=2048,         # larger batch for very large KGs
    lr=0.1,
    optim="Adam",
    random_seed=0,
    log_level="INFO",
)


# ── Experiment dataclass ───────────────────────────────────────────────────
@dataclass
class Experiment:
    label:         str
    dataset:       str
    model:         str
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
        return f"BIG__{self.dataset}__{self.model}__{sig}__d{self.embedding_dim}"

    @property
    def run_dir(self):
        return RUNS_DIR / self.run_id


def make_experiments(datasets: list) -> list:
    exps = []
    for ds in datasets:
        for (p, q, r) in SIGNATURES:
            n = p + q + r
            assert EMBEDDING_DIM % (1 << n) == 0, (
                f"FullDeCaL constraint: dim={EMBEDDING_DIM} not divisible by "
                f"2^{n}={1<<n} for Cl({p},{q},{r})"
            )
            blades = 1 << n
            re = EMBEDDING_DIM // blades
            # DeCaL — same Clifford space, 1+n component vectors
            exps.append(Experiment(
                label=f"DeCaL Cl({p},{q},{r})",
                dataset=ds, model="DeCaL",
                embedding_dim=EMBEDDING_DIM, p=p, q=q, r=r,
            ))
            # FullDeCaL-fixed — same Clifford space, all 2^n blades
            exps.append(Experiment(
                label=f"FullDeCaL-fixed Cl({p},{q},{r})",
                dataset=ds, model="FullDeCaL",
                embedding_dim=EMBEDDING_DIM, p=p, q=q, r=r, auto_signature=False,
            ))
        # FullDeCaL-auto — one run per dataset, discovers its own signature
        exps.append(Experiment(
            label="FullDeCaL-auto",
            dataset=ds, model="FullDeCaL",
            embedding_dim=EMBEDDING_DIM, auto_signature=True,
        ))
    return exps


# ── Run one experiment ─────────────────────────────────────────────────────
def run_one(
    exp: Experiment,
    num_epochs: int,
    use_test_for_stopping: bool,
    eval_every: int,
    es_patience: int,
    es_min_delta: float,
) -> Optional[dict]:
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

    if use_test_for_stopping:
        # Evaluate on the test split periodically and stop when MRR plateaus.
        # This uses the test set as a proxy validation signal.
        ns.eval_model           = "train_test"
        ns.eval_every_n_epochs  = eval_every
        ns.early_stopping       = True
        ns.early_stopping_patience   = es_patience
        ns.early_stopping_monitor    = "MRR"
        ns.early_stopping_min_delta  = es_min_delta
        logger.info(
            f"  Early stopping ON  (test-set MRR, patience={es_patience}, "
            f"eval every {eval_every} epochs)"
        )
    else:
        # No validation set → train for the full fixed epoch budget.
        # Evaluate on the test set only at the very end.
        ns.eval_model           = "train_test"
        ns.early_stopping       = False
        logger.info(f"  Fixed training: {num_epochs} epochs, evaluate at end.")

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
        dataset=exp.dataset,
        model=exp.model,
        signature=exp.signature,
        embedding_dim=exp.embedding_dim,
        label=exp.label,
        elapsed_s=round(elapsed, 1),
        inferred_signature=inferred_sig,
        use_test_for_stopping=use_test_for_stopping,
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

    cli.add_argument("--datasets",      nargs="+", choices=list(DATASETS),
                     default=list(DATASETS),
                     help="Datasets to run (default: all four).")
    cli.add_argument("--epochs",        type=int, default=100,
                     help="Training epochs (default: 100).")
    cli.add_argument("--dry_run",       action="store_true",
                     help="Print the plan and exit without training.")
    cli.add_argument("--skip_existing", action="store_true",
                     help="Skip run_ids already present in big_data_results.csv.")

    # Early stopping via test set
    stop = cli.add_argument_group(
        "test-set early stopping",
        "Only meaningful when there is no validation split. "
        "Uses the test set as a proxy — understand the implications."
    )
    stop.add_argument("--use_test_for_stopping", action="store_true",
                      help="Enable early stopping against the test-set MRR.")
    stop.add_argument("--eval_every",   type=int, default=10,
                      help="Evaluate every N epochs when stopping is on (default: 10).")
    stop.add_argument("--es_patience",  type=int, default=5,
                      help="Patience in evaluation rounds (default: 5).")
    stop.add_argument("--es_min_delta", type=float, default=1e-4,
                      help="Min MRR improvement to reset patience (default: 1e-4).")

    args = cli.parse_args()

    exps = make_experiments(args.datasets)

    done: set = set()
    if args.skip_existing and RESULTS_CSV.exists():
        done = set(pd.read_csv(RESULTS_CSV)["run_id"].tolist())

    logger.info("=" * 72)
    logger.info("DeCaL vs FullDeCaL on large KGs/DW datasets")
    logger.info(f"Embedding dim : {EMBEDDING_DIM}")
    logger.info(f"Signatures    :")
    for (p, q, r) in SIGNATURES:
        n = p + q + r
        blades = 1 << n
        re = EMBEDDING_DIM // blades
        logger.info(
            f"    Cl({p},{q},{r})  n={n}  {blades:4d} blades  "
            f"re={re:4d}  DeCaL comps={1+n}"
        )
    logger.info(f"Datasets      : {args.datasets}")
    logger.info(f"Epochs        : {args.epochs}")
    if args.use_test_for_stopping:
        logger.info(
            f"Stopping      : test-set MRR, patience={args.es_patience}, "
            f"eval every {args.eval_every} epochs, delta={args.es_min_delta}"
        )
    else:
        logger.info("Stopping      : none — fixed epoch budget")
    logger.info(f"Planned       : {len(exps)}  |  skip: {sum(1 for e in exps if e.run_id in done)}")
    logger.info("=" * 72)

    for i, e in enumerate(exps, 1):
        tag = "  [skip]" if e.run_id in done else ""
        logger.info(
            f"  {i:3d}. {e.dataset:12s}  sig={e.signature:12s}  {e.label}{tag}"
        )
    logger.info("=" * 72)

    if args.dry_run:
        logger.info("Dry run — exiting without training.")
        return

    total = len(exps)
    for i, exp in enumerate(exps, 1):
        if exp.run_id in done:
            logger.info(f"[{i}/{total}] skip {exp.run_id}")
            continue
        logger.info(f"\n[{i}/{total}] {exp.dataset}  {exp.label}  (dim={exp.embedding_dim})")

        row = run_one(
            exp,
            num_epochs=args.epochs,
            use_test_for_stopping=args.use_test_for_stopping,
            eval_every=args.eval_every,
            es_patience=args.es_patience,
            es_min_delta=args.es_min_delta,
        )
        if row is None:
            continue

        df_row = pd.DataFrame([row])
        df_row.to_csv(RESULTS_CSV,
                      mode="a", header=not RESULTS_CSV.exists(), index=False)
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
            logger.info(f"\nTest MRR summary:\n{summary.to_string(index=False)}")
    logger.info(f"\nResults saved → {RESULTS_CSV}")


if __name__ == "__main__":
    main()
