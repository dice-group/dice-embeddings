"""Configuration module for DICE embeddings.

Provides the Namespace class with default configuration values
for training knowledge graph embedding models.
"""
import argparse
from typing import Optional


class Namespace(argparse.Namespace):
    """Extended Namespace with default KGE training configuration.

    Provides sensible defaults for all training parameters while
    allowing easy customization through command-line arguments
    or direct assignment.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dataset_dir: Optional[str] = None
        "The path of a folder containing train.txt, and/or valid.txt and/or test.txt"

        self.save_embeddings_as_csv: bool = False
        "Embeddings of entities and relations are stored into CSV files to facilitate easy usage."

        self.storage_path: str = "Experiments"
        "A directory named with time of execution under --storage_path that contains related data about embeddings."

        self.path_to_store_single_run: Optional[str] = None
        "A single directory created that contains related data about embeddings."

        self.path_single_kg = None
        "Path of a file corresponding to the input knowledge graph"

        self.sparql_endpoint = None
        "An endpoint of a triple store."

        self.model: str = "Keci"
        "KGE model"

        self.optim: str = 'Adam'
        "Optimizer"

        self.embedding_dim: int = 64
        "Size of continuous vector representation of an entity/relation"

        self.num_epochs: int = 150
        "Number of pass over the training data"

        self.batch_size: int = 1024
        "Mini-batch size if it is None, an automatic batch finder technique applied"

        self.lr: float = 0.1
        """Learning rate"""

        self.add_noise_rate: Optional[float] = None
        "The ratio of added random triples into training dataset"

        self.gpus = None
        """Number GPUs to be used during training"""

        self.callbacks = dict()
        """Callbacks, e.g., {"PPE":{ "last_percent_to_consider": 10}}"""

        self.backend: str = "pandas"
        """Backend to read, process, and index input knowledge graph. pandas, polars and rdflib available"""

        self.separator: str = r"\s+"
        """separator for extracting head, relation and tail from a triple"""

        self.trainer: str = 'torchCPUTrainer'
        """Trainer for knowledge graph embedding model. Options: 'torchCPUTrainer' (CPU/single GPU), 'PL' (PyTorch Lightning multi-GPU), 'torchDDP' (native DDP), 'TP' (Tensor Parallelism - implements 'Multiple Run Ensemble Learning with Low-Dimensional Knowledge Graph Embeddings')"""

        self.scoring_technique: str = 'KvsAll'
        """Scoring technique for knowledge graph embedding models"""

        self.neg_ratio: int = 0
        """Negative ratio for a true triple in NegSample training_technique"""

        self.weight_decay: float = 0.0
        """Weight decay for all trainable params"""

        self.normalization: str = "None"
        """ LayerNorm, BatchNorm1d, or None """

        self.init_param: Optional[str] = None
        """ xavier_normal or None"""

        self.gradient_accumulation_steps: int = 0
        """ Not tested e"""

        self.num_folds_for_cv: int = 0
        """ Number of folds for CV"""

        self.eval_model: str = "train_val_test"
        """ Evaluate trained model choices:["None", "train", "train_val", "train_val_test", "test"]"""

        self.save_model_at_every_epoch: Optional[int] = None
        """ Not tested """

        self.label_smoothing_rate: float = 0.0

        self.num_core: int = 0
        """Number of CPUs to be used in the mini-batch loading process"""

        self.random_seed: int = 0
        "Random Seed"

        self.log_level: str = "INFO"
        """Logging verbosity: DEBUG, INFO, WARNING, ERROR, or CRITICAL. Dataset info, timing, and
        checkpoint messages are logged at INFO; set to WARNING or higher to silence them."""

        self.sample_triples_ratio: Optional[float] = None
        """Read some triples that are uniformly at random sampled. Ratio being between 0 and 1"""

        self.read_only_few: Optional[int] = None
        """Read only first few triples """

        self.pykeen_model_kwargs = dict()
        """Additional keyword arguments for pykeen models"""

        self.pl_trainer_kwargs = dict()
        """Additional keyword arguments for the PyTorch Lightning Trainer"""

        # Below attributes can be given as model_kwargs argument

        self.kernel_size: int = 3
        """Size of a square kernel in a convolution operation"""

        self.num_of_output_channels: int = 32
        """Number of slices in the generated feature map by convolution."""

        self.p: int = 0
        "P parameter of Clifford Embeddings"

        self.q: int = 1
        "Q parameter of Clifford Embeddings"

        self.auto_signature: bool = False
        """FullDeCaL auto-mode: learn the Clifford signature η end-to-end.
        When True, --p / --q / --r are ignored. n is derived automatically
        from embedding_dim as floor(log2(embedding_dim) / 2), giving a
        balanced split between number of blades (d=2^n) and per-blade width.
        The model discovers which Cl_{p,q,r} best fits the dataset."""

        self.input_dropout_rate: float = 0.0
        """Dropout rate on embeddings of input triples"""

        self.hidden_dropout_rate: float = 0.0
        """Dropout rate on hidden representations of  input triples"""

        self.feature_map_dropout_rate: float = 0.0
        """Dropout rate on a feature map generated by a convolution operation"""

        self.byte_pair_encoding: bool = False
        "WIP: Byte pair encoding"

        self.adaptive_swa: bool = False
        "Adaptive stochastic weight averaging"

        self.swa: bool = False
        "Stochastic weight averaging"

        self.swag: bool = False
        """Stochastic weight averaging - Gaussian"""

        self.ema: bool = False
        """Exponential Moving Average"""

        self.twa: bool = False
        """Trainable weight averaging"""

        self.block_size: Optional[int] = None
        "block size of LLM"

        self.continual_learning: Optional[str] = None
        "Path of a pretrained model size of LLM"

        self.auto_batch_finding: bool = False
        "A flag for using auto batch finding"

        self.eval_every_n_epochs: int = 0
        """Evaluate model every n epochs. If 0, no evaluation is applied."""

        self.save_every_n_epochs: bool = False
        """Save model every n epochs. If True, save model at every epoch."""

        self.eval_at_epochs: Optional[list] = None
        """List of epoch numbers at which to evaluate the model (e.g., 1 5 10)."""

        self.n_epochs_eval_model: str = "val_test"
        """Evaluating link prediction performance on data splits while performing periodic evaluation."""

        self.adaptive_lr = dict()
        """Adaptive learning rate parameters, e.g., '{"scheduler_name": "cca"}'"""

        self.swa_start_epoch: Optional[int] = None
        """Epoch at which to start applying stochastic weight averaging."""

        self.swa_c_epochs: int = 1
        """Number of epochs to average over for SWA, SWAG, EMA, TWA."""

        self.early_stopping: bool = False
        """Enable early stopping.  Requires ``eval_every_n_epochs > 0`` so that a
        validation metric is computed periodically.  Training stops when
        ``early_stopping_monitor`` has not improved by more than
        ``early_stopping_min_delta`` for ``early_stopping_patience``
        consecutive evaluation checks."""

        self.early_stopping_patience: int = 10
        """Number of evaluation checks with no improvement before training is
        stopped.  One check corresponds to one epoch where PeriodicEvalCallback
        ran (i.e. every ``eval_every_n_epochs`` epochs)."""

        self.early_stopping_monitor: str = 'MRR'
        """Metric to monitor for early stopping.  Must be a key inside the 'Val'
        split of the evaluation report, e.g. 'MRR', 'H@1', 'H@3', 'H@10'."""

        self.early_stopping_min_delta: float = 1e-4
        """Minimum absolute improvement in ``early_stopping_monitor`` required to
        reset the patience counter."""

        self.early_stopping_restore_best_weights: bool = True
        """If True (default), the model weights are restored to those from the
        epoch with the best monitored metric when training ends.  Set to False
        to keep the weights from the final epoch instead."""


    def __iter__(self):
        # Iterate
        for k, v in self.__dict__.items():
            yield k, v
