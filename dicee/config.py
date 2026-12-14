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

        self.ultra_checkpoint: Optional[str] = None
        self.ultra_dim: int = 64
        self.ultra_num_layers: int = 6
        self.ultra_query_batch_size: int = 8
        self.ultra_relation_weighting: str = 'binary'
        """ULTRA's relation-graph messages: 'binary' (official ULTRA) or 'normalized' (scaled by the normalized
        incidence count of their edge)."""

        self.ultra_pair_channels: str = 'off'
        """'on' adds two entity-pair edge types to ULTRA's relation graph (6-row relation tables); needs
        ultra_relation_weighting='normalized'."""

        self.trix_checkpoint: Optional[str] = None
        self.trix_dim: int = 32
        self.trix_query_batch_size: int = 8
        self.flock_checkpoint: Optional[str] = None
        self.flock_dim: int = 64
        self.flock_walk_num: int = 128
        self.flock_walk_len: int = 128
        self.flock_refinements: int = 6
        self.flock_num_layers: int = 1
        self.flock_attention_heads: int = 4
        self.flock_test_samples: int = 1
        self.flock_query_batch_size: int = 1
        self.flock_seed: Optional[int] = None
        self.flock_prefetch_walks: bool = True
        self.flock_compact_state: bool = True
        self.flock_compile_sampler: bool = True
        self.flock_pack_walks: bool = True
        self.kgicl_checkpoint: Optional[str] = None
        self.kgicl_dim: int = 32
        self.kgicl_attn_dim: int = 5
        self.kgicl_num_layers: int = 6
        self.kgicl_prompt_layers: int = 3
        self.kgicl_prompt_hops: int = 3
        self.kgicl_shots: int = 5
        self.kgicl_prompt_open_nodes: int = 50
        self.kgicl_prompt_seed: int = 0
        self.kgicl_masked_distances: Optional[list] = None
        self.kgicl_query_batch_size: int = 8
        self.graph_inference_backend: str = 'auto'
        self.graph_relation_cache_mb: int = 64
        self.graph_projection_cache_mb: int = 64
        self.graph_inference_compile: bool = False
        self.grouped_negative_sampling: bool = False
        """Sample a fixed-size group of negatives per positive (positive in column 0)
        via GroupedNegativeSamplingDataset instead of the flat NegSample layout.
        Requires scoring_technique='NegSample', entity prediction, no byte_pair_encoding."""

        self.strict_negative_sampling: bool = False
        """With grouped/adversarial sampling, exclude every known-true triple from the
        negative candidate pool instead of sampling entities uniformly at random."""

        self.adversarial_temperature: Optional[float] = None
        """Softmax temperature for self-adversarial weighting of negatives by their own
        score (dicee.models.sampled_loss.grouped_adversarial_bce); implies grouped
        sampling. 0 weights negatives uniformly; higher values weight high-scoring
        (harder) negatives more. None disables adversarial weighting."""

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

        self.init_param: Optional[str] = 'xavier_normal'
        """Embedding initialisation: 'xavier_normal' (default) or None/'None' for PyTorch's N(0, 1)."""
        """ xavier_normal or None"""

        self.gradient_accumulation_steps: int = 0
        """ Not tested e"""

        self.num_folds_for_cv: int = 0
        """ Number of folds for CV"""

        self.eval_model: str = "train_val_test"
        """ Evaluate trained model choices:["None", "train", "train_val", "train_val_test", "test"]"""

        self.eval_tie_policy: str = "sort"
        """Prediction ties: sort (legacy), optimistic, random, or pessimistic."""

        self.eval_tie_seed: Optional[int] = None
        """Independent random tie seed; None uses random_seed."""

        self.save_model_at_every_epoch: Optional[int] = None
        """ Not tested """

        self.label_smoothing_rate: float = 0.0
        """Smooths dataset targets toward a uniform distribution at construction time
        (dicee/dataset_classes/_label_based.py, _negative_sampling.py), independent of
        loss_fn. Also passed as smoothness_ratio to loss_fn="LS"/"CombinedLSandLR"/
        "AggregatedLSandLR" (see dicee/losses/custom_losses.py)."""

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

        self.margin: float = 4.0
        """Margin used by margin-based scoring functions (e.g. TransE, TransH, RotatE), and by
        torch.nn.MarginRankingLoss when scoring_technique='NegSampleMargin'"""

        self.p: int = 0
        "P parameter of Clifford Embeddings"

        self.q: int = 1
        "Q parameter of Clifford Embeddings"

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

        self.loss_fn: Optional[str] = None
        """Overrides the default entity/relation-prediction loss with one of the classes
        in dicee/losses/custom_losses.py: "LS", "LRLoss", "BCELoss", "WeightedBCELoss",
        "CombinedLSandLR", "AdaptiveLabelSmoothingLoss", "AdaptiveLabelRelaxationLoss",
        "ConfidenceBasedAdaptiveLabelRelaxationLoss", "CombinedAdaptiveLSandAdaptiveLR",
        "AggregatedLSandLR", "ACLS". None (default) keeps the framework's own
        BCEWithLogitsLoss/CrossEntropyLoss/MarginRankingLoss selection. See the
        docstring of each class for what it actually does and known caveats."""

        self.label_relaxation_alpha: float = 0.1
        """alpha for loss_fn="LRLoss"/"CombinedLSandLR"/"AggregatedLSandLR"
        (dicee.losses.custom_losses.LabelRelaxationLoss)."""

        self.amwa: bool = False
        """Adaptive Momentum Weight Averaging"""

        self.amwa_start_epoch: int = 0
        """Epoch at which to start applying AMWA."""

        self.amwa_c_epochs: int = 1
        """Number of epochs between AMWA updates."""

        self.amwa_monitor: str = "MRR"
        """Validation metric used by AMWA to compare BaseNet and StableNet."""

        self.amwa_maximize: bool = True
        """Whether larger values of amwa_monitor are better."""

        self.amwa_beta: Optional[float] = None
        """Fixed beta for AMWA. If None, use adaptive beta_n."""

        self.amwa_beta_window: int = 10
        """Number of recent delta values used to estimate beta_n."""

        self.amwa_beta_init: float = 1.0
        """Initial beta used before enough delta history exists."""

        self.amwa_beta_floor: float = 1e-8
        """Numerical floor for beta_n."""


    def __iter__(self):
        # Iterate
        for k, v in self.__dict__.items():
            yield k, v
