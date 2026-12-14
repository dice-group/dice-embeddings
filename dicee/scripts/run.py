import argparse
import json

from dicee.evaluation._filtering import TIE_POLICIES
from dicee.executer import ContinuousExecute, Execute
from dicee.models.base_model import OPTIMIZERS


def get_default_arguments(description=None):
    """ Extends lightning Trainer's arguments with ours """
    from dicee.models.ultra import PAIR_CHANNELS, RELATION_WEIGHTINGS

    parser = argparse.ArgumentParser(add_help=False)
    # Default Trainer param https://pytorch-lightning.readthedocs.io/en/stable/common/trainer.html#methods
    # Knowledge graph related arguments
    parser.add_argument("--dataset_dir", type=str, default=None,
                        help="The path of a folder containing train.txt, and/or valid.txt and/or test.txt"
                             ",e.g., KGs/UMLS")
    parser.add_argument("--sparql_endpoint", type=str, default=None,
                        help="An endpoint of a triple store, e.g. 'http://localhost:3030/mutagenesis/'. ")
    # TODO: Deprecate --path_single_kg
    # TODO: --dataset_dir either be a single KG file or a folder.
    parser.add_argument("--path_single_kg", type=str, default=None,#"/home/cdemir/Desktop/Softwares/dice-embeddings/dice.nt",
                        help="Path of a file corresponding to the input knowledge graph")
    # Saved files related arguments
    parser.add_argument("--path_to_store_single_run", type=str, default=None,#"DBpedia",
                        help="A single directory created that contains related data about embeddings.")
    parser.add_argument("--storage_path", type=str, default='Experiments',
                        help="A directory named with time of execution under --storage_path "
                             "that contains related data about embeddings.")
    parser.add_argument("--save_embeddings_as_csv", action="store_true",
                        help="A flag for saving embeddings in csv file.")
    parser.add_argument("--backend", type=str, default="pandas",
                        choices=["pandas", "polars", "rdflib"],
                        help='Backend for loading, preprocessing, indexing input knowledge graph.')
    parser.add_argument("--separator", type=str, default=r"\s+",
                        help='Pandas \\s+, t for \t polars works with the last two.')
    parser.add_argument("--reuse_existing_run_dir", action="store_true",
                        help="If set, reuse the existing path_to_store_single_run directory if it exists. "
                             "If not set, the directory will be deleted and recreated if it exists.")
    parser.add_argument("--ultra_checkpoint", default=None, help="ULTRA or ProofPFN checkpoint path")
    parser.add_argument("--ultra_dim", type=int, default=64)
    parser.add_argument("--ultra_num_layers", type=int, default=6)
    parser.add_argument("--ultra_query_batch_size", type=int, default=8)
    parser.add_argument("--ultra_relation_weighting", choices=RELATION_WEIGHTINGS,
                        help="Relation weighting defaults to binary for ULTRA. PCUltra requires normalized.")
    parser.add_argument("--ultra_pair_channels", choices=PAIR_CHANNELS,
                        help="ULTRA defaults to off. Both on and self require normalized weighting. PCUltra requires on.")
    parser.add_argument("--trix_checkpoint", default=None, help="Official TRIX entity/relation checkpoint path")
    parser.add_argument("--trix_dim", type=int, default=32)
    parser.add_argument("--trix_query_batch_size", type=int, default=8)
    parser.add_argument("--flock_checkpoint", default=None, help="Official Flock entity/relation checkpoint path")
    parser.add_argument("--flock_dim", type=int, default=64)
    parser.add_argument("--flock_walk_num", type=int, default=128)
    parser.add_argument("--flock_walk_len", type=int, default=128)
    parser.add_argument("--flock_refinements", type=int, default=6)
    parser.add_argument("--flock_num_layers", type=int, default=1)
    parser.add_argument("--flock_attention_heads", type=int, default=4)
    parser.add_argument("--flock_test_samples", type=int, default=1)
    parser.add_argument("--flock_query_batch_size", type=int, default=1)
    parser.add_argument("--flock_seed", type=int, default=None)
    parser.add_argument('--flock_prefetch_walks', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--flock_compact_state', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--flock_compile_sampler', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--flock_pack_walks', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kgicl_checkpoint", default=None, help="Official KG-ICL model_best.tar path")
    parser.add_argument("--kgicl_dim", type=int, default=32)
    parser.add_argument("--kgicl_attn_dim", type=int, default=5)
    parser.add_argument("--kgicl_num_layers", type=int, default=6)
    parser.add_argument("--kgicl_prompt_layers", type=int, default=3)
    parser.add_argument("--kgicl_prompt_hops", type=int, default=3)
    parser.add_argument("--kgicl_shots", type=int, default=5)
    parser.add_argument("--kgicl_prompt_open_nodes", type=int, default=50)
    parser.add_argument("--kgicl_prompt_seed", type=int, default=0)
    parser.add_argument("--kgicl_masked_distances", type=int, nargs="*", default=None,
                        help="Zero the scores of entities first reached at these hop distances (upstream's optional answer-distance mask)")
    parser.add_argument("--kgicl_query_batch_size", type=int, default=8)
    parser.add_argument('--graph_inference_backend', choices=['auto', 'torch', 'triton'], default='auto')
    parser.add_argument('--graph_relation_cache_mb', type=int, default=64)
    parser.add_argument('--graph_projection_cache_mb', type=int, default=64)
    parser.add_argument('--graph_inference_compile', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--grouped_negative_sampling", action="store_true")
    parser.add_argument("--strict_negative_sampling", action="store_true")
    parser.add_argument("--adversarial_temperature", type=float, default=None)
    # Model related arguments
    parser.add_argument("--model", type=str,
                        default="Keci",
                        choices=["ULTRA", "PCUltra", "TRIX", "TRIXRelation", "Flock", "FlockRelation", "KGICL", "ComplEx", "Keci", "KeciTransformer", "CKeci", "ConEx", "AConEx", "ConvQ", "AConvQ", "ConvO", "AConvO", "QMult",
                                 "OMult", "Shallom", "DistMult", "TransE", "MuRE", "TransH", "RotatE", "DualE",
                                 "BytE", "CoKE",
                                 "Pykeen_MuRE", "Pykeen_QuatE", "Pykeen_DistMult", "Pykeen_BoxE", "Pykeen_CP",
                                 "Pykeen_HolE", "Pykeen_ProjE", "Pykeen_RotatE",
                                 "Pykeen_TransE", "Pykeen_TransF", "Pykeen_TransH",
                                 "Pykeen_TransR", "Pykeen_TuckER", "Pykeen_ComplEx","LFMult", "DeCaL"],
                        help="Available knowledge graph embedding models. "
                             "To use other knowledge graph embedding models available in python, e.g.,"
                             "**Pykeen_BoxE** and add this into choices")
    parser.add_argument('--optim', type=str, default='Adam',
                        help='An optimizer. Defaults to Adam, matching dicee.config.Namespace.',
                        choices=list(OPTIMIZERS))
    parser.add_argument('--embedding_dim', type=int, default=32,
                        help='Number of dimensions for an embedding vector. ')
    parser.add_argument("--num_epochs", type=int, default=10, help='Number of epochs for training. ')
    parser.add_argument('--batch_size', type=int, default=1024,
                        help='Mini batch size. If None, automatic batch finder is applied')
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument('--callbacks', type=json.loads,
                        default={},
                        help='{"PPE":{ "last_percent_to_consider": 10}}'
                             '"Perturb": {"level": "out", "ratio": 0.2, "method": "RN", "scaler": 0.3}')
    parser.add_argument("--trainer", type=str, default='PL',
                        choices=['torchCPUTrainer', 'PL', 'torchDDP', 'torchFSDP', "TP"],
                        help='PL (pytorch lightning trainer), torchDDP (custom ddp), torchFSDP (row-wise sharded entity embeddings + FSDP dense params, multi-GPU), torchCPUTrainer (custom cpu only), TP (Model Parallelism)')
    parser.add_argument("--fsdp_trainer_kwargs", type=json.loads, default={},
                        help='JSON config for the torchFSDP trainer. '
                             'Example: {"precision": "float32", "fsdp_optim_device": "cpu"}. '
                             'precision: float32 (default) | bfloat16 | float16. '
                             'fsdp_optim_device: cpu (default, saves GPU RAM) | gpu (zero-cost Adam steps).')
    parser.add_argument('--scoring_technique', default="NegSample",
                        help="Training technique for knowledge graph embedding model",
                        choices=["AllvsAll", "KvsAll", "1vsAll", "NegSample", "FixedNegSample", "1vsSample", "KvsSample", "FSDP1vsSample"])
    parser.add_argument('--neg_ratio', type=int, default=2,
                        help='The number of negative triples generated per positive triple.')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='L2 penalty e.g.(0.00001)')
    parser.add_argument('--input_dropout_rate', type=float, default=0.0)
    parser.add_argument('--hidden_dropout_rate', type=float, default=0.0)
    parser.add_argument("--feature_map_dropout_rate", type=float, default=0.0)
    parser.add_argument("--normalization", type=str, default="None",
                        choices=["LayerNorm", "BatchNorm1d", None],
                        help="Normalization technique")
    parser.add_argument("--init_param", type=str, default="xavier_normal", choices=["xavier_normal", "None"],
                        help="Embedding initialisation. 'None' keeps PyTorch's N(0, 1) embedding init.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=0,
                        help="e.g. gradient_accumulation_steps=2 "
                             "implies that gradients are accumulated at every second mini-batch")
    parser.add_argument("--label_smoothing_rate", type=float, default=0.0, help='None for not using it.')
    parser.add_argument("--kernel_size", type=int, default=3,
                        help="Square kernel size for convolution based models.")
    parser.add_argument("--num_of_output_channels", type=int, default=2,
                        help="# of output channels in convolution")
    parser.add_argument("--num_core", type=int, default=0,
                        help='Number of cores to be used. 0 implies using single CPU')
    parser.add_argument("--random_seed", type=int, default=1,
                        help='Seed for all, see pl seed_everything().')
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
                        help='Logging verbosity. Dataset info, timing, and checkpoint messages are '
                             'logged at INFO; set to WARNING or higher to silence them.')
    parser.add_argument('--margin', type=float, default=4.0,
                        help='Margin used by margin-based scoring functions (e.g. TransE, TransH, RotatE), '
                             "and by torch.nn.MarginRankingLoss when scoring_technique='NegSampleMargin'.")
    parser.add_argument('--p', type=int, default=0,
                        help='P for Clifford Algebra')
    parser.add_argument('--q', type=int, default=1,
                        help='Q for Clifford Algebra')
    parser.add_argument('--pykeen_model_kwargs', type=json.loads, default={})
    parser.add_argument("--pl_trainer_kwargs",type=json.loads, default={},
        help='Additional PyTorch Lightning Trainer keyword arguments as JSON. '
             'Example: {"accelerator": "gpu", "strategy": "ddp", "precision": "16-mixed"}'
    )

    # Evaluation Related
    parser.add_argument('--num_folds_for_cv', type=int, default=0,
                        help='Number of folds in k-fold cross validation.'
                             'If >2 ,no evaluation scenario is applied implies no evaluation.')
    parser.add_argument("--eval_model", type=str, default="train_val_test",
                        choices=["None", "train", "train_val", "train_val_test", "test", "val_test", "val", "train_test"],
                        help='Evaluating link prediction performance on data splits. ')
    parser.add_argument("--eval_tie_policy", choices=TIE_POLICIES, default="sort",
                        help="Prediction ties: sort ordering, best rank (optimistic), "
                             "uniform random tied rank, or worst rank (pessimistic).")
    parser.add_argument("--eval_tie_seed", type=int, default=None,
                        help="Seed for independent random tie-breaking; defaults to random_seed.")
    parser.add_argument("--save_model_at_every_epoch", type=int, default=None,
                        help='At every X number of epochs model will be saved. If None, we save 4 times.')
    # Continual Learning
    parser.add_argument("--continual_learning", type=str, default=None,
                        help="The path of a folder containing a pretrained model and configurations")

    parser.add_argument("--sample_triples_ratio", type=float, default=None, help='Sample input data.')
    parser.add_argument("--read_only_few", type=int, default=None,
                        help='READ only first N triples. If 0, read all.')
    parser.add_argument("--add_noise_rate", type=float, default=0.0,
                        help='Add x % of noisy triples into training dataset.')
    # WIP

    parser.add_argument('--r', type=int, default=0,
                        help='R for Clifford Algebra')
    parser.add_argument('--block_size', type=int, default=8,
                        help='Block size for BytE')
    parser.add_argument("--byte_pair_encoding",
                        action="store_true",
                        help="Currently only avail. for KGE implemented within dice-embeddings.")
    parser.add_argument("--adaptive_swa",
                        action="store_true",
                        help="Adaptive stochastic weight averaging")
    parser.add_argument("--swa",
                        action="store_true",
                        help="Stochastic weight averaging")
    parser.add_argument("--swag",
                        action="store_true",
                        help="Stochastic weight averaging - Gaussian")
    parser.add_argument("--ema",
                        action="store_true",
                        help="Exponential Moving Average")
    parser.add_argument("--twa",
                        action="store_true",
                        help="Trainable Weight Averaging")
    parser.add_argument("--auto_batch_finding",
                        action="store_true",
                        help="Find a batch size fitting in GPU memory. Not supported with torchFSDP")
    parser.add_argument('--degree', type=int, default=0,
                        help='degree for polynomial embeddings')

    # Learning rate scheduling with configuration
    parser.add_argument("--adaptive_lr", type=json.loads, default={},
                        help='Enable adaptive learning rate scheduling with configuration. '
                             'Example: {"scheduler_name": "cca", "lr_min": 0.01, "num_cycles": 10, '
                             '"weighted_ensemble": true, "n_snapshots": 5}. '
                             'Available schedulers: cca, mmcclr, deferred_cca, deferred_mmcclr')
    parser.add_argument("--swa_start_epoch", type=int, default=None,
                        help='Epoch at which to start applying stochastic weight averaging.')
    parser.add_argument("--swa_c_epochs", type=int, default=1,
                        help='Number of epochs to average over for SWA, SWAG, EMA, TWA.')
    parser.add_argument('--eval_every_n_epochs', type=int, default=0,
                        help='Evaluate model every n epochs. If 0, no evaluation is applied.')
    parser.add_argument('--save_every_n_epochs', action='store_true',
                        help='Save model every n epochs. If True, save model at every epoch.')
    parser.add_argument('--eval_at_epochs',type=int,nargs='+', default=None,
        help="List of epoch numbers at which to evaluate the model (e.g., 1 5 10).")
    parser.add_argument("--n_epochs_eval_model", type=str, default="val_test",
                        choices=["None", "train", "train_val", "train_val_test", "val_test", "val", "train_test","test"],
                        help='Evaluating link prediction performance on data splits while performing periodic evaluation.')

    parser.add_argument('--loss_fn', type=str, default="BCELoss",
                        help='The loss function used in the model')

    parser.add_argument('--label_relaxation_alpha', type=float, default=0.1,
                        help='The alpha value for label relaxation')

    parser.add_argument("--amwa",
                    action="store_true",
                    help="Adaptive Momentum Weight Averaging")

    parser.add_argument("--amwa_start_epoch", type=int, default=0,
                        help="Epoch at which to start applying AMWA.")
    parser.add_argument("--amwa_c_epochs", type=int, default=1,
                        help="Number of epochs between AMWA updates.")
    parser.add_argument("--amwa_monitor", type=str, default="MRR",
                        help="Validation metric used by AMWA to compare BaseNet and StableNet.")

    parser.add_argument("--amwa_maximize", dest="amwa_maximize", action="store_true",
                        help="Treat larger values of --amwa_monitor as better.")
    parser.add_argument("--amwa_minimize", dest="amwa_maximize", action="store_false",
                        help="Treat smaller values of --amwa_monitor as better.")
    parser.set_defaults(amwa_maximize=True)

    parser.add_argument("--amwa_beta", type=float, default=None,
                        help="Fixed beta for AMWA. If omitted, beta_n is estimated adaptively.")
    parser.add_argument("--amwa_beta_window", type=int, default=10,
                        help="Number of recent delta values used to estimate beta_n.")
    parser.add_argument("--amwa_beta_init", type=float, default=1.0,
                        help="Initial beta before enough delta history exists.")
    parser.add_argument("--amwa_beta_floor", type=float, default=1e-8,
                        help="Numerical floor for beta_n.")

    args = parser.parse_args(description)
    if args.model == 'PCUltra':
        from dicee.models.pcultra import pcultra_options

        try:
            vars(args).update(pcultra_options(vars(args), explicit=True))
        except ValueError as error:
            parser.error(str(error))
    else:
        args.ultra_relation_weighting = args.ultra_relation_weighting or 'binary'
        args.ultra_pair_channels = args.ultra_pair_channels or 'off'
    return args

def main():

    args = get_default_arguments()
    if args.continual_learning:
        ContinuousExecute(args).continual_start()
    else:
        Execute(args).start()

if __name__ == '__main__':
    main()
