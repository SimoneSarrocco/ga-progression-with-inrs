import os
from datetime import datetime
import yaml
import argparse
import wandb as wd
from torch.utils.tensorboard import SummaryWriter
from build_model import ModelBuilder
from data_loading.dataset import validate_splits
from utils import reconstruction_modalities, validate_modality_config
from download_lakefs_data import download_dataset
from omega_tb_audit import register_tb_compare_link
from omega_tb_audit import DualTBWandbWriter, init_wandb_if_enabled
os.environ["WANDB__SERVICE_WAIT"] = "500"

# Repo root (this file's directory), so default config paths resolve regardless of the CWD.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CONFIG_DATA = os.path.join(_REPO_ROOT, 'configs', 'config_data.yaml')


def _yaml_safe(obj):
    """Recursively coerce a config tree to plain YAML-dumpable types, so a live object anywhere in it
    (a writer handle, a numpy scalar) degrades to its repr instead of failing the whole dump."""
    if isinstance(obj, dict):
        return {str(k): _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yaml_safe(v) for v in obj]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, 'item') and getattr(obj, 'size', None) == 1:   # 0-d numpy/torch scalar
        try:
            return obj.item()
        except Exception:
            pass
    return repr(obj)


def initial_setup(cmd_args=None):
    """
    1. Loads --config_model (default configs/config_model.yaml) and selects the dataset section in it.
    CLI --config_data overrides args_model['config_data'], fallback 'faf_ga';
    2. Resolves args['dataset']['subject_ids'] from YAML path into {train, val, test} dict and applies CLI overrides
    via ovveride_args.
    3. Runs pre-flight guards validate_modality_config(args) and validate_splits(args)
    aborting immediately on any split overlap or mismatch against expected_split*.yaml.
    4. Runs 16-worker LakeFS pre-fetch download_dataset(config_data, ..., num_workers=16) inside try/except.
    5. Creates timestamped run directory <output_dir>/<config_data><YYYYMMDD_HHMMSS><SLURM_JOB_ID[-3:].
    """
    config_model_path = (cmd_args or {}).get('config_model') or \
        os.path.join(_REPO_ROOT, 'configs', 'config_model.yaml')
    print(f"Loading model config from: {config_model_path}")
    with open(config_model_path, 'r') as stream:
        args_model = yaml.safe_load(stream)
    with open(_DEFAULT_CONFIG_DATA, 'r') as stream:
        config_data = (cmd_args or {}).get('config_data') or args_model.get('config_data', 'faf_ga')
        args_data = {'dataset': yaml.safe_load(stream)[config_data]}
    args = {**args_data, **args_model}
    with open(args['dataset']['subject_ids'], 'r') as stream:
        args['dataset']['subject_ids'] = yaml.safe_load(stream)[args['dataset']['dataset_name']]['subject_ids']
    if cmd_args is not None:
        args = override_args(args, cmd_args)

    validate_modality_config(args)
    # Guarantee train/val/test are disjoint + leakage-free BEFORE any training starts.
    validate_splits(args)

    print(f"\n--- Initiating Multi-threaded LakeFS Pre-fetch for {config_data} ---")
    try:
        download_dataset(config_data, config_path=_DEFAULT_CONFIG_DATA, num_workers=16)
    except Exception as e:
        print(f"Pre-fetch encountered an issue (will fallback to sequential): {e}")
    print("----------------------------------------------------------------\n")

    job_id = os.getenv("SLURM_JOB_ID", "loc")[-3:]
    time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dsetup = args['config_data']

    run_name =f"{dsetup}_{time_stamp}_{job_id}"
    args['output_dir'] = f"{args['output_dir']}/{run_name}"
    os.makedirs(args['output_dir'], exist_ok=True)
    print(f"Output directory: {args['output_dir']}")

    # Save the config files as given, plus the RESOLVED config: args_data/args_model are the files as
    # read from disk, so any --flag override (--seed, --inr_decoder__hidden_size, ...) is absent from
    # them. config_resolved.yaml is what the run actually used, and is the one to reproduce from.
    with open(os.path.join(args['output_dir'], 'config_data.yaml'), 'w') as f:
        yaml.dump(args_data, f)
    with open(os.path.join(args['output_dir'], 'config_model.yaml'), 'w') as f:
        yaml.dump(args_model, f)
    with open(os.path.join(args['output_dir'], 'config_resolved.yaml'), 'w') as f:
        yaml.dump(_yaml_safe(args), f, default_flow_style=False)
    print(f"Saved config files to {args['output_dir']}")

    expected_sr_mods = len(reconstruction_modalities(args))
    if sum(args['inr_decoder']['out_dim'][:-1]) != expected_sr_mods:
        print(f"WARNING: The number of output dimensions ({args['inr_decoder']['out_dim'][0]}) " 
              f"might not match the number of intensity modalities ({expected_sr_mods}).")
    # if args['logging']: # init weights and biases if logging is True
    #    wd.init(config=args, project=args['project_name'],
    #                            entity=args['wandb_entity'], name=run_name)
    
    # Initialise TensorBoard writer (and register clean symlink in runs/tb_compare)
    # tb_log_dir = os.path.join(args['output_dir'], 'tb_logs')
    # args['tb_writer'] = SummaryWriter(log_dir=tb_log_dir)
    # tb_label = (cmd_args or {}).get('run_name') or run_name
    # register_tb_compare_link(tb_log_dir, tb_label, args=args,
    #                         compare_dir=(cmd_args or {}).get('tb_compare_dir'))
    # print(f"TensorBoard log directory: {tb_log_dir}")
    tb_log_dir = os.path.join(args['output_dir'], 'tb_logs')
    tb_label = (cmd_args or {}).get('run_name') or run_name
    wb_on = init_wandb_if_enabled(args, run_label=tb_label, config_dict=_yaml_safe(args))
    args['tb_writer'] = DualTBWandbWriter(SummaryWriter(log_dir=tb_log_dir), wandb_enabled=wb_on)
    register_tb_compare_link(tb_log_dir, tb_label, args=args,
                             compare_dir=(cmd_args or {}).get('tb_compare_dir'))

    return args


def override_args(config_args, cmd_args):
    """
    Applies non-None CLI flags into nested config dicts by splitting double-underscore keys
    (inr_decored__hidden_size --> config_args['inr_decoder']['hidden_size']).
    """
    for key, value in cmd_args.items():
        if value is None:
            continue
        parts = key.split("__")
        if len(parts) == 1:
            config_args[key] = value
        else:
            node = config_args
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = value
    return config_args


def parse_cmd_args():
    parser = argparse.ArgumentParser(description="GAP-INR training entry point")
    parser.add_argument("--config_data", type=str, default=None,
                        help="Override the dataset section in config_data.yaml. If omitted, the "
                             "config_data field inside the --config_model file is used.")
    parser.add_argument("--config_model", type=str, help="Path to a config_model YAML (default: configs/config_model.yaml)")
    parser.add_argument("--output_dir", type=str, default=None, help="Override base output directory")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Clean run label registered in runs/tb_compare/<run_name> for TensorBoard comparison")
    parser.add_argument("--tb_compare_dir", type=str, default=None,
                        help="Override directory for unified TensorBoard run symlinks (default: ./runs/tb_compare)")
    parser.add_argument("--seed", type=int, help="Seed")
    parser.add_argument("--inr_decoder__out_dim", type=int, nargs='+', help="Number of output dimensions [#modalities, #classes of segmentation]")
    parser.add_argument("--inr_decoder__tf_dim", type=int, help="Degrees of freedom for the transformation")
    parser.add_argument("--inr_decoder__cnn_kernel_size", type=int, help="Kernel size for the CNN for spatial modulation")
    parser.add_argument("--inr_decoder__latent_dim", type=int, nargs='+', help="Latent dimension [c,x,y,z]")
    parser.add_argument("--inr_decoder__hidden_size", type=int, help="Hidden size of the sr network")
    parser.add_argument("--inr_decoder__num_hidden_layers", type=int, help="Number of hidden layers of the sr network")
    parser.add_argument("--inr_decoder__modulated_layers", type=int, nargs='+', help="Modulated layers")
    parser.add_argument("--model_gen__cond_scale", type=float, help="Scale of the condition vector")
    parser.add_argument("--n_subjects__train", type=int, help="Number of subjects to use for training")
    parser.add_argument("--n_subjects__val", type=int, help="Number of subjects to use for validation")
    parser.add_argument("--overfit", action="store_true", default=None,
                        help="Use the same subjects for training and validation")
    parser.add_argument("--overfit_subject_id", type=str, help="Specific subject ID to overfit on")
    parser.add_argument("--overfit_eye_laterality", type=str, help="Specific eye laterality (OD or OS) to overfit on")
    parser.add_argument("--wandb", "--logging", dest="logging", action="store_true", default=None,
                        help="Enable Weights & Biases logging alongside TensorBoard")
    args = parser.parse_args()
    cmd_args = {k: v for k, v in vars(args).items() if v is not None}
    return cmd_args


def main():
    cmd_args = parse_cmd_args()
    args = initial_setup(cmd_args)
    print(args['inr_decoder'])
    model_builder = ModelBuilder(args)
    
    # Close TensorBoard writer
    if 'tb_writer' in args and args['tb_writer'] is not None:
        args['tb_writer'].close()


if __name__ == "__main__":
    main()
