import os
import argparse
import yaml
import torch
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

# Import ModelBuilder
from build_model import ModelBuilder
from data_loading.dataset import validate_splits
from utils import reconstruction_modalities, segmentation_modality, validate_modality_config
from omega_tb_audit import (
    register_tb_compare_link,
    resolve_best_checkpoint_from_dir,
    backfill_val_history_to_tb,
    init_wandb_if_enabled,
    DualTBWandbWriter,
)

def parse_args():
    parser = argparse.ArgumentParser(description="GAP-INR Standalone Validation & Evaluation Script")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to a checkpoint .pth file, OR a run directory (with --select_by).")
    parser.add_argument("--select_by", type=str, default="loss", choices=["dice", "loss"],
                        help="If --checkpoint is a run DIR, pick checkpoint_best_loss.pth (loss, default) "
                             "or checkpoint_best.pth (dice). Ignored when --checkpoint is a file.")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Clean run label registered in runs/tb_compare/<run_name> for TensorBoard comparison.")
    parser.add_argument("--tb_compare_dir", type=str, default=None,
                        help="Unified directory for TensorBoard comparison symlinks (default: ./runs/tb_compare).")
    
    # Overrides for validation strategy
    parser.add_argument("--holdout_strategy", type=str, choices=["last", "specific", "leave_one_out", "none"],
                        help="Override validation holdout strategy")
    parser.add_argument("--holdout_visit", type=int,
                        help="Override validation holdout visit (1-indexed chronological position)")
    parser.add_argument("--independent_visits", type=str, choices=["true", "false"],
                        help="Override whether to treat each visit independently")
    parser.add_argument("--support_k", type=int,
                        help="Clinical forecast on the TEST set: fit the latent on the first K "
                             "chronological visits per eye and score ALL later visits (e.g. "
                             "--support_k 1 = fit on baseline, predict visits 2..N). Activates test().")
    parser.add_argument("--pairwise", action="store_true",
                        help="Per-PAIR forecast on the TEST set, matching ImageFlowNet's pairwise "
                             "eval EXACTLY: for every visit pair (a<b) per eye, fit a fresh latent on "
                             "ONLY the older visit a and predict the newer visit b. Scores interp/extrap "
                             "(b is/ isn't the eye's last visit) + minor/major GA growth, into "
                             "leave_one_out_summary_pairwise.csv. Activates test(); overrides --support_k.")
    parser.add_argument("--skip_val", action="store_true",
                        help="Skip the validation routine and only run the test evaluation "
                             "(useful with --support_k to get just the forecast numbers).")
    parser.add_argument("--test", choices=["on", "off"], default=None,
                        help="Force the final TEST-set evaluation on/off, overriding the checkpoint's "
                             "config. 'on' runs test() (LOO interp+extrap on the held-out test eyes) "
                             "inside __init__; 'off' skips it. Default: use the checkpoint's test.activate.")
    
    # Overrides for optimisation parameters
    parser.add_argument("--epochs_val", type=int, help="Override the number of validation optimisation epochs")
    parser.add_argument("--patience_val", type=int, default=None,
                        help="Override val_early_stopping.patience during TTO (e.g. 15)")
    parser.add_argument("--lr_latent", type=float, help="Override validation learning rate for latents")
    parser.add_argument("--val_latent_init", type=str, choices=["random", "nearest_train", "population_mean"],
                        help="Override the validation latent initialisation strategy")
    parser.add_argument("--tto_reconstruction_modalities", nargs='+', default=None,
                        help="Observed-visit reconstruction channels used to fit val/test latents, e.g. "
                             "'faf_path' for FAF+GA TTO or 'faf_path slo_path' for FAF+SLO+GA TTO. "
                             "GA supervision remains controlled by optimizer.seg_loss_val.")
    parser.add_argument("--per_eye_tto", type=str, choices=["true", "false"], default=None,
                        help="Enable ('true', default) or disable ('false') dynamic per-eye TTO early stopping.")
    parser.add_argument("--seg_loss_val", type=str, choices=["true", "false"], default=None,
                        help="Override optimizer.seg_loss_val (true = supervised context masks; false = label-free TTO).")
    
    # Resolution / sampling-grid override (INR is resolution-agnostic -> eval at any grid, no retrain)
    parser.add_argument("--config_data", type=str, default=None,
                        help="Evaluate at a different dataset SECTION from configs/config_data.yaml "
                             "(swaps the INR sampling grid/resolution without retraining), e.g. "
                             "faf_ga_twovar_wktemporal_256 (extrap, IFN-matched) or _620 (interp).")

    # Output path
    parser.add_argument("--wandb", "--logging", dest="logging", action="store_true", default=None,
                        help="Enable Weights & Biases logging alongside TensorBoard")
    parser.add_argument("--output_dir", type=str, help="Override output directory for logging and figures")
    parser.add_argument("--test_latents", type=str, default=None,
                        help="Path to a frozen test-latents file (.pt) for REPRODUCIBLE evaluation. If it "
                             "exists, the per-round optimised latents are RELOADED and the (non-deterministic) "
                             "test-time optimisation is skipped -> identical numbers every run. If it does NOT "
                             "exist, the TTO runs once and SAVES the latents to this path. Default "
                             "<output_dir>/test_latents.pt; pass 'off' to disable.")
    
    # Device
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], help="Override computation device")
    
    return parser.parse_args()

def main():
    args_cmd = parse_args()

    # Resolve a run DIR + --select_by to the matching best checkpoint (dice vs combined loss).
    # The .pth may sit directly in the given dir OR nested in the training run's timestamped
    # subdir (e.g. <run>/faf_ga_twovar_wktemporal_512_<ts>_loc/checkpoint_best.pth), so fall back
    # to a recursive search (shallowest match wins) when it is not at the top level.
    if os.path.isdir(args_cmd.checkpoint) and args_cmd.select_by:
        args_cmd.checkpoint = resolve_best_checkpoint_from_dir(
            args_cmd.checkpoint, select_by=args_cmd.select_by
        )
        print(f"[select_by={args_cmd.select_by}] -> {args_cmd.checkpoint}")

    if not os.path.exists(args_cmd.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at: {args_cmd.checkpoint}")

    print(f"Loading checkpoint from: {args_cmd.checkpoint}")
    chkp = torch.load(args_cmd.checkpoint, map_location="cpu", weights_only=False)
    
    # Extract the configuration args from the checkpoint
    args = chkp["args"]

    # (a) Resolution override FIRST (before other dataset overrides): swap the whole dataset section
    # to a different config_data.yaml entry, exactly like run.py --config_data. Lets a 512-trained INR
    # be evaluated at 256 (extrapolation, matching the IFN 256 run) or 620 (interpolation) with no
    # retraining. Splits are identical across the _256/_512/_620 sections, so no leakage.
    if args_cmd.config_data is not None:
        _cd_yaml = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "config_data.yaml")
        with open(_cd_yaml) as _f:
            _sections = yaml.safe_load(_f)
        if args_cmd.config_data not in _sections:
            raise SystemExit(f"--config_data {args_cmd.config_data!r} not in {_cd_yaml} "
                             f"(have: {sorted(_sections)})")
        args["dataset"] = _sections[args_cmd.config_data]
        args["config_data"] = args_cmd.config_data
        # Resolve subject_ids from its YAML path into a dict, exactly like run.py does at load time.
        # The raw config_data section stores subject_ids as a PATH string; validate_splits (and the
        # loader) expect the resolved {train/val/test: [...]} dict. Without this, sids stays a str
        # and validate_splits crashes at `sids.get(...)`.
        _sids = args["dataset"].get("subject_ids")
        if isinstance(_sids, str):
            with open(_sids) as _sf:
                args["dataset"]["subject_ids"] = yaml.safe_load(_sf)[args["dataset"]["dataset_name"]]["subject_ids"]
        expected_recon = reconstruction_modalities(chkp['args'])
        resolved_recon = reconstruction_modalities(args)
        if resolved_recon != expected_recon:
            raise ValueError(f"Incompatible --config_data modality channels: checkpoint expects "
                             f"{expected_recon}, override provides {resolved_recon}")
        print(f"Overriding config_data -> {args_cmd.config_data} (dataset section swapped; "
              f"INR evaluated at this sampling grid)")

    # Apply CLI overrides if provided
    if args_cmd.holdout_strategy is not None:
        args["validation"]["holdout_strategy"] = args_cmd.holdout_strategy
        print(f"Overriding holdout_strategy -> {args_cmd.holdout_strategy}")
        
    if args_cmd.holdout_visit is not None:
        args["validation"]["holdout_visit"] = args_cmd.holdout_visit
        print(f"Overriding holdout_visit -> {args_cmd.holdout_visit}")
        
    if args_cmd.independent_visits is not None:
        val_val = args_cmd.independent_visits.lower() == "true"
        args["dataset"]["independent_visits"] = val_val
        print(f"Overriding independent_visits -> {val_val}")

    if args_cmd.support_k is not None:
        args.setdefault("test", {})
        args["test"]["support_k"] = args_cmd.support_k
        args["test"]["activate"] = True
        print(f"Overriding test.support_k -> {args_cmd.support_k} (test() will run the "
              f"first-{args_cmd.support_k}-visit forecast on the test set)")

    if args_cmd.pairwise:
        args.setdefault("test", {})
        args["test"]["pairwise"] = True
        args["test"]["activate"] = True
        print("Overriding test.pairwise -> True (test() will run the per-pair forecast on the "
              "test set, matching ImageFlowNet's pairwise eval)")

    if args_cmd.test is not None:
        args.setdefault("test", {})
        args["test"]["activate"] = (args_cmd.test == "on")
        print(f"Overriding test.activate -> {args['test']['activate']}")
        
    if args_cmd.epochs_val is not None:
        args["epochs"]["val"] = args_cmd.epochs_val
        print(f"Overriding epochs.val -> {args_cmd.epochs_val}")
        
    if args_cmd.lr_latent is not None:
        args["optimizer"]["lr_latent"] = args_cmd.lr_latent
        print(f"Overriding optimizer.lr_latent -> {args_cmd.lr_latent}")
        
    if args_cmd.val_latent_init is not None:
        args["optimizer"]["val_latent_init"] = args_cmd.val_latent_init
        print(f"Overriding optimizer.val_latent_init -> {args_cmd.val_latent_init}")

    if args_cmd.tto_reconstruction_modalities is not None:
        args["optimizer"]["tto_reconstruction_modalities"] = args_cmd.tto_reconstruction_modalities
        print(f"Overriding TTO reconstruction modalities -> {args_cmd.tto_reconstruction_modalities}")

    # Default old checkpoints into clean TensorBoard mode + Original Paper TTO unless overridden
    args.setdefault("tensorboard", {"clean_mode": True, "compare_dir": "./runs/tb_compare"})
    es_cfg = args["optimizer"].setdefault("val_early_stopping", {"activate": True, "patience": 10})
    es_cfg.setdefault("per_eye", False)
    es_cfg.setdefault("visit_level_val", False)
    es_cfg.setdefault("nested_refit", False)
    es_cfg.setdefault("holdout_pixel_frac", 0.10)
    es_cfg.setdefault("min_delta", 0.0)
    if args_cmd.patience_val is not None:
        es_cfg["patience"] = int(args_cmd.patience_val)
        print(f"Overriding val_early_stopping.patience -> {es_cfg['patience']}")

    if args_cmd.per_eye_tto is not None:
        es_cfg["per_eye"] = (args_cmd.per_eye_tto.lower() == "true")
        print(f"Overriding val_early_stopping.per_eye -> {es_cfg['per_eye']}")

    if args_cmd.seg_loss_val is not None:
        args["optimizer"]["seg_loss_val"] = (args_cmd.seg_loss_val.lower() == "true")
        print(f"Overriding optimizer.seg_loss_val -> {args['optimizer']['seg_loss_val']}")

    if args.get("validation") is not None and args_cmd.select_by:
        args["validation"]["selection_metric"] = args_cmd.select_by

    if args_cmd.device is not None:
        args["device"] = args_cmd.device
    else:
        args["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device set to: {args['device']}")

    validate_modality_config(args)
    # Split-integrity + checkpoint-vs-split LEAKAGE guard. validate_splits raises if the
    # current config's train/val/test overlap. The latent-bank check catches the dangerous case
    # where the checkpoint was TRAINED on a different split than we now evaluate on: for a per-eye
    # latent model the bank size == #train eyes, so a mismatch means the test set we're about to
    # score may include eyes the checkpoint trained on (leakage).
    sets = validate_splits(args)
    lat = chkp.get("latents")
    indep = args.get("dataset", {}).get("independent_visits", False)
    aug_cfg = args.get("data_augmentation") or {}
    virt_aug = bool(aug_cfg.get("activate", False) and aug_cfg.get("mode") == "virtual_eyes")
    if lat is not None and not indep and not virt_aug and len(sets.get("train", [])) and lat.shape[0] != len(sets["train"]):
        print("\n" + "*" * 78)
        print(f"*** LEAKAGE WARNING: checkpoint has {lat.shape[0]} per-eye latents, but the current "
              f"config\n*** resolves {len(sets['train'])} TRAIN eyes. This checkpoint was trained on a "
              f"DIFFERENT split,\n*** so test-set metrics may be INVALID (test eyes seen in training). "
              f"Re-train on the\n*** current split before reporting test numbers.")
        print("*" * 78 + "\n")

    # Setup directories
    chkp_dir = os.path.dirname(args_cmd.checkpoint)
    chkp_epoch = chkp["epoch"]
    
    if args_cmd.output_dir is not None:
        args["output_dir"] = args_cmd.output_dir
    else:
        time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        strategy = args["validation"]["holdout_strategy"]
        eval_dirname = f"evaluation_ep{chkp_epoch}_{strategy}_joint_{time_stamp}"
        args["output_dir"] = os.path.join(chkp_dir, eval_dirname)
        
    os.makedirs(args["output_dir"], exist_ok=True)
    print(f"Output directory for evaluation results: {args['output_dir']}")

    # Frozen test-latents for REPRODUCIBLE evaluation: default <output_dir>/test_latents.pt.
    # exists -> load & skip TTO (deterministic); missing -> run TTO once & save. 'off' disables.
    if args_cmd.test_latents == "off":
        args["test_latents_mode"] = None
    else:
        _lat_path = args_cmd.test_latents or os.path.join(args["output_dir"], "test_latents.pt")
        args["test_latents_path"] = _lat_path
        args["test_latents_mode"] = "load" if os.path.exists(_lat_path) else "save"
        print(f"[reproducibility] test latents: {args['test_latents_mode'].upper()} <- {_lat_path}")

    # Save the modified config file for reproducibility
    eval_config_path = os.path.join(args["output_dir"], "config_evaluation.yaml")
    with open(eval_config_path, "w") as f:
        # We need to temporarily remove tb_writer if it exists because SummaryWriter is not serializable as YAML
        tb_writer_tmp = args.pop("tb_writer", None)
        yaml.dump(args, f)
        if tb_writer_tmp is not None:
            args["tb_writer"] = tb_writer_tmp
    print(f"Saved evaluation configuration to {eval_config_path}")
    
    # Setup TensorBoard SummaryWriter + clean run link in runs/tb_compare
    if args_cmd.logging:
        args["logging"] = True
    tb_log_dir = os.path.join(args["output_dir"], "tb_logs")
    default_label = f"{os.path.basename(chkp_dir)}_ep{chkp_epoch}_{args_cmd.select_by or 'chkp'}"
    tb_label = args_cmd.run_name or default_label
    args.pop("tb_writer", None)
    wb_on = init_wandb_if_enabled(args, run_label=tb_label, config_dict=dict(args))
    args["tb_writer"] = DualTBWandbWriter(SummaryWriter(log_dir=tb_log_dir), wandb_enabled=wb_on)
    register_tb_compare_link(tb_log_dir, tb_label, args=args, compare_dir=args_cmd.tb_compare_dir)
    backfill_val_history_to_tb(chkp_dir, args["tb_writer"])
    print(f"TensorBoard log directory: {tb_log_dir}")
    # Configure ModelBuilder to load model and not run training. Point it at the checkpoint FILE, so
    # the weights evaluated are the ones in --checkpoint even when no checkpoint_epoch_<N>.pth sits
    # next to it (e.g. a checkpoint_best.pth copied on its own).
    args["epochs"]["train"] = 0
    args["validate_every"] = 1
    args["load_model"] = {
        "path": os.path.abspath(args_cmd.checkpoint),
        "epoch": chkp_epoch
    }
    
    # Ensure validation is activated for standalone script run
    args["validation"]["activate"] = True
    
    print("\nInitializing model and data loading...")
    # NB: if test.activate is set (e.g. via --support_k), test() runs inside ModelBuilder.__init__.
    model_builder = ModelBuilder(args)

    if args_cmd.skip_val:
        print("\n--skip_val set: skipping the validation routine.")
    else:
        print("\nRunning validation/evaluation routine...")
        model_builder.validate(epoch_train=chkp_epoch)

    # Held-out metric summary from the JSONs just written. GA-growth buckets are added only when
    # the dataset actually has a segmentation modality.
    try:
        import subprocess, sys
        here = os.path.dirname(os.path.abspath(__file__))
        cmd = [sys.executable, os.path.join(here, "summarise_eval.py"),
               "--eval_dir", args["output_dir"]]
        _csv = (args.get("dataset") or {}).get("tsv_file")
        if _csv and segmentation_modality(args) is not None:
            cmd += ["--data_csv", _csv]
        subprocess.run(cmd, check=False)
    except Exception as e:
        print(f"[summary] could not build leave-one-out summary: {e}")

    # Clean up TensorBoard
    if args["tb_writer"] is not None:
        args["tb_writer"].close()
        
    print("\nEvaluation successfully completed!")

if __name__ == "__main__":
    main()
