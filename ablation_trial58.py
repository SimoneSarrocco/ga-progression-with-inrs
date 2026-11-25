"""
Controlled 5-run one-factor-at-a-time ablation anchored on Optuna winner Trial 58
(gapinr_omega_v2), strictly evaluated on held-out VAL_EVAL (zero test leakage).

Variants tested (30 epochs, identical seed=1927, global min-max normalization):
  01_trial58_anchor : Exact Trial 58 winner (256x32^2, 384x8, w=15->10, +CRA, last_2, raw, age=T, ve x6+rebaseline)
  02_no_age         : Trial 58 + AgeatVisit=False (weeks_from_baseline only)
  03_plus_sra       : Trial 58 + LatentSpatialAttention (1L, 8H, residual_scale=0.35) on 256x32^2
  04_cond_mlp       : Trial 58 + learned MLP condition encoding (out=16, hidden=32, layers=2)
  05_grid_64        : Trial 58 + finer 64x64 spatial latent grid ([128, 64, 64])

Usage:
  python ablation_trial58.py --run 01_trial58_anchor
  python ablation_trial58.py --summarize
  python ablation_trial58.py --verify
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
import yaml
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from build_model import ModelBuilder
from data_loading.dataset import validate_splits
from sweep_optuna import compute_objective, load_base_args
from utils import validate_modality_config


BASE_TRIAL58_YAML = os.path.join(
    REPO_ROOT, "runs", "optuna_sweeps", "gapinr_omega_v2", "config_model_optuna_best.yaml"
)
DEFAULT_OUT_ROOT = os.path.join(REPO_ROOT, "runs", "ablation_trial58")
DEFAULT_EXPORT_YAML = os.path.join(REPO_ROOT, "configs", "config_model_final_winner.yaml")

VARIANT_SPECS = {
    "01_trial58_anchor": {
        "desc": "Exact Trial 58 winner (256x32^2, 384x8, w=15->10, +CRA, last_2, raw, age=T)",
        "config_data": "faf_ga_twovar_wktemporal_512_globalnorm",
    },
    "02_no_age": {
        "desc": "Trial 58 + drop AgeatVisit (weeks_from_baseline only)",
        "config_data": "faf_ga_wkonly_512_globalnorm",
    },
    "03_plus_sra": {
        "desc": "Trial 58 + SRA LatentSpatialAttention (1L, 8H, scale=0.35) on 256x32^2",
        "config_data": "faf_ga_twovar_wktemporal_512_globalnorm",
    },
    "04_cond_mlp": {
        "desc": "Trial 58 + MLP condition encoding (out=16, hidden=32, layers=2)",
        "config_data": "faf_ga_twovar_wktemporal_512_globalnorm",
    },
    "05_grid_64": {
        "desc": "Trial 58 + finer 64x64 latent grid ([128, 64, 64])",
        "config_data": "faf_ga_twovar_wktemporal_512_globalnorm",
    },
}


def build_variant_args(
    variant: str,
    max_epochs: int = 30,
    num_workers: int = 4,
    for_final_export: bool = False,
) -> tuple[dict, dict]:
    """Build (full_runtime_args, standalone_model_yaml) for a given ablation variant."""
    if variant not in VARIANT_SPECS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(VARIANT_SPECS)}")

    spec = VARIANT_SPECS[variant]
    with open(BASE_TRIAL58_YAML, "r") as f:
        model_cfg = yaml.safe_load(f)

    model_cfg = copy.deepcopy(model_cfg)
    model_cfg["config_data"] = spec["config_data"]
    inr = model_cfg["inr_decoder"]

    if variant == "01_trial58_anchor":
        pass
    elif variant == "02_no_age":
        pass  # handled via config_data = faf_ga_wkonly_512_globalnorm
    elif variant == "03_plus_sra":
        inr["latent_attention"] = {
            "activate": True,
            "num_layers": 1,
            "num_heads": 8,
            "ffn_mult": 2.0,
            "dropout": 0.0,
            "use_ffn": False,
            "use_pos_embed": True,
            "residual_scale": 0.35,
        }
    elif variant == "04_cond_mlp":
        inr["cond_encoding"] = "mlp"
        inr["cond_num_frequencies"] = 0
        inr["cond_mlp_out"] = 16
        inr["cond_mlp_hidden"] = 32
        inr["cond_mlp_layers"] = 2
    elif variant == "05_grid_64":
        inr["latent_dim"] = [128, 64, 64]

    if for_final_export:
        model_cfg["output_dir"] = f"./runs/faf_ga_final_{variant}"
        model_cfg["epochs"]["train"] = 50
        model_cfg["epochs"]["val"] = 25
        model_cfg["save_model"] = True
        model_cfg["save_imgs"] = {"train": False, "val": True, "test": False}
        model_cfg["validation"]["activate"] = True
        model_cfg["validation"]["train_eval_every"] = 1
        model_cfg["validation"]["log_images_every"] = 5
        model_cfg["test"]["activate"] = True
        model_cfg["lesion_analysis"]["activate"] = True
        model_cfg["num_workers"] = 8
        return {}, model_cfg

    # Fast, strictly leakage-free ablation settings (VAL_EVAL only, matching Optuna budget)
    base_args = load_base_args(BASE_TRIAL58_YAML, config_data_override=spec["config_data"])
    args = copy.deepcopy(base_args)
    args["inr_decoder"] = copy.deepcopy(inr)
    args["config_data"] = spec["config_data"]
    # Match Trial 58's exact Optuna per-visit coordinate budget (40,000 coords/visit for 8x virtual eyes)
    args["dataset"]["train_coordinates_per_visit"] = 40000
    args["epochs"]["train"] = int(max_epochs)
    args["validate_every"] = 5
    args["num_workers"] = int(num_workers)
    args["logging"] = False
    args["tb_writer"] = None
    args["save_model"] = False
    args["save_imgs"] = {"train": False, "val": False, "test": False}
    args["validation"]["activate"] = True
    args["validation"]["train_eval_every"] = 0
    args["validation"]["log_images_every"] = 99999
    args["test"]["activate"] = False
    args["lesion_analysis"] = {
        "activate": False,
        "save_individual_plots": False,
        "save_individual_plots_final": False,
    }
    args["_disable_figures"] = True
    return args, model_cfg


def run_single(variant: str, out_root: str, max_epochs: int, num_workers: int):
    os.chdir(REPO_ROOT)
    out_dir = os.path.join(out_root, variant)
    os.makedirs(out_dir, exist_ok=True)
    args, _ = build_variant_args(variant, max_epochs=max_epochs, num_workers=num_workers)
    args["output_dir"] = out_dir

    validate_modality_config(args)
    validate_splits(args, verbose=False)

    with open(os.path.join(out_dir, "config_ablation.yaml"), "w") as f:
        yaml.safe_dump({k: v for k, v in args.items() if not k.startswith("_") and k != "tb_writer"}, f)

    history = []
    best = {"obj": float("-inf"), "summary": None}

    def epoch_callback(epoch_idx: int, summary: dict):
        score = compute_objective(summary, "composite")
        rec = {"epoch": int(epoch_idx), "obj": float(score), **{k: float(v) if isinstance(v, (int, float)) else v for k, v in summary.items()}}
        history.append(rec)
        if score > best["obj"]:
            best["obj"] = float(score)
            best["summary"] = dict(rec)
        # Write live progress after every validation epoch
        with open(os.path.join(out_dir, "progress.json"), "w") as f:
            json.dump({"variant": variant, "status": "RUNNING", "best": best["summary"], "history": history}, f, indent=2)

    args["_epoch_callback"] = epoch_callback

    t0 = time.time()
    print(f"\n================================================================")
    print(f" Running Trial-58 Ablation: {variant}")
    print(f"   {VARIANT_SPECS[variant]['desc']}")
    print(f"   max_epochs={max_epochs}, num_workers={num_workers}, out={out_dir}")
    print(f"================================================================\n", flush=True)

    builder = ModelBuilder(args)
    n_params = int(sum(p.numel() for p in builder.inr_decoder["train"].parameters()))
    elapsed_min = (time.time() - t0) / 60.0

    result = {
        "variant": variant,
        "desc": VARIANT_SPECS[variant]["desc"],
        "status": "COMPLETE",
        "elapsed_min": round(elapsed_min, 2),
        "n_params": n_params,
        "best": best["summary"],
        "history": history,
    }
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n[ablation_trial58] DONE {variant} in {elapsed_min:.1f} min | best={best['summary']}", flush=True)
    del builder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def summarize(out_root: str, export_yaml: str | None = DEFAULT_EXPORT_YAML):
    rows = []
    for variant, spec in VARIANT_SPECS.items():
        res_path = os.path.join(out_root, variant, "result.json")
        prog_path = os.path.join(out_root, variant, "progress.json")
        data = None
        if os.path.exists(res_path):
            with open(res_path) as f:
                data = json.load(f)
        elif os.path.exists(prog_path):
            with open(prog_path) as f:
                data = json.load(f)
        if data and data.get("best"):
            b = data["best"]
            rows.append({
                "variant": variant,
                "status": data.get("status", "RUNNING"),
                "obj": b.get("obj", float("nan")),
                "DICE": b.get("DICE", float("nan")),
                "LPIPS": b.get("LPIPS", float("nan")),
                "PSNR": b.get("PSNR", float("nan")),
                "SSIM": b.get("SSIM", float("nan")),
                "HD": b.get("HD", float("nan")),
                "LOSS": b.get("LOSS", float("nan")),
                "ep": b.get("epoch", -1),
                "params_M": (data.get("n_params", 0) or 0) / 1e6,
                "min": data.get("elapsed_min", float("nan")),
            })
        else:
            rows.append({"variant": variant, "status": "PENDING", "obj": float("-inf")})

    rows_sorted = sorted(rows, key=lambda r: (r["status"] == "PENDING", -(r["obj"] if not math.isnan(r["obj"]) else -1e9)))
    print("\n=== TRIAL-58 CONTROLLED ABLATION (Held-out VAL_EVAL) ===")
    hdr = f"{'variant':20s} {'status':9s} {'obj':>7s} {'DICE':>7s} {'LPIPS':>7s} {'PSNR':>6s} {'SSIM':>6s} {'HD':>6s} {'LOSS':>6s} {'ep':>3s} {'paramsM':>7s} {'min':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows_sorted:
        if r["status"] == "PENDING":
            print(f"{r['variant']:20s} {'PENDING':9s}")
        else:
            p_str = f"{r['params_M']:7.2f}" if r["params_M"] else "    n/a"
            m_str = f"{r['min']:5.1f}" if not math.isnan(r["min"]) else "  n/a"
            print(
                f"{r['variant']:20s} {r['status']:9s} {r['obj']:7.4f} {r['DICE']:7.4f} {r['LPIPS']:7.4f} "
                f"{r['PSNR']:6.2f} {r['SSIM']:6.3f} {r['HD']:6.1f} {r['LOSS']:6.3f} {int(r['ep']):3d} {p_str} {m_str}"
            )

    completed = [r for r in rows_sorted if r["status"] == "COMPLETE"]
    if completed and export_yaml:
        winner = completed[0]["variant"]
        _, final_cfg = build_variant_args(winner, for_final_export=True)
        os.makedirs(os.path.dirname(export_yaml), exist_ok=True)
        with open(export_yaml, "w") as f:
            yaml.safe_dump(final_cfg, f, sort_keys=False)
        print(f"\nCurrent winner: {winner} (obj={completed[0]['obj']:.4f}, DICE={completed[0]['DICE']:.4f}, LPIPS={completed[0]['LPIPS']:.4f})")
        print(f"Exported full 50-epoch + TEST config -> {export_yaml}")
        print(f"Launch final run when all 5 complete:")
        print(f"  ./run_pipeline.sh --config_model {os.path.relpath(export_yaml, REPO_ROOT)}")


def verify_all():
    """Fast smoke-check: instantiate every variant's INR_Decoder and run a 1-step forward pass."""
    from models.inr_decoder import INR_Decoder

    os.chdir(REPO_ROOT)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for v in VARIANT_SPECS:
        args, final_cfg = build_variant_args(v, max_epochs=1, num_workers=2)
        validate_modality_config(args)
        dec = INR_Decoder(args, dev).to(dev)
        n_params = sum(p.numel() for p in dec.parameters())
        lat_shape = (2, *args["inr_decoder"]["latent_dim"])
        lat = torch.randn(lat_shape, device=dev) * 0.01
        coords = torch.rand(128, 2, device=dev) * 2 - 1
        n_cond = sum(1 for val in args["dataset"]["conditions"].values() if val)
        # cond_dims in config is 1 (AgeatVisit handled via Data.load_conditions -> cond_dims=sum(True))
        cond = torch.rand(128, args["inr_decoder"]["cond_dims"], device=dev)
        idcs = torch.zeros(128, dtype=torch.long, device=dev)
        out = dec(coords, lat, cond, idcs_df=idcs)
        assert out.shape == (128, 3) and torch.isfinite(out).all(), f"Bad output on {v}: {out.shape}"
        print(f"[PASS] {v:20s} | params={n_params/1e6:5.2f}M | lat={args['inr_decoder']['latent_dim']} | cond_dims={args['inr_decoder']['cond_dims']} | out={tuple(out.shape)}")
        del dec, lat, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description="5-run controlled Trial-58 ablation")
    p.add_argument("--run", type=str, default=None, choices=list(VARIANT_SPECS))
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out_root", type=str, default=DEFAULT_OUT_ROOT)
    p.add_argument("--export_yaml", type=str, default=DEFAULT_EXPORT_YAML)
    p.add_argument("--max_epochs", type=int, default=30)
    p.add_argument("--num_workers", type=int, default=4)
    cmd = p.parse_args()

    if cmd.verify:
        verify_all()
    elif cmd.run:
        run_single(cmd.run, cmd.out_root, cmd.max_epochs, cmd.num_workers)
    elif cmd.summarize:
        summarize(cmd.out_root, cmd.export_yaml)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
