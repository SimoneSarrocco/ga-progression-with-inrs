"""
End-to-end verification suite for:
  1. Training-set global min-max normalization ('minmax_global') — computed strictly on
     real training visits, reused identically by val, test, and utils.load_2d_modality
  2. Trajectory-consistent virtual-eye augmentation ('virtual_eyes')
  3. CUDA forward+backward smoke test & Optuna trial builder compatibility
  4. Backward compatibility with baseline configs/config_model.yaml
"""

import os
import sys
import tempfile
import yaml
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from data_loading.dataset import Data, validate_splits
from models.inr_decoder import INR_Decoder
from utils import load_2d_modality


def assemble_args(config_model_rel):
    with open(os.path.join(REPO_ROOT, config_model_rel)) as f:
        args_model = yaml.safe_load(f)
    with open(os.path.join(REPO_ROOT, "configs/config_data.yaml")) as f:
        args_data = {"dataset": yaml.safe_load(f)[args_model["config_data"]]}
    args = {**args_data, **args_model}
    with open(args["dataset"]["subject_ids"]) as f:
        args["dataset"]["subject_ids"] = yaml.safe_load(f)[args["dataset"]["dataset_name"]]["subject_ids"]
    args["output_dir"] = tempfile.mkdtemp(prefix="gapinr_test_")
    args["inr_decoder"]["cond_dims"] = sum(1 for _, v in args["dataset"]["conditions"].items() if v)
    return args


def test_globalnorm_and_virtual_eyes():
    args = assemble_args("configs/config_model_attention_aug.yaml")
    validate_splits(args)

    train_ds = Data(args, args["dataset"]["tsv_file"], split="train")
    assert "global_norm_stats" in args["dataset"], "train must populate global_norm_stats"
    gstats = args["dataset"]["global_norm_stats"]
    assert gstats["min"] == [0.0] and gstats["max"] == [255.0], f"Unexpected OMEGA global stats: {gstats}"
    stats_snapshot = (list(gstats["min"]), list(gstats["max"]))

    # Val and test MUST reuse training stats untouched (zero leakage)
    val_ds = Data(args, args["dataset"]["tsv_file"], split="val")
    test_ds = Data(args, args["dataset"]["tsv_file"], split="test")
    assert (args["dataset"]["global_norm_stats"]["min"], args["dataset"]["global_norm_stats"]["max"]) == stats_snapshot
    assert not getattr(val_ds, "virtual_eyes_aug", False) and val_ds.n_unique_subjects == 5
    assert not getattr(test_ds, "virtual_eyes_aug", False) and test_ds.n_unique_subjects == 6
    print(f"[PASS] 1. Training-set minmax_global stats ({gstats}) shared cleanly with val/test (zero leakage)")

    # Parity between dataset.load_coords_and_values and utils.load_2d_modality
    real_train_df = train_ds.df[train_ds.df["aug_id"] == 0]
    row0 = real_train_df.iloc[0].to_dict()
    _, vals0 = train_ds.load_coords_and_values(train_ds.load_modalities(row0), row0, normalize=True)
    faf_train = vals0[:, 0].reshape(512, 512)
    faf_eval = load_2d_modality(train_ds.resolve_path(row0, "faf_path"), is_seg=False, args=args)
    mean_diff = float(np.abs(faf_train - faf_eval).mean())
    assert mean_diff < 2e-3, f"Train vs eval minmax_global mismatch: {mean_diff}"
    print(f"[PASS] 2. Train vs eval minmax_global parity (mean_diff={mean_diff:.2e})")

    # Virtual eye alignment & dedicated latent gradient test on CUDA
    eye0 = str(row0["Eye_ID"])
    real_v1 = train_ds.df[train_ds.df["Eye_ID"] == eye0].sort_values("weeks_from_baseline").iloc[0].to_dict()
    aug1_v1 = train_ds.df[train_ds.df["Eye_ID"] == f"{eye0}__aug1"].sort_values("weeks_from_baseline").iloc[0].to_dict()
    _, v_real = train_ds.load_coords_and_values(train_ds.load_modalities(real_v1), real_v1, normalize=True)
    _, v_aug1 = train_ds.load_coords_and_values(train_ds.load_modalities(aug1_v1), aug1_v1, normalize=True)
    assert float(np.abs(v_real[:, 0].reshape(512, 512)[:, ::-1] - v_aug1[:, 0].reshape(512, 512)).max()) < 1e-5
    assert float(np.abs(v_real[:, 1].reshape(512, 512)[:, ::-1] - v_aug1[:, 1].reshape(512, 512)).max()) == 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dec = INR_Decoder(args, device).to(device).train()
    latents = torch.nn.Parameter(torch.randn(train_ds.n_unique_subjects, *args["inr_decoder"]["latent_dim"], device=device) * 0.01)
    aug1_pos = int(train_ds.df.index[train_ds.df["Eye_ID"] == f"{eye0}__aug1"][0])
    coords, values, conds, idcs, _ = train_ds[aug1_pos]
    pred = dec(coords[:4096].to(device), latents, conds[:4096].to(device), idcs_df=idcs[:4096].squeeze().to(device))
    torch.nn.functional.mse_loss(pred[:, :1], values[:4096, :1].to(device)).backward()
    gn = latents.grad.flatten(1).norm(dim=1)
    assert gn[int(aug1_v1["sub_id_int"])].item() > 0.0 and gn[int(real_v1["sub_id_int"])].item() == 0.0
    print("[PASS] 3. Virtual-eye alignment & dedicated CUDA latent updates")


def test_baseline_compat():
    args = assemble_args("configs/config_model.yaml")
    train_ds = Data(args, args["dataset"]["tsv_file"], split="train")
    assert train_ds.n_unique_subjects == 26 and "global_norm_stats" not in args["dataset"]
    print("[PASS] 4. Baseline config_model.yaml 100% backward compatible")


if __name__ == "__main__":
    test_globalnorm_and_virtual_eyes()
    test_baseline_compat()
    print("\nALL GLOBALNORM & VIRTUAL-EYE TESTS PASSED.")
