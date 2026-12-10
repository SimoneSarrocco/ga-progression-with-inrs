import math
import json
import re
from types import SimpleNamespace
import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import wandb as wd
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import hausdorff_distance
from data_loading.image_io import (
    load_grayscale_image,
    load_enface_oct_fov_mask,
    load_multichannel_biomarker_mask,
)

# ---- LPIPS perceptual metric (lazy, optional) -------------------------------------------------
# LPIPS is a learned perceptual distance (lower = more similar) -- complements PSNR/SSIM, which the
# user notes are sensitive to the inter-visit brightness shifts in FAF-GA FAF. The AlexNet weights ship
# with the lpips package (loads fully offline). Built once on CPU; if lpips is unavailable it disables
# itself and returns None so the metric is simply absent (eval never crashes).
_LPIPS_MODEL = None
_LPIPS_DISABLED = False


def _lpips_score(pred01, ref01):
    """LPIPS(AlexNet) between two 2D [0,1] grayscale arrays (replicated to 3 channels, mapped to
    [-1,1]). Returns a float distance, or None if lpips can't be loaded."""
    global _LPIPS_MODEL, _LPIPS_DISABLED
    if _LPIPS_DISABLED:
        return None
    try:
        if _LPIPS_MODEL is None:
            import lpips as _lpips_pkg
            _LPIPS_MODEL = _lpips_pkg.LPIPS(net='alex', verbose=False).eval()
            for _p in _LPIPS_MODEL.parameters():
                _p.requires_grad_(False)

        def _to_t(a):
            t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).clamp(0.0, 1.0)
            t = t * 2.0 - 1.0                          # [0,1] -> [-1,1]
            return t[None, None].repeat(1, 3, 1, 1)    # (1, 3, H, W)

        with torch.no_grad():
            d = _LPIPS_MODEL(_to_t(pred01), _to_t(ref01))
        return float(d.reshape(-1)[0].item())
    except Exception as e:
        print(f"[LPIPS] disabled ({e}); skipping the perceptual metric.")
        _LPIPS_DISABLED = True
        return None


def _resize_2d(a, size, seg=False):
    """Resize a 2D array to (H, W). Segmentation masks use nearest-neighbour (label-preserving);
    continuous images use area interpolation (correct for downscaling). Used to bring a prediction
    generated at the checkpoint's native grid down to a fixed METRIC grid (e.g. 512 -> 256) so the
    scores are computed on the same resolution as another model (ImageFlowNet: crop620 -> 256)."""
    th, tw = int(size[0]), int(size[1])
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    mode = 'nearest' if seg else 'area'
    out = torch.nn.functional.interpolate(t, size=(th, tw), mode=mode)
    return out[0, 0].numpy()
import scipy.ndimage as ndi
from PIL import Image

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)




def modality_roles(args):
    dataset = args.get('dataset', {})
    modalities = dataset.get('modalities', [])
    configured = dataset.get('modality_roles')
    if configured is not None:
        return dict(configured)
    out_dim = args.get('inr_decoder', {}).get('out_dim') or []
    has_seg = bool(out_dim and out_dim[-1] > 0)
    return {
        key: 'segmentation' if has_seg and i == len(modalities) - 1 else 'reconstruction'
        for i, key in enumerate(modalities)
    }


def reconstruction_modalities(args):
    roles = modality_roles(args)
    return [key for key in args.get('dataset', {}).get('modalities', [])
            if roles.get(key) == 'reconstruction']


def segmentation_modality(args):
    roles = modality_roles(args)
    return next((key for key in args.get('dataset', {}).get('modalities', [])
                 if roles.get(key) == 'segmentation'), None)


def reconstruction_channel_map(args):
    return {key: i for i, key in enumerate(reconstruction_modalities(args))}


def primary_reconstruction_modality(args):
    configured = args.get('dataset', {}).get('primary_reconstruction_modality')
    if configured is not None:
        return configured
    modalities = reconstruction_modalities(args)
    return modalities[0] if modalities else None


def modality_metric_prefix(key):
    stem = str(key)
    if stem.endswith('_path'):
        stem = stem[:-5]
    return ''.join(c if c.isalnum() else '_' for c in stem).strip('_').upper()


def is_multilabel_seg(args) -> bool:
    return bool((args or {}).get('dataset', {}).get('multilabel_seg', False))


def biomarker_channel_indices(args):
    ds = (args or {}).get('dataset', {})
    return [int(c) for c in ds.get('biomarker_channels', [0, 4, 8, 9])]


def multilabel_names(args):
    ds = (args or {}).get('dataset', {})
    names = ds.get('label_names')
    if names:
        return [str(x) for x in names]
    n_ch = int(((args or {}).get('inr_decoder', {}).get('out_dim') or [0])[-1])
    return [f'BIO{i}' for i in range(n_ch)]


def oct_fov_column_name(args):
    ds = (args or {}).get('dataset', {})
    col = ds.get('oct_fov_column')
    return str(col) if col else None


def validate_modality_config(args):
    """
    Verifies that the dataset's modality settings and the INR decoder's output dimensions match.
    Specifically, it checks that dataset.modalities are unique/non-empty, every modality
    has a valid 'reconstruction' or 'segmentation' role, sum(out_dim[:-1]) equals the number of
    reconstruction modalities, out_dim[-1]>0 if a segmentation modality exists, and primary_reconstruction_modalities
    are valid subsets of the reconstruction modalities.
    """
    dataset = args.get('dataset', {})
    modalities = dataset.get('modalities', [])
    if not modalities or len(set(modalities)) != len(modalities):
        raise ValueError("dataset.modalities must contain unique, non-empty modality keys")
    roles = modality_roles(args)
    unknown = set(roles) - set(modalities)
    missing = set(modalities) - set(roles)
    invalid = set(roles.values()) - {'reconstruction', 'segmentation'}
    if unknown or missing or invalid:
        raise ValueError(f"Invalid modality_roles: unknown={sorted(unknown)}, "
                         f"missing={sorted(missing)}, invalid_roles={sorted(invalid)}")
    out_dim = args.get('inr_decoder', {}).get('out_dim') or []
    if not out_dim:
        raise ValueError("inr_decoder.out_dim is required")
    recon = reconstruction_modalities(args)
    seg = segmentation_modality(args)
    if sum(out_dim[:-1]) != len(recon):
        raise ValueError(f"out_dim declares {sum(out_dim[:-1])} reconstruction channels, "
                         f"but modality_roles defines {len(recon)}: {recon}")
    if out_dim[-1] > 0 and seg is None:
        raise ValueError("A segmentation output is configured without a segmentation modality role")
    if out_dim[-1] == 0 and seg is not None:
        raise ValueError("A segmentation modality role is configured without segmentation outputs")
    if out_dim[-1] > 0 and is_multilabel_seg(args):
        ch_idx = biomarker_channel_indices(args)
        names = multilabel_names(args)
        if out_dim[-1] != len(ch_idx) or out_dim[-1] != len(names):
            raise ValueError(
                f"multilabel_seg requires out_dim[-1] ({out_dim[-1]}) == "
                f"len(biomarker_channels) ({len(ch_idx)}) == len(label_names) ({len(names)})"
            )
    primary = primary_reconstruction_modality(args)
    if primary not in recon:
        raise ValueError(f"primary_reconstruction_modality {primary!r} is not in {recon}")
    tto = args.get('optimizer', {}).get('tto_reconstruction_modalities')
    if tto is not None and (not tto or len(set(tto)) != len(tto) or any(key not in recon for key in tto)):
        raise ValueError(f"tto_reconstruction_modalities must be a non-empty subset of {recon}; got {tto}")
    return True


class Criterion(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        # self.tf_weight = args['optimiser']['tf_weight']
        self.n_classes = args['inr_decoder']['out_dim'][-1]-1  # number of classes for segmentation excluding background
        self.sr_dims = sum(args['inr_decoder']['out_dim'][:-1])
        self.n_seg_channels = args['inr_decoder']['out_dim'][-1]
        self.has_seg = self.n_seg_channels > 0
        self.multilabel_seg = is_multilabel_seg(args) and self.has_seg
        validate_modality_config(args)
        self.reconstruction_channels = reconstruction_channel_map(args)
        modalities = args['dataset']['modalities']
        self.target_channels = {key: modalities.index(key) for key in self.reconstruction_channels}
        seg_key = segmentation_modality(args)
        self.seg_target_channel = modalities.index(seg_key) if seg_key is not None else None
        # Default reconstruction-loss weight (config-driven). Counterbalances the
        # CrossEntropy segmentation loss, which is otherwise ~10-50x larger than the
        # MSE on [0,1]-normalised intensities and dominates training.
        self.sr_weight = args['optimizer'].get('sr_weight', 1.0)
        # Relative weight of the soft-Dice term inside the segmentation loss (NISF uses Dice + BCE;
        # here it is Dice + weighted CrossEntropy). Dice is robust to the strong class imbalance of
        # small lesions (e.g. GA). 0.0 -> pure CrossEntropy (original behaviour).
        self.seg_dice_weight = args['optimizer'].get('seg_dice_weight', 0.0)
        # Tversky option for the segmentation loss. Tversky index = TP / (TP + alpha*FP + beta*FN);
        # loss = 1 - TI. alpha>beta penalises FALSE POSITIVES more strongly, suppressing spurious GA
        # far from the real lesion. When active it REPLACES the soft-Dice term (Dice is the special
        # case alpha=beta=0.5).
        tv = args['optimizer'].get('seg_tversky', {}) or {}
        self.tversky_active = bool(tv.get('activate', False))
        self.tversky_alpha = float(tv.get('alpha', 0.7))    # FP penalty weight
        self.tversky_beta = float(tv.get('beta', 0.3))      # FN penalty weight
        self.tversky_weight = float(tv.get('weight', 1.0))  # weight of the Tversky term added to CE
        # Soft (option B) consensus targets: when mask_grader_mode == 'soft' the seg target is a
        # per-pixel probability (mean of graders) rather than a hard class index. Only the binary
        # case (n_seg_channels == 2) is supported as soft; otherwise we fall back to hard labels.
        self.soft_seg = (args['dataset'].get('mask_grader_mode') == 'soft') and (self.n_seg_channels == 2)

        self.criterion_sr = nn.MSELoss() if args['optimizer']['loss_metric'] == 'mse' else nn.L1Loss()
        if self.has_seg and self.multilabel_seg:
            pos_w = (torch.tensor(args['dataset']['pos_weights'], dtype=torch.float32, device=args['device'])
                     if args['dataset'].get('pos_weights') is not None else None)
            self.ce_weights = None
            self.criterion_seg = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        elif self.has_seg:
            self.ce_weights = torch.tensor(args['dataset']['class_weights'], dtype=torch.float32, device=args['device']) if args['dataset'].get('class_weights') is not None else None
            self.criterion_seg = nn.CrossEntropyLoss(weight=self.ce_weights)
        else:
            self.ce_weights = None
            self.criterion_seg = None

    def _target_prob(self, target, seg_logits):
        """Build a per-coordinate class-probability target (N, C) from the raw seg target column.
        Hard labels -> one-hot; soft labels (mask_grader_mode 'soft', binary) -> [1-t, t]."""
        if self.soft_seg:
            t = target[..., self.seg_target_channel].clamp(0.0, 1.0)                       # (N,) GA probability
            return torch.stack([1.0 - t, t], dim=-1).to(seg_logits.dtype)  # (N, 2)
        target_idx = target[..., self.seg_target_channel].to(torch.int64)
        return F.one_hot(target_idx, num_classes=self.n_seg_channels).to(seg_logits.dtype)

    def _soft_dice_loss(self, seg_logits, target_prob):
        """Class-weighted soft Dice over the flat set of sampled coordinates (the batch acts as the
        pixel population). target_prob is a (N, C) probability target (hard one-hot or soft)."""
        probs = torch.softmax(seg_logits, dim=-1)                                  # (N, C)
        inter = (probs * target_prob).sum(dim=0)                                   # (C,)
        denom = probs.sum(dim=0) + target_prob.sum(dim=0)                          # (C,)
        dice = (2.0 * inter + 1.0) / (denom + 1.0)                                 # (C,) Laplace-smoothed
        dice_loss = 1.0 - dice                                                     # (C,)
        if self.ce_weights is not None:
            w = self.ce_weights / self.ce_weights.sum()
            return (dice_loss * w).sum()
        return dice_loss.mean()

    def _tversky_loss(self, seg_logits, target_prob):
        """Soft Tversky loss over the flat set of sampled coordinates (the batch acts as the pixel
        population). Per class: TI = (TP + s) / (TP + alpha*FP + beta*FN + s), loss = 1 - TI, then
        class-weighted (same convention as _soft_dice_loss). alpha > beta makes false positives cost
        more than false negatives -> fewer spurious GA pixels far from the real lesion. target_prob is
        a (N, C) probability target (hard one-hot or soft)."""
        probs = torch.softmax(seg_logits, dim=-1)                                  # (N, C)
        tp = (probs * target_prob).sum(dim=0)                                      # (C,)
        fp = (probs * (1.0 - target_prob)).sum(dim=0)                              # (C,)
        fn = ((1.0 - probs) * target_prob).sum(dim=0)                              # (C,)
        ti = (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)  # Laplace-smoothed
        tv_loss = 1.0 - ti                                                         # (C,)
        if self.ce_weights is not None:
            w = self.ce_weights / self.ce_weights.sum()
            return (tv_loss * w).sum()
        return tv_loss.mean()

    def _seg_ce(self, seg_logits, target, target_prob):
        """Cross-entropy term. Hard labels use nn.CrossEntropyLoss; soft labels use a weighted
        soft cross-entropy -sum_c w_c t_c log softmax(logits)_c (mean over coordinates)."""
        if self.soft_seg:
            logp = F.log_softmax(seg_logits, dim=-1)                               # (N, C)
            if self.ce_weights is not None:
                return -(self.ce_weights * target_prob * logp).sum(dim=-1).mean()
            return -(target_prob * logp).sum(dim=-1).mean()
        return self.criterion_seg(seg_logits, target[..., self.seg_target_channel].to(torch.int64))

    def _multilabel_soft_dice_loss(self, seg_logits, target_bin):
        """Macro-averaged binary soft-Dice across K overlapping biomarker channels."""
        probs = torch.sigmoid(seg_logits)                                          # (N, K)
        inter = (probs * target_bin).sum(dim=0)                                    # (K,)
        denom = probs.sum(dim=0) + target_bin.sum(dim=0)                           # (K,)
        dice = (2.0 * inter + 1.0) / (denom + 1.0)                                 # (K,) Laplace-smoothed
        return (1.0 - dice).mean()

    def _multilabel_tversky_loss(self, seg_logits, target_bin):
        """Macro-averaged binary soft-Tversky across K overlapping biomarker channels."""
        probs = torch.sigmoid(seg_logits)                                          # (N, K)
        tp = (probs * target_bin).sum(dim=0)                                       # (K,)
        fp = (probs * (1.0 - target_bin)).sum(dim=0)                               # (K,)
        fn = ((1.0 - probs) * target_bin).sum(dim=0)                               # (K,)
        ti = (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)
        return (1.0 - ti).mean()

    def _per_eye_or_pooled(self, fn, seg_logits, target_prob, idcs_df=None):
        """Compute region loss (SoftDice / Tversky) per eye and average when a batch mixes >1 eyes,
        so large GA lesions never swamp small GA lesions. Identical to pooled loss for batch_size=1."""
        if idcs_df is not None:
            idcs_flat = idcs_df.reshape(-1)
            unique_subs = torch.unique(idcs_flat)
            if unique_subs.numel() > 1:
                per_eye = []
                for s in unique_subs:
                    m = (idcs_flat == s)
                    if m.any():
                        per_eye.append(fn(seg_logits[m], target_prob[m]))
                if per_eye:
                    return torch.stack(per_eye).mean()
        return fn(seg_logits, target_prob)

    def forward(self, output, target, sr_weight=None, seg_weight=1.0,
                active_reconstruction_modalities=None, idcs_df=None):
        # Components are stored UNWEIGHTED (raw) for interpretable logging; the
        # sr_weight / seg_weight factors are applied only once, in loss['total'].
        sr_weight = self.sr_weight if sr_weight is None else sr_weight
        active = active_reconstruction_modalities or list(self.reconstruction_channels)
        unknown = set(active) - set(self.reconstruction_channels)
        if not active or unknown:
            raise ValueError(f"Invalid active reconstruction modalities {active}; "
                             f"available={list(self.reconstruction_channels)}")
        zero = output.sum() * 0.0
        loss = {'seg': zero, 'sr': zero, 'trafo': zero, 'total': zero}
        masked_mods = set(self.args.get('optimizer', {}).get('mask_zero_padding_modalities') or [])
        active_losses = []
        for key in active:
            output_channel = self.reconstruction_channels[key]
            target_channel = self.target_channels[key]
            pred_ch = output[..., output_channel]
            tgt_ch = target[..., target_channel]
            if key in masked_mods:
                valid = tgt_ch > 1.0e-6
                component = self.criterion_sr(pred_ch[valid], tgt_ch[valid]) if valid.any() else zero
            else:
                component = self.criterion_sr(pred_ch, tgt_ch)
            loss[f"sr_{modality_metric_prefix(key).lower()}"] = component
            active_losses.append(component)
        loss['sr'] = torch.stack(active_losses).mean()

        if seg_weight > 0 and self.has_seg:
            seg_logits = output[..., self.sr_dims:self.sr_dims + self.n_seg_channels]
            if self.multilabel_seg:
                seg_start = self.seg_target_channel
                target_seg = target[..., seg_start:seg_start + self.n_seg_channels]
                valid = target_seg[..., 0] >= 0.0
                if valid.any():
                    logits_v = seg_logits[valid]
                    tgt_v = target_seg[valid].clamp(0.0, 1.0).to(logits_v.dtype)
                    idcs_v = idcs_df[valid] if idcs_df is not None else None
                    seg_loss = self.criterion_seg(logits_v, tgt_v)
                    if self.tversky_active:
                        seg_loss = seg_loss + self.tversky_weight * self._per_eye_or_pooled(
                            self._multilabel_tversky_loss, logits_v, tgt_v, idcs_df=idcs_v)
                    elif self.seg_dice_weight > 0:
                        seg_loss = seg_loss + self.seg_dice_weight * self._per_eye_or_pooled(
                            self._multilabel_soft_dice_loss, logits_v, tgt_v, idcs_df=idcs_v)
                    loss['seg'] = seg_loss
            else:
                target_prob = self._target_prob(target, seg_logits)
                seg_loss = self._seg_ce(seg_logits, target, target_prob)
                if self.tversky_active:
                    # Tversky replaces the Dice term (Dice == Tversky with alpha=beta=0.5).
                    seg_loss = seg_loss + self.tversky_weight * self._per_eye_or_pooled(
                        self._tversky_loss, seg_logits, target_prob, idcs_df=idcs_df)
                elif self.seg_dice_weight > 0:
                    seg_loss = seg_loss + self.seg_dice_weight * self._per_eye_or_pooled(
                        self._soft_dice_loss, seg_logits, target_prob, idcs_df=idcs_df)
                loss['seg'] = seg_loss

        loss['total'] = sr_weight * loss['sr'] + seg_weight * loss['seg']
        return loss




def embed2affine(embed):
    R = euler2rot(embed[..., :3])
    t = embed[..., 3:6]
    if embed.shape[-1] >= 9:  # add 3D scaling
        S = torch.diag_embed(1.0 + embed[..., 6:9])
        R = torch.matmul(R, S)
    if embed.shape[-1] == 12:  # add 3D shear
        S_x = torch.diag_embed(torch.ones_like(embed[..., 9:12]))
        S_y = torch.diag_embed(torch.ones_like(embed[..., 9:12]))
        S_z = torch.diag_embed(torch.ones_like(embed[..., 9:12]))
        S_x[..., 0, 1] = embed[..., 10]  # y
        S_x[..., 0, 2] = embed[..., 11]  # z
        S_y[..., 1, 0] = embed[..., 9]   # x
        S_y[..., 1, 2] = embed[..., 11]  # z
        S_z[..., 2, 0] = embed[..., 9]   # x
        S_z[..., 2, 1] = embed[..., 10]  # y
        R = torch.matmul(R, S_x)
        R = torch.matmul(R, S_y)
        R = torch.matmul(R, S_z)
    return R, t




def euler2rot(theta):
    c1 = torch.cos(theta[..., 0])
    s1 = torch.sin(theta[..., 0])
    c2 = torch.cos(theta[..., 1])
    s2 = torch.sin(theta[..., 1])
    c3 = torch.cos(theta[..., 2])
    s3 = torch.sin(theta[..., 2])
    r11 = c1*c3 - c2*s1*s3
    r12 = -c1*s3 - c2*c3*s1
    r13 = s1*s2
    r21 = c3*s1 + c1*c2*s3
    r22 = c1*c2*c3 - s1*s3
    r23 = -c1*s2
    r31 = s2*s3
    r32 = c3*s2
    r33 = c2
    R = torch.stack([r11, r12, r13, r21, r22, r23, r31, r32, r33], dim=-1)
    R = R.view(R.shape[:-1] + (3, 3))
    return R




def to_device(x, device='cuda'):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    elif isinstance(x, (list, tuple)):
        return type(x)(to_device(t, device) for t in x)
    elif isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    else:
        return x  # Leave non-tensor data as is
    

def normalize_condition(args, condition_key, condition_values, cond_scale=None):
    c_scale = args['model_gen']['cond_scale'] if cond_scale is None else cond_scale
    c_min = args['dataset']['constraints'][condition_key]['min']
    c_max = args['dataset']['constraints'][condition_key]['max']
    # Clamp out-of-range values to the observed [min,max] so render grids stay in-distribution
    # (boundary appearance) instead of saturating the SIREN. No-op when in range. Skipped when
    # extrapolate_beyond_range is set, so render/condition grids may progress past the horizon
    # (consistent with the novel-visit extrapolation path).
    if not args['dataset'].get('extrapolate_beyond_range', False):
        condition_values = np.clip(condition_values, c_min, c_max)
    cv = 2 * ((condition_values - c_min) / (c_max - c_min) - 0.5)
    cv = cv * c_scale
    return cv




def generate_world_grid(args, normed=True, device='cpu'):
    world_bbox = args['dataset']['world_bbox']
    spacing = args['model_gen']['spacing']
    sampling_bbox = args['dataset'].get('sampling_bbox')
    
    if len(world_bbox) == 3:
        x_min, y_min, z_min = 0, 0, 0
        w_box, h_box, d_box = world_bbox[0], world_bbox[1], world_bbox[2]
        
        if sampling_bbox is not None:
            if len(sampling_bbox) == 3:
                d_box, h_box, w_box = sampling_bbox
                z_min = (world_bbox[2] - d_box) // 2
                y_min = (world_bbox[1] - h_box) // 2
                x_min = (world_bbox[0] - w_box) // 2
            elif len(sampling_bbox) == 6:
                x_min, y_min, z_min, x_max, y_max, z_max = sampling_bbox
                w_box = x_max - x_min + 1
                h_box = y_max - y_min + 1
                d_box = z_max - z_min + 1
                
        x_max = x_min + w_box - 1
        y_max = y_min + h_box - 1
        z_max = z_min + d_box - 1
        
        x = torch.arange(x_min, x_max + 1, spacing[0], device=device)
        y = torch.arange(y_min, y_max + 1, spacing[1], device=device)
        z = torch.arange(z_min, z_max + 1, spacing[2], device=device)
        
        if normed:
            x = 2.0 * (x - x_min) / w_box - 1.0
            y = 2.0 * (y - y_min) / h_box - 1.0
            z = 2.0 * (z - z_min) / d_box - 1.0
            
        grid = torch.meshgrid(x, y, z, indexing='ij')
        grid_shape = list(grid[0].shape)
        grid_coords = torch.stack(grid, dim=-1).reshape(-1, 3)
        # affine = torch.diag(torch.tensor([spacing[0], spacing[1], spacing[2], 1.0], device=device))
    elif len(world_bbox) == 2:
        # Native 2D support - return (N, 2) coordinates
        x_min, y_min = 0, 0
        w_box, h_box = world_bbox[0], world_bbox[1]
        
        if sampling_bbox is not None:
            if len(sampling_bbox) == 2:
                w_box, h_box = sampling_bbox
                x_min = (world_bbox[0] - w_box) // 2
                y_min = (world_bbox[1] - h_box) // 2
            elif len(sampling_bbox) == 4:
                x_min, y_min, x_max, y_max = sampling_bbox
                w_box = x_max - x_min + 1
                h_box = y_max - y_min + 1
                
        x_max = x_min + w_box - 1
        y_max = y_min + h_box - 1
        
        x = torch.arange(x_min, x_max + 1, spacing[0], device=device)  # columns (width)
        y = torch.arange(y_min, y_max + 1, spacing[1], device=device)  # rows (height)

        if normed:
            x = 2.0 * (x - x_min) / w_box - 1.0
            y = 2.0 * (y - y_min) / h_box - 1.0

        # Build a ROW-MAJOR (row, col) grid: grid_shape = (H, W) so the reconstruction reshapes to
        # (H, W) and lines up with GT arrays indexed [row, col]. Coordinates are emitted in
        # (x=col, y=row) order to match training (load_coords_and_values) and PyTorch grid_sample.
        # This is correct for NON-SQUARE images; the previous (meshgrid(x,y) + stack([y,x])) form
        # only happened to cancel out when H == W.
        Y, X = torch.meshgrid(y, x, indexing='ij')   # each of shape (H, W)
        grid_shape = list(Y.shape)                    # [H, W]
        grid_coords = torch.stack([X, Y], dim=-1).reshape(-1, 2)  # (x, y) per coordinate
    else:
        raise ValueError(f"world_bbox must be 2 or 3 dims, got {len(world_bbox)}")
        
    return grid_coords, grid_shape  # , affine




def typecheck_img(img):
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    # if isinstance(affine, torch.Tensor):
    #     affine = affine.detach().cpu().numpy()
    if img.dtype == 'int64' or img.dtype == 'int32':
        img = img.astype(np.int16)
    elif img.dtype == 'float64':
        img = img.astype(np.float32)
    return img  # , affine


def save_subject(args, img, sub_row_df=None, sub_name=None, epoch=0, split='train', visit_suffix=None, tb_writer=None, baseline_volume=None):
    """
    Save a subject to disk and log to Tensorboard, including longitudinal change maps if baseline provided.
    Args:
        baseline_volume: Optional reconstruction of the baseline visit for change map computation.
    """
    id_col = args['dataset'].get('id_column', 'subject_id')
    eye_id = None
    visit_id = None
    if sub_row_df is not None:
        eye_id = str(sub_row_df.get(id_col, 'unknown'))
        # Extract visit identifier (supports FAF-GA Visit_Number/Visit_ID and Visit)
        if visit_suffix is not None:
            visit_id = visit_suffix
        elif 'Visit_Number' in sub_row_df:
            visit_id = f"V{sub_row_df['Visit_Number']}"
        elif 'Visit_ID' in sub_row_df:
            visit_id = f"VID{sub_row_df['Visit_ID']}"
        elif 'Visit' in sub_row_df:
            visit_id = f"V{sub_row_df['Visit']}"
        else:
            visit_id = 'V0'
        sub_name = f"{eye_id}_{visit_id}"
    elif sub_name is None:
        print("No subject name provided, assigning random subject name.")
        eye_id = 'subject_' + str(np.random.randint(100000))
        visit_id = visit_suffix if visit_suffix is not None else 'V0'
        sub_name = eye_id
    elif visit_suffix is not None:
        # Use sub_name as eye_id and visit_suffix as visit_id
        eye_id = sub_name
        visit_id = visit_suffix
        sub_name = f"{eye_id}_{visit_id}"

    img = typecheck_img(img)
    mytx = None
    modalities = args['dataset']['modalities']
    has_seg = args['inr_decoder']['out_dim'][-1] > 0
    recon_channels = reconstruction_channel_map(args)
    seg_modality = segmentation_modality(args)
    sr_dims = len(recon_channels)
    for i, mod in enumerate(modalities):
        is_seg = has_seg and mod == seg_modality
        if is_seg and is_multilabel_seg(args):
            n_seg_ch = int(args['inr_decoder']['out_dim'][-1])
            seg_hard = img[..., sr_dims:sr_dims + n_seg_ch]
            img_mod = (seg_hard > 0.5).any(axis=-1).astype(np.int16)
        elif is_seg:
            # inference output: [imgs(sr_dims), seg_hard(1), seg_soft(n_classes)]
            n_seg_classes = img.shape[-1] - sr_dims - 1
            if n_seg_classes > 0:
                seg_soft = img[..., sr_dims + 1:sr_dims + 1 + n_seg_classes]
                img_mod = np.argmax(seg_soft, axis=-1).astype(np.int16)
            else:
                img_mod = img[..., sr_dims].astype(np.int16)
        else:
            img_mod = img[..., recon_channels[mod]].astype(np.float32)
        # Structured path: {split}/{eye_id}/{mod}_{visit_id}_ep={epoch}
        filename = f'{split}/{eye_id}/{mod}_{visit_id}_ep={epoch}.nii.gz'
        # save_img(img_mod, affine, args['output_dir'], filename)

        # Log to TensorBoard with fixed tag for slider
        if tb_writer is not None:
            img_2d = img_mod
            if img_2d.ndim == 3:
                mid = img_2d.shape[2] // 2
                img_2d = img_2d[:, :, mid]
            # Clip to [0, 1] (data already in a consistent [0,1] space) rather than per-image
            # min-max, so GT/pred and successive visits share the same scale and off-intensity
            # reconstructions are not visually hidden.
            img_2d = np.clip(img_2d.astype(np.float32), 0.0, 1.0)
            # Structured tag: {split}/{eye_id}/{mod}/{visit_id}
            tag = f'{split}/{eye_id}/{mod}/{visit_id}'
            tb_writer.add_image(tag, img_2d, epoch, dataformats='HW')

            # --- Longitudinal Change/Difference Maps ---
            if baseline_volume is not None:
                if is_seg:
                    # GA Change Map: Compare current argmax with baseline argmax
                    n_seg_classes = img.shape[-1] - sr_dims - 1

                    if n_seg_classes > 0:
                        seg_soft = img[..., sr_dims + 1:sr_dims + 1 + n_seg_classes]
                        pred_mask = np.argmax(seg_soft, axis=-1)
                        base_mask = (baseline_volume[..., -1] > 0) # simplified check
                        
                        base_n_seg_classes = baseline_volume.shape[-1] - sr_dims - 1
                        if base_n_seg_classes > 0:
                            base_mask = np.argmax(baseline_volume[..., sr_dims+1:sr_dims+1+base_n_seg_classes], axis=-1)
                    else:
                        pred_mask = (img_mod > 0).astype(np.uint8)
                        base_mask = (baseline_volume[..., sr_dims] > 0).astype(np.uint8)

                    # Build RGB Change Map
                    # Green [0,1,0]: Stable, Red [1,0,0]: Growth, Blue [0,0,1]: Resolved
                    change_map = np.zeros((*pred_mask.shape, 3), dtype=np.float32)
                    stable = (pred_mask > 0) & (base_mask > 0)
                    growth = (pred_mask > 0) & (base_mask == 0)
                    lost   = (pred_mask == 0) & (base_mask > 0)
                    change_map[stable] = [0.2, 0.8, 0.4] # Green
                    change_map[growth] = [0.9, 0.1, 0.1] # Red
                    change_map[lost]   = [0.2, 0.4, 0.9] # Blue

                    # Log as RGB image
                    tag_change = f'{split}/{eye_id}/change_map/{mod}/{visit_id}'
                    tb_writer.add_image(tag_change, change_map, epoch, dataformats='HWC')
                else:
                    # Intensity Difference Map
                    base_mod = baseline_volume[..., recon_channels[mod]]
                    # Normalise both to [0, 1] for fair comparison
                    p_min, p_max = img_mod.min(), img_mod.max()
                    b_min, b_max = base_mod.min(), base_mod.max()
                    p_norm = (img_mod - p_min) / (p_max - p_min + 1e-8)
                    b_norm = (base_mod - b_min) / (b_max - b_min + 1e-8)
                    
                    diff_map = (p_norm - b_norm) # [-1, 1]
                    # Log as heatmap (shifted to [0, 1])
                    diff_norm = (diff_map + 1.0) / 2.0
                    tag_diff = f'{split}/{eye_id}/difference/{mod}/{visit_id}'
                    tb_writer.add_image(tag_diff, diff_norm, epoch, dataformats='HW')


def save_img(img, output_path, filename):
    if img.dtype == 'int64' or img.dtype == 'int32':
        img = img.astype(np.int16)
    elif img.dtype == 'float64':
        img = img.astype(np.float32)
    full_path = os.path.join(output_path, filename)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)

    # Save 2D images as BMP.
    img_2d = img[:, :, 0] if len(img.shape) == 3 else img
    # No transpose needed - data is already in (H, W) = (row, col) order
    # Normalise to 0-255 for BMP
    vmin, vmax = img_2d.min(), img_2d.max()
    if vmax > vmin:
        img_uint8 = ((img_2d - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    else:
        img_uint8 = np.zeros_like(img_2d, dtype=np.uint8)
    bmp_path = full_path.replace('.nii.gz', '.bmp').replace('.nii', '.bmp')
    Image.fromarray(img_uint8).save(bmp_path)
    print(f'Saved {os.path.basename(bmp_path)} to {output_path}')


def assert_correct_coord_normalization(coords, min_val=-1.0, max_val=1.0, tolerance=0.1):
    """
    Args:
        coords: numpy array of shape (n, dim)
        min_val: minimum allowed value of the normalised coordinates
        max_val: maximum allowed value of the normalised coordinates
        tolerance: allowed overshoot beyond min_val/max_val (e.g. 0.1 for 10%)
    """
    # t_min = min_val - tolerance
    # t_max = max_val + tolerance
    t_min = min_val
    t_max = max_val
    
    if coords.shape[1] == 3:
        min_x, min_y, min_z = coords.min(axis=0)
        max_x, max_y, max_z = coords.max(axis=0)
        assert min_x >= t_min, f"min_x = {min_x} is less than {t_min}"
        assert max_x <= t_max, f"max_x = {max_x} is greater than {t_max}"
        assert min_y >= t_min, f"min_y = {min_y} is less than {t_min}"
        assert max_y <= t_max, f"max_y = {max_y} is greater than {t_max}"
        assert min_z >= t_min, f"min_z = {min_z} is less than {t_min}"
        assert max_z <= t_max, f"max_z = {max_z} is greater than {t_max}"
    else:
        min_x, min_y = coords.min(axis=0)
        max_x, max_y = coords.max(axis=0)
        assert min_x >= t_min, f"min_x = {min_x} is less than {t_min}"
        assert max_x <= t_max, f"max_x = {max_x} is greater than {t_max}"
        assert min_y >= t_min, f"min_y = {min_y} is less than {t_min}"
        assert max_y <= t_max, f"max_y = {max_y} is greater than {t_max}"

# Wraps a 2D array with the get_fdata()/affine/shape accessors the loaders call on every modality.
class Simple2DImage:
    def __init__(self, data, affine=None):
        self._data = data
        self.affine = affine

    @property
    def shape(self):
        return self._data.shape
        
    def get_fdata(self):
        return self._data


# add background halo to segmentation to allow masking of the brain in the postprsocessing step


    



def compute_metrics(
    args,
    pred,
    # affine,
    df_row_dict,
    epoch=0,
    split='train',
    reg_type='Rigid',
    bg_label=None,
    tb_writer=None,
    baseline_volume=None,
    gt_baseline_row=None,       # NEW: row dict of the GT baseline visit
    return_images=False,        # NEW: if True, return image arrays for tiling
    patient_stats=None,         # NEW: dict of patient-level min/max stats
):
    """
    Compute metrics and log images + difference maps to TensorBoard.

    Images logged per modality per visit
    -------------------------------------
    Always (intra-visit differences):
      {split}/{eye_id}/{mod}/{visit_id}_pred        predicted current visit
      {split}/{eye_id}/{mod}/{visit_id}_ref         GT current visit
      {split}/{eye_id}/{mod}/{visit_id}_diff_pred_gt  pred minus GT (intensity images)
      {split}/{eye_id}/{mod}/{visit_id}_diff_pred_gt_seg  TP/FP/FN map (seg only)

    When baseline_volume is provided (differences wrt predicted baseline, with the aim of understanding whether the model is wrongly predicting always the same images regardless of time or not):
      {split}/{eye_id}/longitudinal_diff/{mod}/{visit_id}         intensity diff
      {split}/{eye_id}/longitudinal_change/{mod}/{visit_id}       RGB change map (seg)

    When gt_baseline_row is provided (GT-level difference maps, new):
      {split}/{eye_id}/gt_longitudinal_diff/{mod}/{visit_id}      pred_current - GT_baseline (FAF)
      {split}/{eye_id}/gt_longitudinal_change/{mod}/{visit_id}    pred_current vs GT_baseline (seg)
      {split}/{eye_id}/gt_gt_change/{mod}/{visit_id}              GT_current vs GT_baseline (seg)

    Args:
        args:             experiment config dict
        pred:             INR output, (H, W, C) for 2D or (H, W, Z, C) for 3D
        affine:           affine matrix (np.ndarray)
        df_row_dict:      current visit row as dict
        epoch:            training epoch (used in filenames and TB step)
        split:            'train' | 'val'
        reg_type:         '2D' registration type (unused when commented out)
        bg_label:         segmentation background label index
        tb_writer:        TensorBoard SummaryWriter or None
        baseline_volume:  model prediction at baseline age, same shape as pred, or None
        gt_baseline_row:  row dict of the chronologically first visit of this patient-eye, or None
    """
    pred = typecheck_img(pred)
    if baseline_volume is not None and hasattr(baseline_volume, 'cpu'):
        baseline_volume = baseline_volume.cpu().numpy()

    # Ensure 4×4 affine
    # if affine.shape != (4, 4):
    #     affine = np.eye(4)

    id_col = args['dataset'].get('id_column', 'subject_id')
    eye_id = str(df_row_dict.get(id_col, 'unknown'))

    if 'Visit_Number' in df_row_dict:
        visit_id = f"V{df_row_dict['Visit_Number']}"
    elif 'Visit_ID' in df_row_dict:
        visit_id = f"VID{df_row_dict['Visit_ID']}"
    elif 'Visit' in df_row_dict:
        visit_id = f"V{df_row_dict['Visit']}"
    else:
        visit_id = 'V0'

    sub_id = f"{eye_id}_{visit_id}"
    metrics = {'Subject': sub_id, 'PSNR': [], 'SSIM': [], 'LPIPS': [], 'DICE': [], 'Precision': [], 'Recall': [], 'IoU': [], 'HD': [], 'LOSS': []}
    modalities = args['dataset']['modalities']
    recon_modalities = reconstruction_modalities(args)
    recon_channels = reconstruction_channel_map(args)
    seg_modality = segmentation_modality(args)
    primary_modality = primary_reconstruction_modality(args)
    for key in recon_modalities:
        for metric_name in ('PSNR', 'SSIM', 'LPIPS'):
            metrics[f'{modality_metric_prefix(key)}_{metric_name}'] = []

    if bg_label is None and args['dataset'].get('label_names') and 'BG' in args['dataset']['label_names']:
        bg_label = args['dataset']['label_names'].index('BG')
    elif bg_label is None:
        bg_label = 0

    has_seg = args['inr_decoder']['out_dim'][-1] > 0
    img_dict = {}

    for i, mod in enumerate(modalities):
        is_seg = has_seg and mod == seg_modality
        is_ml_seg = is_seg and is_multilabel_seg(args)
        ref_path = df_row_dict[mod]
        mod_imgs = {}

        # Load GT current visit normalised between [0,1] (or multi-label (H,W,K) with -1 outside OCT FOV)
        oct_col = oct_fov_column_name(args)
        oct_path = df_row_dict.get(oct_col) if oct_col else None
        if is_ml_seg:
            ref_data = load_multilabel_seg_modality(ref_path, args=args, oct_fov_path=oct_path)
        else:
            ref_data = load_2d_modality(ref_path, is_seg, patient_stats=patient_stats,
                                        mod_index=recon_channels.get(mod, 0), args=args)

        # Crop reference using sampling_bbox if specified
        sampling_bbox = args['dataset'].get('sampling_bbox')
        if sampling_bbox is not None:
            h_ref, w_ref = ref_data.shape[:2]
            if len(sampling_bbox) == 2:
                w_box, h_box = sampling_bbox
                x_min = (w_ref - w_box) // 2
                y_min = (h_ref - h_box) // 2
                x_max = x_min + w_box - 1
                y_max = y_min + h_box - 1
            elif len(sampling_bbox) == 4:
                x_min, y_min, x_max, y_max = sampling_bbox
            ref_data = ref_data[y_min:y_max+1, x_min:x_max+1]

        # Inference output is [reconstruction channels, hard segmentation, soft segmentation].
        if is_ml_seg:
            sr_dims = len(recon_modalities)
            n_seg_ch = int(args['inr_decoder']['out_dim'][-1])
            pred_data = pred[..., sr_dims:sr_dims + n_seg_ch].astype(np.float32)
        elif is_seg:
            sr_dims = len(recon_modalities)
            pred_data = pred[..., sr_dims].astype(np.float32)
        else:
            pred_data = pred[..., recon_channels[mod]].astype(np.float32)

        # Centre crop reference to match prediction spatial shape if they differ
        if ref_data.shape[:2] != pred_data.shape[:2]:
            H_ref, W_ref = ref_data.shape[:2]
            H_pred, W_pred = pred_data.shape[:2]
            h_start = max(0, (H_ref - H_pred) // 2)
            w_start = max(0, (W_ref - W_pred) // 2)
            ref_data = ref_data[h_start:h_start + H_pred, w_start:w_start + W_pred]
            if ref_data.shape[:2] != pred_data.shape[:2]:
                H_ref_new, W_ref_new = ref_data.shape[:2]
                h_start_pred = max(0, (H_pred - H_ref_new) // 2)
                w_start_pred = max(0, (W_pred - W_ref_new) // 2)
                pred_data = pred_data[h_start_pred:h_start_pred + H_ref_new, w_start_pred:w_start_pred + W_ref_new]

        # Optional METRIC-GRID resize: generate at the checkpoint's native world_bbox, then score
        # on a fixed grid (dataset.metric_resize, e.g. 512 -> 256) to match another model's metric
        # resolution (ImageFlowNet: crop620 -> 256). Resize COPIES only -- pred_data/ref_data stay
        # native for the figures/saves/dumps below. Both pred and GT go to the same grid.
        _mres = args['dataset'].get('metric_resize')
        if _mres is not None:
            _tgt = (int(_mres[0]), int(_mres[1]))
            if is_ml_seg:
                pred_m = (pred_data if pred_data.shape[:2] == _tgt
                          else np.stack([_resize_2d(pred_data[..., c], _tgt, seg=True)
                                         for c in range(pred_data.shape[-1])], axis=-1))
                ref_m = (ref_data if ref_data.shape[:2] == _tgt
                         else np.stack([_resize_2d(ref_data[..., c], _tgt, seg=True)
                                        for c in range(ref_data.shape[-1])], axis=-1))
            else:
                pred_m = pred_data if pred_data.shape == _tgt else _resize_2d(pred_data, _tgt, seg=is_seg)
                ref_m = ref_data if ref_data.shape == _tgt else _resize_2d(ref_data, _tgt, seg=is_seg)
        else:
            pred_m, ref_m = pred_data, ref_data

        # Metrics --> always computed between predicted current visit and corresponding GT current visit
        if not is_seg:
            prefix = modality_metric_prefix(mod)
            masked_mods = set(args.get('optimizer', {}).get('mask_zero_padding_modalities') or [])
            eval_pred, eval_ref = pred_m, ref_m
            if mod in masked_mods:
                valid_fov = eval_ref > 1.0e-6
                if valid_fov.any() and not valid_fov.all():
                    eval_pred = np.where(valid_fov, eval_pred, 0.0).astype(np.float32)
                    mse_fov = float(np.mean(np.square(eval_pred[valid_fov] - eval_ref[valid_fov])))
                    psnr_value = float(100.0 if mse_fov <= 1.0e-12 else -10.0 * np.log10(mse_fov))
                else:
                    psnr_value = psnr_metric(eval_pred, eval_ref, data_range=1.0)
            else:
                psnr_value = psnr_metric(eval_pred, eval_ref, data_range=1.0)
            ssim_value = ssim_metric(eval_pred, eval_ref, data_range=1.0)
            metrics[f'{prefix}_PSNR'].append(psnr_value)
            metrics[f'{prefix}_SSIM'].append(ssim_value)
            if mod == primary_modality:
                metrics['PSNR'].append(psnr_value)
                metrics['SSIM'].append(ssim_value)
            _lp = _lpips_score(eval_pred, eval_ref)
            if _lp is not None:
                metrics[f'{prefix}_LPIPS'].append(_lp)
                if mod == primary_modality:
                    metrics['LPIPS'].append(_lp)
        elif is_ml_seg:
            ml_names = multilabel_names(args)
            seg_m = compute_multilabel_seg_metrics(pred_m, ref_m, ml_names)
            metrics['DICE'].append(seg_m['DICE'])
            metrics['Precision'].append(seg_m['Precision'])
            metrics['Recall'].append(seg_m['Recall'])
            metrics['IoU'].append(seg_m['IoU'])
            metrics['HD'].append(seg_m['HD'])
            for lbl, sub_d in seg_m['per_class'].items():
                lpfx = modality_metric_prefix(lbl)
                for mk in ('DICE', 'Precision', 'Recall', 'IoU', 'HD'):
                    metrics[f'{lpfx}_{mk}'] = [sub_d[mk]]
        else:
            seg_m = compute_seg_overlap_metrics(pred_m, ref_m, bg_label)
            metrics['DICE'].append(seg_m['DICE'])
            metrics['Precision'].append(seg_m['Precision'])  # TP/(TP+FP): drops with false positives
            metrics['Recall'].append(seg_m['Recall'])        # TP/(TP+FN): drops with missed GA
            metrics['IoU'].append(seg_m['IoU'])
            metrics['HD'].append(seg_m['HD'])                # Hausdorff distance (grid px)

        # Prepare 2D/RGB display & binary union masks so multi-label (H,W,K) never hits matplotlib RGBA bug
        if is_ml_seg:
            valid_vis = ref_data[..., 0] >= 0.0
            pred_vis = _multilabel_seg_to_rgb(pred_data, valid_mask=valid_vis)
            ref_vis = _multilabel_seg_to_rgb(ref_data, valid_mask=valid_vis)
            pred_bin = ((pred_data > 0.5).any(axis=-1) & valid_vis).astype(np.float32)
            ref_bin = ((ref_data > 0.5).any(axis=-1) & valid_vis).astype(np.float32)
        else:
            pred_vis, ref_vis = pred_data, ref_data
            pred_bin, ref_bin = pred_data, ref_data

        # File saves
        if args.get('save_imgs', {}).get(split, False):
            save_img(pred_bin if is_ml_seg else pred_data, args['output_dir'],
                     f'{split}/{eye_id}/{mod}_{visit_id}_ep={epoch}.bmp')
            save_img(ref_bin if is_ml_seg else ref_data, args['output_dir'],
                     f'{split}/{eye_id}/{mod}_{visit_id}_ref.bmp')

        # Image Collection for Tiling
        if return_images:
            mod_imgs['pred'] = pred_vis  # predicted current visit
            mod_imgs['ref'] = ref_vis    # GT current visit
            if is_ml_seg:
                mod_imgs['pred_union'] = pred_bin
                mod_imgs['ref_union'] = ref_bin
                mod_imgs['valid_fov'] = valid_vis
            if not is_seg:
                mod_imgs['diff_intra'] = _signed_diff_map_gray(pred_data, ref_data)
            else:
                mod_imgs['diff_intra'] = _seg_tpfpfn_map(pred_bin, ref_bin)

        # Individual TensorBoard Logging (skip if tiling)
        if tb_writer is not None and not return_images:
            tb_writer.add_image(
                f'{split}/{eye_id}/{mod}/{visit_id}_pred',
                _to_tb(pred_vis, is_seg), epoch,
                dataformats='HWC' if pred_vis.ndim == 3 else 'HW')
            tb_writer.add_image(
                f'{split}/{eye_id}/{mod}/{visit_id}_ref',
                _to_tb(ref_vis, is_seg), epoch,
                dataformats='HWC' if ref_vis.ndim == 3 else 'HW')

            if not is_seg:
                tb_writer.add_image(
                    f'{split}/{eye_id}/{mod}/{visit_id}_diff_pred_gt',
                    _signed_diff_map_gray(pred_data, ref_data), epoch, dataformats='HWC')
            else:
                tb_writer.add_image(
                    f'{split}/{eye_id}/{mod}/{visit_id}_diff_pred_gt_seg',
                    _seg_tpfpfn_map(pred_bin, ref_bin), epoch, dataformats='HWC')

        # Longitudinal Difference Maps --> comparison between model's current predicted visit and the predicted baseline visit --> to see if the model is learning temporal dynamics or just predicting the same image across different timepoints
        if baseline_volume is not None:
            sr_dims = len(recon_modalities)
            base_n_seg_classes = baseline_volume.shape[-1] - sr_dims - 1

            if not is_seg:
                base_mod = baseline_volume[..., recon_channels[mod]].astype(np.float32)
                diff_long = _signed_diff_map_gray(pred_data, base_mod)  # difference map between predicted current visit and predicted baseline visit
                if return_images: mod_imgs['diff_long'] = diff_long
                if tb_writer is not None and not return_images:
                    tb_writer.add_image(f'{split}/{eye_id}/longitudinal_diff/{mod}/{visit_id}', diff_long, epoch, dataformats='HW')
            else:
                if is_ml_seg:
                    n_seg_ch = int(args['inr_decoder']['out_dim'][-1])
                    base_mask = (baseline_volume[..., sr_dims:sr_dims + n_seg_ch] > 0.5).any(axis=-1).astype(np.float32)
                    change_rgb = _seg_change_map(pred_bin, base_mask)
                else:
                    if base_n_seg_classes > 0:
                        base_mask = baseline_volume[..., sr_dims].astype(np.float32)
                    else:
                        base_mask = (baseline_volume[..., sr_dims] > 0).astype(np.float32)
                    change_rgb = _seg_change_map(pred_data, base_mask)
                if return_images: mod_imgs['change_long'] = change_rgb
                if tb_writer is not None and not return_images:
                    tb_writer.add_image(f'{split}/{eye_id}/longitudinal_change/{mod}/{visit_id}', change_rgb, epoch, dataformats='HWC')

        # GT-level difference maps (new)
        if gt_baseline_row is not None:
            gt_base_path = gt_baseline_row.get(mod, None)
            if gt_base_path is not None:
                if is_ml_seg:
                    base_oct_p = gt_baseline_row.get(oct_col) if oct_col else None
                    gt_base_raw = load_multilabel_seg_modality(gt_base_path, args=args, oct_fov_path=base_oct_p)
                    gt_base_data = ((gt_base_raw > 0.5).any(axis=-1) & (gt_base_raw[..., 0] >= 0.0)).astype(np.float32)
                else:
                    gt_base_data = load_2d_modality(gt_base_path, is_seg, patient_stats=patient_stats,
                                                    mod_index=recon_channels.get(mod, 0), args=args)

                # Crop baseline using sampling_bbox if specified
                if sampling_bbox is not None:
                    h_gt, w_gt = gt_base_data.shape[:2]
                    if len(sampling_bbox) == 2:
                        w_box, h_box = sampling_bbox
                        x_min = (w_gt - w_box) // 2
                        y_min = (h_gt - h_box) // 2
                        x_max = x_min + w_box - 1
                        y_max = y_min + h_box - 1
                    elif len(sampling_bbox) == 4:
                        x_min, y_min, x_max, y_max = sampling_bbox
                    gt_base_data = gt_base_data[y_min:y_max+1, x_min:x_max+1]

                # Centre crop baseline to match prediction shape if they differ
                cur_pred_cmp = pred_bin if is_ml_seg else pred_data
                cur_ref_cmp = ref_bin if is_ml_seg else ref_data
                if gt_base_data.shape[:2] != cur_pred_cmp.shape[:2]:
                    H_gt, W_gt = gt_base_data.shape[:2]
                    H_pred, W_pred = cur_pred_cmp.shape[:2]
                    h_start = max(0, (H_gt - H_pred) // 2)
                    w_start = max(0, (W_gt - W_pred) // 2)
                    gt_base_data = gt_base_data[h_start:h_start + H_pred, w_start:w_start + W_pred]
                    if gt_base_data.shape[:2] != cur_pred_cmp.shape[:2]:
                        H_gt_new, W_gt_new = gt_base_data.shape[:2]
                        h_start_pred = max(0, (H_pred - H_gt_new) // 2)
                        w_start_pred = max(0, (W_pred - W_gt_new) // 2)
                        cur_pred_cmp = cur_pred_cmp[h_start_pred:h_start_pred + H_gt_new, w_start_pred:w_start_pred + W_gt_new]
                        if cur_ref_cmp.shape[:2] != cur_pred_cmp.shape[:2]:
                            cur_ref_cmp = cur_ref_cmp[h_start_pred:h_start_pred + H_gt_new, w_start_pred:w_start_pred + W_gt_new]

                if not is_seg:
                    diff_gt_base = _signed_diff_map_gray(cur_pred_cmp, gt_base_data)
                    diff_gt_gt = _signed_diff_map_gray(cur_ref_cmp, gt_base_data)
                    if return_images:
                        mod_imgs['gt_long_diff'] = diff_gt_base
                        mod_imgs['gt_gt_diff'] = diff_gt_gt
                    if tb_writer is not None and not return_images:
                        tb_writer.add_image(f'{split}/{eye_id}/gt_longitudinal_diff/{mod}/{visit_id}', diff_gt_base, epoch, dataformats='HW')
                        tb_writer.add_image(f'{split}/{eye_id}/gt_gt_diff/{mod}/{visit_id}', diff_gt_gt, epoch, dataformats='HW')
                else:
                    change_gt_base = _seg_change_map(cur_pred_cmp, gt_base_data)
                    if return_images: mod_imgs['gt_long_change'] = change_gt_base
                    if tb_writer is not None and not return_images:
                        tb_writer.add_image(f'{split}/{eye_id}/gt_longitudinal_change/{mod}/{visit_id}', change_gt_base, epoch, dataformats='HWC')

                    gt_gt_change = _seg_change_map(cur_ref_cmp, gt_base_data)
                    if return_images: mod_imgs['gt_gt_change'] = gt_gt_change
                    if tb_writer is not None and not return_images:
                        tb_writer.add_image(f'{split}/{eye_id}/gt_gt_change/{mod}/{visit_id}', gt_gt_change, epoch, dataformats='HWC')
            
        img_dict[mod] = mod_imgs

    # Held-out objective: reconstruction MSE recovered from PSNR, plus 1-Dice when a segmentation
    # target exists. Reconstruction-only datasets therefore retain checkpoint selection and logging.
    recon_psnr = [value for key in recon_modalities
                  for value in metrics[f'{modality_metric_prefix(key)}_PSNR']]
    if recon_psnr:
        _srw = float(args['optimizer'].get('outer_sr_weight',
                                           args['optimizer'].get('sr_weight', 1.0)))
        _mse = float(np.mean([10.0 ** (-float(p) / 10.0) for p in recon_psnr]))
        _segloss = 1.0 - float(np.mean(metrics['DICE'])) if metrics['DICE'] else 0.0
        metrics['LOSS'] = [float(_segloss + _srw * _mse)]

    if return_images:
        return metrics, img_dict
    return metrics


# ------------------------------------------------------------
# Private helpers, all pure functions, no side effects
# ------------------------------------------------------------

def _minmax(x: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]. Returns zeros if range is zero."""
    mn, mx = x.min(), x.max()
    if mx > mn:
        return (x - mn) / (mx - mn)
    return np.zeros_like(x)


def center_crop_2d(img: np.ndarray, sampling_bbox) -> np.ndarray:
    """Centre-crop a 2D (H, W) or 3D (H, W, C) array using sampling_bbox."""
    if sampling_bbox is None:
        return img
    h, w = img.shape[:2]
    if len(sampling_bbox) == 2:
        w_box, h_box = sampling_bbox
        x_min = (w - w_box) // 2
        y_min = (h - h_box) // 2
        x_max = x_min + w_box - 1
        y_max = y_min + h_box - 1
    elif len(sampling_bbox) == 4:
        x_min, y_min, x_max, y_max = sampling_bbox
    else:
        return img
    return img[y_min:y_max+1, x_min:x_max+1]

def _to_tb(img: np.ndarray, is_seg: bool) -> np.ndarray:
    """Prepare a 2D array for TensorBoard add_image (HW, float32 in [0,1]).

    Intensity (recon) and GT are already in a consistent per-patient [0,1] space (the decoder output
    is clamped to [0,1]; GT is minmax_patient-normalised), so CLIP to [0,1] rather than re-applying a
    per-image min-max stretch. Per-image min-max put GT and prediction on different scales and
    visually hid low-contrast / off-intensity reconstructions; clipping keeps them on the same scale
    and consistent with the composite figures (which use fixed vmin=0, vmax=1). `is_seg` is kept for
    signature compatibility, segmentation masks are already {0,1} so clipping is a no-op for them.
    """
    img = img.astype(np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    return img.clip(0, 1)


def _signed_diff_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Returns (a - b) mapped to an RGB image using a Blue-White-Red (bwr) diverging colormap.
    No change (0.0) is mapped to white, positive changes to red, and negative to blue.
    Both inputs should already be in [0, 1].
    """
    diff = a.astype(np.float32) - b.astype(np.float32)
    diff = np.clip(diff, -1.0, 1.0)
    
    h, w = diff.shape[:2]
    rgb = np.ones((h, w, 3), dtype=np.float32)
    
    # Positive differences (0 to 1) -> transition from white [1, 1, 1] to red [1, 0, 0]
    pos_mask = diff > 0
    if np.any(pos_mask):
        val = diff[pos_mask]
        rgb[pos_mask, 1] = 1.0 - val # G decreases
        rgb[pos_mask, 2] = 1.0 - val # B decreases
        
    # Negative differences (-1 to 0) -> transition from white [1, 1, 1] to blue [0, 0, 1]
    neg_mask = diff < 0
    if np.any(neg_mask):
        val = -diff[neg_mask]
        rgb[neg_mask, 0] = 1.0 - val # R decreases
        rgb[neg_mask, 1] = 1.0 - val # G decreases
        
    return rgb


def _signed_diff_map_gray(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Returns (a - b) mapped to [0, 1] where 0.5 = no change.
    Both inputs should already be in [0, 1].
    """
    diff = a.astype(np.float32) - b.astype(np.float32)
    return ((diff + 1.0) / 2.0).clip(0.0, 1.0).astype(np.float32)



def _seg_tpfpfn_map(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    RGB map comparing predicted segmentation to GT for the SAME visit.
      Green  [0.2, 0.8, 0.4], True positive  (pred=GA, GT=GA)
      Red    [0.9, 0.1, 0.1], False positive  (pred=GA, GT=BG)
      Blue   [0.2, 0.4, 0.9], False negative  (pred=BG, GT=GA)
      Black  [0,   0,   0  ], True negative   (pred=BG, GT=BG)
    Both pred and ref are expected to be float arrays with 0=BG, >0=GA.
    Returns (H, W, 3) float32.
    """
    p = (pred > 0).astype(bool)
    r = (ref  > 0).astype(bool)
    rgb = np.zeros((*pred.shape[:2], 3), dtype=np.float32)
    rgb[p  & r ] = [0.2, 0.8, 0.4]   # TP
    rgb[p  & ~r] = [0.9, 0.1, 0.1]   # FP
    rgb[~p & r ] = [0.2, 0.4, 0.9]   # FN
    return rgb


def _seg_change_map(current: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """
    RGB map comparing current segmentation to a baseline segmentation.
      Green, stable GA (both current and baseline positive)
      Red, new / grown GA (current positive, baseline negative)
      Blue, resolved GA (current negative, baseline positive)
      Black, stable background
    Returns (H, W, 3) float32.
    """
    c = (current  > 0).astype(bool)
    b = (baseline > 0).astype(bool)
    rgb = np.zeros((*current.shape[:2], 3), dtype=np.float32)
    rgb[c  & b ] = [0.2, 0.8, 0.4]   # stable GA
    rgb[c  & ~b] = [0.9, 0.1, 0.1]   # new / grown GA
    rgb[~c & b ] = [0.2, 0.4, 0.9]   # resolved GA
    return rgb


def _match_geometry(data: np.ndarray, is_seg: bool, args: dict) -> np.ndarray:
    """Apply the training crop/resize so reference images and predictions share a field of view.

    With sampling_bbox set and no crop_before_resize, geometry is unchanged here and the caller
    performs the corresponding crop. Masks use nearest-neighbour resampling; images use bilinear.
    """
    ds = args.get('dataset', {}) if args else {}
    wb = ds.get('world_bbox')
    if not wb:
        return data
    wb = (int(wb[0]), int(wb[1]))  # PIL (width, height)
    resample = Image.Resampling.NEAREST if is_seg else Image.Resampling.BILINEAR
    crop_pre = ds.get('crop_before_resize')
    if crop_pre is not None:
        cw, ch = int(crop_pre[0]), int(crop_pre[1])
        H, W = data.shape[:2]
        left, top = (W - cw) // 2, (H - ch) // 2
        data = data[top:top + ch, left:left + cw]
        data = np.asarray(Image.fromarray(data.astype(np.float32)).resize(wb, resample),
                          dtype=np.float32)
    elif ds.get('sampling_bbox') is None:
        data = np.asarray(Image.fromarray(data.astype(np.float32)).resize(wb, resample),
                          dtype=np.float32)
    return data


def _multilabel_seg_to_rgb(mask_hwk: np.ndarray, valid_mask: np.ndarray = None) -> np.ndarray:
    """Render a multi-label `(H, W, K)` mask into a color-coded `(H, W, 3)` RGB image.

    Palette (first 4 channels): Drusen=gold, HRD=cyan, PED=magenta, RPE=coral-red.
    Co-occurring biomarkers blend additively so overlapping pixels remain clearly visible.
    """
    palette = [
        (0.95, 0.78, 0.15),  # 0: Drusen (gold)
        (0.15, 0.88, 0.95),  # 1: HRD (cyan)
        (0.82, 0.28, 0.92),  # 2: PED (magenta)
        (0.95, 0.25, 0.20),  # 3: RPE loss (red)
        (0.25, 0.85, 0.45),
        (0.35, 0.55, 0.98),
    ]
    H, W = mask_hwk.shape[:2]
    K = mask_hwk.shape[2] if mask_hwk.ndim == 3 else 1
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    if valid_mask is not None:
        rgb[~valid_mask] = 0.08  # faint slate border outside the 3D OCT scan box
    for c in range(K):
        m = (mask_hwk[..., c] > 0.5)
        if valid_mask is not None:
            m = m & valid_mask
        if m.any():
            col = np.asarray(palette[c % len(palette)], dtype=np.float32)
            rgb[m] = np.clip(rgb[m] + 0.80 * col, 0.0, 1.0)
    return rgb


def load_multilabel_seg_modality(path: str, args: dict = None, oct_fov_path: str = None) -> np.ndarray:
    """Load `(H, W, K)` multi-label biomarker mask on the configured target grid.

    Pixels outside the registered 3D OCT scan footprint (`enface_oct <= 1e-6`) are marked `-1.0`
    across all K channels so both training (`Criterion`) and evaluation (`compute_metrics`) ignore
    the unacquired superior/inferior SLO strips.
    """
    ch_indices = biomarker_channel_indices(args)
    raw = load_multichannel_biomarker_mask(path, channel_indices=ch_indices)  # (H0, W0, K) in {0, 1}
    if args is not None:
        slices = [_match_geometry(raw[..., c], is_seg=True, args=args) for c in range(raw.shape[-1])]
        data = np.stack([(s > 0.5).astype(np.float32) for s in slices], axis=-1)
    else:
        data = (raw > 0.5).astype(np.float32)

    # Resolve sibling enface OCT FOV mask if oct_fov_column is enabled
    if oct_fov_path is None and args is not None and oct_fov_column_name(args):
        bn = os.path.basename(path)
        if bn.startswith('registered_biomarkers_'):
            cand = os.path.join(os.path.dirname(path), bn.replace('registered_biomarkers_', 'registered_enface_oct_', 1))
            if os.path.isfile(cand):
                oct_fov_path = cand

    if oct_fov_path is not None and os.path.isfile(str(oct_fov_path)):
        fov = load_enface_oct_fov_mask(oct_fov_path)
        if args is not None:
            fov = _match_geometry(fov, is_seg=True, args=args)
        if fov.shape == data.shape[:2]:
            data[fov <= 0.5, :] = -1.0

    if args is not None and args.get('dataset', {}).get('canonicalize_laterality', False):
        pu = path.upper()
        base = os.path.basename(pu)
        stem = base[:-7] if base.endswith('.NII.GZ') else os.path.splitext(base)[0]
        if '/OS/' in pu or '_OS_' in base or stem.endswith('_OS'):
            data = data[:, ::-1, :].copy()
    return data.astype(np.float32)


def compute_multilabel_seg_metrics(pred_hwk: np.ndarray, ref_hwk: np.ndarray, label_names: list,
                                   skip_hd: bool = False) -> dict:
    """Compute per-biomarker and macro-averaged overlap metrics strictly within the valid OCT FOV."""
    if pred_hwk.shape != ref_hwk.shape:
        raise ValueError(f"Shape mismatch in multi-label metrics: pred={pred_hwk.shape} vs ref={ref_hwk.shape}")
    valid = ref_hwk[..., 0] >= 0.0
    K = pred_hwk.shape[-1]
    diag = float(np.sqrt(sum(float(d) ** 2 for d in pred_hwk.shape[:2])))
    per_class = {}
    dice_s, prec_s, rec_s, iou_s, hd_s = [], [], [], [], []
    for c in range(K):
        name = label_names[c] if c < len(label_names) else f'BIO{c}'
        pm = (pred_hwk[..., c] > 0.5) & valid
        rm = (ref_hwk[..., c] > 0.5) & valid
        tp = np.count_nonzero(pm & rm)
        fp = np.count_nonzero(pm & (~rm) & valid)
        fn = np.count_nonzero((~pm) & rm & valid)
        d_val = 1.0 if (2 * tp + fp + fn) == 0 else float((2.0 * tp) / (2 * tp + fp + fn))
        p_val = 1.0 if (tp + fp) == 0 else float(tp / (tp + fp))
        r_val = 1.0 if (tp + fn) == 0 else float(tp / (tp + fn))
        i_val = 1.0 if (tp + fp + fn) == 0 else float(tp / (tp + fp + fn))
        if skip_hd:
            h_val = float('nan')
        elif not pm.any() and not rm.any():
            h_val = 0.0
        elif not pm.any() or not rm.any():
            h_val = diag
        else:
            h_val = float(hausdorff_distance(pm, rm))
        per_class[name] = {'DICE': d_val, 'Precision': p_val, 'Recall': r_val, 'IoU': i_val, 'HD': h_val}
        dice_s.append(d_val); prec_s.append(p_val); rec_s.append(r_val); iou_s.append(i_val); hd_s.append(h_val)
    return {
        'DICE': float(np.mean(dice_s)),
        'Precision': float(np.mean(prec_s)),
        'Recall': float(np.mean(rec_s)),
        'IoU': float(np.mean(iou_s)),
        'HD': float(np.nanmean(hd_s)) if not np.all(np.isnan(hd_s)) else 0.0,
        'per_class': per_class,
    }


def load_2d_modality(path: str, is_seg: bool, patient_stats: dict = None, mod_index: int = 0,
                     args: dict = None) -> np.ndarray:
    if is_seg and args is not None and is_multilabel_seg(args):
        return load_multilabel_seg_modality(path, args=args)
    """
    Load a 2D modality from disk. Returns a float32 (H, W) array.
    For intensity images: min-max normalised to [0, 1] using patient_stats if provided,
    otherwise using individual-visit stats.
    For segmentation:    binarised to {0, 1}.

    patient_stats['min']/['max'] may be per-intensity-modality arrays (shape (n_mod,)), the
    same layout produced by Data._compute_patient_stats and used in load_coords_and_values.
    `mod_index` selects this modality's entry so the normalisation matches training exactly
    (the previous scalar form only worked for a single intensity modality and threw for >1).

    `args`: pass the run config so the GT undergoes the SAME crop_before_resize -> resize geometry as
    training (see `_match_geometry`). REQUIRED for any GT used in metrics/figures whenever
    `crop_before_resize` is set, else GT and prediction land on different fields of view.
    """
    data = np.array(load_grayscale_image(path)).astype(np.float32)

    # Match the training/dataset FOV (crop_before_resize -> resize) BEFORE normalise/binarise.
    if args is not None:
        data = _match_geometry(data, is_seg, args)

    # Canonicalize laterality: mirror LEFT (OS) eyes so GT lands in the SAME flipped orientation as the
    # training data (dataset.py). Detected from the path (…/OS/… or …_OS_…). Must match dataset.py's
    # PIL FLIP_LEFT_RIGHT -> horizontal flip = data[:, ::-1].
    if args is not None and args.get('dataset', {}).get('canonicalize_laterality', False):
        pu = path.upper()
        base = os.path.basename(pu)
        stem = base[:-7] if base.endswith('.NII.GZ') else os.path.splitext(base)[0]
        if '/OS/' in pu or '_OS_' in base or stem.endswith('_OS'):
            data = data[:, ::-1].copy()

    if is_seg:
        return (data > 0).astype(np.float32)
    else:
        data = data.astype(np.float32)
        norm_type = args.get('dataset', {}).get('normalize_values', 'minmax') if args is not None else 'minmax'
        if norm_type == 'minmax_global':
            gstats = args.get('dataset', {}).get('global_norm_stats') if args is not None else None
            if gstats is not None and 'min' in gstats and 'max' in gstats:
                mn_arr = np.asarray(gstats['min'], dtype=np.float32).reshape(-1)
                mx_arr = np.asarray(gstats['max'], dtype=np.float32).reshape(-1)
                i = mod_index if 0 <= mod_index < mn_arr.size else 0
                mn, mx = float(mn_arr[i]), float(mx_arr[i])
                if mx > mn:
                    return np.clip((data - mn) / (mx - mn), 0.0, 1.0).astype(np.float32)
                return np.zeros_like(data)
        if norm_type == 'minmax_patient_robust':
            p1, p99 = np.percentile(data, [1, 99])
            if p99 > p1:
                return np.clip((data - float(p1)) / float(p99 - p1), 0.0, 1.0).astype(np.float32)
            return np.zeros_like(data)
        if norm_type == 'ref_match' and patient_stats is not None and 'ref_med' in patient_stats:
            i = mod_index if 0 <= mod_index < np.asarray(patient_stats['ref_med']).size else 0
            ref_med = float(np.asarray(patient_stats['ref_med']).reshape(-1)[i])
            ref_iqr = float(np.asarray(patient_stats['ref_iqr']).reshape(-1)[i])
            ref_p1 = float(np.asarray(patient_stats['ref_p1']).reshape(-1)[i])
            ref_p99 = float(np.asarray(patient_stats['ref_p99']).reshape(-1)[i])
            m_v = float(np.median(data))
            q25, q75 = np.percentile(data, [25, 75])
            s_v = max(float(q75 - q25), 1e-6)
            matched = (data - m_v) / s_v * ref_iqr + ref_med
            denom = ref_p99 - ref_p1 if (ref_p99 - ref_p1) > 0 else 1.0
            return np.clip((matched - ref_p1) / denom, 0.0, 1.0).astype(np.float32)
        if patient_stats is not None and 'min' in patient_stats and 'max' in patient_stats:
            mn_arr = np.asarray(patient_stats['min']).reshape(-1)
            mx_arr = np.asarray(patient_stats['max']).reshape(-1)
            i = mod_index if 0 <= mod_index < mn_arr.size else 0
            mn, mx = float(mn_arr[i]), float(mx_arr[i])
            if mx > mn:
                return np.clip((data - mn) / (mx - mn), 0.0, 1.0)
            else:
                return np.zeros_like(data)
        return _minmax(data)




def compute_dice(pred, ref, bg_label):
    """
    Compute the Dice score between a predicted and a reference segmentation.
    Ignores the background labels 0 and bg_label.
    
    Args:
        pred (np.ndarray): predicted segmentation, shape (X,Y,Z)
        ref (np.ndarray): reference segmentation, shape (X,Y,Z)
        bg_label (int): label value to ignore (in addition to 0)
    
    Returns:
        float: Average Dice score across non-background labels.
    
    Raises:
        ValueError: If input shapes of 'pred' and 'ref' do not match.
    """
    # Ensure that the shapes of pred and ref match
    if pred.shape != ref.shape:
        raise ValueError("The shape of pred and ref must be the same.")
    
    # Compute the union of labels from both pred and ref 
    # so that we don't miss any label that appears in one but not in the other.
    labels = np.union1d(np.unique(pred), np.unique(ref))
    
    # Exclude background labels: both 0 and the provided bg_label.
    labels = labels[(labels != 0) & (labels != bg_label)]
    
    # If no labels remain, either everything is background 
    # or there is no relevant information, return 1.0 (perfect match) or raise an error.
    if len(labels) == 0:
        return 1.0
    
    dice_scores = []
    for label in labels:
        # Create boolean masks for the current label
        pred_mask = (pred == label)
        ref_mask = (ref == label)
        
        # Compute intersection and size of each mask using count_nonzero
        intersection = np.count_nonzero(pred_mask & ref_mask)
        pred_sum = np.count_nonzero(pred_mask)
        ref_sum = np.count_nonzero(ref_mask)
        
        # When both masks are empty, consider the score perfect (dice = 1.0).
        if pred_sum + ref_sum == 0:
            dice = 1.0
        else:
            dice = (2.0 * intersection) / (pred_sum + ref_sum)
        dice_scores.append(dice)
    
    # Return the mean dice over all labels.
    return np.mean(dice_scores)


def compute_seg_overlap_metrics(pred, ref, bg_label):
    """Overlap metrics for the foreground (non-background) labels, averaged over labels.

    Returns a dict with:
      DICE      = 2·TP / (2·TP + FP + FN), overlap; INSENSITIVE to small FP when the GT is large.
      Precision = TP / (TP + FP), drops when there are false positives (e.g. GA predicted
                                              far from the real lesion). Use this to catch the failure
                                              mode Dice hides.
      Recall    = TP / (TP + FN), drops when real GA is missed.
      IoU       = TP / (TP + FP + FN), Jaccard; stricter than Dice.

    Background labels 0 and `bg_label` are ignored, matching compute_dice. When both pred and ref are
    empty for every foreground label, all metrics are 1.0 (a true empty match). When pred predicts
    nothing for a label that IS present in the GT, precision is defined as 1.0 (no false positives)
    while recall is 0.0, so a "predict nothing" degenerate solution shows up as low recall, and a
    "predict everywhere" solution shows up as low precision.
    """
    if pred.shape != ref.shape:
        raise ValueError("The shape of pred and ref must be the same.")
    labels = np.union1d(np.unique(pred), np.unique(ref))
    labels = labels[(labels != 0) & (labels != bg_label)]
    if len(labels) == 0:
        return {'DICE': 1.0, 'Precision': 1.0, 'Recall': 1.0, 'IoU': 1.0, 'HD': 0.0}

    dice_s, prec_s, rec_s, iou_s, hd_s = [], [], [], [], []
    for label in labels:
        pm = (pred == label)
        rm = (ref == label)
        tp = np.count_nonzero(pm & rm)
        fp = np.count_nonzero(pm & ~rm)
        fn = np.count_nonzero(~pm & rm)
        dice_s.append(1.0 if (2 * tp + fp + fn) == 0 else (2.0 * tp) / (2 * tp + fp + fn))
        prec_s.append(1.0 if (tp + fp) == 0 else tp / (tp + fp))
        rec_s.append(1.0 if (tp + fn) == 0 else tp / (tp + fn))
        iou_s.append(1.0 if (tp + fp + fn) == 0 else tp / (tp + fp + fn))
        # Hausdorff distance (grid pixels) with the ImageFlowNet baselines' empty-mask convention: both-empty -> 0;
        # one-empty -> the array diagonal (max possible distance); else skimage HD.
        if not pm.any() and not rm.any():
            hd_s.append(0.0)
        elif not pm.any() or not rm.any():
            hd_s.append(float(np.sqrt(sum(float(d) ** 2 for d in pm.shape))))
        else:
            hd_s.append(float(hausdorff_distance(pm, rm)))
    return {'DICE': float(np.mean(dice_s)), 'Precision': float(np.mean(prec_s)),
            'Recall': float(np.mean(rec_s)), 'IoU': float(np.mean(iou_s)), 'HD': float(np.mean(hd_s))}


def log_metrics(args, metrics, epoch, df=None, split='train', tb_writer=None):
    """
    Log metrics to wandb, TensorBoard and save to disk.
    Deduplicates unqualified PSNR/SSIM/LPIPS aliases when modality-prefixed keys
    (e.g. FAF_PSNR, SLO_PSNR) are already present, and prints a concise summary.
    Metrics JSON saved to disk retains all keys unchanged for downstream scripts.
    """
    modality_keys = sorted({key for entry in metrics for key in entry
                            if re.match(r'^[A-Z0-9_]+_(?:PSNR|SSIM|LPIPS)$', key)})
    biomarker_dice_keys = sorted({key for entry in metrics for key in entry
                                  if re.match(r'^[A-Z0-9_]+_DICE$', key)})
    has_prefixed_recon = len(modality_keys) > 0
    metrics_keys = [] if has_prefixed_recon else ['PSNR', 'SSIM', 'LPIPS']
    metrics_keys += modality_keys
    metrics_keys += ['DICE', 'Precision', 'Recall', 'IoU', 'HD'] + biomarker_dice_keys + ['LOSS']

    primary_mod = primary_reconstruction_modality(args)
    seg_mods = [segmentation_modality(args)] if segmentation_modality(args) is not None else []
    seg_metric_keys = {'DICE', 'Precision', 'Recall', 'IoU', 'HD'}
    wandb_payload = {}  # batch all (metric, modality) values into ONE wd.log call (shared step)
    summary_parts = []

    for metric_key in metrics_keys:
        if metric_key in seg_metric_keys:
            mods_for_metric = seg_mods
        elif metric_key in ('PSNR', 'SSIM', 'LPIPS'):
            mods_for_metric = [primary_mod]
        else:
            mods_for_metric = [None]

        all_vals = []
        for m_sub in metrics:
            if metric_key in m_sub and len(m_sub[metric_key]) > 0:
                all_vals.append(m_sub[metric_key])
        if not all_vals:
            continue

        all_vals = np.array(all_vals)
        means = np.mean(all_vals, axis=0)
        stds = np.std(all_vals, axis=0)

        for i, mod in enumerate(mods_for_metric):
            if i >= len(means):
                break
            m_mean = means[i].item()
            m_std = stds[i].item()
            tag = f"{split}/{metric_key}" if mod is None else f"{split}/{mod}_{metric_key}"
            label = metric_key
            summary_parts.append(f"{label}={m_mean:.3f}±{m_std:.3f}")

            # if args['logging']:
            #    wandb_payload[tag] = m_mean
            if tb_writer is not None:
                tb_writer.add_scalar(tag, m_mean, epoch)

    if summary_parts:
        print(f"[{split} ep={epoch}] " + " | ".join(summary_parts))

    # if args['logging'] and wandb_payload:
        # wandb_payload[f"{split}/epoch"] = epoch
        # wd.log(wandb_payload)  # one batched call (no explicit step; see log_loss note)
    if tb_writer is not None:
        tb_writer.flush()

    # save to disk as json with proper formatting (keeps all raw keys incl. PSNR/SSIM/LPIPS aliases)
    metrics_path = os.path.join(args['output_dir'], f'{split}/{split}_metrics_ep={epoch}.json')
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4, cls=NumpyEncoder)
    if df is not None:
        df.to_csv(os.path.join(args['output_dir'], f'{split}/{split}_df.csv'), index=False)


def log_loss(loss, epoch, split, log=True, tb_writer=None, global_step=None):
    """Log loss components to wandb and TensorBoard (deduplicating single-modality sr_* keys)."""
    def _val(v):
        return v.item() if hasattr(v, 'item') else v

    tb_step = global_step if global_step is not None else epoch
    sr_subkeys = [key for key in loss if key.startswith('sr_')]
    # Only log per-modality sr_* breakdowns when >1 reconstruction modality exists;
    # for single-modality runs loss['sr_faf'] is identical to loss['sr'].
    log_sr_subkeys = sr_subkeys if len(sr_subkeys) > 1 else []

    # if log:
    #    payload = {f"{split}/epoch": epoch}
    #    if 'total' in loss: payload[f"{split}/loss"] = _val(loss['total'])
    #    if 'sr' in loss:    payload[f"{split}/loss_sr"] = _val(loss['sr'])
    #    if 'seg' in loss:   payload[f"{split}/loss_seg"] = _val(loss['seg'])
    #    for k in ['tf_rot', 'tf_trans', 'tf_scale', 'tf']:
    #        if k in loss:
    #            payload[f"{split}/loss_{k}"] = _val(loss[k])
    #    for key in log_sr_subkeys:
    #        payload[f'{split}/loss_{key}'] = _val(loss[key])
        # wd.log(payload)
    # Log to TensorBoard
    if tb_writer is not None:
        keys = ['total', 'sr', 'seg', 'tf', 'tf_rot', 'tf_trans', 'tf_scale'] + log_sr_subkeys
        for key in keys:
            if key in loss:
                tb_writer.add_scalar(f'{split}/loss_{key}', _val(loss[key]), tb_step)
        tb_writer.flush()


def normalize_intensities(values, norm_type, has_seg=True, reconstruction_indices=None):
    """Normalise reconstruction channels independently, leaving segmentation targets unchanged."""
    values = values.copy()
    if reconstruction_indices is None:
        reconstruction_indices = list(range(values.shape[-1] - 1 if has_seg else values.shape[-1]))
    values[..., reconstruction_indices] = np.clip(values[..., reconstruction_indices], 0, None)
    if norm_type == 'minmax':
        values_mod = values[..., reconstruction_indices]
        v_min, v_max = values_mod.min(axis=0), values_mod.max(axis=0)
        denom = v_max - v_min
        denom[denom == 0] = 1.0
        values[..., reconstruction_indices] = (values_mod - v_min) / denom
    elif norm_type == 'zscore':
        values_mod = values[..., reconstruction_indices]
        v_mean, v_std = values_mod.mean(axis=0), values_mod.std(axis=0)
        values[..., reconstruction_indices] = (values_mod - v_mean) / (v_std + 1e-5)
    return values




def fig_to_numpy(fig):
    """Convert a Matplotlib figure to a 3D NumPy array (RGB) for TensorBoard."""
    fig.canvas.draw()
    # Use buffer_rgba for compatibility with Matplotlib 3.8+
    data = np.asarray(fig.canvas.buffer_rgba())
    # Extract RGB channels (discard Alpha)
    rgb_data = data[:, :, :3]
    plt.close(fig)
    return rgb_data


def make_longitudinal_tiled_figure(images_row1, images_row2, labels, row1_name="Prediction", row2_name="Reference", title=None,
                                   row1_sublabels=None, row2_sublabels=None):
    """
    Create a tiled figure with two rows.
    images_row1: list of (H, W) or (H, W, 3) arrays
    images_row2: list of (H, W) or (H, W, 3) arrays
    labels: list of column labels (e.g. visit IDs)
    row1_sublabels / row2_sublabels: optional list of per-column annotation strings
        (e.g. metrics / lesion sizes) drawn under each tile via set_xlabel.
    """
    n_cols = len(images_row1)
    fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 4, 8.6), squeeze=False)

    if title:
        fig.suptitle(title, fontsize=16)

    for c in range(n_cols):
        # Row 1 -- annotation goes into the TITLE (top) so it can never overlap row 2's title.
        img1 = images_row1[c]
        if img1.ndim == 2:
            axes[0, c].imshow(img1, cmap='gray', vmin=0, vmax=1)
        else:
            axes[0, c].imshow(img1)
        t1 = f"{row1_name}\n{labels[c]}"
        if row1_sublabels is not None and c < len(row1_sublabels) and row1_sublabels[c]:
            t1 += f"\n{row1_sublabels[c]}"
        axes[0, c].set_title(t1, fontsize=10)
        axes[0, c].axis('off')

        # Row 2 -- annotation goes UNDER the bottom image (xlabel), no neighbour below it.
        img2 = images_row2[c]
        if img2.ndim == 2:
            axes[1, c].imshow(img2, cmap='gray', vmin=0, vmax=1)
        else:
            axes[1, c].imshow(img2)
        axes[1, c].set_title(f"{row2_name}\n{labels[c]}", fontsize=10)
        axes[1, c].set_xticks([]); axes[1, c].set_yticks([])
        if row2_sublabels is not None and c < len(row2_sublabels) and row2_sublabels[c]:
            axes[1, c].set_xlabel(row2_sublabels[c], fontsize=9)
            for sp in axes[1, c].spines.values():
                sp.set_visible(False)
        else:
            axes[1, c].axis('off')

    plt.tight_layout(h_pad=2.5)
    return fig




def make_interleaved_figure(images, labels, is_gt_flags, title=None, sublabels=None):
    """
    Single-row figure with GT columns (green border) and Pred columns (orange border).

    Args:
        images:       list of (H, W) or (H, W, 3) arrays, sorted chronologically
        labels:       list of column labels (e.g. 'GT@0w', 'Pred@6w', ...)
        is_gt_flags:  list of bool, True for GT columns, False for predicted
        title:        optional figure title
        sublabels:    optional list of per-column captions shown under each panel
                      (e.g. predicted lesion sizes 'Pred 6.42 mm²'); None entries are skipped
    Returns:
        matplotlib Figure
    """
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(n * 3.5, 4), squeeze=False)
    if title:
        fig.suptitle(title, fontsize=14)

    for c in range(n):
        ax = axes[0, c]
        img = images[c]
        if img.ndim == 2:
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        else:
            ax.imshow(img)
        ax.set_title(labels[c], fontsize=9)
        if sublabels is not None and c < len(sublabels) and sublabels[c]:
            color = '#2ecc71' if is_gt_flags[c] else '#e67e22'
            ax.set_xlabel(sublabels[c], fontsize=9, color=color, fontweight='semibold')

        # Hide ticks and labels but keep spines visible for the border
        ax.set_xticks([])
        ax.set_yticks([])

        # Coloured border: green for GT, orange for predictions
        color = '#2ecc71' if is_gt_flags[c] else '#e67e22'
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(3)

    plt.tight_layout()
    return fig
