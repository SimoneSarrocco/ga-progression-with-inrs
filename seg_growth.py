"""Shows where a lesion grew, not only how much. Spatial counterpart to the area plots.

Supports both legacypredicted-only calls and the OMEGA Report 3 four-panel layout:
  (1) Ground-truth GA growth rings on baseline FAF (solid contours at observed visits);
  (2) GAP-INR predicted GA growth rings on baseline FAF, distinguishing:
        - solid contours  ('—') : predictions at observed GT visit weeks
        - dashed contours ('--'): interpolated visits between GT weeks
        - dotted contours (':') : extrapolated future visits beyond last GT visit
      with foveal centre marked ('+');
  (3) Raw GA lesion area A(t) [mm^2] vs weeks (GT vs Observed/LOO, Interp, Extrap);
  (4) Square-root GA lesion area sqrt(A(t)) [mm] vs weeks with OMEGA Report 3 LME fit
      and 95% trajectory band.

Uses numpy and matplotlib only (no torch dependency in the plotting function).
"""
import os
import numpy as np


def save_seg_growth_figure(
    weeks,
    masks,
    out_path=None,
    faf_bg=None,
    title="",
    cmap="viridis",
    area_per_px_mm2=None,
    gt_weeks=None,
    gt_masks=None,
    pred_kinds=None,
    fovea_xy=None,
    lme_band=None,
    return_rgb=False,
    save_disk=True,
):
    """Render per-eye GA growth rings and area trajectories.

    When `gt_weeks` and `gt_masks` are supplied, renders the 4-panel OMEGA Report 3
    comparison figure (GT rings | Pred rings [obs/interp/extrap] | Area mm^2 | sqrt(Area) mm).
    Otherwise falls back to the 3-panel predicted-only figure for backward compatibility.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    if out_path and save_disk:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    weeks = [float(w) for w in weeks]
    masks = [np.asarray(m).astype(bool) for m in masks]
    H, W = masks[0].shape

    has_gt = (gt_weeks is not None) and (gt_masks is not None) and (len(gt_weeks) > 0)
    if has_gt:
        gt_weeks = [float(w) for w in gt_weeks]
        gt_masks = [np.asarray(m).astype(bool) for m in gt_masks]

    all_w = list(weeks) + (list(gt_weeks) if has_gt else [])
    w_min = min(all_w) if all_w else 0.0
    w_max = max(all_w) if (all_w and max(all_w) > w_min) else (w_min + 1.0)
    norm = Normalize(vmin=w_min, vmax=w_max)
    cmapf = plt.get_cmap(cmap)

    bg = np.clip(np.asarray(faf_bg, dtype=float), 0.0, 1.0) if faf_bg is not None else np.zeros((H, W))
    scale = float(area_per_px_mm2) if area_per_px_mm2 is not None else 1.0
    unit_area = "mm²" if area_per_px_mm2 is not None else "px"
    unit_sqrt = "mm" if area_per_px_mm2 is not None else "√px"

    # Legacy 3-panel mode when no GT masks are supplied
    if not has_gt:
        fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8),
                               gridspec_kw={"width_ratios": [1, 1, 1.15]})
        ax[0].imshow(bg, cmap="gray", vmin=0, vmax=1)
        for w, m in zip(weeks, masks):
            if m.any():
                ax[0].contour(m.astype(float), levels=[0.5], colors=[cmapf(norm(w))], linewidths=2.0)
        if fovea_xy is not None:
            ax[0].plot(fovea_xy[0], fovea_xy[1], marker="+", color="#ffeb3b", markersize=10, mew=1.8)
        ax[0].set_title("Predicted GA rings"); ax[0].axis("off")

        onset = np.full((H, W), np.nan, dtype=float)
        for w, m in sorted(zip(weeks, masks), key=lambda x: x[0]):
            onset[m & np.isnan(onset)] = w
        ax[1].imshow(bg, cmap="gray", vmin=0, vmax=1)
        ax[1].imshow(np.ma.masked_invalid(onset), cmap=cmap, norm=norm, alpha=0.88)
        ax[1].set_title("Predicted GA onset week"); ax[1].axis("off")

        sm = cm.ScalarMappable(norm=norm, cmap=cmapf); sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax[:2], fraction=0.046, pad=0.02, location="bottom")
        cbar.set_label("Weeks from baseline")

        areas = np.array([float(m.sum()) * scale for m in masks])
        order = np.argsort(weeks)
        w_s, a_s = np.asarray(weeks)[order], areas[order]
        ax[2].plot(w_s, a_s, "-", color="#d1495b", lw=1.8, zorder=2)
        ax[2].scatter(w_s, a_s, c=w_s, cmap=cmap, norm=norm, s=50, zorder=3, edgecolors="k", linewidths=0.6)
        if len(w_s) >= 2:
            slope_yr = float(np.polyfit(w_s / 52.1775, a_s, 1)[0])
            ax[2].annotate(f"rate ≈ {slope_yr:+.2f} {unit_area}/yr", xy=(0.04, 0.91),
                           xycoords="axes fraction", fontsize=9.5,
                           bbox=dict(boxstyle="round", fc="white", ec="0.75", alpha=0.9))
        ax[2].set_xlabel("Weeks from baseline"); ax[2].set_ylabel(f"GA area ({unit_area})")
        ax[2].set_title("GA area over time"); ax[2].grid(alpha=0.25)
        if title:
            fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
        rgb = _finalize_fig(fig, out_path if save_disk else None, return_rgb=return_rgb)
        return rgb

    # ------------------------------------------------------------------
    # OMEGA Report 3 Four-Panel Comparison Figure (GT vs Pred Rings + A + sqrt(A))
    # ------------------------------------------------------------------
    if pred_kinds is None:
        last_gt = max(gt_weeks)
        gt_set = {round(w, 2) for w in gt_weeks}
        pred_kinds = [
            "obs" if round(w, 2) in gt_set else ("extrap" if w > last_gt + 1e-3 else "interp")
            for w in weeks
        ]
    else:
        pred_kinds = [str(k).lower() for k in pred_kinds]

    fig, ax = plt.subplots(1, 4, figsize=(19.5, 4.9),
                           gridspec_kw={"width_ratios": [1.0, 1.0, 1.12, 1.12]})

    # Panel 0: Ground-Truth Growth Rings
    ax[0].imshow(bg, cmap="gray", vmin=0, vmax=1)
    for w, m in sorted(zip(gt_weeks, gt_masks), key=lambda x: x[0]):
        if m.any():
            ax[0].contour(m.astype(float), levels=[0.5], colors=[cmapf(norm(w))],
                          linewidths=2.2, linestyles="solid")
    if fovea_xy is not None:
        ax[0].plot(fovea_xy[0], fovea_xy[1], marker="+", color="#ffeb3b", markersize=10, mew=1.8)
    ax[0].set_title(f"GT Growth Rings ({len(gt_weeks)} visits)")
    ax[0].axis("off")

    # Panel 1: Predicted Growth Rings (solid = obs/LOO, dashed = interp, dotted = extrap)
    ax[1].imshow(bg, cmap="gray", vmin=0, vmax=1)
    style_map = {
        "obs": ("solid", 2.2, 0.98),
        "loo": ("solid", 2.2, 0.98),
        "interp": ("dashed", 1.9, 0.95),
        "extrap": ("dotted", 2.1, 0.95),
    }
    for w, m, knd in sorted(zip(weeks, masks, pred_kinds), key=lambda x: x[0]):
        if m.any():
            ls, lw, al = style_map.get(knd, ("solid", 1.8, 0.9))
            ax[1].contour(m.astype(float), levels=[0.5], colors=[cmapf(norm(w))],
                          linewidths=lw, linestyles=ls, alpha=al)
    if fovea_xy is not None:
        ax[1].plot(fovea_xy[0], fovea_xy[1], marker="+", color="#ffeb3b", markersize=10, mew=1.8)
    ring_legend = [
        Line2D([0], [0], color="white", lw=2.1, ls="-", label="Pred @ GT wk"),
        Line2D([0], [0], color="white", lw=1.8, ls="--", label="Interpolated"),
        Line2D([0], [0], color="white", lw=2.0, ls=":", label="Extrapolated"),
    ]
    if fovea_xy is not None:
        ring_legend.append(Line2D([0], [0], color="#ffeb3b", lw=0, marker="+", markersize=8, label="Fovea"))
    leg = ax[1].legend(handles=ring_legend, loc="lower right", fontsize=7.8, framealpha=0.65,
                       facecolor="#1a1a1a", labelcolor="white", edgecolor="0.4")
    ax[1].set_title("GAP-INR Growth Rings")
    ax[1].axis("off")

    sm = cm.ScalarMappable(norm=norm, cmap=cmapf); sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax[:2], fraction=0.042, pad=0.02, location="bottom")
    cbar.set_label("Weeks from baseline (shared colour scale)")

    # Prepare GT & Predicted Area / sqrt(Area) arrays
    gt_order = np.argsort(gt_weeks)
    gw = np.asarray(gt_weeks)[gt_order]
    ga = np.asarray([float(gt_masks[i].sum()) * scale for i in gt_order])
    gs = np.sqrt(np.clip(ga, 0.0, None))

    pr_order = np.argsort(weeks)
    pw = np.asarray(weeks)[pr_order]
    pa = np.asarray([float(masks[i].sum()) * scale for i in pr_order])
    ps = np.sqrt(np.clip(pa, 0.0, None))
    pk = [pred_kinds[i] for i in pr_order]

    last_gt_w = float(gw[-1]) if len(gw) else 0.0

    # Panel 2: Raw Area A(t) [mm^2] & Panel 3: Square-Root Area sqrt(A(t)) [mm]
    for p_idx, (gt_y, pr_y, ylabel, panel_title, u_str) in enumerate([
        (ga, pa, f"GA Area ({unit_area})", "Lesion Area A(t)", unit_area),
        (gs, ps, f"√GA Area ({unit_sqrt})", "OMEGA Rpt 3 √Area & LME Fit", unit_sqrt),
    ], start=2):
        axp = ax[p_idx]
        if len(pw) and float(pw.max()) > last_gt_w + 1e-3:
            axp.axvspan(last_gt_w, float(pw.max()) * 1.03, color="#e05a70", alpha=0.09, zorder=0,
                        label="Extrap zone" if p_idx == 2 else None)
            axp.axvline(last_gt_w, color="0.65", lw=1.0, ls="--", zorder=1)

        # Optional LME 95% trajectory band on sqrt(Area) panel
        if p_idx == 3 and lme_band is not None:
            bw = np.asarray(lme_band.get("weeks", []), dtype=float)
            b_mean = np.asarray(lme_band.get("mean", []), dtype=float)
            b_lo = np.asarray(lme_band.get("lo", []), dtype=float)
            b_hi = np.asarray(lme_band.get("hi", []), dtype=float)
            if len(bw) >= 2:
                axp.fill_between(bw, b_lo, b_hi, color="#2a78d6", alpha=0.14, zorder=1, label="GT LME 95% band")
                axp.plot(bw, b_mean, "--", color="#2a78d6", lw=1.4, zorder=2, label="GT LME trend")

        # GT curve & filled black dots
        axp.plot(gw, gt_y, "-", color="#1a1a1a", lw=1.9, zorder=3, label="GT")
        axp.scatter(gw, gt_y, color="#1a1a1a", s=46, marker="o", zorder=5)

        # Continuous GAP-INR curve
        axp.plot(pw, pr_y, "-", color="#d1495b", lw=1.6, alpha=0.85, zorder=4, label="GAP-INR")

        # Distinct marker shapes per prediction regime
        m_obs = [i for i, k in enumerate(pk) if k in ("obs", "loo")]
        m_int = [i for i, k in enumerate(pk) if k == "interp"]
        m_ext = [i for i, k in enumerate(pk) if k == "extrap"]
        if m_obs:
            axp.scatter(pw[m_obs], pr_y[m_obs], facecolors="white", edgecolors="#d1495b",
                        linewidths=1.8, s=50, marker="o", zorder=6, label="Pred @ GT wk")
        if m_int:
            axp.scatter(pw[m_int], pr_y[m_int], color="#d1495b", edgecolors="#7a1324",
                        linewidths=0.7, s=54, marker="^", zorder=6, label="Interp")
        if m_ext:
            axp.scatter(pw[m_ext], pr_y[m_ext], color="#d1495b", edgecolors="#7a1324",
                        linewidths=0.8, s=78, marker="*", zorder=7, label="Extrap")

        # Slope annotation (annualized: 1 yr = 52.1775 wks)
        txt_lines = []
        if len(gw) >= 2 and (gw[-1] > gw[0]):
            s_gt = float(np.polyfit(gw / 52.1775, gt_y, 1)[0])
            txt_lines.append(f"GT: {s_gt:+.2f} {u_str}/yr")
        if len(pw) >= 2 and (pw[-1] > pw[0]):
            s_pr = float(np.polyfit(pw / 52.1775, pr_y, 1)[0])
            txt_lines.append(f"Pred: {s_pr:+.2f} {u_str}/yr")
        if txt_lines:
            axp.annotate("\n".join(txt_lines), xy=(0.03, 0.96), xycoords="axes fraction",
                         va="top", ha="left", fontsize=8.5,
                         bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="0.78", alpha=0.9))

        axp.set_xlabel("Weeks from baseline")
        axp.set_ylabel(ylabel)
        axp.set_title(panel_title)
        axp.grid(alpha=0.25)
        if p_idx == 3:
            axp.legend(loc="lower right", fontsize=7.6, framealpha=0.88)

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)

    return _finalize_fig(fig, out_path if save_disk else None, return_rgb=return_rgb)


def _finalize_fig(fig, out_path=None, return_rgb=False):
    import matplotlib.pyplot as plt
    rgb = None
    if return_rgb:
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        rgb = buf[..., :3].copy()
    if out_path:
        fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return rgb


if __name__ == "__main__":
    # Quick standalone smoke check with synthetic concentric rings
    H = W = 128
    yy, xx = np.ogrid[:H, :W]
    r2 = (xx - 64) ** 2 + (yy - 64) ** 2
    gt_w = [0, 24, 48]
    gt_m = [r2 <= rad ** 2 for rad in (16, 20, 24)]
    pr_w = [0, 12, 24, 36, 48, 60, 72]
    pr_m = [r2 <= rad ** 2 for rad in (16, 18, 20, 22, 24, 26, 28)]
    rgb = save_seg_growth_figure(
        pr_w, pr_m, out_path=None, faf_bg=np.full((H, W), 0.35),
        gt_weeks=gt_w, gt_masks=gt_m, fovea_xy=(64, 64),
        area_per_px_mm2=0.0002, title="Synthetic OMEGA Ring Check",
        return_rgb=True, save_disk=False,
    )
    print("Rendered RGB shape:", None if rgb is None else rgb.shape)
