"""Turn one evaluation directory into the leave-one-out table reported in the paper.

evaluate.py runs this at the end of every evaluation. Call it by hand only to
re-summarise a directory that already exists. It reads files, so it needs no GPU
and never touches the model.

    python summarise_eval.py --eval_dir runs/faf_ga/<run>/evaluation_<timestamp>

INPUT

Files are found by recursive glob, so the names below are a contract. Rename them
and the script finds nothing.

  **/<set>/*metrics*.json      Required. One file per held-out set, written by
                               build_model during validation and test. <set> is the
                               containing directory name and decides how the file is
                               read, so it must follow this naming:
                                 contains "eval"       held-out visits (read)
                                 contains "opt"        fitted visits (skipped)
                                 contains "loo_avg"    pooled copy of the per-position
                                                       files (skipped)
                                 contains "pair_V"     per-pair forecast (skipped; build_model
                                                       writes its own pairwise summary)
                                 starts "val"/"test"   which split the row lands in
                                 "holdout_V<p>"        hold-out position p, 1-indexed
                                                       (absent means a single
                                                       hold-out, the 'last' strategy)
                               The epoch is parsed from the file name ("ep=<n>"), not
                               from the directory. Each JSON holds one record per eye
                               with a "Subject" field (such as EYE09_OS_V2) and one
                               entry per metric.
  **/lesion_areas*.csv         Optional. Adds the GA-area MAE column. Needs the
                               columns Patient_Eye, Set, GT_Area_mm2, Pred_Area_mm2.
                               The epoch comes from the file name ("epoch_<n>").
  **/lesion_monotonicity*.csv  Optional. Adds the monotonicity violation rate.

Passing --data_csv <clinical_metadata.csv> also splits every held-out visit into minor-
and major-growth buckets. Growth is 1 - DSC(previous visit, held-out visit) measured on
the raw ground-truth masks, looked up by eye and visit number. It is therefore a property of the data rather than of
the model, and is directly comparable with the ImageFlowNet baselines. That CSV
needs a ga_mask_path column. Masks are read on the canonical grid: --crop_size 620
centre-crop, then resize to --score_res 512 with nearest neighbour, then binarise
above 127.

OUTPUT

  <eval_dir>/leave_one_out_summary.csv    (leave_one_out_summary_best.csv with
                                           --best_checkpoint)

The same table is printed to stdout. There is one row per (split, group), where
group is one of:

  V<p> (interpolation|extrapolation)   a single hold-out position
  last (extrapolation)                 the single-hold-out run ('<tag> (extrapolation)'
                                       for other single rounds, e.g. test_supportk1)
  interpolation, extrapolation         pooled over positions
  ALL                                  pooled over everything
  minor_growth, major_growth           only with --data_csv

A held-out visit counts as extrapolation when it is the last visit of its own eye,
and as interpolation otherwise. Holding out visit 1 is therefore in the
interpolation bucket although the latent is fitted only on later visits; the V1 row
reports it separately.

Columns are split, group, <metric>_mean and <metric>_se for each of --metrics
(default: DICE Precision Recall IoU HD PSNR SSIM LPIPS LOSS, plus discovered
modality-prefixed metrics such as FAF_PSNR and SLO_PSNR), n_heldout_visits,
areaMAE_mean/_se (lesion-area MAE per bucket), area_MAE_mm2 (lesion-area MAE of
the last hold-out round, on the extrapolation row) and mono_decrease_mm2.

Metrics are aggregated per patient-eye: averaged within an eye first, then mean and
standard error over eyes. So n_heldout_visits is the number of eyes (6 on the test
split), and an eye with more held-out visits does not count for more. The growth
rows are the exception: they pool held-out visits, and n_heldout_visits counts visits.

By default every validation epoch in the directory is pooled, which shows the
training trajectory. Pass --best_checkpoint to report the single best validation
epoch instead. That is the epoch checkpoint_best.pth was saved at, and the number
to quote in a paper.
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd


def _load_metric_json(path):
    """Return (metrics, subjects): metric -> list of per-eye scalars, and the aligned list of
    Subject (eye) ids (same order), from a GAP-INR metrics JSON."""
    d = json.load(open(path))
    out = {}
    subjects = []
    for entry in d:
        subjects.append(str(entry.get("Subject", "")))
        for k, v in entry.items():
            if k == "Subject":
                continue
            # Append NaN (not skip) for empty/None/non-numeric so every metric list stays length-aligned
            # with `subjects` -- the growth buckets index per-eye by position. _mean_se drops the NaNs.
            if isinstance(v, list):
                val = v[0] if len(v) else np.nan
            else:
                val = v
            try:
                out.setdefault(k, []).append(float(val) if val is not None else np.nan)
            except (TypeError, ValueError):
                out.setdefault(k, []).append(np.nan)
    return out, subjects


def _load_mask_512(path, crop, res):
    """Load a GA mask the SAME way the ImageFlowNet baselines' eval_faf_ga.py does: centre-crop `crop` (620) then resize to
    `res` (512) NEAREST, binarise >127. So GAP-INR's growth uses identical masks to ImageFlowNet."""
    from PIL import Image
    m = Image.open(path).convert("L")
    W, H = m.size
    l, t = (W - crop) // 2, (H - crop) // 2
    m = m.crop((l, t, l + crop, t + crop)).resize((res, res), Image.NEAREST)
    return (np.array(m) > 127).astype(np.uint8)


def _dsc(a, b):
    inter = float(np.logical_and(a, b).sum())
    return (2.0 * inter + 1e-12) / (float(a.sum()) + float(b.sum()) + 1e-12)


def _eye_growth(data_csv, crop, res):
    """{eye_id: {visit_number: growth}} with growth = 1 - DSC(previous visit's mask, this visit's
    mask) from the RAW GT masks (the first visit uses its successor). GT-only, so identical across
    methods and matched to the ImageFlowNet baselines' eval_faf_ga.py definition. Keyed by
    Visit_Number, the same number the metric JSONs carry in their Subject field (EYE09_OS_V2)."""
    df = pd.read_csv(data_csv).dropna(subset=["ga_mask_path"])
    out = {}
    for eye, g in df.groupby("Eye_ID"):
        g = g.sort_values("Visit_Number")
        vis = [(int(v), _load_mask_512(p, crop, res)) for v, p in zip(g["Visit_Number"], g["ga_mask_path"])
               if isinstance(p, str) and os.path.exists(p)]
        if len(vis) < 2:
            out[str(eye)] = {v: 0.0 for v, _ in vis}
            continue
        gr = {vis[k][0]: 1.0 - _dsc(vis[k - 1][1], vis[k][1]) for k in range(1, len(vis))}
        gr[vis[0][0]] = 1.0 - _dsc(vis[0][1], vis[1][1])
        out[str(eye)] = gr
    return out


def _eye_of(subject):
    """'EYE09_OS_V2' -> 'EYE09_OS' (the Subject field is per held-out visit)."""
    return re.sub(r"_V[\d.]+$", "", str(subject))


def _visit_of(subject):
    """'EYE09_OS_V2' -> 2, or None when the Subject carries no visit number."""
    m = re.search(r"_V([\d.]+)$", str(subject))
    return int(float(m.group(1))) if m else None


def _subset(r, keep):
    """Copy of a metric record restricted to the entries whose index is in `keep`."""
    keep = sorted(keep)
    out = dict(r)
    out["subjects"] = [r["subjects"][i] for i in keep]
    out["kinds"] = [r["kinds"][i] for i in keep] if "kinds" in r else None
    out["metrics"] = {m: [v[i] for i in keep if i < len(v)] for m, v in r["metrics"].items()}
    return out


def _mean_se(vals):
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return np.nan, np.nan, 0
    se = float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else 0.0
    return float(a.mean()), se, int(a.size)


def _select_best_epoch(rows, criterion="DICE"):
    """Keep only the rows from the single best validation epoch, per split. The best epoch is the one
    whose AGGREGATE held-out DICE (mean over ALL held-out eyes and positions of that split at that
    epoch) is highest -- exactly the criterion build_model uses to save checkpoint_best.pth. So the
    reported numbers are the SELECTED checkpoint's, not an average over the whole training trajectory.

    The chosen epoch is picked by DICE; every other metric (PSNR/SSIM/area) is then read off that same
    epoch, so only DICE carries the (standard early-stopping) selection bias.

    Falls back to keeping a split's rows unchanged (pooled) if its filenames carry no 'ep=' tag.

    Returns (kept_rows, best_epoch_by_split) -- the latter is used to read the SAME epoch's
    lesion-area / monotonicity CSVs, so EVERY reported metric comes from the one selected checkpoint.
    """
    out, best_by_split = [], {}
    for split in sorted({r["split"] for r in rows}):
        srows = [r for r in rows if r["split"] == split]
        epochs = sorted({r["epoch"] for r in srows if r["epoch"] is not None})
        if not epochs:
            print(f"[best_checkpoint] {split}: no 'ep=' in filenames -> keeping pooled rows.")
            out.extend(srows)
            continue
        best_ep, best_agg = None, None
        for ep in epochs:
            vals = [v for r in srows if r["epoch"] == ep for v in r["metrics"].get(criterion, [])]
            if not vals:
                continue
            agg = float(np.mean(vals))
            if best_agg is None or agg > best_agg:
                best_agg, best_ep = agg, ep
        if best_ep is None:           # criterion absent in all JSONs -> keep pooled
            print(f"[best_checkpoint] {split}: '{criterion}' not found -> keeping pooled rows.")
            out.extend(srows)
            continue
        kept = [r for r in srows if r["epoch"] == best_ep]
        best_by_split[split] = best_ep
        npos = len({r["position"] for r in kept})
        print(f"[best_checkpoint] {split}: best epoch = {best_ep} "
              f"(mean {criterion} {best_agg:.4f} over {npos} held-out position(s)).")
        out.extend(kept)
    return out, best_by_split


def main():
    default_metrics = ["DICE", "Precision", "Recall", "IoU", "HD", "PSNR", "SSIM", "LPIPS", "LOSS"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--metrics", nargs="+", default=default_metrics)
    # Optional minor/major GA-growth stratification (ImageFlowNet Table 1 framing). Pass the data
    # CSV (with ga_mask_path) to enable it; growth = 1 - DSC(prev visit, held-out visit) from the GT
    # masks, identical to the ImageFlowNet baselines. Off by default -> existing summary is unchanged.
    ap.add_argument("--data_csv", default=None, help="data CSV to enable minor/major-growth buckets")
    ap.add_argument("--crop_size", type=int, default=620)
    ap.add_argument("--score_res", type=int, default=512)
    ap.add_argument("--growth_thr", type=float, default=0.1, help="major growth if 1-DSC > thr")
    ap.add_argument("--best_checkpoint", action="store_true",
                    help="Report metrics from the SINGLE best validation epoch (reconstructs "
                         "checkpoint_best.pth) instead of POOLING every validation epoch. Per split, "
                         "picks the epoch with the highest aggregate held-out DICE -- the same "
                         "criterion build_model uses to save checkpoint_best.pth -- then reports every "
                         "held-out position's metrics AT that one epoch. Falls back to pooled for any "
                         "split whose metric filenames lack an 'ep=' tag.")
    args = ap.parse_args()

    # 1. Gather held-out metric JSONs by (split, position).
    rows = []  # one row per (split, position) with per-eye metric arrays
    n_pair = 0
    for jp in glob.glob(os.path.join(args.eval_dir, "**", "*metrics*.json"), recursive=True):
        name = os.path.basename(os.path.dirname(jp))
        # held-out sets only: val_eval_holdout_V{p}, test_eval(_test), *_eval*
        m = re.search(r"holdout_V(\d+)", name)
        if "eval" not in name:
            continue
        if "opt" in name:        # skip the observed-visit (opt) sets
            continue
        if "loo_avg" in name:    # pooled copy of the per-position files; counting it would double every visit
            continue
        if "pair_V" in name:     # per-pair forecast: summarised by build_model (leave_one_out_summary_pairwise.csv)
            n_pair += 1
            continue
        split = "val" if name.startswith("val") else ("test" if name.startswith("test") else "other")
        pos = int(m.group(1)) if m else None     # None = single hold-out (e.g. test 'last')
        tag = name.split("_eval_", 1)[1] if "_eval_" in name else ""
        ep_m = re.search(r"ep=(\d+)", os.path.basename(jp))   # epoch is in the FILENAME, not the dir
        epoch = int(ep_m.group(1)) if ep_m else None
        metrics, subjects = _load_metric_json(jp)
        rows.append({"split": split, "position": pos, "epoch": epoch, "tag": tag,
                     "metrics": metrics, "subjects": subjects})
    if n_pair:
        print(f"Skipped {n_pair} per-pair record(s); see leave_one_out_summary_pairwise.csv.")

    if not rows:
        print(f"No held-out metric JSONs found under {args.eval_dir}")
        return

    if args.metrics == default_metrics:
        discovered = sorted({key for row in rows for key in row['metrics']
                             if re.match(r'^[A-Z0-9_]+_(?:PSNR|SSIM|LPIPS|DICE|IoU|Precision|Recall|HD)$', key)})
        args.metrics += [key for key in discovered if key not in args.metrics]

    # --best_checkpoint: collapse each split to its single best validation epoch (reconstructs
    # checkpoint_best.pth) instead of pooling all epochs into the running training-average.
    best_by_split = {}
    if args.best_checkpoint:
        rows, best_by_split = _select_best_epoch(rows)

    # 2. Label every held-out visit. With leave-one-out a visit is extrapolation when it is the LAST
    #    visit of its own eye (the largest position that eye was held out at), otherwise
    #    interpolation, so eyes with fewer visits than the longest one are classified correctly. A
    #    visit listed at two positions (older runs held out the last visit again when an eye had no
    #    visit at a position) is kept once, at its first position. Single hold-out records carry no
    #    position and are extrapolation.
    seen, eye_last, kept = set(), {}, []
    for r in sorted(rows, key=lambda r: (r["position"] is None, r["position"] or 0)):
        keep = []
        for i, s in enumerate(r["subjects"]):
            key = (r["split"], r["epoch"], r["position"] is None, s)
            if key in seen:
                continue
            seen.add(key)
            keep.append(i)
            if r["position"] is not None:
                ek = (r["split"], r["epoch"], _eye_of(s))
                eye_last[ek] = max(eye_last.get(ek, 0), r["position"])
        kept.append(_subset(r, keep))
    rows = [r for r in kept if r["subjects"]]
    for r in rows:
        r["kinds"] = ["extrapolation" if (r["position"] is None or
                                          r["position"] == eye_last[(r["split"], r["epoch"], _eye_of(s))])
                      else "interpolation" for s in r["subjects"]]

    # 3. lesion-area MAE + lesion-size MONOTONICITY (held-out), epoch-consistent with the metrics
    #    above. In --best_checkpoint mode we read ONLY the CSV at each split's selected epoch (so every
    #    reported number is the SAME checkpoint's); otherwise we pool every epoch's rows.
    def _csv_epoch(path):
        mm = re.search(r"epoch_(\d+)", os.path.basename(path))
        return int(mm.group(1)) if mm else None

    def _epoch_consistent_frames(pattern, split):
        """All CSV frames for `split`, restricted to that split's best epoch in --best_checkpoint mode."""
        frames = []
        for cp in glob.glob(os.path.join(args.eval_dir, "**", pattern), recursive=True):
            if args.best_checkpoint and split in best_by_split and _csv_epoch(cp) != best_by_split[split]:
                continue                                  # wrong epoch -> not this checkpoint
            try:
                frames.append(pd.read_csv(cp))
            except Exception:
                pass
        return frames

    area_mae = {}
    for split in ("val", "test"):
        sub = []
        for df in _epoch_consistent_frames("lesion_areas*.csv", split):
            if "Set" not in df.columns or "GT_Area_mm2" not in df.columns:
                continue                                  # e.g. lesion_areas_newvisits_*.csv (no 'Set')
            s = df[df["Set"].astype(str).str.startswith(f"{split}_eval")].dropna(
                subset=["GT_Area_mm2", "Pred_Area_mm2"])
            if len(s):
                sub.append(s)
        if sub:
            alls = pd.concat(sub, ignore_index=True)
            area_mae[split] = float((alls["Pred_Area_mm2"] - alls["GT_Area_mm2"]).abs().mean())

    # lesion-size monotonicity: mean total predicted GA-area DECREASE (mm^2) over each eye's FULL
    # predicted trajectory ('{split}_full' rows). 0 = perfectly non-decreasing (the clinical ideal).
    mono = {}
    for split in ("val", "test"):
        sub = []
        for df in _epoch_consistent_frames("lesion_monotonicity*.csv", split):
            if "Set" not in df.columns or "pred_decrease_mm2" not in df.columns:
                continue
            s = df[df["Set"].astype(str) == f"{split}_full"]
            if len(s):
                sub.append(s)
        if sub:
            alls = pd.concat(sub, ignore_index=True)
            mono[split] = float(alls["pred_decrease_mm2"].astype(float).mean())

    # 4. Build summary rows: per (split, position), and aggregated by kind + overall per split.
    out_rows = []

    def _by_eye(recs, get):
        """{eye_id: [values]} collected across recs; `get(r)` -> (subjects, values) aligned lists.
        The Subject field is per HELD-OUT VISIT (e.g. 'EYE09_OS_V2'); strip the trailing '_V<n>'
        so values are grouped by PATIENT-EYE, giving n = #eyes (=6 on test), not #held-out visits."""
        d = {}
        for r in recs:
            subs, vals = get(r)
            for sid, v in zip(subs, vals):
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    d.setdefault(_eye_of(sid), []).append(float(v))
        return d

    def summarise(label, split, recs, single_holdout=False):
        # PER-PATIENT aggregation: average each metric WITHIN an eye (over that eye's held-out visits
        # in this bucket), THEN mean +/- se OVER EYES. So n = #eyes (=6 on the test set), and no eye
        # with more held-out visits is over-weighted vs one with fewer.
        row = {"split": split, "group": label}
        n = 0
        for m in args.metrics:
            per_eye = [float(np.mean(v)) for v in
                       _by_eye(recs, lambda r, m=m: (r["subjects"], r["metrics"].get(m, []))).values()]
            mu, se, metric_n = _mean_se(per_eye)
            n = max(n, metric_n)
            row[f"{m}_mean"], row[f"{m}_se"] = mu, se
        row["n_heldout_visits"] = n          # per-patient aggregation -> this is the eye count (=6)
        # area_MAE_mm2 comes from the lesion_areas CSV, which holds only the LAST hold-out round (the
        # extrapolation round under leave-one-out), so it belongs to the extrapolation row, and to ALL
        # only when there was a single hold-out. The per-bucket areaMAE_mean below covers every
        # bucket. Monotonicity is trajectory-level: attach to ALL / extrapolation.
        if label == "extrapolation" or (label == "ALL" and single_holdout):
            if split in area_mae:
                row["area_MAE_mm2"] = area_mae[split]
        if label in ("ALL", "extrapolation"):
            if split in mono:
                row["mono_decrease_mm2"] = mono[split]
        # Per-BUCKET area-MAE, ALSO per-eye: mean over each eye's held-out |pred-gt| areas, then over eyes.
        eye_amae = _by_eye(recs, lambda r: (r["subjects"],
                                            [abs(pi - gi) for gi, pi in zip(r["metrics"].get("GT_Area_mm2", []),
                                                                            r["metrics"].get("Pred_Area_mm2", []))]))
        eye_amae = [float(np.mean(v)) for v in eye_amae.values()]
        if eye_amae:
            a_mu, a_se, _ = _mean_se(eye_amae)
            row["areaMAE_mean"], row["areaMAE_se"] = a_mu, a_se
        return row

    def _pos_label(pos, recs):
        if pos is None:
            tags = {r["tag"] for r in recs}
            tag = tags.pop() if len(tags) == 1 else "single"
            return f"{'last' if tag in ('holdout_last', 'test', '') else tag} (extrapolation)"
        kinds = {k for r in recs for k in r["kinds"]}
        return f"V{pos} ({kinds.pop() if len(kinds) == 1 else 'mixed'})"

    for split in sorted({r["split"] for r in rows}):
        srecs = [r for r in rows if r["split"] == split]
        # per position (records without a position are grouped by their tag, e.g. 'last', 'test_supportk1')
        for pos in sorted({r["position"] for r in srecs}, key=lambda x: (x is None, x)):
            precs = [r for r in srecs if r["position"] == pos]
            if pos is None:
                for tag in sorted({r["tag"] for r in precs}):
                    trecs = [r for r in precs if r["tag"] == tag]
                    out_rows.append(summarise(_pos_label(None, trecs), split, trecs))
            else:
                out_rows.append(summarise(_pos_label(pos, precs), split, precs))
        # grouped interpolation / extrapolation + overall, from the per-position records when there
        # are any (leave-one-out), else from the single hold-out records (holdout_strategy last).
        posrecs = [r for r in srecs if r["position"] is not None]
        grouprecs = posrecs if posrecs else srecs
        for kind in ("interpolation", "extrapolation"):
            krecs = [_subset(r, [i for i, k in enumerate(r["kinds"]) if k == kind]) for r in grouprecs]
            krecs = [r for r in krecs if r["subjects"]]
            if krecs:
                out_rows.append(summarise(kind, split, krecs))
        # overall
        out_rows.append(summarise("ALL", split, grouprecs, single_holdout=not posrecs))

    # 4b. OPT-IN minor/major GA-growth buckets (ImageFlowNet framing). Isolated + fail-soft so it
    # can never break the main interp/extrap summary. growth = 1 - DSC(prev, held-out) from GT masks.
    if args.data_csv:
        try:
            grw = _eye_growth(args.data_csv, args.crop_size, args.score_res)
            for split in sorted({r["split"] for r in rows}):
                srecs = [r for r in rows if r["split"] == split]
                posrecs = [r for r in srecs if r["position"] is not None]
                # same record set as the interpolation/extrapolation rows, so no visit counts twice
                srecs = posrecs if posrecs else srecs
                # collect per-metric values into minor/major bins
                bins = {"minor_growth": {m: [] for m in args.metrics},
                        "major_growth": {m: [] for m in args.metrics}}
                ncount = {"minor_growth": 0, "major_growth": 0}
                for r in srecs:
                    for i, subject in enumerate(r["subjects"]):
                        # growth of the held-out visit, looked up by eye and visit number
                        g = grw.get(_eye_of(subject), {}).get(_visit_of(subject))
                        if g is None:
                            continue
                        b = "major_growth" if g > args.growth_thr else "minor_growth"
                        ncount[b] += 1
                        for mname in args.metrics:
                            vals = r["metrics"].get(mname, [])
                            if i < len(vals):
                                bins[b][mname].append(vals[i])
                for b in ("minor_growth", "major_growth"):
                    row = {"split": split, "group": b}
                    nn = 0
                    for mname in args.metrics:
                        mu, se, nn2 = _mean_se(bins[b][mname])
                        row[f"{mname}_mean"], row[f"{mname}_se"] = mu, se
                        nn = max(nn, nn2)
                    row["n_heldout_visits"] = ncount[b]
                    out_rows.append(row)
        except Exception as e:
            print(f"[growth] skipped minor/major-growth buckets: {type(e).__name__}: {e}")

    sdf = pd.DataFrame(out_rows)
    # --best_checkpoint writes a SEPARATE file so the pooled (training-trajectory) summary is preserved.
    out_name = "leave_one_out_summary_best.csv" if args.best_checkpoint else "leave_one_out_summary.csv"
    out_csv = os.path.join(args.eval_dir, out_name)
    sdf.to_csv(out_csv, index=False)

    # 5. Pretty print
    print(f"\n==== Leave-one-out held-out summary ({args.eval_dir}) ====")
    for split in sorted(set(sdf["split"])):
        print(f"\n[{split.upper()}]")
        for _, r in sdf[sdf["split"] == split].iterrows():
            parts = [f"{m}={r[f'{m}_mean']:.3f}±{r[f'{m}_se']:.3f}" for m in args.metrics
                     if not np.isnan(r[f'{m}_mean'])]
            def _has(c):
                return c in r and not pd.isna(r.get(c))
            extra = (f"  areaMAE={r['area_MAE_mm2']:.3f}mm²" if _has("area_MAE_mm2") else "")
            extra += (f"  areaMAE*={r['areaMAE_mean']:.3f}±{r['areaMAE_se']:.3f}mm²" if _has("areaMAE_mean") else "")
            extra += (f"  monoDec={r['mono_decrease_mm2']:.3f}mm²" if _has("mono_decrease_mm2") else "")
            print(f"  {r['group']:<26} n={int(r['n_heldout_visits']):<3} " + "  ".join(parts) + extra)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
