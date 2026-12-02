"""Publication figures for Beyond the Stopwatch (NFL Big Data Bowl 2027)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .speed_translation import MILESTONE_YARDS, MPH_PER_YD_S, compute_oof_stopwatch_residual

NAVY = "#0F172A"
SLATE = "#475569"
MUTED = "#94A3B8"
TEAL = "#0D9488"
BLUE = "#2563EB"
CORAL = "#DC2626"
AMBER = "#D97706"
BG = "#FFFFFF"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#1E293B", labelsize=9.5)
    ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8)


def _save_or_show(fig: plt.Figure, out_path: Path | None, show: bool) -> None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor=BG)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_audit_and_phase_gradient(
    rep_40: pd.DataFrame,
    rep_go: pd.DataFrame,
    phase_results: list[dict],
    out_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Figure 1: Blind Tier-1 reliability audit + Tier-2 phase gradient & negative controls."""
    r40 = rep_40.set_index("metric")["spearman_r"]
    rgo = rep_go.set_index("metric")["spearman_r"]

    with plt.rc_context({"font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"], "axes.edgecolor": "#CBD5E1"}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.4), facecolor=BG)
        fig.subplots_adjust(wspace=0.68, top=0.82)

        # Panel A: Tier-1 Reliability (Genuine signals vs Documented Quantization Artifacts)
        labels_a = [
            "GAUNTLET Core Max Ang\n(Within-Yr Artifact)",
            "DB BACK_PEDAL Core Accel\n(Within-Yr Artifact)",
            "FORTY 0–10 yd Mean Speed\n(Year Drift p < 0.001)",
            "GO_ROUTE_RIGHT Peak\n(n=7 WR Pairs)",
            "FORTY 0.3s Smoothed Peak\n(n=375 Pairs, p=0.96 stable)",
            "FORTY Flying 20–40 yd\n(n=212 Pairs)",
        ]
        vals_a = [
            -0.054,  # F1 documented within-year artifact (raw +0.502)
            0.037,   # F1 documented within-year artifact (raw +0.711)
            float(r40.loc["s_0_10_mean"]),
            float(rgo.loc["max_sm"]),
            float(r40.loc["max_sm"]),
            float(r40.loc["s_20_40"]),
        ]
        colors_a = [CORAL, CORAL, AMBER, BLUE, TEAL, TEAL]
        y_a = np.arange(len(labels_a))

        _style_ax(ax1)
        ax1.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8)
        ax1.grid(axis="y", visible=False)
        ax1.axvline(0.0, color=SLATE, linewidth=1.0)
        bars = ax1.barh(y_a, vals_a, height=0.58, color=colors_a, alpha=0.9, edgecolor="none")
        for bar, val in zip(bars, vals_a):
            offset = 0.025 if val >= 0 else -0.025
            ha = "left" if val >= 0 else "right"
            ax1.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}",
                     va="center", ha=ha, fontsize=9, fontweight="bold", color=NAVY)
        ax1.set_yticks(y_a)
        ax1.set_yticklabels(labels_a, fontsize=8.8)
        ax1.set_xlim(-0.28, 1.15)
        ax1.set_xlabel("Attempt 1 vs Attempt 2 Spearman r (Blind Combine Gate)", fontsize=9.5, color=NAVY)
        ax1.set_title("A. Blind Combine Gate Separates Noise from True Top Gear", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)

        # Panel B: Tier-2 Judge Phase Gradient & Double Dissociation
        labels_b = [item["label"] for item in phase_results]
        vals_b = [item["partial_r"] for item in phase_results]
        pvals_b = [item["perm_p"] for item in phase_results]
        colors_b = [MUTED if p > 0.05 else (BLUE if "Go" in lbl or "Combined" in lbl else TEAL)
                    for lbl, p in zip(labels_b, pvals_b)]
        y_b = np.arange(len(labels_b))

        _style_ax(ax2)
        ax2.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8)
        ax2.grid(axis="y", visible=False)
        ax2.axvline(0.0, color=SLATE, linewidth=1.0)
        bars2 = ax2.barh(y_b, vals_b, height=0.58, color=colors_b, alpha=0.9)
        for bar, val, p in zip(bars2, vals_b, pvals_b):
            sig = f"perm p={p:.3f}" if p <= 0.05 else f"NS (p={p:.2f})"
            ax2.text(max(val, 0.0) + 0.015, bar.get_y() + bar.get_height() / 2,
                     f"r={val:+.3f}  [{sig}]", va="center", ha="left", fontsize=8.5,
                     fontweight="bold" if p <= 0.05 else "normal", color=NAVY if p <= 0.05 else SLATE)
        ax2.set_yticks(y_b)
        ax2.set_yticklabels(labels_b, fontsize=8.8)
        ax2.set_xlim(-0.08, 0.78)
        ax2.set_xlabel("Partial Spearman r vs NFL Speed (Ctrl: 40, 10-yd, Size, Jumps, Pick, Year)", fontsize=9.2, color=NAVY)
        ax2.set_title("B. Late-Dash Specificity & Horizontal Route Negative Control", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)

        fig.suptitle("Two-Tier Scientific Judge: Why Only Late-Phase Velocity Translates to NFL Vertical Speed",
                     fontsize=13, fontweight="bold", color=NAVY, y=0.96)
        _save_or_show(fig, out_path, show)
        return fig


def plot_mirage_vs_fifth_gear(
    wr_df: pd.DataFrame,
    out_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Figure 2: Velocity-by-distance curves for Q1 Mirage vs Q4 Fifth Gear + matched case studies."""
    cc = wr_df.dropna(subset=["f40_max_sm", "forty", "ten_yd_split", "vert_s_p90"]).copy()
    cc = cc[cc["n_vert"] >= 20].copy()
    cc["oof_resid"] = compute_oof_stopwatch_residual(cc)
    cc["q"] = pd.qcut(cc["oof_resid"], 4, labels=["Q1", "Q2", "Q3", "Q4"])

    mcols = [f"f40_s_{m}yd" for m in MILESTONE_YARDS]
    xs = np.array(MILESTONE_YARDS, dtype=float)

    with plt.rc_context({"font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"]}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=BG)
        fig.subplots_adjust(wspace=0.28, top=0.82)

        # Panel A: Q4 vs Q1 average curves +/- 1 SE
        _style_ax(ax1)
        for q_lbl, title, col, ls in [
            ("Q4", f"Q4 Fifth-Gear (40={cc[cc.q=='Q4'].forty.mean():.2f}s | NFL Vert={cc[cc.q=='Q4'].vert_s_p90_mph.mean():.2f} mph)", TEAL, "-"),
            ("Q1", f"Q1 Stopwatch Mirage (40={cc[cc.q=='Q1'].forty.mean():.2f}s | NFL Vert={cc[cc.q=='Q1'].vert_s_p90_mph.mean():.2f} mph)", CORAL, "--"),
        ]:
            sub = cc[cc["q"] == q_lbl]
            mean_mph = sub[mcols].mean().to_numpy() * MPH_PER_YD_S
            se_mph = sub[mcols].sem().to_numpy() * MPH_PER_YD_S
            ax1.plot(xs, mean_mph, color=col, linestyle=ls, linewidth=2.5, marker="o", markersize=5, label=title)
            ax1.fill_between(xs, mean_mph - se_mph, mean_mph + se_mph, color=col, alpha=0.14)

        ax1.axvline(15.0, color=MUTED, linestyle=":", linewidth=1.2)
        ax1.text(15.4, 16.2, "15-yd Crossover:\nidentical 10-yd splits\n(1.531s vs 1.531s)", fontsize=8.4, color=SLATE)
        ax1.set_xlabel("Combine 40-Yard Dash Distance (yards)", fontsize=9.8, color=NAVY)
        ax1.set_ylabel("Smoothed Velocity (mph)", fontsize=9.8, color=NAVY)
        ax1.set_ylim(14.0, 23.6)
        ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
        ax1.set_title("A. Same Stopwatch & Split, Opposite Late-Phase Gear (n=62)", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)

        # Panel B: Specific matched WR pairs
        _style_ax(ax2)
        pairs = [
            ("Isaiah Bond", TEAL, "-", "o"),
            ("Ladd McConkey", CORAL, "--", "o"),
            ("Jermaine Burton", BLUE, "-", "s"),
            ("Rome Odunze", AMBER, "--", "s"),
        ]
        by_name = wr_df.set_index("display_name")
        for nm, col, ls, mk in pairs:
            if nm not in by_name.index:
                continue
            row = by_name.loc[nm]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            vals = row[mcols].to_numpy(dtype=float) * MPH_PER_YD_S
            valid = np.isfinite(vals)
            lbl = f"{nm} ({row['forty']:.2f}s -> NFL {row['vert_s_p90_mph']:.1f} mph)"
            ax2.plot(xs[valid], vals[valid], color=col, linestyle=ls, linewidth=2.3, marker=mk, markersize=4.8, label=lbl)

        ax2.set_xlabel("Combine 40-Yard Dash Distance (yards)", fontsize=9.8, color=NAVY)
        ax2.set_ylabel("Smoothed Velocity (mph)", fontsize=9.8, color=NAVY)
        ax2.set_ylim(14.0, 24.4)
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
        ax2.set_title("B. Matched-Stopwatch Case Studies (4.39s & 4.45s Pairs)", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)

        fig.suptitle("Decomposing the 40-Yard Dash: Drive-Phase Time Masks Peak Vertical Velocity",
                     fontsize=13, fontweight="bold", color=NAVY, y=0.96)
        _save_or_show(fig, out_path, show)
        return fig


def plot_scouting_residuals_and_cv(
    wr_df: pd.DataFrame,
    judge_both: dict,
    out_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Figure 3: Scouting residual map + Leave-One-Draft-Class-Out CV gains."""
    cc = wr_df.dropna(subset=["f40_max_sm", "forty", "ten_yd_split", "vert_s_p90"]).copy()
    cc = cc[cc["n_vert"] >= 20].copy()
    cc["oof_resid_mph"] = compute_oof_stopwatch_residual(cc) * MPH_PER_YD_S
    cc["vert_mph"] = cc["vert_s_p90"] * MPH_PER_YD_S

    with plt.rc_context({"font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"]}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3), facecolor=BG)
        fig.subplots_adjust(wspace=0.28, top=0.82)

        # Panel A: Residual vs NFL vertical speed scatter
        _style_ax(ax1)
        ax1.axvline(0.0, color=MUTED, linestyle="--", linewidth=1.0)
        x = cc["oof_resid_mph"].to_numpy()
        y = cc["vert_mph"].to_numpy()
        pt_cols = np.where(x >= 0.25, TEAL, np.where(x <= -0.25, CORAL, SLATE))
        ax1.scatter(x, y, c=pt_cols, s=54, alpha=0.85, edgecolor="white", linewidth=0.7)

        slope, intercept = np.polyfit(x, y, 1)
        x_grid = np.linspace(x.min() - 0.05, x.max() + 0.05, 50)
        ax1.plot(x_grid, slope * x_grid + intercept, color=NAVY, linewidth=1.8, linestyle="-")

        callouts = {
            "Isaiah Bond": (-60, 10),
            "Jimmy Horn": (-70, 8),
            "Jermaine Burton": (10, 7),
            "Jalin Hyatt": (10, -7),
            "Jalen Brooks": (10, -14),
            "Ladd McConkey": (10, -2),
            "Rome Odunze": (8, -10),
            "Jamari Thrash": (8, -4),
            "Jayden Higgins": (8, 12),
        }
        for _, row in cc[cc["display_name"].isin(callouts)].iterrows():
            dx, dy = callouts[row["display_name"]]
            tag = f"{row['display_name']} ({row['forty']:.2f})"
            ax1.annotate(
                tag,
                xy=(row["oof_resid_mph"], row["vert_mph"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.0,
                fontweight="bold",
                color=NAVY,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7},
            )

        ax1.set_xlim(x.min() - 0.14, x.max() + 0.16)
        ax1.set_xlabel("Combine Peak Residual Above Official 40 + 10-yd Split (mph)", fontsize=9.5, color=NAVY)
        ax1.set_ylabel("NFL Vertical-Route Speed p90 (GO/POST/CORNER, mph)", fontsize=9.5, color=NAVY)
        ax1.set_title("A. Scouting Map: Unseen Combine Gear -> NFL Game Speed (n=62)", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)

        # Panel B: Model comparison & Leave-One-Draft-Class-Out Validation
        _style_ax(ax2)
        models = ["Mean\nBaseline", "Trad Combine\n+ Draft Pick", "+ 10 Hz Peak\n(40 + GO)"]
        maes = [judge_both["mean_mae"], judge_both["ctrl_mae"], judge_both["ctrl_plus_track_mae"]]
        cls_df = pd.DataFrame(judge_both["by_draft_class"])

        x_pos = np.arange(len(models))
        bars = ax2.bar(x_pos, maes, width=0.52, color=[MUTED, BLUE, TEAL], alpha=0.92)
        for bar, val in zip(bars, maes):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.4f} yd/s\n({val * MPH_PER_YD_S:.2f} mph)",
                     ha="center", va="bottom", fontsize=8.7, fontweight="bold", color=NAVY)

        cls_lines = "\n".join(
            f"  Holdout {int(r.held_out_year)} (n={int(r.n_test)}): gain {r.gain_over_ctrl:+.4f} yd/s"
            for r in cls_df.itertuples()
        )
        summary_box = (
            f"n={judge_both['n_players']} WRs | 5x5 Player CV\n"
            f"MAE Gain: +{judge_both['gain_over_ctrl']:.4f} yd/s (-{100 * judge_both['gain_over_ctrl'] / judge_both['ctrl_mae']:.1f}%)\n"
            f"Within-Year Perm p = {judge_both['within_year_perm_p']:.4f}\n"
            f"Leave-One-Draft-Class-Out:\n{cls_lines}"
        )
        ax2.text(0.97, 0.96, summary_box, transform=ax2.transAxes, ha="right", va="top", fontsize=8.3,
                 color=NAVY, bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"})

        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(models, fontsize=9.2)
        ax2.set_ylim(0.0, judge_both["mean_mae"] * 1.48)
        ax2.set_ylabel("Out-of-Sample MAE (yd/s on vert_s_p90)", fontsize=9.5, color=NAVY)
        ax2.set_title("B. Nested CV MAE & Held-Out Draft-Class Generalization", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)

        fig.suptitle("Out-of-Sample Translation: Sensor Peak Speed Outperforms Stopwatch & Holds Across Classes",
                     fontsize=13, fontweight="bold", color=NAVY, y=0.96)
        _save_or_show(fig, out_path, show)
        return fig


def plot_optout_bridge(
    wr_df: pd.DataFrame,
    bridge_res: dict,
    out_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Figure 4: Rescuing 40-yard opt-outs via live GO_ROUTE_RIGHT tracking."""
    paired = wr_df.dropna(subset=["f40_max_sm", "go_max_sm"]).copy()
    optouts = wr_df[wr_df["f40_max_sm"].isna() & wr_df["go_max_sm"].notna() & (wr_df["n_vert"] >= 5)].copy()

    pipe = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    pipe.fit(paired[["go_max_sm"]], paired["f40_max_sm"])
    if not optouts.empty:
        optouts["pred_f40_sm"] = pipe.predict(optouts[["go_max_sm"]])

    with plt.rc_context({"font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"]}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=BG)
        fig.subplots_adjust(wspace=0.28, top=0.82)

        # Panel A: GO_ROUTE_RIGHT -> FORTY_YARD_DASH calibration + Opt-Outs overlaid
        _style_ax(ax1)
        x_p = paired["go_max_sm"].to_numpy() * MPH_PER_YD_S
        y_p = paired["f40_max_sm"].to_numpy() * MPH_PER_YD_S
        ax1.scatter(x_p, y_p, color=MUTED, alpha=0.65, s=42, label=f"Paired WRs (n={len(paired)}, OOF r={bridge_res['go_to_f40_oof_r']:.2f})")

        gx = np.linspace(min(x_p.min(), (optouts["go_max_sm"] * MPH_PER_YD_S).min()) - 0.3, x_p.max() + 0.2, 60)
        gy = pipe.predict(pd.DataFrame({"go_max_sm": gx / MPH_PER_YD_S})) * MPH_PER_YD_S
        ax1.plot(gx, gy, color=NAVY, linewidth=2.0, label=f"Ridge Bridge (MAE={bridge_res['go_to_f40_oof_mae'] * MPH_PER_YD_S:.2f} mph)")

        if not optouts.empty:
            ox = optouts["go_max_sm"].to_numpy() * MPH_PER_YD_S
            oy = optouts["pred_f40_sm"].to_numpy() * MPH_PER_YD_S
            ax1.scatter(ox, oy, color=CORAL, marker="*", s=180, zorder=5, edgecolor="white", linewidth=0.8,
                        label="40-Yd Missing WRs (Bridged)")

        opt_offsets = {
            "Puka Nacua": (-78, 22),
            "Quentin Johnston": (10, -24),
            "Tahj Washington": (10, -20),
            "Jack Bech": (-56, 18),
            "Jake Bobo": (-10, 26),
            "Xavier Restrepo": (10, -20),
        }
        for _, row in optouts.iterrows():
            nm = row["display_name"]
            if nm not in opt_offsets:
                continue
            dx, dy = opt_offsets[nm]
            pick_txt = f"#{int(row['draft_overall_pick'])}" if np.isfinite(row["draft_overall_pick"]) else "UDFA"
            ax1.annotate(
                f"{nm} ({pick_txt})\nNFL Vert: {row['vert_s_p90_mph']:.1f} mph",
                xy=(row["go_max_sm"] * MPH_PER_YD_S, row["pred_f40_sm"] * MPH_PER_YD_S),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color=NAVY,
                arrowprops={"arrowstyle": "-", "color": CORAL, "lw": 0.8},
            )

        ax1.set_xlim(18.7, 23.15)
        ax1.set_ylim(21.1, 24.3)
        ax1.set_xlabel("Combine GO_ROUTE_RIGHT Peak Speed (mph)", fontsize=9.5, color=NAVY)
        ax1.set_ylabel("Combine 40-Yd Peak Speed (Actual or Bridged, mph)", fontsize=9.5, color=NAVY)
        ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
        ax1.set_title("A. Live GO_ROUTE_RIGHT Speed Bridges Missing 40-Yd Tracking", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)

        # Panel B: OOF MAE Reduction (Overall vs Missing-40 Subset)
        _style_ax(ax2)
        groups = [
            f"Full Bridged Cohort\n(n={bridge_res['n_players']} WRs)",
            f"Missing 40-Yd Tracking\n(n={bridge_res['n_missing_f40']} Opt-Outs / Dropouts)",
        ]
        ctrl_vals = [bridge_res["ctrl_mae"], bridge_res["optout_ctrl_mae"]]
        br_vals = [bridge_res["bridged_mae"], bridge_res["optout_bridged_mae"]]
        xg = np.arange(len(groups))
        w = 0.34
        b1 = ax2.bar(xg - w / 2, ctrl_vals, width=w, color=BLUE, alpha=0.88, label="Traditional Combine + Draft Pick")
        b2 = ax2.bar(xg + w / 2, br_vals, width=w, color=TEAL, alpha=0.92, label="+ Bridged Top-Gear (GO_ROUTE_RIGHT)")

        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom",
                         fontsize=9.0, fontweight="bold", color=NAVY)

        for i, (cv, bv) in enumerate(zip(ctrl_vals, br_vals)):
            pct = 100.0 * (cv - bv) / cv
            ax2.text(i, max(cv, bv) + 0.025, f"-{pct:.1f}% MAE\n(+{cv - bv:.4f} yd/s)",
                     ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=TEAL)

        ax2.set_xticks(xg)
        ax2.set_xticklabels(groups, fontsize=9.3)
        ax2.set_ylim(0.0, max(ctrl_vals) * 1.32)
        ax2.set_ylabel("Nested OOF MAE on NFL vert_s_p90 (yd/s)", fontsize=9.5, color=NAVY)
        ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
        ax2.set_title("B. Nested Fold-Only Bridge Error Reduction Without Leakage", fontsize=10.8, fontweight="bold", color=NAVY, loc="left", pad=10)

        fig.suptitle("Practical Scouting Application: Evaluating Top-Gear Speed When Players Skip the 40-Yard Dash",
                     fontsize=13, fontweight="bold", color=NAVY, y=0.96)
        _save_or_show(fig, out_path, show)
        return fig
