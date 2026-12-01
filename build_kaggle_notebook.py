"""Package the checked project code into a standalone Kaggle notebook."""
from pathlib import Path

import nbformat as nbf

root = Path(__file__).resolve().parent
source = (root / "src/nfl_bdb/analysis.py").read_text()
source = source.split('if __name__ == "__main__":')[0]
cells = [
    nbf.v4.new_markdown_cell(
        "# Does Combine tracking improve WR YAC forecasts?\n\n"
        "Team 3 | NFL Big Data Bowl 2027. Attach the official competition input, then Run All. "
        "Locally set NFL_DATA_DIR to the folder containing the supplied CSVs."
    ),
    nbf.v4.new_code_cell(source),
    nbf.v4.new_code_cell(
        'import os\n'
        'from IPython.display import display\n'
        'if "NFL_DATA_DIR" in os.environ:\n'
        '    data = Path(os.environ["NFL_DATA_DIR"])\n'
        'else:\n'
        '    matches = sorted(Path("/kaggle/input").rglob("combine_tracking.csv"))\n'
        '    if len(matches) != 1:\n'
        '        raise ValueError("Attach one official dataset or set NFL_DATA_DIR")\n'
        '    data = matches[0].parent\n'
        'results = run(data)\n'
        'display(pd.Series(results["outcome_flow"], name="Rows retained"))\n'
        'display(pd.DataFrame(results["coverage"]))\n'
        'comparison = pd.DataFrame(results["comparisons"])\n'
        'display(comparison.round(3))'
    ),
    nbf.v4.new_code_cell(
        'primary = comparison.query("window == \'all\' and threshold == 20 and angle == 35").iloc[0]\n'
        'names = ["Training mean", "Traditional Ridge", "Combined Ridge", "Tracking-only Ridge"]\n'
        'scores = pd.Series(primary[["mean_baseline", "traditional_ridge", '
        '"tracking_ridge", "tracking_only_ridge"]].astype(float).to_numpy(), index=names)\n'
        'ax = scores.plot.barh(color=["#75899b", "#2d6082", "#138879", "#53748c"])\n'
        'ax.invert_yaxis()\n'
        'ax.bar_label(ax.containers[0], fmt="%.3f", padding=5)\n'
        'ax.set_xlim(0, scores.max() * 1.14)\n'
        'ax.set_xlabel("Held-out MAE (yards per reception)")\n'
        'ax.set_title(f"2023–2025 pooled seasons, {primary.players} receivers")\n'
        'ax.figure.tight_layout()\n'
        'ax.figure.savefig("wr_yac_mae.png", dpi=200, bbox_inches="tight")'
    ),
    nbf.v4.new_markdown_cell(
        "## Does recovery speed travel across draft classes?\n"
        "Compare rookie-year YAC above expected and raw YAC on the same catches. "
        "Each test fold holds out one entire draft class. Positive MAE gain favors adding recovery."
    ),
    nbf.v4.new_code_cell(
        'recovery = pd.DataFrame(results["recovery_check"]["by_class"])\n'
        'recovery["gain"] = recovery["traditional"] - recovery["with_recovery"]\n'
        'display(recovery.round(3))\n'
        'gain = recovery.pivot(index="draft_year", columns="outcome", values="gain")\n'
        'gain = gain.rename(columns={"excess": "YAC above expected", "raw": "Raw YAC"})\n'
        'ax = gain.plot.bar(rot=0, color=["#148577", "#67839b"])\n'
        'ax.axhline(0, color="#263746", linewidth=1)\n'
        'ax.set_xlabel("Held-out draft class")\n'
        'ax.set_ylabel("Traditional minus recovery MAE (yards per catch)")\n'
        'ax.set_title("Does a Combine recovery measure improve rookie forecasts?")\n'
        'ax.figure.tight_layout()\n'
        'ax.figure.savefig("wr_rookie_recovery.png", dpi=200, bbox_inches="tight")'
    ),
    nbf.v4.new_markdown_cell(
        "## Does recovery repeat within the same drill?\n"
        "Pair the first two distinct accepted attempts per player and named drill. "
        "Report the median absolute difference and Pearson correlation by drill. "
        "The example comes from the largest drill sample and is selected closest to its median gap."
    ),
    nbf.v4.new_code_cell(
        'import matplotlib.pyplot as plt\n'
        'audit = results["tracking_audit"][35]["repeatability"]\n'
        'print(f"{audit[\'pairs\']} player-drill pairs across {audit[\'players\']} players")\n'
        'display(pd.DataFrame(audit["by_drill"]).round(3))\n'
        'if audit["example"]:\n'
        '    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4.5))\n'
        '    for ax, rep in zip(axes, audit["example"]):\n'
        '        xy = np.asarray(rep["xy"]) - rep["xy"][0]\n'
        '        cut = rep["cut_frame"]\n'
        '        ax.plot(*xy.T, color="#316284", linewidth=2)\n'
        '        ax.scatter(*xy[0], color="#142a44", label="Start", zorder=3)\n'
        '        ax.scatter(*xy[cut], color="#e17b38", label="Turn window midpoint", zorder=3)\n'
        '        ax.set_title(f"Attempt {rep[\'attempt\']} · recovery {rep[\'recovery\']:.2f} yd/s")\n'
        '        ax.set_xlabel("X from start (yards)")\n'
        '        ax.set_aspect("equal", adjustable="box")\n'
        '    axes[0].set_ylabel("Y from start (yards)")\n'
        '    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)\n'
        '    rep = audit["example"][0]\n'
        '    fig.suptitle(f"{rep[\'drill\'].replace(\'_\', \' \').title()} · player {rep[\'player\']}")\n'
        '    fig.tight_layout(rect=(0, .08, 1, .94))\n'
        '    fig.savefig("wr_recovery_attempts.png", dpi=200, bbox_inches="tight")\n'
        '    plt.show()'
    ),
]
cells.extend([
    nbf.v4.new_markdown_cell(
        "## Can the conclusion survive one missing receiver?\n"
        "For the fixed 2025 forecasts, recompute paired MAE gains after omitting "
        "each test receiver in turn. The ranges describe sensitivity, not confidence intervals. "
        "The OUT-route check requires five eligible catches per player and skips scoring "
        "if fewer than five test players or eight training players qualify."
    ),
    nbf.v4.new_code_cell(
        'route = results["route_check"]\n'
        'print("OUT-route coverage, pooled drill recovery:", route["eligible_players_by_class"])\n'
        'print("OUT-route coverage, matching Speed Out drills:", route["matched_drill"]["eligible_players_by_class"])\n'
        'for label, report in [("Pooled drills", route), ("Matching drills", route["matched_drill"])]:\n'
        '    if report["by_class"]:\n'
        '        display(pd.DataFrame(report["by_class"]))\n'
        '    else:\n'
        '        print(f"{label}: sample too small for a 2025 model comparison.")\n'
        'test = [r for r in results["recovery_check"]["by_class"] if r["draft_year"] == 2025]\n'
        'fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 3.8))\n'
        'for ax, key, title in zip(axes, ["traditional_vs_mean", "recovery_vs_traditional"],\n'
        '                          ["Traditional Ridge vs. mean", "Adding recovery to Ridge"]):\n'
        '    for i, row in enumerate(test):\n'
        '        lower, upper = row["omit_one_test_player"][key]\n'
        '        gain = (row["training_mean"] - row["traditional"] if key == "traditional_vs_mean"\n'
        '                else row["traditional"] - row["with_recovery"])\n'
        '        ax.hlines(i, lower, upper, color="#316284", linewidth=4)\n'
        '        ax.scatter(gain, i, color="#148577", zorder=3)\n'
        '    ax.axvline(0, color="#263746", linestyle="--")\n'
        '    ax.set_title(title)\n'
        '    ax.set_xlabel("MAE gain (yd/catch)")\n'
        'axes[0].set_yticks([0, 1], ["YAC above expected", "Raw YAC"])\n'
        'fig.suptitle("2025 holdout: full sample (dot) and leave-one-player-out range (line)")\n'
        'fig.tight_layout()\n'
        'fig.savefig("wr_2025_player_sensitivity.png", dpi=200, bbox_inches="tight")\n'
        'plt.show()'
    ),
])
cells.extend([
    nbf.v4.new_markdown_cell(
        "## Where does the algorithm select the Gauntlet turn?\n"
        "Each window is classified by its midpoint in thirds of recorded duration. "
        "These are timing bins, not annotated drill phases. The example pair has the largest "
        "midpoint separation in normalized time."
    ),
    nbf.v4.new_code_cell(
        'phase = results["tracking_audit"][35]["repeatability"]["gauntlet_phase"]\n'
        'bins = ["First third", "Middle third", "Final third"]\n'
        'display(pd.DataFrame(phase["phase_counts"], index=bins, columns=bins)\n'
        '        .rename_axis(index="Attempt 1", columns="Attempt 2"))\n'
        'print("Same-third pairs:", phase["same_third"], "of", phase["pairs"])\n'
        'print("Same-third Pearson r:", phase["pearson_same_third"])\n'
        'print("Forward-position audit:", phase["near_forward_end"], "of", phase["forward_windows"])\n'
        'print("Candidates before 90% forward progress:", phase["interior_candidates"])\n'
        'if phase["example"]:\n'
        '    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))\n'
        '    for col, rep in enumerate(phase["example"]):\n'
        '        xy = np.asarray(rep["xy"]) - rep["xy"][0]\n'
        '        t, s = np.asarray(rep["speed_time"]), np.asarray(rep["speed"])\n'
        '        i = rep["window_start"]\n'
        '        lo, hi = t[i], t[i+6]\n'
        '        selected = (np.asarray(rep["seconds"]) >= lo) & (np.asarray(rep["seconds"]) <= hi)\n'
        '        ax = axes[0, col]\n'
        '        ax.plot(*xy.T, color="#316284")\n'
        '        ax.plot(*xy[selected].T, color="#c26132", linewidth=3)\n'
        '        ax.scatter(*xy[0], color="#152b44", s=20)\n'
        '        ax.set_aspect("equal", adjustable="datalim")\n'
        '        ax.set(title=f"Recorded attempt {col+1}", xlabel="X from start (yd)", ylabel="Y from start (yd)")\n'
        '        ax = axes[1, col]\n'
        '        ax.plot(t, s, color="#316284")\n'
        '        ax.axvspan(lo, hi, color="#c26132", alpha=.24)\n'
        '        low = i + np.argmin(s[i:i+7])\n'
        '        ax.scatter(t[[low,i+6]], s[[low,i+6]], color="#c26132", zorder=3)\n'
        '        ax.set(xlabel="Seconds from first frame", ylabel="Speed (yd/s)", ylim=(0, 13))\n'
        '    fig.suptitle("Gauntlet: selected turn windows occur late in both recordings")\n'
        '    fig.tight_layout()\n'
        '    fig.savefig("wr_gauntlet_phase_audit.png", dpi=200, bbox_inches="tight")\n'
        '    plt.show()'
    ),
])
speed_out_source = (root / "src/nfl_bdb/speed_out_audit.py").read_text()
speed_out_source = speed_out_source.split('if __name__ == "__main__":')[0]
cells.extend([
    nbf.v4.new_markdown_cell("## Speed Out repeatability without using NFL outcomes"),
    nbf.v4.new_code_cell(
        speed_out_source.replace("def run(root):", "def run_speed_out(root):")
        + "\ndisplay(run_speed_out(data))"
    ),
])
notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
})
nbf.validate(notebook)
destination = root / "notebooks/05_ridge_analysis.ipynb"
destination.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, destination)
