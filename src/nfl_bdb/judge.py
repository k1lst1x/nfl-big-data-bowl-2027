"""Strict two-tier Judge for Combine reliability and NFL translation testing.

Tier 1 (Blind Gate): evaluates repeatability, cross-year stability, and
redundancy with traditional Combine metrics without touching NFL outcomes.

Tier 2 (NFL Judge): evaluates player-grouped out-of-sample prediction over
traditional Combine + draft-capital controls, plus within-year permutation tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import lstsq as scipy_lstsq, solve as scipy_solve
from scipy.stats import kruskal, pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CONTROL_COLS = [
    "combine_height",
    "combine_weight",
    "forty",
    "ten_yd_split",
    "vertical",
    "broad_jump",
    "draft_overall_pick",
]


def blind_repeatability_report(pair_df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Evaluate blind test-retest repeatability on paired attempts of the same drill.

    pair_df must contain columns `<metric>_1` and `<metric>_2` plus `draft_year` (optional).
    """
    rows = []
    for metric in metrics:
        c1, c2 = f"{metric}_1", f"{metric}_2"
        sub = pair_df[[c1, c2]].dropna()
        n = len(sub)
        if n < 5 or sub[c1].std() == 0 or sub[c2].std() == 0:
            rows.append({
                "metric": metric, "n_pairs": n, "spearman_r": np.nan,
                "spearman_p": np.nan, "pearson_r": np.nan, "median_abs_gap": np.nan,
            })
            continue
        rho, pval = spearmanr(sub[c1], sub[c2])
        pr, _ = pearsonr(sub[c1], sub[c2])
        rows.append({
            "metric": metric,
            "n_pairs": n,
            "spearman_r": float(rho),
            "spearman_p": float(pval),
            "pearson_r": float(pr),
            "median_abs_gap": float(np.median(np.abs(sub[c1] - sub[c2]))),
        })
    return pd.DataFrame(rows)


def blind_stability_and_redundancy(
    player_df: pd.DataFrame,
    feature_cols: list[str],
    trad_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Check cross-year drift (2023-2025) and R^2 predictability from traditional Combine."""
    trad = [c for c in (trad_cols or CONTROL_COLS) if c in player_df.columns]
    rows = []
    for feat in feature_cols:
        sub = player_df.dropna(subset=[feat])
        n = len(sub)
        years = sorted(sub["draft_year"].dropna().unique())
        year_meds = {int(y): float(sub.loc[sub["draft_year"] == y, feat].median()) for y in years}
        if len(years) >= 2 and all((sub["draft_year"] == y).sum() >= 3 for y in years):
            groups = [sub.loc[sub["draft_year"] == y, feat].to_numpy() for y in years]
            kw_stat, kw_p = kruskal(*groups)
        else:
            kw_stat, kw_p = np.nan, np.nan

        # Out-of-fold R^2 predicting `feat` from traditional Combine + draft pick
        if n >= 20 and trad:
            X = sub[trad]
            y = sub[feat].to_numpy()
            preds = np.zeros(n)
            for tr, te in KFold(n_splits=5, shuffle=True, random_state=501).split(X):
                pipe = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                    Ridge(alpha=10.0),
                )
                pipe.fit(X.iloc[tr], y[tr])
                preds[te] = pipe.predict(X.iloc[te])
            ss_res = np.sum((y - preds) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            r2_from_trad = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
        else:
            r2_from_trad = np.nan

        rows.append({
            "feature": feat,
            "n_players": n,
            "year_medians": year_meds,
            "kw_year_p": float(kw_p) if np.isfinite(kw_p) else np.nan,
            "r2_from_trad": r2_from_trad,
        })
    return pd.DataFrame(rows)


def _cv_mae_and_preds(
    df: pd.DataFrame,
    cols: list[str],
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> np.ndarray:
    """Compute per-player average out-of-fold absolute error across identical CV splits."""
    errors = np.zeros(len(df))
    visits = np.zeros(len(df))
    for tr, te in splits:
        visits[te] += 1
        if not cols:
            preds = np.full(len(te), y[tr].mean())
        else:
            pipe = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                Ridge(),
            )
            search = GridSearchCV(
                pipe,
                {"ridge__alpha": list(alphas)},
                cv=KFold(min(4, len(tr)), shuffle=True, random_state=501),
                scoring="neg_mean_absolute_error",
            )
            search.fit(df.iloc[tr][cols], y[tr])
            preds = search.predict(df.iloc[te][cols])
        errors[te] += np.abs(y[te] - preds)
    safe_visits = np.where(visits > 0, visits, 1.0)
    return np.where(visits > 0, errors / safe_visits, np.nan)


def evaluate_nfl_translation(
    df: pd.DataFrame,
    outcome_col: str,
    tracking_cols: list[str],
    control_cols: list[str] | None = None,
    n_repeats: int = 5,
    n_folds: int = 5,
    n_permutations: int = 200,
    seed: int = 501,
) -> dict:
    """Strict Scientific Judge: nested player-CV + draft-class holdout + within-year permutation."""
    controls = [c for c in (CONTROL_COLS if control_cols is None else control_cols) if c in df.columns]
    cols_needed = [outcome_col, "draft_year"] + tracking_cols
    clean = df.dropna(subset=cols_needed).sort_index().copy()
    n = len(clean)
    if n < 15:
        return {"n_players": n, "status": "INSUFFICIENT_SAMPLE"}

    y = clean[outcome_col].to_numpy(dtype=float)
    splits = list(RepeatedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed).split(clean))

    err_mean = _cv_mae_and_preds(clean, [], y, splits)
    err_ctrl = _cv_mae_and_preds(clean, controls, y, splits)
    err_both = _cv_mae_and_preds(clean, controls + tracking_cols, y, splits)
    err_track = _cv_mae_and_preds(clean, tracking_cols, y, splits)

    observed_gain = float((err_ctrl - err_both).mean())

    # Also compute partial Spearman correlation controlling for controls + draft_year via OLS residuals
    if controls:
        X_ctrl = StandardScaler().fit_transform(
            SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(clean[controls])
        )
    else:
        X_ctrl = np.empty((n, 0))
    if "draft_year" in clean.columns and clean["draft_year"].nunique() > 1:
        yr_dummies = pd.get_dummies(clean["draft_year"], drop_first=True, dtype=float).to_numpy()
        Z = np.hstack([np.ones((n, 1)), X_ctrl, yr_dummies])
    else:
        Z = np.hstack([np.ones((n, 1)), X_ctrl])

    def _residualize(vec: np.ndarray) -> np.ndarray:
        coef, *_ = scipy_lstsq(Z, vec)
        return vec - np.einsum("ij,j->i", Z, coef)

    y_res = _residualize(y)

    partial_corrs = {}
    for tc in tracking_cols:
        x_val = clean[tc].to_numpy(dtype=float)
        x_res = _residualize(x_val)
        rho, pval = spearmanr(x_res, y_res)
        partial_corrs[tc] = {"partial_spearman_r": float(rho), "partial_p": float(pval)}

    # Leave-one-draft-class-out check
    class_rows = []
    for yr in sorted(clean["draft_year"].unique()):
        tr_idx = np.flatnonzero(clean["draft_year"].ne(yr))
        te_idx = np.flatnonzero(clean["draft_year"].eq(yr))
        if len(tr_idx) >= 10 and len(te_idx) >= 5:
            e_m = _cv_mae_and_preds(clean, [], y, [(tr_idx, te_idx)])[te_idx].mean()
            e_c = _cv_mae_and_preds(clean, controls, y, [(tr_idx, te_idx)])[te_idx].mean()
            e_b = _cv_mae_and_preds(clean, controls + tracking_cols, y, [(tr_idx, te_idx)])[te_idx].mean()
            class_rows.append({
                "held_out_year": int(yr),
                "n_test": int(len(te_idx)),
                "mean_mae": float(e_m),
                "ctrl_mae": float(e_c),
                "ctrl_plus_track_mae": float(e_b),
                "gain_over_ctrl": float(e_c - e_b),
            })

    # Precompute control-only fixed alpha=10 Ridge baseline and standardized fold matrices
    # so within-year permutations run identically without repeated sklearn/pandas overhead.
    alpha = 10.0
    vis = np.zeros(n)
    e_c = np.zeros(n)
    fold_cache = []
    X_ctrl_raw = clean[controls].to_numpy(dtype=float) if controls else np.empty((n, 0))
    for tr, te in splits:
        vis[te] += 1
        y_tr, y_te = y[tr], y[te]
        y_tr_mean = float(y_tr.mean())
        y_tr_c = y_tr - y_tr_mean
        if controls:
            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            scl = StandardScaler()
            Xc_tr = scl.fit_transform(imp.fit_transform(X_ctrl_raw[tr]))
            Xc_te = scl.transform(imp.transform(X_ctrl_raw[te]))
            nc = Xc_tr.shape[1]
            gram_c = np.einsum("ki,kj->ij", Xc_tr, Xc_tr) + alpha * np.eye(nc)
            w_c = scipy_solve(gram_c, np.einsum("ki,k->i", Xc_tr, y_tr_c), assume_a="pos")
            pred_c = y_tr_mean + np.einsum("ki,i->k", Xc_te, w_c)
        else:
            Xc_tr = np.empty((len(tr), 0))
            Xc_te = np.empty((len(te), 0))
            pred_c = np.full(len(te), y_tr_mean)
        e_c[te] += np.abs(y_te - pred_c)
        fold_cache.append((tr, te, Xc_tr, Xc_te, y_tr_mean, y_tr_c, y_te))

    safe_vis = np.where(vis > 0, vis, 1.0)
    mean_err_c = e_c / safe_vis

    def fast_fixed_gain(track_vals: np.ndarray) -> float:
        e_b = np.zeros(n)
        for tr, te, Xc_tr, Xc_te, y_tr_mean, y_tr_c, y_te in fold_cache:
            xt_tr = track_vals[tr]
            mu = xt_tr.mean(axis=0)
            sd = xt_tr.std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
            Xt_tr = (xt_tr - mu) / sd
            Xt_te = (track_vals[te] - mu) / sd
            X_tr = np.hstack([Xc_tr, Xt_tr])
            X_te = np.hstack([Xc_te, Xt_te])
            p = X_tr.shape[1]
            gram = np.einsum("ki,kj->ij", X_tr, X_tr) + alpha * np.eye(p)
            w = scipy_solve(gram, np.einsum("ki,k->i", X_tr, y_tr_c), assume_a="pos")
            pred_b = y_tr_mean + np.einsum("ki,i->k", X_te, w)
            e_b[te] += np.abs(y_te - pred_b)
        return float((mean_err_c - (e_b / safe_vis)).mean())

    # Within-year permutation test on the tracking block (using fixed alpha=10 Ridge)
    rng = np.random.default_rng(seed)
    year_groups = [np.flatnonzero(clean["draft_year"].eq(yr)) for yr in sorted(clean["draft_year"].unique())]
    base_vals = clean[tracking_cols].to_numpy(dtype=float)
    obs_fixed_gain = fast_fixed_gain(base_vals)
    perm_gains = []
    if n_permutations > 0 and controls:
        for _ in range(n_permutations):
            shuffled = base_vals.copy()
            for idx in year_groups:
                shuffled[idx] = base_vals[rng.permutation(idx)]
            perm_gains.append(fast_fixed_gain(shuffled))
        perm_p = float((np.sum(np.asarray(perm_gains) >= obs_fixed_gain) + 1) / (n_permutations + 1))
    else:
        perm_p = np.nan

    return {
        "n_players": n,
        "outcome": outcome_col,
        "tracking_cols": tracking_cols,
        "mean_mae": float(err_mean.mean()),
        "ctrl_mae": float(err_ctrl.mean()),
        "ctrl_plus_track_mae": float(err_both.mean()),
        "track_only_mae": float(err_track.mean()),
        "gain_over_ctrl": observed_gain,
        "gain_over_mean": float((err_mean - err_both).mean()),
        "fixed_alpha10_gain": obs_fixed_gain,
        "within_year_perm_p": perm_p,
        "partial_corrs": partial_corrs,
        "by_draft_class": class_rows,
    }
