"""Export Phase 11B evidence and provisional development selections."""

from dataclasses import asdict
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.final_evaluation import write_json
from src.ml_experiments.candidate_models import ALIASES, CONTROLS
from src.ml_experiments.experiment_data import PHASE_A
from src.ml_experiments.reporting import BLUE, TEAL, _save, markdown_table


LABELS = {"demand_lag": "A1 · One-step demand", "demand_calendar": "A2 · Future demand",
          "energy": "B · Delivered energy", "duration": "C · Elapsed session time"}
UNITS = {"demand_lag": "starts / 15 min", "demand_calendar": "starts / 15 min",
         "energy": "kWh", "duration": "min"}
ROLES = ("best_reference", "best_control", "best_alternative", "best_overall", "best_deployment_compatible")


def _selected(rankings, candidates):
    registry = {entry.candidate_id: entry for entry in candidates}
    selections = {}
    for task, group in rankings.groupby("task", sort=False):
        entries = {}
        for role in ROLES:
            rows = group.loc[group[role]]
            if rows.empty:
                entries[role] = None
                continue
            row = rows.iloc[0]
            candidate = registry[row.candidate_id]
            ratio = row["improvement_vs_control_pct"]
            entries[role] = dict(**asdict(candidate), validation_folds=int(row.completed_folds),
                                 validation_primary=float(row[f"mean_{candidate.primary_metric}"]),
                                 validation_secondary=float(row[f"mean_{candidate.secondary_metric}"]),
                                 validation_primary_sd=float(row[f"sd_{candidate.primary_metric}"]),
                                 control_candidate=CONTROLS[task],
                                 improvement_vs_control_pct=float(ratio) if pd.notna(ratio) else None,
                                 justification=f"Complete matched development folds. Ranked for {role} by mean "
                                 f"{candidate.primary_metric}, then mean {candidate.secondary_metric}, then declared simplicity and ID.")
        selections[task] = entries
    return dict(scope="provisional development selection", historical_test_predictions=False, july_calibration=False,
                final_refit=False, tasks=selections)


def write_outputs(directory, candidates, *, config, outputs=None, root=None, smoke=False,
                  elapsed=0, station=None, integrity=None):
    rows = []
    for candidate in candidates:
        row = asdict(candidate)
        row["features"] = "; ".join(candidate.features)
        row["categorical"] = "; ".join(candidate.categorical)
        row["parameters"] = json.dumps(candidate.parameters, sort_keys=True)
        row["global_fit_budget"] = config["future_training_budget"]["max_candidate_fit_attempts"]
        row["wall_budget_minutes"] = config["future_training_budget"]["max_wall_minutes"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(directory / "candidate_manifest.csv", index=False)
    if outputs is None:
        return
    for name, frame in outputs.items():
        if name == "validation_predictions":
            frame.to_csv(directory / f"{name}.csv.gz", index=False,
                         compression={"method": "gzip", "compresslevel": 5, "mtime": 0})
        else:
            frame.to_csv(directory / f"{name}.csv", index=False)
    selections = _selected(outputs["model_rankings"], candidates)
    write_json(directory / "provisional_selected_models.json", selections)
    if not smoke:
        figures = root / "outputs/figures/ml_experiments/phase11b"
        figures.mkdir(parents=True, exist_ok=True)
        write_figures(figures, outputs, selections)
        write_report(root, outputs, selections, elapsed, station, integrity)


def _comparison_ids(task, selections):
    group = selections["tasks"].get(task, {})
    return list(dict.fromkeys([CONTROLS[task], *(group[key]["candidate_id"] for key in
                ("best_overall", "best_alternative") if group.get(key))]))


def _panels():
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    return fig, zip(axes.flat, ALIASES, strict=True)


def write_figures(folder, outputs, selections):
    matplotlib.rcParams["svg.hashsalt"] = "cm4607-phase-11b"
    rankings = outputs["model_rankings"]
    folds = outputs["validation_fold_metrics"]
    predictions = outputs["validation_predictions"]
    for name, metric in (("01_primary_validation_error", "primary"), ("02_validation_r_squared", "r2"),
                         ("03_improvement_vs_original", "improvement"), ("11_training_runtime", "runtime")):
        fig, panels = _panels()
        for ax, task in panels:
            ranked = rankings.loc[rankings.task.eq(task) & rankings["rank"].notna()].sort_values("rank", ascending=False)
            error = None
            if metric == "primary":
                primary = rankings.loc[rankings.task.eq(task), "primary_metric"].iloc[0]
                field, xlabel = f"mean_{primary}", f"{primary.upper()} ({UNITS[task]})"
                error = ranked[f"sd_{primary}"].fillna(0)
            else:
                field, xlabel = {"r2": ("mean_r2", "Mean fold R²"),
                                 "improvement": ("improvement_vs_control_pct", "Error reduction vs control (%)"),
                                 "runtime": ("mean_fit_seconds", "Mean fit time (s, logarithmic)")}[metric]
            ax.barh(ranked.candidate_id, ranked[field], xerr=error,
                    color=[BLUE if label == CONTROLS[task] else TEAL for label in ranked.candidate_id])
            if metric == "runtime" and not ranked.empty:
                ax.set_xscale("log")
            ax.set(title=LABELS[task], xlabel=xlabel)
        _save(fig, folder, name)

    for name, source in (("04_fold_errors", "all"), ("10_upper_tail_errors", "tail")):
        fig, panels = _panels()
        for ax, task in panels:
            if source == "all":
                table = folds.loc[folds.status.eq("success")]
                metric = "rmse" if task.startswith("demand_") else "mae"
            else:
                key, subset = ("demand_bias_comparison", "high") if task.startswith("demand_") else ("target_range_errors", "upper_tail")
                table = outputs[key].loc[outputs[key].subset.eq(subset)]
                metric = "mae"
            selected = table.loc[table.task.eq(task) & table.candidate_id.isin(_comparison_ids(task, selections))]
            for candidate, group in selected.groupby("candidate_id"):
                ax.plot(group.fold, group[metric], marker="o", label=candidate)
            if len(selected):
                ax.legend()
            ax.set(title=LABELS[task], ylabel=f"{metric.upper()} ({UNITS[task]})")
        _save(fig, folder, name)

    fig, panels = _panels()
    ablations = outputs["feature_ablation_results"]
    for ax, task in panels:
        rows = ablations.loc[ablations.task.eq(task) & ablations.fold.eq("mean")]
        names = rows.candidate_id + " vs " + rows.reference_id + " · " + rows.change
        ax.barh(names, rows.improvement_pct, color=[TEAL if value >= 0 else "#a76038" for value in rows.improvement_pct])
        ax.tick_params(axis="y", labelsize=8)
        ax.axvline(0, color="#435260", linewidth=.7)
        ax.set(title=LABELS[task], xlabel="Error reduction (%)")
    _save(fig, folder, "05_controlled_ablations")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6))
    for ax, task in zip(axes, ("demand_lag", "demand_calendar"), strict=True):
        chosen = _comparison_ids(task, selections)
        part = predictions.loc[predictions.task.eq(task) & predictions.candidate_id.isin(chosen)
                               & predictions.target_time.ge(pd.Timestamp("2022-06-01"))
                               & predictions.target_time.lt(pd.Timestamp("2022-06-03"))]
        if not part.empty:
            actual = part.drop_duplicates("row_in_fold")
            ax.step(actual.target_time, actual.actual, where="post", color="#626971", label="Observed", alpha=.65)
            for candidate, segment in part.groupby("candidate_id"):
                ax.plot(segment.target_time, segment.predicted, linewidth=1, label=candidate)
            ax.legend(ncols=4)
        ax.set(title=LABELS[task], ylabel=UNITS[task])
    _save(fig, folder, "06_demand_validation_series")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    for ax, task in zip(axes, ("demand_lag", "demand_calendar"), strict=True):
        ids = _comparison_ids(task, selections)
        data = folds.loc[folds.task.eq(task) & folds.candidate_id.isin(ids) & folds.status.eq("success")]
        if not data.empty:
            observed = data.drop_duplicates("fold")
            ax.plot(observed.fold, observed.actual_total, "o--", color="#30363d", label="Observed")
            for candidate, group in data.groupby("candidate_id"):
                ax.plot(group.fold, group.predicted_total, "o-", label=candidate)
            ax.legend()
        ax.set(title=LABELS[task], ylabel="Starts on scored targets")
    _save(fig, folder, "07_demand_validation_totals")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task in zip(axes, ("energy", "duration"), strict=True):
        chosen = _comparison_ids(task, selections)
        part = predictions.loc[predictions.task.eq(task) & predictions.candidate_id.isin(chosen) & predictions.fold.eq("2022-06")]
        if not part.empty:
            high = max(part.actual.max(), part.predicted.max())
            ax.plot([0, high], [0, high], "--", color="#758596", linewidth=1)
            for candidate, group in part.groupby("candidate_id"):
                ax.scatter(group.actual, group.predicted, alpha=.2, s=9, label=candidate, rasterized=True)
            ax.legend()
        ax.set(title=f"{LABELS[task]} · June", xlabel=f"Observed ({UNITS[task]})", ylabel=f"Predicted ({UNITS[task]})")
    _save(fig, folder, "08_sessions_actual_vs_predicted")

    fig, panels = _panels()
    for ax, task in panels:
        ids = _comparison_ids(task, selections)
        part = predictions.loc[predictions.task.eq(task) & predictions.candidate_id.isin(ids)]
        if not part.empty:
            bins = np.linspace(part.residual.min(), part.residual.max(), 32)
            for candidate, group in part.groupby("candidate_id"):
                ax.hist(group.residual, bins=bins, histtype="step", density=True, label=candidate)
            ax.legend()
        ax.set(title=LABELS[task], xlabel=f"Observed minus predicted ({UNITS[task]})", ylabel="Density")
    _save(fig, folder, "09_validation_residuals")


def write_report(root, outputs, selections, elapsed, station, integrity):
    """Summarise matched development evidence and separately label historical scores."""
    directory = root / PHASE_A
    targets = pd.read_csv(directory / "target_statistics.csv")
    quality = pd.read_csv(directory / "dataset_quality.csv", keep_default_na=False)
    old = pd.read_csv(directory / "original_model_audit.csv")
    sanity = pd.read_csv(directory / "baseline_sanity.csv")
    relationship = pd.read_csv(directory / "energy_duration_relationship.csv")
    reference = sanity.loc[sanity.task.eq("demand_calendar") & sanity.subset.eq("all")].groupby("method").rmse.mean()
    resolutions = targets.loc[targets.group.eq("resolution")].set_index("level")
    counts = quality.loc[quality.check.eq("records")].set_index("scope")["count"]
    pearson = relationship.loc[relationship.group.eq("all"), "pearson"].iloc[0]
    ranking = outputs["model_rankings"]
    folds = outputs["validation_fold_metrics"]
    attempted = int(folds.attempts.sum()) if "attempts" in folds else int(folds.status.ne("not_run").sum())
    succeeded = int(folds.status.eq("success").sum())
    unattempted = int(folds.status.eq("not_run").sum())
    smoke_checkpoints = list((directory / "phase11b_smoke").glob("*/checkpoints/*.json"))
    smoke_completed = sum(json.loads(path.read_text(encoding="utf-8"))["status"] == "success" for path in smoke_checkpoints)
    failures = outputs["candidate_failures"]
    recovered = int(failures["disposition"].eq("recovered").sum()) if "disposition" in failures else 0
    input_link = "../outputs/results/ml_experiments/phase11b"
    lines = [
        "# Phase 11B · Controlled model comparison", "",
        "The comparison asks whether alternative algorithms, available temporal features and robust target treatments improve predictions on matched development rows. A1 uses observed history to predict one interval. A2 forecasts future counts from calendar and frozen profiles. B predicts delivered kWh and C predicts recorded elapsed session time in minutes. These recorded outcomes are proxies when mapped to synthetic requests.", "",
        "## Phase 11A evidence and historical context", "",
        f"The original dataset has {counts.loc['raw']:,} records and the public slow-charging cohort has {counts.loc['cohort']:,} sessions. "
        f"Development bins with zero starts accounted for {resolutions.loc['15min','zero_percentage']:.2f}% at 15 minutes and "
        f"{resolutions.loc['1h','zero_percentage']:.2f}% at one hour, with {resolutions.loc['1D','mean']:.2f} daily starts on average. "
        f"The energy–duration Pearson correlation was {pearson:.3f} in eligible development rows. "
        f"A2's Phase 11A hourly and weekday-slot references achieved {reference.loc['hourly_weekday_hour_then_pooled_shares']:.4f} "
        f"and {reference.loc['weekday_slot_mean']:.4f} RMSE. "
        "The original forests underestimated historical arrival totals, and the session models underestimated June upper tails. "
        "Log1p reversed both target skews and increased absolute duration skew. [Phase 11A audit](ml_feature_experiments.md)", "",
        "These archived August–September scores describe the original historical evaluation. All improvements below use matched fold-refitted controls.", "",
        markdown_table(["Task", "Historical MAE", "Historical RMSE", "Historical R²", "Observed total", "Predicted total"], [
            (ALIASES[row.task], f"{row.mae:.4f}", f"{row.rmse:.4f}", f"{row.r2:.4f}", f"{row.actual_total:.2f}", f"{row.predicted_total:.2f}")
            for row in old.loc[old.partition.eq("test") & old.family.ne("reference")].itertuples(index=False)]), "",
        "## Fixed design and leakage controls", "",
        "Training expands from 1 October 2021 to each March–June 2022 origin. The Phase 11A feature tables were reconstructed from development data and compared with the supplied fold exports. This verifies strict session label availability, fold-specific histories, and the existing A2 horizon edges. Candidate comparisons share ordered validation targets and a row fingerprint within each task and month. July remains reserved for later calibration. The August–September scores above come from the existing audit.", "",
        "A1 uses only completed bins at issue time. A2 scores the same unrounded +15 to +120 minute targets for every candidate, using disjoint issue blocks. Hourly candidates fit complete pre-origin hours and use four training-only quarter-hour shares that sum to each hourly forecast. Validation hours never update those shares. Daily errors include only complete 96-slot dates. For A2, the statistical references use the complete earlier training grid, while the direct learned candidates use the common prepared training rows after horizon-edge exclusions.", "",
        "The fixed manifest includes the frozen Random Forest and absolute-loss Gradient Boosting settings, Poisson regression for sparse counts, shallow Extra Trees, robust Huber variants and log1p treatment for session targets. A1 tests shifted summaries of completed bins. A2 tests additional clock features and historical weekday-hour and weekday-slot profiles. B and C test completed-session group mean, median, spread and support. All scaling and category encoding are fold-local. Session group features for training rows use completed earlier sessions, and inference uses fixed training summaries. The inverse transforms precede all original-unit scoring. "
        f"[Manifest and hyperparameters]({input_link}/candidate_manifest.csv)", "",
        f"The manifest included {len(ranking)} configurations and {len(folds)} planned fold jobs. "
        f"The smoke run completed {smoke_completed} of {len(smoke_checkpoints)} attempts. "
        f"The full comparison completed {succeeded} jobs in {attempted} attempts, with "
        f"{attempted-succeeded} unsuccessful attempts, "
        f"{recovered} recovered attempts and {unattempted} unattempted jobs. "
        f"Active comparison time was {elapsed:.2f} s including startup. All candidates used seed 42 and one estimator worker. "
        "The primary ranking uses mean fold RMSE for demand and MAE for sessions, then the secondary metric, declared simplicity and ID. "
        "Standard deviations use the four fold scores. Win counts are descriptive because the folds share parts of their training history.", "",
        "## Matched validation results", "",
    ]
    if recovered:
        lines.extend(["The first full pass recorded an A2 setup failure where the full-grid history lacked calendar keys. "
                      "Adding deterministic features from that history's timestamps recovered the affected folds. "
                      "The manifest, eligibility rules and completed checkpoints stayed fixed. "
                      f"The first and recovered attempts are recorded in the [failure inventory]({input_link}/candidate_failures.csv).", ""])
    for task, group in ranking.groupby("task", sort=False):
        metric = group.primary_metric.iloc[0]
        lines.extend([f"### {LABELS[task]}", "",
            markdown_table(["Rank", "ID", "Algorithm", "Features / target", "MAE", "RMSE", "R²", "Bias",
                            f"SD {metric.upper()}", "Reduction vs control", "Fold wins", "Fit s"], [
                (row["rank"] if pd.notna(row["rank"]) else "—", row.candidate_id, row.algorithm,
                 f"{row.feature_block} / {row.target_treatment}", f"{row.mean_mae:.4f}", f"{row.mean_rmse:.4f}",
                 f"{row.mean_r2:.4f}", f"{row.mean_bias:+.4f}", f"{row[f'sd_{metric}']:.4f}",
                 f"{row.improvement_vs_control_pct:+.2f}%" if pd.notna(row.improvement_vs_control_pct) else "—",
                 row.folds_win if row.role != "control" else "—", f"{row.mean_fit_seconds:.3f}")
                for _, row in group.iterrows()]), "",
        ])
        for key in ROLES:
            entry = selections["tasks"][task][key]
            name = key.replace("_", " ").capitalize()
            lines.append(f"- **{name}.** {entry['candidate_id']} at {entry['validation_primary']:.4f} {metric.upper()}."
                         if entry else f"- **{name}.** No eligible configuration.")
        lines.append("")
        alternative = selections["tasks"][task]["best_alternative"]
        if alternative and alternative["improvement_vs_control_pct"] is not None:
            effect = alternative["improvement_vs_control_pct"]
            n_won = group.loc[group.candidate_id.eq(alternative["candidate_id"]), "folds_win"].iloc[0]
            lines.extend([f"Against the original control, the best alternative's primary error changed by "
                          f"{-effect:+.2f}% and it won {n_won} of the four matched folds on that metric.", ""])
        chosen = _comparison_ids(task, selections)
        scored = folds.loc[folds.task.eq(task) & folds.candidate_id.isin(chosen) & folds.status.eq("success")]
        if len(scored):
            lines.extend([markdown_table(["Fold", "Configuration", "Primary error", "Bias", "MAE", "RMSE", "R²"], [
                (row["fold"], row.candidate_id, f"{row[metric]:.4f}", f"{row.bias:+.4f}", f"{row.mae:.4f}",
                 f"{row.rmse:.4f}", f"{row.r2:.4f}") for _, row in scored.iterrows()]), ""])
    ablations = outputs["feature_ablation_results"]
    lines.extend(["## Controlled feature and target ablations", "",
        markdown_table(["Change", "Same-family pair", "Folds", "Reference", "Candidate", "Reduction"], [
            (row.change, f"{row.reference_id} → {row.candidate_id}", row.matched_folds, f"{row.reference_error:.4f}",
             f"{row.candidate_error:.4f}", f"{row.improvement_pct:+.2f}%")
            for row in ablations.loc[ablations.fold.eq("mean")].itertuples(index=False)]), "",
        "Feature comparisons hold the estimator settings fixed. The log1p and Huber rows isolate target scale and loss. Algorithm rankings describe complete configurations.", "",
        "## Bias, tails and computation", "",
    ])
    diagnostic_rows = []
    for task in ALIASES:
        ids = _comparison_ids(task, selections)
        source, tail_label = (("demand_bias_comparison", "high") if task.startswith("demand_")
                              else ("target_range_errors", "upper_tail"))
        source_rows = outputs[source]
        per_tail = source_rows.loc[source_rows.subset.eq(tail_label)].groupby("candidate_id")[["mae", "bias"]].mean()
        overall = folds.loc[folds.candidate_id.isin(ids) & folds.status.eq("success")].groupby("candidate_id")
        for candidate, values in overall:
            tail = per_tail.loc[candidate]
            daily = values.daily_mae.mean()
            diagnostic_rows.append((ALIASES[task], candidate, f"{values.bias.mean():+.3f}", f"{tail.mae:.3f}", f"{tail.bias:+.3f}",
                                    f"{daily:.2f}" if pd.notna(daily) else "—",
                                    f"{values.fit_seconds.sum():.2f}", f"{values.prediction_seconds.sum():.3f}"))
    lines.extend([markdown_table(["Task", "ID", "Mean fold bias", "Tail MAE", "Tail bias", "Daily MAE", "Fit s", "Prediction s"],
                                 diagnostic_rows), "",
        "Bias is prediction minus observation. Residuals use observed minus predicted. Session target ranges use fold-training terciles and the 90th percentile for the upper tail. High demand uses the 90th percentile of positive training counts. The four busiest training hours define each peak subset. Forecast lead errors are reported separately for all eight A2 leads.", "",
        f"[Fold metrics]({input_link}/validation_fold_metrics.csv) · [Matched differences]({input_link}/paired_model_comparisons.csv) · "
        f"[Lead metrics]({input_link}/forecast_horizon_metrics.csv) · [Demand bias]({input_link}/demand_bias_comparison.csv) · "
        f"[Target ranges]({input_link}/target_range_errors.csv) · [Runtime]({input_link}/training_runtime_summary.csv)", "",
        "## Deployment and next phase", "",
        f"A2 requires the issue clock and frozen training statistics. B/C features were reconstructed with the original virtual context "
        f"({station['Location']}, charger class {station['ChargerType']}, operator code {station['ChargerCompany']}). "
        "Group features need the frozen lookup and fallback in a future adapter. A1 requires observed pooled history and is excluded from the operational GA forecast shortlist. A later phase can freeze a development choice, refit it, calibrate it on July, and report the previously inspected test months as an exploratory comparison. Prediction differences alone cannot establish a realised control benefit.", "",
        "The small, pooled cohort and overlapping expanding windows limit generalisation. Sparse demand and underpredicted upper tails remain relevant even if average errors improve. "
        f"The protected snapshot matched across {integrity['file_count']:,} original and Phase 11A files. "
        f"[Integrity check]({input_link}/artifact_integrity.json) · [Rankings]({input_link}/model_rankings.csv) · "
        f"[Provisional configurations]({input_link}/provisional_selected_models.json) · [Figures](../outputs/figures/ml_experiments/phase11b/)", "",
        f"[Failed and incomplete jobs]({input_link}/candidate_failures.csv)", "",
        "## Reproduce in Windows CMD", "",
        "~~~cmd",
        r"cd /d C:\EV_Charging_Optimisation",
        r".venv\Scripts\python.exe -W error -m scripts.train_ml_experiments --smoke",
        r".venv\Scripts\python.exe -W error -m scripts.train_ml_experiments",
        r'.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_ml_experiment*.py" -v',
        r".venv\Scripts\python.exe -W error -m unittest discover -s tests",
        "~~~",
    ])
    overall = ranking.loc[ranking.best_overall]
    if not overall.empty:
        gains = overall.improvement_vs_control_pct.dropna()
        primary_notes = [
            "## Interpretation", "",
            f"The reductions in the primary metric for the provisional winners ranged from {gains.min():.3f}% to {gains.max():.3f}% "
            "relative to their matched controls. Treat these as small development differences.", "",
        ] if not gains.empty else []
        for row in overall.itertuples(index=False):
            reference_row = ranking.loc[ranking.candidate_id.eq(CONTROLS[row.task])].iloc[0]
            primary_notes.append(f"- **{ALIASES[row.task]} {row.candidate_id}.** Mean RMSE was {row.mean_rmse:.4f} "
                                 f"against {reference_row.mean_rmse:.4f} for the control. Mean bias was "
                                 f"{row.mean_bias:+.4f} against {reference_row.mean_bias:+.4f}.")
        leads = outputs["forecast_horizon_metrics"]
        best = selections["tasks"].get("demand_calendar", {}).get("best_overall")
        if best:
            lead_errors = leads.loc[leads.candidate_id.eq(best["candidate_id"])].groupby("lead_minutes").rmse.mean()
            if len(lead_errors):
                primary_notes.extend(["", "A2 mean fold RMSE by lead for the provisional winner was " +
                                      ", ".join(f"+{lead:g} min {error:.4f}" for lead, error in lead_errors.items()) + "."])
        insertion = lines.index("## Deployment and next phase")
        lines[insertion:insertion] = [*primary_notes, ""]
    (root / "reports/ml_improvement_evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
