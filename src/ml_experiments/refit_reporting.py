"""Write measured historical comparisons and describe the experimental adapter."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ml_experiments.candidate_models import ALIASES
from src.ml_experiments.prediction_adapter import UNITS
from src.ml_experiments.reporting import BLUE, TEAL, _save, markdown_table


DISPLAY = {"archived_phase5": "Archived Phase 5", "refitted_control": "Matched control",
           "selected": "Selected experiment", "statistical_reference": "Training reference"}
COLOURS = ["#8193a2", BLUE, TEAL, "#99835a"]
LABELS = {"demand_lag": "A1 · One-step demand", "demand_calendar": "A2 · Future demand",
          "energy": "B · Delivered energy", "duration": "C · Elapsed duration"}


def write_figures(output, figures):
    matplotlib.rcParams["svg.hashsalt"] = "cm4607-phase-11c"
    figures.mkdir(parents=True, exist_ok=True)
    metrics = output["historical_test_metrics"]
    for number, metric, name in (("01", "mae", "MAE"), ("02", "rmse", "RMSE"), ("03", "r2", "R²"), ("04", "bias", "Signed bias")):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, task in zip(axes.flat, ALIASES, strict=True):
            scores = metrics.loc[metrics.task.eq(task)]
            ax.barh(scores.role.map(DISPLAY), scores[metric], color=COLOURS)
            ax.invert_yaxis()
            if metric in ("r2", "bias"):
                ax.axvline(0, color="#344963", linewidth=.8)
            ax.set(title=LABELS[task], xlabel=name if metric == "r2" else f"{name} ({UNITS[task]})")
        _save(fig, figures, f"{number}_historical_{metric}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task in zip(axes, ("demand_lag", "demand_calendar"), strict=True):
        scores = metrics.loc[metrics.task.eq(task)]
        ax.bar(range(len(scores)), scores.predicted_total, color=COLOURS)
        ax.axhline(scores.actual_total.iloc[0], label="Observed", linestyle="--", color="#283d50")
        ax.set(title=LABELS[task], ylabel="Pooled starts over matched targets", xticks=range(len(scores)),
               xticklabels=["Archived", "Control", "Selected", "Reference"])
        ax.legend()
    _save(fig, figures, "05_historical_demand_totals")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, task in zip(axes.flat, ALIASES, strict=True):
        key, name = ("demand_bias_comparison", "high") if task.startswith("demand_") else ("target_range_errors", "upper_tail")
        data = output[key]
        selected = data.loc[data.task.eq(task) & data.subset.eq(name)]
        ax.barh(selected.role.map(DISPLAY), selected.mae, color=COLOURS)
        ax.invert_yaxis()
        ax.set(title=LABELS[task], xlabel=f"High-target MAE ({UNITS[task]})")
    _save(fig, figures, "06_upper_tail_errors")

    predictions = output["historical_test_predictions"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, task in zip(axes.flat, ALIASES, strict=True):
        panel = predictions.loc[predictions.task.eq(task) & predictions.role.isin(("refitted_control", "selected"))]
        high = max(panel.actual.max(), panel.predicted.max())
        ax.plot([0, high], [0, high], "--", color="#627782", linewidth=1)
        for role, colour in (("refitted_control", BLUE), ("selected", TEAL)):
            sample = panel.loc[panel.role.eq(role)]
            ax.scatter(sample.actual, sample.predicted, alpha=.22, c=colour, s=10, label=DISPLAY[role], rasterized=True)
        ax.set(title=LABELS[task], xlabel=f"Observed ({UNITS[task]})", ylabel=f"Predicted ({UNITS[task]})")
        ax.legend()
    _save(fig, figures, "07_historical_actual_vs_predicted")


def write_report(path, outputs, selection, integrity, elapsed):
    assessment = outputs["historical_test_metrics"]
    relative = outputs["original_vs_experimental"]
    refit = outputs["refit_summary"]
    population = selection["training_populations"]
    results_link = "../outputs/results/ml_experiments/phase11c"
    lines = [
        "# Phase 11C · Frozen experimental refits and historical evaluation", "",
        "This phase refits the four configurations selected by the predeclared Phase 11B metrics and their matched original controls. "
        "It evaluates them on previously inspected historical observations. The evaluation is exploratory. Results describe prediction "
        "errors on the recorded charging cohort. The effect on queueing and power allocation remains unmeasured.", "",
        "## Frozen choices and training populations", "",
        markdown_table(["Task", "Frozen candidate", "Matched control", "Through-June rows per fit", "Selection metric",
                        "Validation control", "Validation candidate", "Validation reduction"], [
            (ALIASES[task], choices["selected"]["candidate_id"], choices["refitted_control"]["candidate_id"],
             f"{population[task]['eligible_rows']:,}", choices["selected"]["primary_metric"].upper(),
             f"{choices['refitted_control']['validation']['primary_mean']:.4f}",
             f"{choices['selected']['validation']['primary_mean']:.4f}",
             f"{choices['selected']['validation']['improvement_vs_control_pct']:+.3f}%")
            for task, choices in selection["tasks"].items()]), "",
        "A1-09 uses 64 Extra Trees, depth 8 and minimum leaf size 15. It adds shifted recent count summaries and remains a one-step "
        "observed-history benchmark. A2-11 keeps the original 80-tree Random Forest, depth 7 and minimum leaf size 20, adding "
        "hour-by-weekend and cyclical month features. B-07 and C-07 use independent absolute-loss Gradient Boosting estimators with "
        "120 trees, learning rate 0.04, depth 3 and minimum leaf size 12. Their saved estimators apply log1p in fitting and expm1 "
        "during prediction. C-07 is the predeclared validation MAE winner. Its development RMSE, bias magnitude and R² were worse "
        "than the matched control's. The improvements were marginal across the four validation months. "
        "[Frozen selection](../models/experiments/selected_models.json) · [Phase 11B evidence](ml_improvement_evaluation.md)", "",
        "All eight model fits used rows from 2021-10-01 inclusive to 2022-07-01 exclusive. A1 drops the lag warm-up. A2 excludes "
        "partial issue blocks using the Phase 11A boundaries and scores leads of 15 through 120 minutes. Session rows come from the "
        "original public slow-charging cohort and require valid positive elapsed time, finite nonnegative energy and completion "
        "strictly before the cutoff. Session inputs contain only the recorded-start calendar and existing venue, charger class and "
        "operator. All transformations and category vocabularies were fitted using the relevant development rows. Missing session "
        "categories use the Phase 11A missing marker and the fitted encoder accepts unseen levels.", "",
        "Archived models were fitted before June. Training each original configuration through June on the exact population of its "
        "experimental counterpart separates additional training data from configuration differences. The configuration comparison "
        "for A1 changes the estimator and features together. A2 isolates the extra calendar features and the two session comparisons "
        "isolate target scale. The seal was written before historical scoring, and predictions began after all eight saved binaries "
        "and their reload checks passed.", "",
        "## Exploratory historical testing", "",
        "Recorded targets start on 2022-08-01 and exclude 2022-09-30. Session labels must complete strictly before 2022-10-01. "
        "For A1, timestamps and counts leading up to each issue, including the preceding July history, serve only as completed lag "
        "context. A2 reconstructs every predictor from its future calendar targets. Its common test population excludes eight "
        "edge bins, so its archived comparator was scored again on the same smaller grid. The older published A2 score on 5,760 "
        "bins is historical context. A1 uses the training weekday-slot reference, A2 uses an hourly weekday-hour reference with "
        "training-quarter proportions, and the session targets use training medians.", "",
        markdown_table(["Task", "Comparison", "ID", "Train n", "Test n", "MAE", "RMSE", "R²", "Bias", "Median abs. error"], [
            (ALIASES[row.task], DISPLAY[row.role], row.candidate_id, f"{row.train_n:,}", f"{row.n:,}", f"{row.mae:.4f}",
             f"{row.rmse:.4f}", f"{row.r2:.4f}", f"{row.bias:+.4f}", f"{row.median_absolute_error:.4f}")
            for row in assessment.itertuples(index=False)]), "",
        "Demand errors are in starts per 15 minutes, energy errors in kWh and elapsed-duration errors in minutes. Bias is "
        "prediction minus observation. Train counts for the hourly reference are complete hourly bins. Daily demand errors include "
        "only complete 96-slot dates. [Historical metrics](" + results_link + "/historical_test_metrics.csv)", "",
        "## Matched differences and trade-offs", "",
        markdown_table(["Task", "Main metric", "Control", "Experimental", "Historical reduction", "MAE reduction", "RMSE reduction",
                        "R² change", "Bias change"], [
            (ALIASES[row.task], row.primary_metric.upper(), f"{getattr(row, f'control_{row.primary_metric}'):.4f}",
             f"{getattr(row, f'candidate_{row.primary_metric}'):.4f}", f"{row.primary_error_reduction_pct:+.3f}%",
             f"{row.mae_reduction_pct:+.3f}%", f"{row.rmse_reduction_pct:+.3f}%",
             f"{row.candidate_minus_control_r2:+.4f}", f"{row.candidate_minus_control_bias:+.4f}")
            for row in relative.itertuples(index=False)]), "",
    ]
    for row in relative.itertuples(index=False):
        direction = "lower" if row.primary_error_reduction_pct > 0 else "higher" if row.primary_error_reduction_pct < 0 else "unchanged"
        lines.append(f"- **{ALIASES[row.task]} {row.candidate_id}.** Historical {row.primary_metric.upper()} was {direction} "
                     f"relative to the matched control ({row.primary_error_reduction_pct:+.3f}% reduction).")
    lines.extend(["", "The two demand RMSE gains seen in Phase 11B reversed on historical testing even though their MAE fell. "
                  "Both selected demand models underestimated volume more than their matched controls. B and C retained small MAE "
                  "reductions. C also worsened on RMSE, signed bias magnitude, R² and upper-tail MAE. The sealed selection is retained.", ""])
    demand_total = outputs["demand_bias_comparison"].query("subset == 'all'")
    lines.extend([markdown_table(["Task", "Comparison", "Observed starts", "Expected starts", "Relative bias", "Complete-day MAE"], [
        (ALIASES[row.task], DISPLAY[row.role], f"{row.actual_total:.0f}", f"{row.predicted_total:.2f}",
         f"{row.aggregate_relative_bias_pct:+.2f}%", f"{row.daily_mae:.2f}") for row in demand_total.itertuples(index=False)
    ]), ""])
    lines.extend(["", markdown_table(["Task", "Upper-tail n", "Control MAE", "Selected MAE", "Control bias", "Selected bias"], [
        (ALIASES[row.task], int(row.upper_tail_n), f"{row.refitted_control_upper_tail_mae:.3f}",
         f"{row.selected_upper_tail_mae:.3f}", f"{row.refitted_control_upper_tail_bias:+.3f}",
         f"{row.selected_upper_tail_bias:+.3f}") for row in relative.loc[relative.task.isin(("energy", "duration"))].itertuples(index=False)
    ]), "", "Session ranges and upper tails use matched development terciles and the development 90th percentile. Demand "
        "diagnostics include zero and positive bins, training-defined high demand and peak hours, relative aggregate bias, daily MAE "
        "and all A2 lead times.", "",
        f"[Paired comparison]({results_link}/original_vs_experimental.csv) · [Demand bias]({results_link}/demand_bias_comparison.csv) · "
        f"[Lead metrics]({results_link}/forecast_horizon_metrics.csv) · [Target ranges]({results_link}/target_range_errors.csv) · "
        "[Figures](../outputs/figures/ml_experiments/phase11c/)", "",
        "## Deployment, integrity and next phase", "",
        f"The saved package is {selection['model_version']}. A2 generated eight future quarter-hour expectations over a midnight "
        "boundary in both roles. B and C accepted the original virtual station context of public area, charger class 0 and the "
        "training-derived operator. The adapter validates the model files, schemas and transformation ownership. The A1 adapter "
        "requires uninterrupted observed starts from the recorded history origin and is separate from the A2 future-forecast entry point.", "",
        "July uncertainty calibration remains reserved for Phase 12A. Future July residuals should be rebuilt with these fitted pipelines, "
        "the recorded issue and lead for A2, and the same eligible source-row IDs for B and C. These IDs support alignment and are "
        "excluded from prediction inputs. New uncertainty and rolling-controller tests are required before replacing any production "
        "forecasts. The recorded dataset pools session starts and measures delivered energy and elapsed time, not requested energy, "
        "physical station arrivals or intended departure deadlines.", "",
        f"Eight measured fit times total {refit.fit_seconds.sum():.2f} s. The run took {elapsed:.2f} s through scoring, before "
        f"figure and report export. The SHA-256 inventory matched across {integrity['file_count']:,} protected original and earlier-phase "
        "files. Binary models and prediction datasets are ignored by Git. "
        f"[Runtime]({results_link}/runtime_summary.csv) · [Compatibility]({results_link}/deployment_compatibility.csv) · "
        f"[Integrity]({results_link}/artifact_integrity.json)", "",
        "## Reproduce in Windows CMD", "",
        "~~~cmd",
        r"cd /d C:\EV_Charging_Optimisation",
        r".venv\Scripts\python.exe -W error -m scripts.refit_ml_experiments",
        r'.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_ml_experiment*.py" -v',
        r".venv\Scripts\python.exe -W error -m unittest discover -s tests",
        "~~~",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
