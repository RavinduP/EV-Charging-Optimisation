"""Export reproducible plots and the Phase 11A evidence report."""

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {"demand_lag": "A1 · Lag demand", "demand_calendar": "A2 · Calendar demand",
          "energy": "B · Delivered energy", "duration": "C · Elapsed duration"}
BLUE = "#245d83"
TEAL = "#087e87"


def _save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=160)
    fig.savefig(folder / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def write_figures(folder, counts, profile, sessions, records):
    """Plot eligible development observations with interpretable physical units."""
    matplotlib.rcParams["svg.hashsalt"] = "cm4607-phase-11a"
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (resolution, values) in zip(axes.flat, counts.items(), strict=True):
        bins = np.arange(values.min() - .5, values.max() + 1.5)
        ax.hist(values, bins=bins, color=BLUE)
        ax.set(title=f"{resolution} · {values.eq(0).mean():.1%} zero bins", xlabel="Recorded starts", ylabel="Bins")
    _save(fig, folder, "01_arrival_count_distribution")

    hourly = profile.loc[profile.resolution.eq("1h") & profile.group.eq("hour")]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(hourly.level.astype(int), hourly["mean"], "o-", color=TEAL)
    ax.set(xlabel="Recorded hour", ylabel="Mean starts / hour", xticks=range(0, 24, 2))
    _save(fig, folder, "02_hourly_demand")

    weekly = profile.loc[profile.group.eq("weekday_hour"), ["level", "mean"]].copy()
    weekly[["weekday", "hour"]] = weekly.level.str.split("|", expand=True).astype(int)
    grid = weekly.pivot(index="weekday", columns="hour", values="mean")
    fig, ax = plt.subplots(figsize=(9, 4))
    heat = ax.imshow(grid, aspect="auto", cmap="YlGnBu")
    ax.set(xlabel="Recorded hour", xticks=range(0, 24, 2), yticks=range(7),
           yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    fig.colorbar(heat, ax=ax, label="Mean starts / hour")
    _save(fig, folder, "03_weekday_hour_heatmap")

    counts_15 = counts["15min"]
    lags = np.arange(1, 673)
    acf = [counts_15.autocorr(lag) for lag in lags]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(lags, acf, color=BLUE, linewidth=1)
    ax.axhline(0, color="#546270", linewidth=.7)
    ax.set(xlabel="Lag (15-minute intervals)", ylabel="Pearson autocorrelation", xticks=range(0, 673, 96))
    _save(fig, folder, "04_demand_autocorrelation")

    for number, column, title, unit in (
        ("05", "delivered_energy_kwh", "delivered_energy", "Delivered energy (kWh)"),
        ("06", "elapsed_duration_minutes", "elapsed_duration", "Elapsed session time (min)"),
    ):
        values = sessions[column]
        fig, (raw, log) = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, samples, xlabel in ((raw, values, unit), (log, np.log1p(values), f"log1p({unit})")):
            ax.hist(samples, bins=45, color=TEAL)
            ax.set(xlabel=xlabel, ylabel="Sessions")
        _save(fig, folder, f"{number}_{title}_distribution")

    fig, ax = plt.subplots(figsize=(7, 5))
    density = ax.hexbin(sessions.delivered_energy_kwh, sessions.elapsed_duration_minutes,
                        gridsize=36, mincnt=1, bins="log", cmap="viridis")
    ax.scatter(sessions.delivered_energy_kwh, sessions.elapsed_duration_minutes, s=2, alpha=.08, color="#25334B")
    ax.set(xlabel="Delivered energy (kWh)", ylabel="Elapsed session time (min)")
    fig.colorbar(density, ax=ax, label="Sessions per bin (log colour)")
    _save(fig, folder, "07_energy_duration_joint")

    for number, kind in (("08", "residuals"), ("09", "actual_vs_predicted")):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, (task, slices) in zip(axes.flat, records.items(), strict=True):
            june = slices["selection"]
            unit = "starts / 15 min" if task.startswith("demand_") else "kWh" if task == "energy" else "min"
            if kind == "residuals":
                ax.hist(june.residual, bins=35, color=BLUE)
                ax.axvline(0, color="#485559")
                ax.set(xlabel=f"Observed minus predicted ({unit})", ylabel="Observations")
            else:
                high = max(june.actual.max(), june.predicted.max())
                ax.plot([0, high], [0, high], "--", color="#74808a", linewidth=1)
                ax.scatter(june.actual, june.predicted, s=9, alpha=.26, color=TEAL)
                ax.set(xlabel=f"Observed ({unit})", ylabel=f"Predicted ({unit})")
            ax.set_title(LABELS[task])
        fig.suptitle("Frozen models · June 2022 selection observations")
        _save(fig, folder, f"{number}_june_{kind}")


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(str(value).replace("|", "/") for value in row) + " |" for row in rows)])


def write_report(path, config, original, raw, quality, audit, targets, profile, relationships, residuals, counts, baseline):
    q = quality.set_index(["scope", "check", "field"])["count"]
    blanks = int(quality.loc[quality.check.eq("blank_values"), "count"].sum())
    tests = audit.loc[audit.partition.eq("test")]
    saved = tests.loc[tests.family.ne("reference")]
    contexts = []
    for row in saved.itertuples(index=False):
        reference = tests.loc[tests.task.eq(row.task) & tests.family.eq("reference")].iloc[0]
        pairs = audit.loc[audit.task.eq(row.task) & audit.model_id.eq(row.model_id)].set_index("partition")
        contexts.append([LABELS[row.task], row.model_id, f"{row.train_n:,} / {row.selection_n:,} / {row.test_n:,}",
                         f"{pairs.loc['train','mae']:.4f} / {pairs.loc['selection','mae']:.4f}",
                         f"{pairs.loc['train','rmse']:.4f} / {pairs.loc['selection','rmse']:.4f}",
                         f"{row.mae:.4f}", f"{row.rmse:.4f}", f"{row.r2:.4f}", f"{row.bias:+.4f}",
                         f"{reference.mae:.4f} / {reference.rmse:.4f}"])
    table = markdown_table(["Task", "Frozen choice", "Train / June / test n", "Train / June MAE", "Train / June RMSE",
                            "Test MAE", "Test RMSE", "Test R²", "Test bias", "Test reference MAE / RMSE"], contexts)
    demand_stats = targets.loc[targets.group.eq("resolution")]
    volume = markdown_table(["Resolution", "Bins", "Zero bins", "Mean", "SD", "P95", "Max"], [
        (row.level, f"{row.n:,}", f"{row.zero_percentage:.2f}%", f"{row.mean:.3f}", f"{row.sd:.3f}",
         f"{row.p95:g}", f"{row.maximum:g}") for row in demand_stats.itertuples(index=False)
    ])
    month = profile.loc[profile.resolution.eq("1D") & profile.group.eq("month")]
    peak = profile.loc[profile.resolution.eq("1h") & profile.group.eq("hour")].nlargest(4, "mean")
    weekday = profile.loc[profile.resolution.eq("1D") & profile.group.eq("weekend")]
    acf = profile.loc[profile.group.eq("autocorrelation")].set_index("level")["mean"]
    total_session = targets.loc[targets.group.eq("all")]
    session_table = markdown_table(["Target", "n", "Mean", "Median", "SD", "P05", "P95", "IQR flags", "Skew"], [
        (row.target, f"{row.n:,}", f"{row.mean:.2f}", f"{row.median:.2f}", f"{row.sd:.2f}",
         f"{row.p05:.2f}", f"{row.p95:.2f}", row.iqr_outliers, f"{row.skewness:.2f}")
        for row in total_session.itertuples(index=False)
    ])
    overall = relationships.loc[relationships.group.eq("all")].iloc[0]
    tails = residuals.loc[residuals.partition.eq("selection") & residuals.subset.eq("high_training_threshold")]
    residual_table = markdown_table(["Task", "Training high threshold", "June tail n", "Tail MAE", "Tail bias",
                                     "Tail signed residual P05 / median / P95"], [
        (LABELS[row.task], f"{row.high_target_threshold:.2f}", row.n, f"{row.mae:.3f}", f"{row.bias:+.3f}",
         f"{row.residual_p05:.2f} / {row.residual_median:.2f} / {row.residual_p95:.2f}") for row in tails.itertuples(index=False)
    ])
    sanity = baseline.loc[baseline.subset.eq("all")].groupby(["task", "method"], sort=False)[["rmse", "mae", "daily_mae"]].mean()
    reference_table = markdown_table(["Task", "Sanity reference", "Mean fold RMSE", "Mean fold MAE", "Mean fold daily MAE"],
                                     [(LABELS[task], method, f"{row.rmse:.4f}", f"{row.mae:.4f}", f"{row.daily_mae:.2f}")
                                      for (task, method), row in sanity.iterrows()])
    fold_table = markdown_table(["Month", "Task", "Train rows", "Validation rows", "Late training labels", "Late validation labels"],
                                [(fold, LABELS[task], f"{part.loc['train','eligible_rows']:,}", f"{part.loc['validation','eligible_rows']:,}",
                                  part.loc["train", "late_label_excluded"], part.loc["validation", "late_label_excluded"])
                                 for (fold, task), group in counts.groupby(["fold", "task"], sort=False)
                                 for part in [group.set_index("partition")]])
    log_stats = targets.loc[targets.group.eq("target_scale")].set_index("target")["skewness"]
    month_range = f"{month['mean'].min():.2f}–{month['mean'].max():.2f}"
    limit = config["future_training_budget"]
    doc = fr"""# Phase 11A · Machine learning audit and feature engineering

This phase audited the four original estimators, built chronological feature tables and ran low-cost demand references. The study uses the existing public slow-charging cohort. The four saved models were loaded for inference. All alternative estimator fits, parameter searches and integration experiments are deferred.

## Source, cohort and data quality

The [original dataset audit](dataset_analysis.md) identifies the file as the South Korean Figshare release with DOI 10.6084/m9.figshare.22495141.v1. The read-only CSV contains **{raw['raw_rows']:,} rows and {len(raw['raw_fields'])} fields**. Columns are {', '.join(raw['raw_fields'])}. The configured venues are public area and public parking lot, charger class 0, pooled across recorded charger codes. Exact-copy removal dropped {q.loc[('raw','exact_duplicate_copies','')]:,} copies overall and {q.loc[('cohort','exact_duplicate_copies','')]} from the cohort, leaving **{raw['cohort_rows']:,} cohort sessions**. Raw SHA-256 is `{raw['raw_sha256']}`.

The raw audit found **{blanks:,} blank cells**. The cohort had **{q.loc[('cohort','invalid_start_timestamp','')]} invalid starts**, **{q.loc[('cohort','invalid_end_timestamp','')]} invalid ends**, **{q.loc[('cohort','invalid_delivered_energy','')]} invalid energy values** and **{q.loc[('cohort','nonpositive_elapsed_duration','')]} nonpositive timestamp-derived elapsed duration**. {q.loc[('cohort','duration_disagreement','')]:,} recorded durations differed from the derived value by more than one minute. The redundant timestamp checks found {q.loc[('cohort','redundant_timestamp_disagreement_at_minute','Start')]:,} start and {q.loc[('cohort','redundant_timestamp_disagreement_at_minute','End')]:,} end disagreements at minute precision among parseable pairs. Those fields remain audit-only. The cohort has {q.loc[('cohort','distinct_nonmissing','Location')]} venues, {q.loc[('cohort','distinct_nonmissing','ChargerCompany')]} operator codes, {q.loc[('cohort','distinct_nonmissing','ChargerType')]} charger class and {q.loc[('cohort','distinct_nonmissing','ChargerID')]:,} charger codes. The feature tables omit account and charger codes. [Data quality](../outputs/results/ml_experiments/dataset_quality.csv)

Demand means recorded session starts in the pooled cohort, including constructed zero bins. It does not measure true vehicle arrivals or waiting times. B predicts historically delivered kWh. C predicts recorded end minus start in minutes, which can include inactive time and discrepancies. The data do not establish desired energy, intended deadlines, true site identity, queue state or site-wide capacity. Battery state, battery size, vehicle and driver attributes and traffic are absent. The simulator maps historical proxies to synthetic requests separately.

## Original model audit

{table}

Errors use recorded starts per 15 minutes for A1 and A2, kWh for B and minutes for C. Bias is predicted minus observed. Test references are the training weekday-slot mean for A1 and A2, and the training median for B and C. Test aggregates come from the original saved evaluation. Frozen inference on train and June reproduced the June metrics. June was the original selection window, so its errors are diagnostic. The fitted forests are A1 depth 12 with 100 trees and A2 depth 7 with 80 trees. B and C use absolute-loss boosting, depth 3 and 120 trees. Session models one-hot encode known location, charger class and operator. The full original input distributions, missing counts, metadata and selected predictions are traceable through the [audit tables](../outputs/results/ml_experiments/) and [original report](ml_model_evaluation.md).

- **A1.** Features include the known calendar, lags at 1, 4, 96 and 672 bins and past means over 4 and 96 bins. Its train-to-June gap provides some evidence of limited generalisation. The original weekday-slot reference achieved slightly lower historical test RMSE. Current lags reflect pooled behaviour and require immediate start visibility. Multi-step performance is outside the one-step evidence.
- **A2.** Calendar-only demand is genuinely forecastable ahead. The forest has no input that directly captures shifts in demand level or episodic load. June and historical test totals show underprediction. Extra cyclic terms may improve representation, while testing sparse interactions against simpler profiles is important.
- **B.** Delivered energy varies substantially within venue categories. The model improves historical MAE over the median, but the high-energy tail is underpredicted in June. Charger class is constant and charger operator and venue are imbalanced. Unobserved battery and vehicle state are plausible contributors.
- **C.** The elapsed-time model has the lowest historical R² and large tail errors on June data. Differences between reported and derived duration further limit interpretation, and the dataset has no intended departure feature. Elapsed time may reflect behaviour after charging. That mechanism is a hypothesis.

Demand errors increase from train to June, with a larger RMSE gap for A1. B and C have slightly lower June errors than training errors, so the aggregate gap offers little evidence of overfitting for either session model. All four underestimate high targets in June. This is consistent with regression toward typical values and may reflect limited features or insufficient flexibility. The cause remains uncertain because training and June differ in target composition and June was used for selection. Absolute-loss models estimate a central tendency suited to MAE, which can understate the upper tail of a skewed target.

## Development EDA

Feature decisions use observations from **{original['train_start']} through June 2022**. Session distributions use valid paired targets with labels complete strictly before July. All-cohort quality counts are descriptive only.

{volume}

Mean daily starts across development months ranged from **{month_range}**. Weekday and weekend daily means were **{weekday.loc[weekday.level.eq(False),'mean'].iloc[0]:.2f}** and **{weekday.loc[weekday.level.eq(True),'mean'].iloc[0]:.2f}**. The four highest-development hour means occurred at **{', '.join(f'{int(hour):02}:00' for hour in peak.level)}**. Quarter-hour Pearson autocorrelations at lags 1, 96 and 672 were **{acf.loc[1]:.3f}**, **{acf.loc[96]:.3f}** and **{acf.loc[672]:.3f}**. Descriptive variation by time and month motivates profile and drift checks. Sparse bins and the short calendar span limit inference about seasonality.

{session_table}

The IQR rule flags both low and high extremes for inspection. Valid eligible records were retained. Log1p skewness was **{log_stats.loc['delivered_energy_kwh']:.2f}** for B and **{log_stats.loc['elapsed_duration_minutes']:.2f}** for C. The transformation reverses skew in both targets and increases its magnitude for duration. Compare it with raw and robust targets in original units before choosing a treatment. Pearson energy–duration correlation was **{overall.pearson:.3f}**, and Spearman was **{overall.spearman:.3f}** in {int(overall.n):,} eligible development sessions. The [category breakdown](../outputs/results/ml_experiments/energy_duration_relationship.csv) includes groups with at least {config['minimum_group_rows']} rows and describes association. Actual energy and duration cannot be used to predict each other at recorded start.

## Residual evidence

Development residuals are observed minus predicted. The high thresholds come from the original training targets, using positive counts for demand. The following rows describe June. [Full residual groups](../outputs/results/ml_experiments/residual_analysis.csv) · [Extreme errors](../outputs/results/ml_experiments/extreme_residuals.csv)

{residual_table}

Both demand forests predict positive counts in many empty bins and understate active intervals. High-target residuals are the dominant direction of tail error for B and C under the development diagnostics. The August–September archive was already evaluated and inspected. Its results are descriptive context, and none of its residuals were used to design or select features.

## Proposed features and leakage controls

| Task | First comparison | Additional alternatives to test separately |
| --- | --- | --- |
| A1 | Original observed-history benchmark plus shifted sums over 30, 60 and 120 minutes | Shifted dispersion, zero share, recent trend and exponentially weighted counts. One step only. Daily and weekly lags are retained controls. A recursive design would feed its own predictions to later steps. |
| A2 | Original calendar plus fold-frozen weekday, slot and weekday-hour profiles | Coarse weekly interactions, cyclic encodings and 60-minute forecasts distributed into four 15-minute slots. No future observed counts are inputs. |
| B | Recorded-start clock, venue and operator plus past-only group energy statistics | Venue/time interaction, log1p or robust targets. Charger class and its time interaction add no independent signal in the current cohort. |
| C | Same arrival-time context plus past-only group duration statistics | Log1p or robust targets. A predicted-energy stack would require separate leakage-safe out-of-fold predictions in a later experiment. |

The experimental feature exports are a registry of candidate columns. Select feature blocks in the next phase. Avoid simultaneously adding equivalent clock and slot encodings or the category and its hand-coded indicators. Treat ISO week, month–hour and weekday-slot interactions as exploratory on this short, sparse history. Use fold-local categorical preprocessing and explicit missing values. Public holidays are excluded because a verified prediction-time input was not supplied.

Profiles for training use complete days strictly before the forecast issue date, including when the target crosses midnight. Validation profiles freeze at the fold origin. B and C training encodings use only eligible observations that finished strictly before each training row's start, with smaller groups backed off to the past global distribution. At validation, these summaries are frozen from training only. The group frequencies and support counts distinguish fallback from directly observed group estimates. At cold start zero-valued summary fields come with zero history support. The CSV schema exports timestamps and targets as separate roles outside the explicit predictor lists.

Identifiers, raw end fields, duration-agreement flags, actual energy/duration as cross-target inputs, current/future counts, all-data target summaries, unavailable vehicle variables and virtual station states are blocked. Session labels ending exactly at a training or validation cutoff are excluded. No fold reads an unfinished label. [Feature inventory](../outputs/results/ml_experiments/feature_inventory.csv) · [Leakage audit](../outputs/results/ml_experiments/feature_leakage_audit.csv) · [Feature blocks](../outputs/results/ml_experiments/feature_set_summary.csv)

## Validation and bounded Phase 11B plan

Original train starts {original['train_start']} and stops before {original['selection_start']}. Original June selection stops before {original['calibration_start']}. July calibration stops before {original['test_start']}. Historical test starts {original['test_start']} and excludes {original['test_stop']}; session follow-up is strictly before {original['test_label_cutoff']}. July remains reserved. August–September can later be reported as an exploratory historical comparison only after selection is frozen.

The expanding origins score March, April, May and June respectively. Train starts stay fixed. Training transforms and target-dependent summaries are fit separately per fold. A1 predicts the interval beginning at its issue time using completed bins. A2 uses disjoint 120-minute issue blocks and scores the +15 to +120 minute targets on the same 15-minute grid for every compared method. The partial edge blocks are excluded so no feature fit uses a count unavailable at the first issue. A2 scores daily totals only on date groups present for all 96 slots. Methods share feature-task populations within folds. There is no random split or resampling across temporal boundaries.

{fold_table}

The following small reference checks use identical validation targets within each task. The hourly reference learns weekday/hour means and pooled training quarter-hour shares, then converts predictions back to 15-minute slots before scoring. These checks assess feasibility. They do not establish an improved trained model.

{reference_table}

Primary selection uses mean fold **RMSE** for A1 and A2 and mean fold **MAE** for B and C. Use the other absolute-error metric as tie-breaker, then prefer the simpler predeclared configuration. Report R², signed bias, actual and predicted totals, daily and peak errors, and zero/nonzero demand separately. Report median absolute error and original-unit target-range errors for energy and duration. Fit training-only target range thresholds. MAPE is unsuitable as a primary count metric with frequent zeros. For later uncertainty comparisons, report empirical coverage, average interval width and calibration by horizon and supported group.

Start with statistical references, fold-refitted original controls, regularised Poisson or shallow Extra Trees for demand, and Extra Trees plus raw/robust/log targets for sessions. Add at most one external boosted-tree family only if the first stage justifies it. Candidate rows explain where CatBoost, XGBoost and LightGBM could help. Use seed {config['seed']}, at most {limit['max_candidate_configurations_per_task']} configurations per task including up to {limit['max_optional_external_configurations_per_task']} external configurations, {limit['max_search_folds_per_configuration']} folds each, {limit['max_candidate_fit_attempts']} total fit attempts, one worker per estimator and a {limit['max_wall_minutes']}-minute budget for comparison. Record failures and elapsed time. This scope fits the small session cohort and controls selection effort. Hold any final development refit and July calibration for later. [Candidate plan](../outputs/results/ml_experiments/candidate_model_plan.csv)

Inference diagnostics, feature tables and baseline summaries do not demonstrate better control outcomes. Any relationship between prediction quality and realised queue or power outcomes requires a separate matched integration experiment.

## Reproduction

Run from the project root with the existing Windows virtual environment and the original data and models on disk.

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m scripts.audit_ml_models
.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_ml_experiment*.py" -v
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~

Files are isolated under [results](../outputs/results/ml_experiments/), [PNG and SVG figures](../outputs/figures/ml_experiments/) and [compressed fold tables](../data/processed/ml_experiments/). No new estimator binary is required. The report and registry are derived outputs.
"""
    path.write_text(doc, encoding="utf-8")
