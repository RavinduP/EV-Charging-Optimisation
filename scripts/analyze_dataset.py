"""Audit the original EV session CSV and reproduce aggregate EDA figures."""

import csv
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "ev_charging_transactions.csv"
FIGURE_DIR = ROOT / "outputs" / "figures" / "eda"
DICTIONARY_CSV = ROOT / "reports" / "data_dictionary.csv"

# Column semantics follow the source paper, qualified using the actual file.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC10907370/#Tab7
COLUMNS = {
    "UserID": ("De-identified account code. Zero is a shared code for non-subscribers of the operator.", "code", "Aggregate coverage checks. Omit raw account codes from model features."),
    "ChargerID": ("De-identified charger identifier. Site and connector topology are unavailable.", "code", "Group charger histories and check coverage. Unit identifier proxy only."),
    "ChargerCompany": ("Operator grouping. 0 is other operator and 1 is the collecting operator.", "category code", "Static charger metadata if known at decision time."),
    "Location": ("Category of the location where the charger is installed.", "category", "Compare venue types. This is a category, not a physical site identifier."),
    "ChargerType": ("Speed class. 0 is slow and 1 is fast.", "category code", "Static charger metadata. Does not specify a kW rating."),
    "StartDay": ("Date component of the recorded session start, labelled connection start by the source.", "YYYY-MM-DD", "Combine with StartTime for start counts and calendar features."),
    "StartTime": ("Clock-time component of the recorded session start. No offset is stored.", "H:MM:SS or HH:MM:SS", "Combine with StartDay, retaining seconds."),
    "EndDay": ("Date component of the recorded session end, labelled connection end by the source.", "YYYY-MM-DD", "Combine with EndTime to derive an elapsed-session target."),
    "EndTime": ("Clock-time component of the recorded session end. No offset is stored.", "H:MM:SS or HH:MM:SS", "Combine with EndDay, retaining seconds. Only observed after the start."),
    "StartDatetime": ("Minute-precision representation of the session start in this CSV.", "YYYY-MM-DD H:MM or HH:MM", "Cross-check the seconds-resolution start reconstructed from the split fields."),
    "EndDatetime": ("Minute-precision representation of the session end in this CSV.", "YYYY-MM-DD H:MM or HH:MM", "Cross-check the seconds-resolution end reconstructed from the split fields."),
    "Duration": ("Source-reported connection duration. Some values disagree with the recorded timestamps.", "min", "Audit against timestamp elapsed time. Possible target after label validation."),
    "Demand": ("Total energy delivered during the recorded session.", "kWh", "Delivered-energy target, available as an outcome after the session."),
}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def read_sessions(path):
    """Check CSV structure before letting pandas infer the column types."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        if next(reader, None) != list(COLUMNS):
            raise ValueError("CSV header differs from the 13 expected columns.")
        for row in reader:
            if len(row) != len(COLUMNS):
                raise ValueError(f"Malformed CSV record ending at line {reader.line_num}: "
                                 f"expected {len(COLUMNS)} fields, got {len(row)}.")

    sessions = pd.read_csv(path, encoding="utf-8-sig", skip_blank_lines=False, on_bad_lines="error")
    if sessions.empty:
        raise ValueError("The CSV contains no session records.")
    return sessions


def analyze_times(sessions):
    """Parse both timestamp representations and measure elapsed session time."""
    times = pd.DataFrame(index=sessions.index)
    for event in ("Start", "End"):
        combined = sessions[f"{event}Day"] + " " + sessions[f"{event}Time"]
        full = pd.to_datetime(combined, format="%Y-%m-%d %H:%M:%S", errors="coerce")
        minute = pd.to_datetime(sessions[f"{event}Datetime"], format="%Y-%m-%d %H:%M", errors="coerce")
        times[event.lower()] = full
        mismatch = full.notna() & minute.notna() & full.dt.floor("min").ne(minute)
        print(f"{event}: {full.min()} to {full.max()} (wall clock), "
              f"{full.dt.normalize().nunique():,} distinct dates, "
              f"{full.isna().sum():,} unavailable parsed seconds timestamps, "
              f"{minute.isna().sum():,} unavailable parsed minute timestamps, "
              f"{mismatch.sum():,} mismatches among parseable pairs")

    times["elapsed_minutes"] = (times["end"] - times["start"]).dt.total_seconds() / 60
    return times


def write_dictionary(sessions):
    """Combine documented meanings with the observed schema and missingness."""
    rows = []
    for column, (description, units, usage) in COLUMNS.items():
        values = sessions[column]
        rows.append({
            "column_name": column,
            "dtype": str(values.dtype),
            "description": description,
            "units_or_format": units,
            "missing_count": int(values.isna().sum()),
            "missing_percent": round(100 * values.isna().mean(), 6),
            "distinct_nonmissing_values": values.nunique(),
            "proposed_usage": usage,
        })
    pd.DataFrame(rows).to_csv(DICTIONARY_CSV, index=False)


def print_audit(sessions, times):
    """Print reproducible checks without printing any account or charger IDs."""
    duplicate_rows = sessions.duplicated(keep=False)
    print(f"Exact duplicate copies beyond the first: {sessions.duplicated().sum():,}. "
          f"Rows in duplicate groups: {duplicate_rows.sum():,}.")
    blank_count = sessions.select_dtypes(include=["string", "object"]).apply(
        lambda column: column.str.fullmatch(r"\s*").sum()
    ).sum()
    print(f"Null cells: {sessions.isna().sum().sum():,}. Whitespace-only text cells: {blank_count:,}.")
    print(f"Distinct UserID codes: {sessions['UserID'].nunique():,}. "
          f"Zero-code rows: {sessions['UserID'].eq(0).sum():,}. "
          f"Distinct nonzero codes: {sessions.loc[sessions['UserID'].ne(0), 'UserID'].nunique():,}. "
          f"Rows with UserID above 2,337: {sessions['UserID'].gt(2337).sum():,}.")
    print(f"Distinct ChargerID codes: {sessions['ChargerID'].nunique():,}.")
    print(sessions.groupby("ChargerCompany")["ChargerID"].nunique().to_string())
    print("Session counts by charger company, charger type and location:")
    for column in ("ChargerCompany", "ChargerType", "Location"):
        print(sessions[column].value_counts().sort_index().to_string())
    metadata_fields = ["ChargerCompany", "ChargerType", "Location"]
    print("Charger ID metadata conflicts:", sessions.groupby("ChargerID")[metadata_fields]
          .nunique().gt(1).sum().to_dict())
    print("Charger records per code (min, median, max):",
          sessions["ChargerID"].value_counts().agg(["min", "median", "max"]).to_dict())

    elapsed = times["elapsed_minutes"]
    values = sessions[["Duration", "Demand"]].assign(elapsed_minutes=elapsed)
    print(values.describe(percentiles=[0.25, 0.50, 0.75, 0.99]).round(3).to_string())
    for column in values:
        series = values[column]
        q1, q3 = series.quantile([0.25, 0.75])
        spread = 1.5 * (q3 - q1)
        lower, upper = q1 - spread, q3 + spread
        print(f"{column}: {series.lt(0).sum():,} negative, {series.eq(0).sum():,} zero, "
              f"{series.gt(upper).sum():,} above {upper:.3f}, "
              f"{series.lt(lower).sum():,} below {lower:.3f} (1.5 x IQR).")

    difference = sessions["Duration"].sub(elapsed).abs()
    positive_elapsed = elapsed.gt(0)
    duration_agreement = positive_elapsed & sessions["Duration"].gt(0) & difference.le(1)
    print(f"Positive elapsed durations: {positive_elapsed.sum():,}. "
          f"Positive reported and elapsed durations agreeing within 1 minute: {duration_agreement.sum():,}. "
          f"Absolute differences >1 minute: {difference.gt(1).sum():,}, "
          f">2 minutes: {difference.gt(2).sum():,}, and maximum: {difference.max():.2f} minutes.")
    ordered = times.loc[positive_elapsed, ["start", "end"]].assign(ChargerID=sessions["ChargerID"])
    ordered = ordered.sort_values(["ChargerID", "start", "end"])
    previous_latest_end = ordered.groupby("ChargerID")["end"].transform(lambda ends: ends.cummax().shift())
    print(f"Positive intervals starting before a prior interval ends on the same charger code: "
          f"{ordered['start'].lt(previous_latest_end).sum():,} (duplicates still included).")
    demand = sessions["Demand"]
    print(f"Energy total: {demand.sum():,.2f} kWh. Records at or below 0.1 kWh: {demand.le(0.1).sum():,}. "
          f"Pearson r for positive elapsed time and energy: {elapsed[positive_elapsed].corr(demand):.3f}.")
    print("Energy by location (kWh):", demand.groupby(sessions["Location"]).sum().round(2).to_dict())

    start = times["start"]
    print("Source order chronological:", start.is_monotonic_increasing)
    print("Monthly starts:", start.groupby(start.dt.to_period("M")).size().to_dict())
    print("Hourly starts:", start.dt.hour.value_counts().sort_index().to_dict())
    print("Weekday energy (kWh):", demand.groupby(start.dt.day_name()).sum().round(2).to_dict())
    print("Daily counts (min, mean, max):", start.groupby(start.dt.normalize()).size()
          .agg(["min", "mean", "max"]).round(3).to_dict())
    bins = pd.date_range(start.min().floor("15min"), start.max().floor("15min"), freq="15min")
    counts = start.groupby(start.dt.floor("15min")).size().reindex(bins, fill_value=0)
    print(f"Quarter-hour bins across the start range: {len(counts):,}, "
          f"including {counts.eq(0).sum():,} with no recorded starts and {counts.max()} at peak.")

    print("Illustrative split counts (includes exact duplicate rows):")
    for label, first, stop in (
        ("Train", "2021-10-01", "2022-06-01"),
        ("Validation", "2022-06-01", "2022-08-01"),
        ("Test", "2022-08-01", "2022-09-30"),
    ):
        in_period = start.ge(first) & start.lt(stop)
        period_counts = counts.loc[(counts.index >= first) & (counts.index < stop)]
        print(f"{label}: {len(period_counts):,} bins, {period_counts.eq(0).sum():,} empty, "
              f"{in_period.sum():,} starts, {(in_period & positive_elapsed).sum():,} positive elapsed labels, "
              f"{(in_period & duration_agreement).sum():,} with positive durations agreeing within 1 minute.")


def save_figure(figure, name):
    """Write a PNG and release the figure's memory."""
    figure.savefig(FIGURE_DIR / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_time_patterns(start, energy):
    """Summarise patterns by the start of the recorded session."""
    figure, ax = plt.subplots(figsize=(9, 4))
    hourly = start.dt.hour.value_counts().reindex(range(24), fill_value=0)
    ax.bar(hourly.index, hourly, color="#24698a")
    ax.set(xticks=range(0, 24, 2), xlabel="Recorded start hour", ylabel="Sessions", title="Sessions by hour of day")
    save_figure(figure, "01_sessions_by_hour")

    figure, ax = plt.subplots(figsize=(10, 4))
    daily = start.dropna().dt.normalize().value_counts().sort_index().asfreq("D", fill_value=0)
    ax.plot(daily.index, daily, linewidth=1.15, color="#24698a")
    ax.set(xlabel="Recorded start date", ylabel="Sessions", title="Daily recorded session starts")
    save_figure(figure, "02_daily_sessions")

    figure, ax = plt.subplots(figsize=(8, 4))
    weekday_totals = energy.groupby(start.dt.day_name()).sum().reindex(WEEKDAYS, fill_value=0)
    ax.bar([day[:3] for day in WEEKDAYS], weekday_totals, color="#317960")
    ax.set(xlabel="Weekday of session start", ylabel="Total delivered energy (kWh)", title="Sessions’ delivered energy by start weekday")
    save_figure(figure, "03_energy_by_weekday")

    figure, ax = plt.subplots(figsize=(10, 4))
    monthly = start.groupby(start.dt.to_period("M")).size().sort_index()
    bars = ax.bar(monthly.index.astype(str), monthly, color="#24698a")
    bars[0].set_hatch("//")
    ax.bar_label(bars, labels=["Partial month"] + [""] * (len(bars) - 1), padding=4, fontsize=9)
    ax.tick_params(axis="x", rotation=40)
    ax.set(xlabel="Month of recorded start", ylabel="Sessions", title="Monthly recorded session starts")
    save_figure(figure, "04_monthly_sessions")


def plot_session_patterns(sessions, elapsed):
    """Show energy, duration, venue and data completeness without identifiers."""
    energy = sessions["Demand"]
    figure, ax = plt.subplots(figsize=(8, 4))
    ax.hist(energy.dropna(), bins=40, color="#317960")
    ax.set(xlabel="Delivered energy (kWh)", ylabel="Sessions", title="Energy delivered per recorded session")
    save_figure(figure, "05_delivered_energy")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    largest_duration = max(elapsed.max(), sessions["Duration"].max())
    edges = np.geomspace(1 / 60, largest_duration * 1.01, 38)
    for ax, (label, minutes) in zip(axes, [("Source-reported", sessions["Duration"]), ("From recorded timestamps", elapsed)]):
        valid = minutes[minutes.gt(0)]
        ax.hist(valid, bins=edges, color="#24698a")
        ax.set(xscale="log", xlabel="Minutes (log scale)", title=f"{label}\n{len(valid):,} positive durations")
    axes[0].set_ylabel("Sessions")
    save_figure(figure, "06_session_duration")

    figure, ax = plt.subplots(figsize=(9, 6))
    by_location = energy.groupby(sessions["Location"]).sum().sort_values()
    ax.barh(by_location.index, by_location, color="#317960")
    ax.set(xlabel="Total delivered energy (kWh)", title="Delivered energy by charger location category")
    save_figure(figure, "07_energy_by_location_category")

    figure, ax = plt.subplots(figsize=(8.5, 5))
    paired = elapsed.gt(0) & energy.notna()
    density = ax.hexbin(elapsed[paired], energy[paired], xscale="log", gridsize=52,
                       mincnt=1, bins="log", cmap="viridis")
    figure.colorbar(density, ax=ax, label="Sessions per hexagon (log colour scale)")
    ax.set(xlabel="Elapsed session minutes (log scale)", ylabel="Delivered energy (kWh)",
           title=f"Elapsed session duration and delivered energy ({paired.sum():,} pairs)")
    save_figure(figure, "08_duration_vs_delivered_energy")

    figure, ax = plt.subplots(figsize=(8, 5.5))
    missing = sessions.isna().mean().mul(100).iloc[::-1]
    bars = ax.barh(missing.index, missing, color="#24698a")
    ax.bar_label(bars, labels=[f"{pct:.2f}%" for pct in missing], padding=5, fontsize=9)
    ax.set(xlim=(0, 100), xlabel="Null cells (%)", title="Missing values by raw CSV column")
    save_figure(figure, "09_missing_values")


def main():
    """Audit the raw file, then generate the dictionary and exploratory charts."""
    sessions = read_sessions(RAW_CSV)
    sns.set_theme(style="whitegrid")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DICTIONARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"Input: {RAW_CSV.relative_to(ROOT)} ({sessions.shape[0]:,} rows x {sessions.shape[1]} columns)")
    print("SHA-256:", hashlib.sha256(RAW_CSV.read_bytes()).hexdigest())
    print("MD5 (comparison with Figshare's file metadata):", hashlib.md5(RAW_CSV.read_bytes()).hexdigest())
    print(sessions.dtypes.to_string())
    times = analyze_times(sessions)
    print_audit(sessions, times)
    write_dictionary(sessions)
    plot_time_patterns(times["start"], sessions["Demand"])
    plot_session_patterns(sessions, times["elapsed_minutes"])
    print(f"Wrote {DICTIONARY_CSV.relative_to(ROOT)} and 9 figures under {FIGURE_DIR.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
