"""Declare availability, provenance and allowed feature blocks for Phase 11."""

import numpy as np
import pandas as pd

from src.ml_data import TASKS
from src.preprocessing import CALENDAR_FEATURES, SESSION_CATEGORIES, forecast_feature_names
from src.ml_experiments.feature_engineering import (
    CALENDAR_EXTRAS, GROUP_FEATURES, PROFILE_KEYS, SESSION_INTERACTIONS,
)


DEMAND = ("demand_lag", "demand_calendar")
SESSIONS = ("energy", "duration")
ALL_TASKS = (*DEMAND, *SESSIONS)
CATEGORIES = ("time_of_day", "hour_weekday", "hour_weekend", "slot_weekday", "month_hour",
              *SESSION_CATEGORIES, *SESSION_INTERACTIONS)


def history_extra(config):
    return tuple(f"count_previous_{measure}_{width}" for width in config["historical_windows_intervals"]
                 for measure in ("sum", "sd", "zero_share")) + (
        f"count_ewm_{config['ewm_span_intervals']}", "count_recent_trend",
    )


def feature_blocks(forecast, config):
    original_history = tuple(forecast_feature_names(forecast))
    return {
        "demand_lag": {"original": (*CALENDAR_FEATURES, *original_history), "calendar": CALENDAR_EXTRAS,
                       "observed_history": history_extra(config)},
        "demand_calendar": {"original": CALENDAR_FEATURES, "calendar": CALENDAR_EXTRAS,
                            "training_profiles": tuple(PROFILE_KEYS)},
        **{task: {"original": (*CALENDAR_FEATURES, *SESSION_CATEGORIES), "calendar": CALENDAR_EXTRAS,
                  "context_interactions": SESSION_INTERACTIONS, "completed_session_history": GROUP_FEATURES}
           for task in SESSIONS},
    }


def check_feature_schema(task, frame, blocks):
    """Make every exported column's role explicit and guard the model input list."""
    _, target, time = TASKS[task]
    names = [name for block in blocks[task].values() for name in block]
    allowed_metadata = [time, "issue_time", "lead_minutes"] if task in DEMAND else [time]
    metadata_and_target = {*allowed_metadata, target}
    expected = set(names) | metadata_and_target
    if (set(names) & metadata_and_target or target not in frame or not frame.columns.is_unique
            or len(set(names)) != len(names) or set(frame) != expected or frame.isna().any().any()):
        raise ValueError(f"Unexpected, overlapping or missing fields in the prepared {task} schema.")
    numeric = [target, *(name for name in names if name not in CATEGORIES)]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all() or frame[target].lt(0).any():
        raise ValueError(f"Prepared {task} numeric features must be finite and targets nonnegative.")
    return names


def inventory(forecast, config):
    """Record one decision per feature and applicable model, including rejected fields."""
    blocks = feature_blocks(forecast, config)
    calendar_reasons = {
        "hour": "Coarse within-day pattern.", "minute": "Offset within the hour.",
        "day_of_week": "Weekly schedule.", "month": "Seasonal proxy with less than a full annual cycle in training.",
        "is_weekend": "Compact weekday/weekend contrast.",
        "hour_sin": "Continuous clock pattern across midnight.", "hour_cos": "Companion component for cyclic time.",
        "day_of_week_sin": "Cyclic weekly boundary.", "day_of_week_cos": "Companion component for cyclic weekday.",
        "iso_week": "Time-of-year proxy. Short coverage, ordinal boundary and extrapolation limit the case for use.",
        "day_of_month": "Candidate calendar rhythm. No billing-cycle assumption is established.",
        "time_slot": "Maps clock to one of 96 quarter-hour bins.",
        "time_of_day": "Coarse pooling reduces sparsity.",
        "month_sin": "Cyclic month representation to compare with ordinal month.",
        "month_cos": "Companion component for cyclic month.",
        "slot_sin": "Cyclic quarter-hour representation. Usually replace the existing clock pair.",
        "slot_cos": "Companion use with slot sin. Redundant on the exact demand grid with the existing clock pair.",
        "hour_weekday": "Allows each weekly hour to differ.",
        "hour_weekend": "Lower-cardinality alternative to hour by weekday.",
        "slot_weekday": "Fine-grained weekly slot interaction. May be sparse.",
        "month_hour": "Seasonal daily shape. Unseen months and sparse groups require a fold-safe encoder.",
    }
    result = []

    def add(task, name, source, dtype, available, preprocessing, risk, simulator, status, reason):
        result.append(dict(task=task, feature=name, source=source, data_type=dtype, availability=available,
                           preprocessing=preprocessing, leakage_risk=risk, simulated_station=simulator,
                           status=status, reason=reason))

    for task, definitions in blocks.items():
        for block, names in definitions.items():
            for name in names:
                dtype = "categorical" if name in CATEGORIES else "numeric"
                prep = "Fold-local categorical encoder; keep missing and allow unseen values" if dtype == "categorical" else "Deterministic or fold-local numeric value"
                status = "accepted" if block == "original" else "experimental"
                if name in (*CALENDAR_FEATURES, *CALENDAR_EXTRAS):
                    reason = calendar_reasons.get(name, "Binary clock-band alternative; avoid combining with time_of_day.")
                    add(task, name, "Recorded-start clock or target calendar", dtype, "before arrival", prep,
                        "Low; clock only", "yes", status, reason)
                elif name.startswith("count_"):
                    if "zero_share" in name:
                        reason = "Trailing share of empty bins measures recent demand sparsity."
                    elif "_sd_" in name:
                        reason = "Trailing population standard deviation measures recent bursts."
                    elif "_sum_" in name:
                        reason = "Trailing total describes volume over a fixed recent duration."
                    elif "_ewm_" in name:
                        reason = "Exponentially weighted mean emphasises the newest completed bins."
                    elif "trend" in name:
                        reason = "Subtract the preceding four-bin mean from the latest four-bin mean."
                    elif "_mean_" in name:
                        reason = "Average recent completed counts at the stated span."
                    else:
                        reason = "A count from the stated prior offset gives recent or seasonal context."
                    add(task, name, "Earlier pooled recorded starts", dtype, "before target interval with observed history", prep,
                        "High if the current or a future bin enters the feature", "conditional; requires comparable pooled observations",
                        status, reason)
                elif name in PROFILE_KEYS:
                    add(task, name, "Historical count means grouped by " + " and ".join(PROFILE_KEYS[name]),
                        dtype, "before arrival", "Previous complete days for train, frozen train lookup for validation",
                        "High if fit on validation outcomes", "conditional; historical cohort profile, scale separately", status,
                        "Calendar profile provides repeatable demand context for future slots.")
                elif name in GROUP_FEATURES:
                    add(task, name, f"Completed {task} outcomes, Location and time_of_day", dtype,
                        "at recorded start", "Strict past-only for train; frozen eligible train prefix for validation; global fallback",
                        "High if self, unfinished sessions or validation targets enter", "conditional; requires public context", status,
                        "Tests how much pooled historical group statistics add; group count records the support.")
                else:
                    details = {"Location": "Recorded venue context, subject to pooling imbalance.",
                               "ChargerType": "Required for original comparison. Constant in the selected cohort and omit from new candidates.",
                               "ChargerCompany": "Operator may proxy differences in recorded sessions. Known operator required.",
                               "charger_time_of_day": "Feasible, but duplicates time_of_day in this fixed charger class.",
                               "location_time_of_day": "Plausible venue-specific timing effect; use minimum support."}
                    add(task, name, "Recorded charger/venue fields and clock", dtype, "at recorded start", prep,
                        "Do not infer category from outcomes", "conditional; known virtual station context", status, details[name])

    rejected = [
        ("UserID", "Raw account code", "at recorded start if available", "Private proxy and shared codes; no reliable user identity."),
        ("ChargerID", "Raw charger code", "at recorded start if available", "Charger code is not a physical site. Sparse memorisation and no equivalent virtual-station ID."),
        ("source_row_id", "Audit key", "audit only", "Export alignment only. No deployment meaning and may encode record order."),
        ("session_end", "EndDay, EndTime, EndDatetime", "after completion", "Future outcome and a label-availability check only."),
        ("delivered_energy_kwh", "Demand", "after completion", "Energy target; actual delivered energy leaks the outcome into duration forecasting."),
        ("elapsed_duration_minutes", "End minus start", "after completion", "Duration target; elapsed outcome leaks information into energy forecasting."),
        ("reported_duration_minutes", "Duration", "after completion", "Logged outcome, not available at start."),
        ("duration_agreement_and_quality_flags", "Reported duration, end timestamp and delivered energy", "after completion",
         "Quality and disagreement flags use outcomes. Audit strata only."),
        ("current_or_future_count", "Pooled starts in the target/future bins", "after target interval", "Direct target leakage; unavailable in a forecast."),
        ("fitted_on_all_rows_group_statistics", "Targets across partitions", "after relevant evaluation windows", "Leaks self and held-out labels."),
        ("realised_charging_power_or_energy_so_far", "Unrecorded within-session telemetry", "during session", "Unrecorded and later than arrival."),
        ("virtual_queue_and_power", "Synthetic simulator state", "during simulation", "No compatible pooled historical measurements."),
        ("initial_soc", "Unavailable battery telemetry", "unobserved", "No measured state of charge."),
        ("battery_capacity", "Unavailable vehicle attributes", "unobserved", "No measured battery size."),
        ("vehicle_manufacturer", "Unavailable vehicle attributes", "unobserved", "No manufacturer field."),
        ("driver_identity", "Unobserved real driver identity", "unobserved", "Account codes do not establish driver identity."),
        ("traffic_conditions", "Unavailable external observations", "unobserved", "No sourced local, prediction-time input."),
        ("requested_departure_deadline", "Unrecorded driver intent", "unobserved", "Recorded elapsed minutes cannot establish intended departure."),
        ("driver_requested_energy", "Unrecorded driver intent", "unobserved", "Delivered kWh cannot establish requested energy."),
        ("physical_station_id", "Unavailable site identifier", "unobserved", "No verified mapping between charger IDs and physical sites."),
        ("south_korean_public_holiday", "Potential external calendar", "before arrival if sourced", "No verified input supplied or used in this phase."),
    ]
    for name, source, available, reason in rejected:
        add("all", name, source, "excluded", available, "None", "Blocked", "no", "rejected", reason)
    add("duration", "predicted_energy", "B model output", "numeric", "at recorded start if separately computed",
        "Past-only nested out-of-fold predictions for train, frozen B for validation",
        "High if in-sample predictions or actual energy are used", "conditional", "experimental",
        "Deferred stacked feature. Keep B and C independent during Phase 11A.")
    return pd.DataFrame(result)


def leakage_audit(registry):
    decisions = {"accepted": "allow original inputs", "experimental": "allow only with stated contract", "rejected": "block"}
    columns = ["task", "feature", "availability", "status", "leakage_risk", "preprocessing", "reason"]
    return registry[columns].assign(gate=registry["status"].map(decisions),
                                    phase_11a_export=lambda rows: rows["status"].ne("rejected") & rows["feature"].ne("predicted_energy"))
