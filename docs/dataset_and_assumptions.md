# Dataset and simulation assumptions

## Source and cohort

The dataset audit matched `data/raw/ev_charging_transactions.csv` to the South Korean `ChargingRecords.csv` release, Figshare DOI `10.6084/m9.figshare.22495141.v1`. The original CSV has **72,856 rows and 13 columns**. Phase 2 removes 13 exact duplicate copies from the full table. It selects public areas and public parking lots in recorded charger class 0, yielding **9,891 cleaned sessions**. The pooled cohort spans multiple charger codes. It cannot identify one physical station or measure its local queue. [Dataset audit and release links](../reports/dataset_analysis.md) · [Preprocessing summary](../reports/preprocessing_summary.md) · [Cohort configuration](../config/data_config.json)

| Available observation | Implemented use | Interpretation limit |
| --- | --- | --- |
| Session start timestamp | Historical demand target and time-of-day input to the synthetic request generator | A recorded start may occur after the driver arrived |
| Delivered energy `Demand`, in kWh | Historical regression target and proxy for simulated requested energy | Delivered energy may be less than the driver's desired energy |
| Timestamp-derived elapsed session time | Duration target and input to a simulated deadline window | Session duration does not identify a driver's departure deadline or charging curve |
| Venue, charger class and operator labels | Cohort selection and prediction-time session context | Labels do not identify site layout, site power or vehicle limits |

## Prediction and calibration partitions

| Period | Use |
| --- | --- |
| October 2021 to May 2022 | Train candidates and statistical references. Produce a training-only calibration table for realised simulation requests. |
| June 2022 | Select models by demand RMSE or session-target MAE. |
| July 2022 | Build residual pools using observations and predictions from the frozen models. |
| August through 29 September 2022 | Assess historical predictive performance with the fixed model and references. |

Session labels from later outcomes must be observable by their partition cutoff. A1 features are lagged or shifted counts with a verified history. A2 features are calendar-only and can be constructed for future times. Models B and C use the calendar at session start and venue or charger fields when available. The rolling forecast uses A2, B and C. Statistical demand substitutes the training weekday-slot mean for A2. [Historical model evaluation](../reports/ml_model_evaluation.md) · [Feature manifest](../reports/model_feature_definitions.json)

Demand uncertainty uses time-ordered July residual day blocks. Energy and elapsed-duration residuals are sampled jointly from matched sessions, preserving their relationship. Forecast counts are scaled from the pooled cohort to the nominated virtual demand. Point mode rounds cumulatively and stochastic mode uses stochastic rounding. Synthetic forecasts place requests strictly after the issue boundary and preserve generated deadlines even when those fall beyond the arrival horizon. [Uncertainty evaluation](../reports/uncertainty_evaluation.md)

## Virtual station assumptions

| Parameter | Value and interpretation |
| --- | --- |
| Station and ports | One station, eight non-preemptive ports |
| Grid and port power | 50 kW station cap, 11 kW maximum per port |
| Vehicle limit | Drawn from 3.7, 7 or 11 kW |
| Charging intervals and efficiency | 15-minute grid, constant efficiency of 1.0 |
| Demand levels | Low 15, normal 25, high 40 and stress 60 arrivals per synthetic day |
| Completion and departure | Release on completion, process deadlines, and continue after midnight to the latest relevant deadline |
| Departure window | Take the greater of recorded elapsed duration and feasible solo charging time, then add 30 minutes and round up to the interval grid |

Realised requests are drawn with replacement from training-only time, energy and duration tuples, then assigned a configured vehicle limit. The evaluation uses a synthetic calendar date of 1 January 2025. Each realised case seed controls the draws independently of the forecast/evolution streams. The forecast arrival window closes at midnight, while the simulator can continue resolving the day. [Station configuration](../config/station_config.json) · [Request generator](../src/scenario_generator.py) · [Final protocol](../reports/final_evaluation_protocol.md)

These settings define a historically informed study. The main limitations are the pooled origin of the data, assumed demand and capacity at a single site, grid-rounded events, synthetic charge requirements and deadlines, and dependence on one month of forecast calibration. Methods can be compared within these assumptions. Field validation would require observed waiting, arrivals before admission, station equipment limits and intended departure times.
