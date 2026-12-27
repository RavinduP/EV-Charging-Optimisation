# Phase 3 station simulation

## Purpose and run settings

The simulator tracks a virtual EV station with eight charging points, a 50 kW shared supply, an 11 kW limit per point and 15-minute decision intervals. The reference runs use first-come, first-served (FCFS) and capped equal-share power allocation. Energy delivery assumes 100% efficiency. These settings, the daily vehicle counts and vehicle power options are assumptions configured in [`station_config.json`](../config/station_config.json).

The demo is handcrafted. Low, normal, high and stress use 15, 25, 40 and 60 synthetic arrivals, respectively, with seed 42. Their source is the 6,029-row Phase 2 calibration CSV, which has one paired start, delivered-energy and elapsed-duration observation per training row. The generator rejects calibration rows labeled validation or test. Scenario inputs are exported separately from simulated outcomes with their source type and, for data-informed draws, their calibration row ID. See the [Phase 2 preprocessing summary](preprocessing_summary.md).

## How a station interval works

1. At the boundary, process completions from the preceding interval. Release completed vehicles by default. Remove remaining connected and waiting vehicles whose deadlines have arrived. Completion takes precedence when it coincides with the deadline.
2. Add arrivals for this boundary to the waiting queue. The queue policy sees only arrived vehicles and the currently observable station state. FCFS prioritises recorded synthetic arrivals and breaks ties lexicographically by vehicle ID. It admits only as many vehicles as there are free points. Vehicles already connected retain their points until completion or departure.
3. Pass a fresh snapshot to the power policy. The station gives each occupied point a cap equal to the minimum of its rating, the vehicle's rate limit and `remaining_kWh / (interval_hours × efficiency)`. The power policy starts with equal shares of the station supply. It satisfies the lowest caps first and redistributes unused power among vehicles that can accept it.
4. Check policy selections, connection assignments and every kW allocation. Invalid decisions abort with a timestamped error. Floating-point comparisons use an absolute tolerance of `1e-9` kW or kWh. The engine clamps round-off at the equipment or energy limits.
5. Deliver `allocated_kW × interval_hours × efficiency`, record the interval and update cumulative energy. At the next boundary, a vehicle with energy remaining at or below the tolerance completes. Otherwise it continues while its deadline allows. When `release_on_completion` is false, a completed vehicle occupies its point at zero power until its deadline.

The scheduler holds future requests privately. A snapshot contains detached point and vehicle states for currently connected and waiting vehicles. Requests are immutable, so the same scenario can be run again with different policies. The engine rejects off-grid events, duplicate IDs and horizons that leave any request unresolved. The closing boundary can register departures and completions without granting an extra charging interval.

## Synthetic arrival and deadline rules

The demonstration starts with one vehicle and then presents a burst of 11. The burst includes a deliberately impossible request, competing power limits and two vehicles with one interval to secure admission. The handcrafted example keeps this deliberately infeasible request outside the sampled demand scenarios.

The data-informed generator samples training rows with replacement. It draws time of day, delivered kWh and elapsed minutes **from the same row**. The recorded time of day is floored to its containing simulation interval on a synthetic date starting at midnight on 1 January 2025. Delivered kWh becomes the synthetic requested-energy proxy. Each vehicle receives a unique ID and draws a power limit from 3.7, 7 or 11 kW.

For each synthetic request, the departure window is the larger of the sampled elapsed minutes and the minimum charging time with immediate access at the feasible solo power. The solo power is the minimum of the vehicle, charging point and station limits, and the time formula includes configured efficiency. The generator adds a 30-minute buffer and rounds the window upward to whole intervals. This permits each sampled request to be fulfilled when a point is available immediately at its feasible power, while queueing and site-wide competition can still cause shortfalls. The sampled timing reflects pooled recorded sessions. The daily counts, achievable rates, true arrival and departure are simulated.

## Observed results

The table reports actual output from the bundled configuration. The demo covers 00:00 to 03:00. The data-informed runs cover the full arrival day and continue through the latest generated deadline, including idle intervals. Each listed end is exclusive for charging and inclusive for boundary events. The date inside the simulator is synthetic.

| Scenario | Hours | Arrived | Admitted | Satisfied | Departed incomplete | Left queue | Individually infeasible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Demo | 3.00 | 12 | 10 | 9 (75.0%) | 1 | 2 | 1 |
| Low, seed 42 | 29.00 | 15 | 15 | 15 (100%) | 0 | 0 | 0 |
| Normal, seed 42 | 29.00 | 25 | 25 | 25 (100%) | 0 | 0 | 0 |
| High, seed 42 | 33.25 | 40 | 40 | 39 (97.5%) | 1 | 0 | 0 |
| Stress, seed 42 | 33.75 | 60 | 57 | 48 (80.0%) | 9 | 3 | 0 |

| Scenario | Mean wait all (min) | Mean wait admitted (min) | Max wait (min) | Requested (kWh) | Delivered (kWh) | Unmet (kWh) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Demo | 3.75 | 1.50 | 15 | 55.975 | 51.050 | 4.925 |
| Low | 0.00 | 0.00 | 0 | 273.110 | 273.110 | 0.000 |
| Normal | 1.20 | 1.20 | 30 | 427.260 | 427.260 | 0.000 |
| High | 4.88 | 4.88 | 120 | 715.160 | 709.845 | 5.315 |
| Stress | 25.50 | 22.89 | 120 | 1,031.260 | 996.802 | 34.458 |

| Scenario | Point utilisation | Peak (kW) | Mean (kW) | Max connected | Max waiting | Constraint violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Demo | 41.67% | 50.00 | 17.02 | 8 | 3 | 0 |
| Low | 20.26% | 33.10 | 9.42 | 5 | 0 | 0 |
| Normal | 31.68% | 47.50 | 14.73 | 8 | 1 | 0 |
| High | 43.61% | 50.00 | 21.35 | 8 | 3 | 0 |
| Stress | 63.15% | 50.00 | 29.53 | 8 | 5 | 0 |

In the demo, the solo vehicle received 4.125 kWh in two intervals. The deliberately infeasible vehicle requested 1.85 kWh and received 0.925 kWh before its one-interval deadline. Two unadmitted requests accounted for another 4 kWh of unmet energy. The normal run filled all eight points at peak occupancy while reaching 47.5 kW and satisfying all requests. The stress run hit both the point count and power limit. All 60 stress requests could have been met individually, but shared capacity and deadline competition left 12 unsatisfied under the reference policies.

## Metric definitions

| Metric | Definition |
| --- | --- |
| Arrivals and admissions | All scheduled requests in the completed run, and the subset assigned a charging point at least once. |
| Fully satisfied | Requests completed by their deadline, within the energy tolerance. The percentage divides by all arrivals. |
| Departed incomplete | Admitted vehicles that leave at the deadline with energy remaining. |
| Left queue | Waiting vehicles whose deadline arrives before admission. |
| Wait | Arrival to first connection, or arrival to deadline departure for an unadmitted vehicle. The overall mean and maximum include all arrivals. The admitted mean uses only admitted vehicles. |
| Requested, delivered and unmet energy | Sums over all arrivals. Unmet is requested minus delivered energy, so unadmitted vehicles contribute their full requests. |
| Point utilisation | Occupied point-intervals divided by the configured point count times the number of simulated intervals, including idle periods. Holding a completed connection occupies a point. |
| Peak and mean power | Maximum and arithmetic mean of station-side interval allocations across the observation window. The mean includes idle periods and any tail after midnight. |
| Individually infeasible | The request exceeds the energy it could receive with immediate access at feasible solo power for its entire arrival-to-deadline window. |
| Queue and connection counts | Measured after processing boundary departures and new admissions, before energy is applied. The peaks are maxima over those interval records. |
| Constraint violations | Number of failed checks in the recorded allocations, occupancy, temporal eligibility and energy accounting. Invalid live policy decisions abort the run. |

Empty denominators report zero. Interval power is the grid-side allocation. Delivered energy reflects the configured efficiency. Since run windows differ, utilisation and mean power depend both on activity and on the time available for completion.

## Verification and output files

All **35 automated tests** passed, including 14 existing preprocessing tests and 21 simulation tests. The tests cover grid alignment, sizing, queues, FCFS tie-breaking, remaining-energy caps, redistribution, completion exactly at a deadline, efficiency, seed reproducibility, future event isolation and the effects of corrupted allocation records. Capacity and energy were also checked against the exported records. The raw dataset and training calibration file were read without modification.

Each run has its own folder under `outputs/results/simulation/`. The six files are `synthetic_vehicle_requests.csv`, `vehicle_results.csv`, `station_intervals.csv`, `power_allocations.csv`, `events.csv` and `summary_metrics.json`. The summary JSON includes the actual window, seed and settings. Find the reported runs in [demo](../outputs/results/simulation/demo/summary_metrics.json), [low](../outputs/results/simulation/low/seed_42/summary_metrics.json), [normal](../outputs/results/simulation/normal/seed_42/summary_metrics.json), [high](../outputs/results/simulation/high/seed_42/summary_metrics.json) and [stress](../outputs/results/simulation/stress/seed_42/summary_metrics.json).

Each corresponding directory under `outputs/figures/simulation/` contains `01_station_power.png`, `02_connected_vehicles.png`, `03_waiting_queue.png`, `04_energy_by_vehicle.png`, `05_waiting_distribution.png` and `06_charging_point_gantt.png`. The stress run’s [power trace](../outputs/figures/simulation/stress/seed_42/01_station_power.png) and [occupancy chart](../outputs/figures/simulation/stress/seed_42/06_charging_point_gantt.png) show the high-load period.

## Limitations and next experiments

The 15-minute grid delays port release until the next boundary. Each vehicle has a constant maximum charging rate and an assumed known request and departure deadline at arrival. Sampled observations omit correlated arrival bursts, power tapering, faults, prices and losses that vary with operating conditions. Site operation and real customer arrival patterns are unknown in the training CSV. One configured seed provides an implementation check, with no basis for estimates of real station performance or policy superiority.

In Phase 4, compare queue and power policies on the same generated requests across multiple seeds. Report uncertainty for waiting and unmet energy, and test sensitivity to the departure buffer, power mix, interval length and supply limit. Real validation requires station-level queue, vehicle deadline and metered charging data.
