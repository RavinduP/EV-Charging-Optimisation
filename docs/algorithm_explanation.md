# Algorithm explanation

## Why use simulation-based evolutionary optimisation?

Public charging stations make two linked decisions when demand exceeds capacity. Assigning a port commits it until charging completes or the vehicle departs. Sharing site power changes completion times, which changes later port availability and queue choices. Even a boundary with two free ports and ten eligible waiters has 45 possible unordered admission pairs before accounting for continuous power allocation. Arrival time, requested energy and deadline uncertainty affect which choices work best over the next several intervals.

Ordinary queue rules remain practical. The project uses them as baselines and falls back to FCFS with capped equal share when the rolling controller detects no capacity competition. A rule is cheap to execute. Its service trade-offs under uncertain future demand are measured by the simulator.

The implemented search tunes six continuous weights for a queue-and-power policy and scores each candidate through the same discrete-event simulator. Rankings, caps, completions and percentile metrics can make small weight changes produce abrupt changes in the outcome. A real-valued GA can explore this score without derivatives or a separate mathematical model of those events. Holding the forecast bank fixed inside a search gives each chromosome the same candidate futures.

Numerical optimisation is feasible for useful formulations. With a fixed admission plan and known windows, continuous power scheduling can be formulated as a linear programme for objectives such as delivered energy. A mixed-integer formulation can represent admission and occupancy, and a scenario-based formulation can add uncertainty and nonanticipativity. Representing full event logic, percentile waits and multiple futures would require additional modelling choices and runtime comparisons. The GA offers a bounded search over the implemented simulator. It supplies no optimality certificate. Grid search, local search and other derivative-free methods are also plausible comparisons. The project evaluates conventional policies and matched-budget random search, so its results support conclusions about those tested methods.

## Six real-valued genes

The chromosome begins with the balanced candidate `(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)`. Each gene is bounded to `[0, 1]`. [`src.ga_policies`](../src/ga_policies.py)

| Genes | Feature | Effect of a higher weight |
| --- | --- | --- |
| 1, queue wait | Minutes waited divided by minutes waited plus 120 | Prioritises vehicles that have waited longer |
| 2, queue urgency | Minimum feasible charge time divided by time to deadline, clipped at 1 | Prioritises time-pressured requests |
| 3, queue fast completion | 1 divided by 1 plus minimum feasible charging minutes divided by 60 | Prioritises requests that could finish sooner |
| 4, power urgency | The same urgency calculation using the assigned port | Favours urgent connected requests in power sharing |
| 5, power remaining fraction | Remaining requested energy divided by initial requested energy | Favours requests with a larger fraction left |
| 6, power near completion | The same fast-completion calculation using the assigned port | Favours connected vehicles with shorter remaining charging times |

The decoder normalises each group of three weights by its sum when that sum is positive. It ranks eligible waiters by their queue scores, breaking ties by arrival time then vehicle ID. The highest-ranked waiters fill the free ports. For connected vehicles, grid power is shared in proportion to power scores. Each capped share is removed and the remaining capacity is redistributed. When the remaining scores sum to zero, those vehicles receive equal shares subject to their caps.

## Objective and constraints

Let `W` be mean wait in minutes and `T` be P95 wait for the case. Let `U` be unmet energy divided by requested energy and `S` be the fraction of requests that did not complete.

`C = 0.25 × W / 120 + 0.15 × T / 120 + 0.40 × U + 0.20 × S`

Wait is measured to first connection or, for unadmitted vehicles, departure from the queue. Zero denominators use zero. The two 120-minute values scale the waiting terms. A cost is unitless and lower is preferred. [`ObjectiveConfig.cost`](../src/fitness.py)

For a forecast bank of size `N`, let `M` be mean case cost and `R` the mean of the worst `ceil(0.10 × N)` case costs. The GA minimises `(1 − w) × M + w × R`. G4 uses `w = 0` and G5 uses `w = 0.25`. With ten cases, the tail contains one scenario. With one case, mean and worst-tail cost coincide. The same base cost formula is applied once to realised whole-day outcomes for final evaluation. [`aggregate_costs`](../src/fitness.py) · [`realised_metrics`](../src/integration_experiments.py)

The simulator validates each proposed action. At most eight vehicles can charge at once, with one vehicle per port and no preemption. The station power sum is capped at 50 kW. Each vehicle is limited by its own rate, the port's maximum and the energy it can still receive in the usable interval. A vehicle receives power only while admitted and before its deadline. Completions are processed before deadline departures at the boundary. The audit checks capacities, eligibility and energy conservation in the recorded traces. [Station configuration](../config/station_config.json) · [Simulator](../src/simulation.py) · [Constraint audit](../src/metrics.py)

## DEAP search and first-step application

![DEAP loop from initial population through scenario fitness, selection, arithmetic crossover, Gaussian mutation, repair and elitism, ending with first-step decisions.](diagrams/ga_flow.svg)

[Editable Mermaid source](diagrams/ga_flow.mmd) · [PNG export](diagrams/ga_flow.png)

1. Form an initial population with the balanced chromosome and seeded uniform candidates. Evaluate its generation-zero fitness on the fixed bank.
2. Copy the best candidates as elites. Select offspring parents with tournaments sampled with replacement.
3. Apply arithmetic crossover to pairs with the configured probability. Apply Gaussian perturbations to selected genes in offspring. Clip every changed gene to its bounds after each applied operator.
4. Form the next generation. Reuse exact-chromosome scores within this context. Record population mean, current best and best-so-far fitness. The search runs for the configured generation budget.
5. Decode the best evaluated chromosome into validated first-step admissions and kW. Future simulated actions are used only to estimate that candidate's score. The actual simulator applies one interval, then the controller observes the next boundary.

The frozen final rolling preset uses eight individuals, three generations, two elites and tournaments of three. Crossover probability is 0.8, individual mutation probability is 0.2, per-gene mutation probability is 0.2, and Gaussian standard deviation is 0.15. The initial forecast horizon is 120 minutes and rolling stochastic searches use ten cases while future arrival slots remain. The development dashboard may select a separate budget. [`GAConfig` and DEAP implementation](../src/genetic_algorithm.py) · [Rolling configuration](../config/rolling_config.json)

The optional random comparator begins with the same generation-zero candidates. A shadow GA on the random policy's current snapshot supplies the number of unique evaluations to match. This provides an equal budget per matched decision context. Different realised trajectories may trigger different numbers of searches. Shadow computation is reported separately. [Final evaluation protocol](../reports/final_evaluation_protocol.md)
