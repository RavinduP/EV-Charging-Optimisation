# Phase 13B · Final dashboard quality assurance

The six-page dashboard is ready for a local coursework demonstration with the saved artifacts in this workspace. The study selector, live provider selector and independent findings are distinct controls. The original provider remains the default.

## Issues found and fixed

| Issue | Change |
| --- | --- |
| The sidebar called the Phase 9 base archive the active experiment version, even while browsing another suite. | The sidebar labels the base archive and points to the separate study and live forecast controls. |
| A replay CSV could reach chart rendering with missing columns or malformed numbers. Power could also exceed limits while matching a corrupt interval total. | Replay loading checks columns and numeric values. The adapter rejects negative allocations and allocations above vehicle, port or site limits. |
| A missing July target subset could surface an indexing error. | The calibration view checks that the selected diagnostic has coverage and bias rows for all three versions and names the evidence to restore. |
| Independent findings followed three original sections, and long interval values could overflow small metric cards. | The findings have named study tabs and long KPI values wrap within the card. The navy, teal and light theme remains in use. |

## Evidence and workflows verified

- **Overview and results.** The original, pilot and independent archives contain 960, 14 and 280 runs. Phase 12C has 40 matched scenario groups, seven policies, and 20 seeds per demand level. It recorded 5,968 searches, 115,221 candidate evaluations, 984,126 rollouts and zero violations. Phase 9 also recorded zero violations. The CSV regression test captures the actual payload and checks that the selected demand, policy and seed population are reflected.
- **Primary comparison.** Recomputing the Phase 12C stress pair from run-level costs gave G5-E minus G5-R of −0.000205. The 10,000-resample interval is [−0.008535, +0.008561]. The saved result has 12 wins, 2 ties and 6 losses. The interval spans zero, so the dashboard shows the result as inconclusive.
- **Machine learning.** Checked the original, refitted and experimental metadata and matched historical prediction evidence for all four tasks. A2 horizon errors, development rankings and the July calibration views were checked separately from live predictions. Each operational provider generated all four forecast modes on the frozen synthetic demonstration date.
- **Station simulation.** Checked the Phase 9 archived replay and its occupancy, power, queue, cumulative energy and session outcomes against the saved traces. The live replay advanced and restored the selected boundary using Next and Previous. Ran all six G4/G5 and provider combinations with high demand, seed 42 and the Quick budget. Each run searched eight times, performed 117 or 123 forecast rollouts and passed checks for occupancy, site and vehicle power, duplicate allocation and energy accounting. Verification used temporary output directories.
- **Genetic algorithm.** Checked the archived chromosome, convergence, fitness and first-step action evidence. The explicitly run seed-42 quick demo returned six genes, 22 unique candidate evaluations and three forecast cases. The page distinguishes risk-neutral and risk-aware forecast fitness from realised service cost.
- **Error handling and caching.** Tests exercise missing models and calibration, missing and malformed results, invalid dates and reserved seeds, empty result filters, unsupported provider-policy choices, cache invalidation after file edits, and the requirement for explicit actions.

## Test results and integrity

| Check | Result |
| --- | --- |
| Requested dashboard pytest command | 31 tests and 26 subtests passed in 32.31 s |
| Requested full pytest command | 219 tests and 153 subtests passed in 46.22 s |
| Python dependency consistency | No broken requirements |
| Actual Microsoft Edge browser | All six routes rendered at 1366 px. Overview and Results also rendered at 1024 px and 390 px, with no page-level horizontal overflow in the tested views. |
| Protected research files | Before and after inventories matched across 3,629 files at SHA-256 `c4c622aaa51ae905a5466056284891758c250e64e745817e9d632128aaf51d37`. The original Phase 9 protocol seal verified separately. |

The browser check used a headless Edge instance against the running local Streamlit app. Source consistency and control behaviour were exercised with AppTest and local checks. Browser viewport checks cover the initial views and do not replace a rehearsal on the presentation equipment.

## Remaining limitations and handoff

The study is a historically informed synthetic station, with proxy energy and duration inputs and fixed infrastructure assumptions. The independent study has 20 pairs per demand condition. Secondary intervals are exploratory. Saved replay requires the Phase 9 trace exports. Live GA workloads take longer than cached research views, especially with the rolling budget.

The local checkout contains the required evidence. The portability audit identified 105 unique artifact and configuration paths, of which 83 are ignored by Git. Restore them from the authorised research workspace when moving to another computer. Use the archive views if a live workload is slow during the demo.

[Demonstration checklist](../docs/demo_acceptance_checklist.md) · [Reproducibility manifest](../docs/reproducibility_manifest.md) · [Launch and test commands](../README.md#run-the-research-dashboard)
