# Dashboard demonstration and verification

## Start the dashboard

Run these commands in Windows CMD from the project root. Open the local URL printed by Streamlit.

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-demo.txt
.venv\Scripts\python.exe -m streamlit run dashboard/app.py
~~~

The sidebar shows **Original Phase 9** as the active experiment version. The registry associates this version with the Phase 5 model and evaluation files and the frozen Phase 9 research archive. The demonstrations also use the local Phase 2 simulation inputs, July calibration inputs and Phase 7 search settings. [Registry](../dashboard/assets/registry.json) · [Dashboard setup](../README.md#run-the-research-dashboard)

## Walk through the six pages

| Page | Demonstration | Evidence to discuss |
| --- | --- | --- |
| Research Overview | Start with the study setup and switch the demand level. | The eight-port, 50 kW virtual station is a configurable assumption. The overview reports 72,856 historical sessions and 960 final simulations. |
| Charging Station Simulation | Choose **Saved simulation replay**, select a saved method and step forward or backward with **Next**, **Previous** or the interval slider. To exercise a live run, switch to **New development simulation**, pick low demand, B1 and seed 42, then select **Run simulation**. For a rolling GA example choose G5 and **Quick**. | Port allocations, queue membership and energy come from the saved or newly computed traces. The replay covers the archived stress case at seed 1000 across all 12 primary methods. Development exports appear in new run directories under [dashboard development outputs](../outputs/results/dashboard_development/simulation/). |
| Machine Learning | Visit the four frozen model views. In the forecast form, set 6 January 2025 at 17:00, stress demand and **Uncertainty-aware scenarios**, then select **Generate forecast**. | The live check generated 20 scenarios containing 298 synthetic requests in total. The expected-arrival total was 14.82 across the forecast horizon. The saved evaluation figures describe historical model targets. The forecast request distributions describe simulated arrivals, energy and durations. |
| Genetic Algorithm | Inspect the saved **Full** search and its six weights. Set development seed 42 and select **Run quick GA demonstration**. | The archived full run has a best forecast-bank fitness of 0.507313. The live quick example produced 0.562118 under its own settings. Compare GA and matched random-search rows within one demonstration. Search budgets and forecast banks affect results across demonstrations. |
| Experimental Results | Select high demand and **Fully satisfied**, then change to stress and view the paired comparisons and constraint audit. | Summary points and seed-level results come from the frozen tables. Paired differences compare methods on matched seeds. |
| Research Findings | Read the G5 versus B1 stress comparison. Review forecast and risk ablations and the separate random-search comparison. | G5 had lower mean realised service cost than B1 by 0.004681. The 95% interval for G5 minus B1 is [−0.012320, +0.003112], which includes zero. |

Existing dashboard captures show the [station replay](../outputs/figures/dashboard_demo/01_station_replay.png), [ML forecast](../outputs/figures/dashboard_demo/02_ml_forecast.png) and [GA comparison](../outputs/figures/dashboard_demo/03_ga_comparison.png).

## Phase 10C verification

~~~cmd
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~

All **136 automated tests passed**. A separate live Streamlit session checked all six pages, replay navigation, switching to the development form, all four registered model views, explicit forecast generation, explicit quick GA execution, the high-demand satisfaction chart against the archived summary, and the Findings comparison. The development simulation is covered by the automated dashboard tests. The live verification left the development simulation form unsubmitted.

The combined SHA-256 fingerprint of 2,199 source, model, final result, final figure and archived GA files matched the pre-verification fingerprint. The frozen protocol also verified its recorded input and source hashes and the archive inventory of 960 primary and 20 separate random-search runs. [Frozen protocol and results](../outputs/results/final/)

~~~text
d5dc021c2960d8792af805ea834f951883b1bb06a67f1599ef3fbcebefa0e8e1
~~~

## Known limitations

- Saved replay covers one representative stress seed. The archive summary includes all four demand levels and all 20 final seeds. Development runs accept seeds outside the reserved range 1000–1019.
- Live simulations run synchronously with progress and wall time shown. Rolling searches can take longer at high or stress demand. The quick GA demonstration stays in the current dashboard session. A submitted development simulation writes its run files to an isolated directory.
- Interactive forecasts use the original calendar demand, delivered energy and elapsed duration artifacts, with their July calibration data. The A1 historical demand model needs recent observations and is available in its historical evaluation view. Later models need registered artifacts and corresponding calibration before they can be demonstrated.
- The verification used the local archive and the version listed in the registry. Reproducing the demonstration elsewhere requires those artifacts and the dashboard dependencies. [Dashboard dependencies](../requirements-demo.txt) · [Dataset and assumptions](dataset_and_assumptions.md)
