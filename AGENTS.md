# CM4607 project instructions

## Project scope

This undergraduate Computational Intelligence coursework project is titled **Machine Learning-Assisted Genetic Algorithm for Electric Vehicle Charging Station Queue and Power Allocation Optimisation Under Uncertainty**. Build an academic Python prototype that adapts charging queue priorities and power allocation to limited station capacity and uncertain future demand.

The planned work covers historical data analysis and preprocessing, machine learning for supported prediction targets, a virtual charging station, conventional queue and power allocation baselines, future demand scenarios, a Genetic Algorithm that jointly optimises queue priorities and power allocation, integration, and experimental evaluation with visualisations and documentation. The proposed tools are Python, Pandas, NumPy, Scikit-learn, DEAP, Matplotlib, Seaborn and Git.

## Development workflow

- Develop one phase at a time. Complete and test each component before moving to the next phase. Keep the initial setup limited to project documentation.
- Write simple, readable, modular Python. Explain what each module does, why it is needed and how it fits into the project. Use explanations suited to a student learning the concepts.
- Document assumptions, limitations, important technical decisions and how to reproduce experiments. Use recorded random seeds where applicable.
- Keep changes relevant to the active phase and install only necessary dependencies. Create a website, database, backend API or mobile app only if explicitly requested.
- Get the user's approval before making Git commits or pushing files to GitHub.

## Data and prediction

- Treat `data/raw/ev_charging_transactions.csv` as read-only. Save derived datasets and synthetic simulation inputs separately and label them clearly in files, plots and reports.
- Treat **EV Charging Transactions Dataset – South Korea** as a candidate identification. Inspect the actual CSV before making claims about its schema, contents or station configuration. Verify provenance separately against the dataset source before attributing it. Report any gaps in the available evidence.
- Assess whether the records support predicting vehicle arrivals, energy requirements and connection durations. Document each target definition, any proxy and its limitations. Use synthetic assumptions for simulation inputs where needed and label them explicitly.
- Prevent machine learning data leakage. Use chronological splits for forecasting, fit preprocessing on training data only and restrict features to information available at prediction time. Keep the final test period held out from model selection and tuning.
- Report measured experimental results and describe how they were obtained. Do not fabricate dataset facts or results.

## Simulation and evaluation

- Use configurable starting assumptions of one station, eight charging points, 50 kW total station capacity, an illustrative 11 kW maximum per point and 15-minute decision intervals. These values describe the proposed simulation.
- Allow scenarios with varying vehicle arrivals, energy requirements, charging rate limits and departure deadlines. Keep realised future events hidden from policies until they become observable.
- Enforce charging point availability, station power capacity, per-point and vehicle power limits, remaining energy requirements and departure deadlines across all policies. Test these constraints in the simulator and during integration.
- Compare conventional policies with the Genetic Algorithm under matched scenarios. Record the scenario inputs, seeds, policy settings, available information and metric definitions used for each comparison.
