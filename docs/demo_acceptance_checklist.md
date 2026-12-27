# Coursework demonstration checklist

## Before the session

- [ ] Use the [reproducibility manifest](reproducibility_manifest.md) to restore the local results, models and calibration inputs. Confirm the Phase 9 replay and both experimental suites open on the demonstration computer.
- [ ] Start the dashboard using the README command. Open it at normal browser zoom. Check the sidebar, chart labels and metric cards on the presentation display.

## Suggested walkthrough

1. **Research Overview.** Explain the eight-port, 50 kW virtual station, the separate forecast and actual request streams, and the observed-state feedback loop. Point to the original and independent evaluation counts.
2. **Machine Learning.** Contrast A1 observed-history diagnosis with A2 operational forecasts. Show the matched controls and one A2 diagnostic. Use Uncertainty Calibration to distinguish early-July fitting from late-July coverage. Submit one experimental forecast explicitly.
3. **Charging Station Simulation.** Open the saved Phase 9 stress replay. Step backwards and forwards at a queue boundary. Point out admissions, available ports, power and cumulative energy. If time permits, select high demand, G4 or G5, the Quick budget and seed 42. Confirm the original provider displays by default and explicitly choose another provider before running.
4. **Genetic Algorithm.** Use the archived quick comparison to explain the six genes, operators, random comparator and first-step decisions. Explain G4 mean forecast fitness and G5 mean-plus-tail fitness. Use the live quick button only as an optional demonstration.
5. **Experimental Results.** Switch from the original archive to the seed-42 pilot and then to the independent results. Select stress and G5-E/G5-R. Show the primary interval crossing zero and the CSV download for the selected policies. Explain that the 20 paired differences compare the same realised requests within each seed.
6. **Research Findings.** Open the independent ML–GA tab. Explain waiting time, energy, satisfaction and runtime trade-offs, the two-run realised tail and the limits of synthetic station evidence. Return to the original findings if asked how the earlier study differs.

## Closeout

- [ ] Confirm the screen shows the provider used for each live run. Keep the demonstration seed separate from the reserved evaluation seeds.
- [ ] Leave the saved evidence in place. If a live computation is slow, use the archived replay, forecast calibration or GA comparison to continue the walkthrough.
