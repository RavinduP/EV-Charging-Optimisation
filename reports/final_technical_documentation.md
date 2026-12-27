# Phase 14A · Technical documentation verification

The final documentation describes the implemented prototype and the completed studies. It distinguishes historical observations, forecast scenario inputs and realised synthetic requests. It also separates the untouched operational default from the explicitly selected refitted and experimental providers, and distinguishes forecast fitness from realised outcomes.

| Deliverable | Content verified |
| --- | --- |
| [System architecture](../docs/system_architecture.md) | Separate information paths for forecast and realised arrivals, a contention gate, first-step execution and state feedback |
| [Module specifications](../docs/module_specifications.md) | Eight module diagrams with data inputs, interfaces, outputs, constraints and source links |
| [Algorithm methodology](../docs/algorithm_methodology.md) | Four prediction tasks and three model versions, chronological calibration, chromosome, GA operators, cost, risk and feasibility |
| [Experimental methodology](../docs/experimental_methodology.md) | Separate original, pilot and independent studies, their paired units, audit counts and frozen conclusions |
| [Part A traceability](../docs/coursework_requirements_traceability.md) | Five requirements mapped to implemented source, evidence, recommended sections and gaps |
| [Diagram index](../docs/diagrams/README.md) | Ten editable Mermaid sources and SVG exports. The prior three diagram families are retained. |

The diagrams were rendered with the Mermaid bundle already installed with Streamlit in local headless Edge. Rendered nodes were checked for overlapping boxes, and the diagrams were visually reviewed as a contact sheet. The SVGs retain at least an estimated 8-point label size when proportionally fitted into a 170 × 247 mm area on A4. Use a full report column for the system and rolling-flow figures.

The documented station settings, rolling budget, task features and fitted configurations were checked against local settings and model metadata. The final studies use separate seed populations. Their primary intervals remain inconclusive. The August–September comparison is described as previously inspected historical evidence. The learned request and duration outputs are proxies and the study covers a single synthetic station. These limitations carry into any coursework claims.

## Verification

- Full project tests passed with **219 tests and 153 subtests** using `python -m pytest tests -q` in the existing virtual environment.
- The protected inventory of **3,629 files** matched before and after. The original Phase 9 protocol seal verified.
- Verified 220 local documentation links and all ten standalone SVGs.

The [demo checklist](../docs/demo_acceptance_checklist.md) and [reproducibility manifest](../docs/reproducibility_manifest.md) cover the live prototype. The final coursework layout and submission remain separate deliverables.
