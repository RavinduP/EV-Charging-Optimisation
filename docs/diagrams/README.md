# Architecture diagram index

The final Mermaid sources and SVG exports sit side by side. The SVGs are scalable and designed for portrait report pages. Preserve the aspect ratio and use a full text column. The three legacy diagram families remain available for the original Phase 10C architecture and flow.

| Editable source | SVG export | Purpose and suggested coursework section |
| --- | --- | --- |
| [final-system.mmd](final-system.mmd) | [final-system.svg](final-system.svg) | Holistic architecture, separating the realised event stream from the synthetic forecast path |
| [final-preprocessing.mmd](final-preprocessing.mmd) | [final-preprocessing.svg](final-preprocessing.svg) | Data engineering and chronological inputs |
| [final-ml.mmd](final-ml.mmd) | [final-ml.svg](final-ml.svg) | ML task definitions, training and inference |
| [final-uncertainty.mmd](final-uncertainty.mmd) | [final-uncertainty.svg](final-uncertainty.svg) | Residual calibration, scenario generation and the forecast bank |
| [final-ga.mmd](final-ga.mmd) | [final-ga.svg](final-ga.svg) | Evolutionary search process and termination |
| [final-policies.mmd](final-policies.mmd) | [final-policies.svg](final-policies.svg) | Queue admission and power allocation |
| [final-rolling.mmd](final-rolling.mmd) | [final-rolling.svg](final-rolling.svg) | Simulator event order and rolling feedback |
| [final-evaluation.mmd](final-evaluation.mmd) | [final-evaluation.svg](final-evaluation.svg) | Matched evaluation workflow and statistical analysis |
| [final-dashboard.mmd](final-dashboard.mmd) | [final-dashboard.svg](final-dashboard.svg) | Implementation, evidence browsing and live demonstrations |
| [final-chromosome.mmd](final-chromosome.mmd) | [final-chromosome.svg](final-chromosome.svg) | Six genes, triplet normalisation and their role in decisions |

Earlier figures: [holistic](holistic_architecture.svg), [modular](modular_architecture.svg) and [GA flow](ga_flow.svg). For source entry points and implemented assumptions, see the [module specifications](../module_specifications.md).
