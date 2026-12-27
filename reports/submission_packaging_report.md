# Phase 14B software packaging report

The coursework software ZIP is at `C:\EV_Charging_Optimisation_Submission\EV_Charging_Optimisation_Software.zip`. The unpacked release is at `C:\EV_Charging_Optimisation_Submission\EV_Charging_Optimisation`. The first file to open is `START_HERE.md`. The [submission user guide](../docs/submission_user_guide.md) covers batch and manual installation, dashboard navigation and authorised restoration.

## Package contents and integrity

| Item | Verified result |
| --- | --- |
| ZIP size | 15,774,121 bytes, approximately 15.04 MiB |
| Archive membership | 428 files under one `EV_Charging_Optimisation/` root |
| ZIP SHA-256 | `4ac72451cd078ed76e86f407468736d68e0eb7d3d3a190dfb9fd3fc320de4cc8` |
| Manifest | 427 file records. `SUBMISSION_MANIFEST.json` omits its own hash. Each record has its relative path, size, SHA-256, category and purpose. |
| ZIP and extraction | CRC passed. All member names were relative and unique under case-insensitive comparison. Every inventoried file matched the source and the extracted byte size and SHA-256. |
| Source revision | `c95b8495854b387699727c5d3c8dc47c5e54e17c`, with local uncommitted Phase 13B, 14A and packaging files. The manifest records the release bytes. |
| Installation | The pinned Windows dependency file installed inside a fresh CPython 3.12.6 x64 virtual environment. The setup script and `pip check` succeeded. |

The manifest is the explicit allowlist. It includes the scientific source, runner scripts, dashboard, configs, all 12 frozen pipelines and metadata, pooled demand and demand residuals, saved aggregate ML and calibration evidence, representative replay and GA traces, all three evaluation tables and audit summaries, selected figures and architecture diagrams, documentation and tests. It includes the pre-retry source snapshot because the original Phase 9 protocol verifies its hash when the full suite runs. Files ignored by Git were selected by their contents and use in the application, protocol or tests.

Git metadata, local environments, caches, editor settings, credentials, locks, old dashboard development runs, raw history, linkable session-level input tables, checkpoint trees and unrelated intermediate exports are excluded. The entry review checked text files for credential and local-profile patterns, and CSV headers for raw account, charger and source-row identifier fields. Original reports refer to field names and aggregate counts. The archived simulation traces use synthetic vehicle identifiers.

## Runtime and reproduction

| Workflow | Required evidence and status |
| --- | --- |
| Dashboard startup and original views | Registry, station and data configs, four model files and metadata, Phase 9 metrics, data-quality summary and original figures. Included. |
| Pilot and independent views | Phase 12B and 12C summaries, run rows, audits, comparisons, runtime and scenario evidence. Included. |
| Historical ML comparison and calibration | Three-version model metadata, Phase 11B rankings, Phase 11C comparison and horizon metrics, original figures and Phase 12A summary tables. Included. The historical row-level prediction diagnostics restore a separate compressed export. |
| Archived replay and GA | Phase 9 representative interval, allocation and vehicle outcome exports. Phase 7 full and quick chromosome, convergence, fitness and first-step archives. Included. |
| Live forecast and quick GA | The pinned pipelines, pooled demand and demand residuals, ML and GA configs and quick GA budget metadata are included. Restore the cleaned audit, training pairs and selected provider's session residuals at the manifest paths. |
| New development simulation | Restore the training-pair input for the actual request sampler. GA policies also need the selected provider's live forecast inputs. Use development seed 42. |
| Historical reconstruction | The research runners and frozen protocols are included. Use the authorised workspace for raw data, derived training files, intermediate features and archived checkpoints or run ledgers if needed. The distributed archive supports inspecting the evidence and reproducing the documented demo scope. |

A full live walkthrough passed in a separate restored extraction. The standard ZIP supports all archive pages and summaries immediately after setup. The [clean verification report](clean_environment_verification.md) records the distinct test scopes.

## Dataset distribution review

The data source is the version 1 release by Keon Baek, Eunjung Lee and Jinho Kim, associated with *Scientific Data* 11, 262 (2024). The release API confirms the name, size and MD5 of `ChargingRecords.csv`. Its licence fields are null. The authors explicitly apply CC BY 4.0 to the dataset in the paper's Data Availability statement. The package uses that author statement to attribute and distribute identifier-free derivatives. The raw and linkable session files are withheld as a privacy and distribution choice. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10907370/) · [Figshare v1](https://doi.org/10.6084/m9.figshare.22495141.v1) · [Versioned metadata](https://api.figshare.com/v2/articles/22495141/versions/1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Artifact type | Distribution decision |
| --- | --- |
| Original raw CSV | Withheld. Contains persistent pseudonymous account and charger codes. The user guide records the versioned download and checksum verification for authorised local use. |
| Cleaned sessions | Withheld. The frozen table retains charger code, session timestamps and source-row linkage. |
| Training calibration pairs and session training tables | Withheld. Exact times, source-row keys and observed energy or elapsed duration link to historical sessions. |
| Prediction outputs | Include aggregate errors, comparisons and saved plots. Withhold the row-level historical prediction archive, which preserves target timestamps and observed outcomes. |
| Residual calibration pools | Include pooled demand residuals and aggregate diagnostics. Withhold session-level energy, duration and paired residuals with row keys. Restore exact provider hashes where required. |
| Trained ML artifacts | Include 12 frozen pipelines and their metadata. The fitted input schemas use timing, pooled historical counts and station categories. They omit account and individual charger identifiers. |
| Synthetic simulation results | Include evaluation summaries, synthetic requests, representative replay and saved GA actions. Vehicle labels identify generated requests within simulation cases. |
| Aggregate metrics | Include all three suites, ML evaluation and uncertainty summaries, with source hashes and attribution. |

The project filtered a pooled historical cohort, aggregated arrivals, fitted prediction models and calculated residuals before generating synthetic simulation requests. These derivatives are identified in the guide. The manifest gives the exact path and source hash for each required withheld file. The guide provides a hash-checked local restoration procedure.

## Research reconciliation and protection

The before-and-after comparison matched across 3,629 protected research files, with aggregate SHA-256 `c4c622aaa51ae905a5466056284891758c250e64e745817e9d632128aaf51d37`. Both original and restored copies verified the frozen Phase 9 protocol seal `e645a1aa1c35753092069c85f47b9a3d8c39f40caafbdecea1c037b7984ab675`. Phase 9 has 960 runs and its constraint audit reports zero violations. The development pilot has 14 runs. Phase 12C has 280 runs across seven policies and 40 matched scenario groups, with zero violations. Recomputing the stress G5-E minus G5-R mean and 95% bootstrap interval from the packaged run rows gave −0.0002045531 and [−0.0085345663, +0.0085607503], with 20 matched pairs. The interval includes zero.

Packaging changes are limited to launchers, a dependency lock, guides, manifest and packaging reports. The original model provider stays the default. Verification used the saved research archives and small isolated development demonstrations. The software ZIP is supplied as one archive. No submission size cap has been assumed.
