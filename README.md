[README.md](https://github.com/user-attachments/files/36799428/README.md)
# High-Speed Rail Thermal Insulation Fabric & Climate Resilience Model

Reproducible Python code accompanying the *Nature Sustainability* manuscript:
**"Water-free thermal fabrics and track orientation enable sustainable high-speed rail climate resilience"**
Authors: Donghoon Kang, Ph.D. (Korea Railroad Research Institute; ORCID: 0000-0002-7356-1082) & Juyeop Park (KRRI / Hanyang University)

## Contents
- `rail_sim.py` — Calibrated 2D UIC60 transient rail heat-transfer model with directional solar projection and 90 mm multilayer thermal insulation fabric layer (`d_f = 0.490 mm`).
- `hsr_tier_analysis.py` — 29-segment South Korean HSR/semi-HSR geodesic azimuth calculator and 2026 baseline heatwave risk-tier classification.
- `hsr_ssp_projection.py` — Nine-scenario IPCC AR6 SSP (SSP1-2.6 through SSP5-8.5, mid- and late-century) incremental delta-change projection model.
- `sensitivity_wind_soiling_latitude.py` — Convective wind speed, optical soiling reflectance degradation, tipping-zone sweep, mid-latitude transferability, and 1991–2020 climatology / CMIP6 IQR ensemble analyses.
- `field_validation_2025_and_structure.py` — 2025 Jungbu-Naeryuk Line 50 m testbed 75-day non-rainy empirical validation and six-line tunnel/track-structure-adjusted exposure modeling.
- `oos_cv_and_mechanics.py` — Temporal split and 5-fold LOMO out-of-sample cross-validation, directional west/east web separation, ±10% dry-heat sensitivity, and UIC60 CWR axial thermal-stress relief.
- `montecarlo_azimuth_sensitivity.py` — 1,000-trial Monte Carlo corridor-azimuth perturbation sensitivity (±15° / ±30°).
- `global_hsr_assessment.py` — Global assessment of 13 high-speed rail corridors across 4 continents and continuous latitude (`20°–55° N`) × azimuth (`0°–180°`) cooling nomogram (Supplementary Fig. S2 and Table S4b).

## Environment Setup
```bash
pip install -r requirements.txt
```

## Input Data
Place the accompanying source workbook (`06_Source_Data_NatureSustainability.xlsx`) and field dataset (`./data/jungbu_naeryuk_2025_daily.xlsx`) relative to the repository root before running scripts.

## License
Released under the MIT License (see `LICENSE`).
- `sustainability_cobenefits.py`: Water–energy–carbon co-benefits and kinematic passenger delay-hours across IPCC AR6 SSPs.
