# F1 Driver Rankings: Hybrid Era (2014–2025)

A Bayesian Hierarchical Model for ranking Formula 1 drivers by race performance, independent of car quality.

📊 **[View Interactive Driver Rankings](https://shanethakkar.github.io/f1_driver_ranking/outputs/driver_rankings_interactive.html)**

🗺️ **[View Interactive Constructor Heatmap](https://shanethakkar.github.io/f1_driver_ranking/outputs/team_season_heatmap_interactive.html)**

---

## Overview

This project builds a principled statistical model to answer one of the most debated questions in motorsport: **who are the best F1 drivers, independent of the car they drove?**

Rather than using raw championship points or finishing positions — both of which are heavily influenced by constructor performance — this model uses a Bayesian hierarchical framework to isolate each driver's individual contribution to race outcomes after accounting for car performance, grid position, and season-level team effects.

The model produces **posterior probability distributions** for each driver's skill, not just point estimates. This means instead of saying "Hamilton is ranked #1," the model says "there is an 85.2% probability that Hamilton's true driver effect is better than Verstappen's" — a fundamentally more honest and statistically rigorous claim.

---

## Key Outputs

### Driver Rankings
![Driver Rankings](outputs/driver_rankings.png)

### Constructor Dominance Arcs
![Team Season Heatmap](outputs/team_season_heatmap.png)

### Posterior Predictive Check
![Posterior Predictive Check](outputs/posterior_predictive_check.png)

---

## Methodology

### The Core Problem

In F1, race results conflate two things: the driver's skill and the car's performance. A naive ranking based on championship points would reward the best car designer, not the best driver. Separating these two signals requires a model.

### The Outcome Variable: `finish_residual`

The key insight is to measure not where a driver finished, but **how much better or worse they finished than expected given their starting position**.

For each race, we compute:

```
finish_residual = finishing_position - expected_finish
```

Where `expected_finish` is the **empirical mean finishing position for that grid slot within that specific season**. This means a P7 in 2014 is benchmarked against 2014 P7 outcomes only — not blended with 2023 realities where the competitive order was completely different.

A **negative residual is good** — the driver finished better than their grid slot historically produces. A **positive residual is bad**.

### Why TeamSeason Effect Still Matters

The benchmark controls for where the car qualifies but not for race pace above qualifying. A dominant car that qualifies P2 and finishes P1 still generates a negative residual — because the P2 benchmark includes every midfield car that has ever started second and typically fell back. The `TeamSeason_Effect` term absorbs this residual car advantage, ensuring only genuine driver contribution remains.

### The Hierarchical Model

```
finish_residual ~ StudentT(ν, μ, σ)

μ = α
  + Driver_Effect[i]
  + TeamSeason_Effect[j]
  + β_dnf × dnf_driver_fault
```

**Parameters:**

| Parameter | Description | Prior |
|---|---|---|
| `Driver_Effect[i]` | Per-driver offset from grid average | `ZeroSumNormal(σ_driver)` |
| `TeamSeason_Effect[j]` | Per-constructor-per-season offset | `ZeroSumNormal(σ_team)` |
| `β_dnf` | Penalty for driver-fault retirements | `Normal(3, 1)` |
| `α` | Global intercept | `Normal(0, 1)` |
| `ν` | StudentT degrees of freedom | `Gamma(4, 0.5)` |
| `σ` | Observation scale | `HalfNormal(1)` |

**Why StudentT likelihood?** F1 race residuals have fat tails — safety cars, first-lap incidents, and rain races create extreme outliers. StudentT handles these robustly without discarding them. The model learned ν ≈ 3.5 from the data itself, confirming genuine heavy-tailed behavior.

**Why ZeroSumNormal on both effect sets?** Constraining both `Driver_Effect` and `TeamSeason_Effect` to sum to zero prevents the intercept and group effects from drifting against each other. Every driver comparison is expressed relative to the grid average driver. Every team comparison is relative to the average constructor-season.

**Why season-level team effects?** Red Bull in 2023 (21 wins from 22 races) and Red Bull in 2019 are fundamentally different competitive entities. Season-level indexing captures the year-by-year arc of each constructor honestly.

### DNF Treatment

Driver-fault retirements (crashes, spins, collisions) are penalized explicitly. Mechanical retirements are not — a driver should not be punished for their car failing. All FastF1 status strings across 11 seasons were manually audited and classified into four categories: finished, driver-fault, mechanical, and ambiguous. The 140 ambiguous "Retired" rows were excluded rather than misclassified.

---

## Key Findings

### Driver Rankings

Hamilton ranks first on this metric with an 85.2% probability of having a better driver effect than Verstappen. The ordering of Perez above Verstappen is a known structural property of the metric — see the **Verstappen Paradox** section below.

**Notable results:**
- **HAM** at the top reflects his career-long pattern of extracting more from the car than qualifying position suggested
- **ALB** ranking highly reflects Alexander Albon's consistent over-performance of the Williams, which regularly qualifies below its race pace potential
- **KUB, SAR, MAZ** at the bottom — Kubica, Sargeant, and Mazepin consistently underperformed their grid slots
- Drivers with fewer than 20 races are excluded from the rankings due to insufficient data

### The Verstappen Paradox

This model measures **race craft relative to qualifying expectation**, not absolute pace. A driver who qualifies P1 and finishes P1 generates a residual near zero — the model sees no surprise. Verstappen's dominant 2022–2024 seasons involved many weekends of pole-to-win perfection, generating near-zero residuals. This causes him to rank below drivers like Perez and Hamilton on this specific metric — not because he is worse, but because the metric cannot reward perfection from the front.

This is acknowledged as a design characteristic, not a flaw. It is the primary motivation for the Version 2 model described below.

### Pairwise Probabilities

| Comparison | Probability |
|---|---|
| P(HAM better than VER) | 85.2% |
| P(HAM better than ALO) | 98.6% |
| P(VER better than LEC) | 72.8% |
| P(VER better than PER) | 21.4% |
| P(ALO better than RIC) | 42.2% |
| P(NOR better than LEC) | 45.9% |

### Constructor Dominance

The TeamSeason heatmap tells the story of Hybrid Era constructor performance more honestly than any points table. Key patterns:
- **Mercedes 2022 (−2.11)** — most dominant season relative to expectation in the dataset
- **Red Bull 2022 (−1.93)** — peak of the RB18 dominance
- **Haas 2023 (+2.90)** — single worst team-season in the dataset
- **Alpine 2025 (+2.56)** — competitive collapse immediately visible
- **Williams 2018–2024** — sustained red streak showing multi-year decline

---

## Validation

### Convergence
All parameters show R-hat ≈ 1.0. No parameters exceeded the 1.05 threshold.

### Posterior Predictive Check
Simulated residuals from the fitted model closely match the observed residual distribution, confirming the StudentT likelihood is correctly capturing the shape of real F1 race outcomes.

### Holdout RMSE
Trained on 2014–2024, evaluated on fully held-out 2025 season:

| Model | RMSE |
|---|---|
| Bayesian Hierarchical Model | 3.114 |
| Naive baseline (predict residual = 0) | 3.146 |

The model beats the naive baseline on a completely unseen season containing new regulations, new rookies, and new team compositions.

---

## Data

**Source:** FastF1 API (official F1 timing data)  
**Scope:** Formula 1 Hybrid Era, 2014–2025  

| Metric | Value |
|---|---|
| Raw observations | 5,105 |
| Modeling observations | 4,871 |
| Ambiguous rows excluded | 234 |
| Drivers in final rankings | 46 |

---

## Project Structure

```
f1_driver_ranking/
├── data/
│   └── raw/                          # FastF1 cache (local only, not in repo)
├── outputs/                          # All generated plots and HTML files
│   ├── driver_rankings.png
│   ├── driver_rankings_interactive.html
│   ├── team_season_heatmap.png
│   ├── team_season_heatmap_interactive.html
│   └── posterior_predictive_check.png
├── src/
│   ├── data_pipeline.py              # FastF1 ingestion (2014–2025)
│   ├── features.py                   # Feature engineering + DNF classification
│   ├── model.py                      # PyMC hierarchical model
│   ├── validation.py                 # R-hat, PPC, holdout RMSE
│   ├── visualizations.py             # Static forest plot + heatmap
│   └── interactive_visualizations.py # Interactive Plotly HTML outputs
├── PLAN.md                           # Full model specification
├── README.md
└── requirements.txt
```

---

## Setup and Usage

### Prerequisites
- Anaconda or Miniconda
- Python 3.11 (via conda environment)

### Installation

```bash
# Create and activate environment
conda create -n f1_ranking python=3.11
conda activate f1_ranking

# Install PyMC via conda-forge first (handles C dependencies correctly)
conda install -c conda-forge pymc

# Install remaining dependencies
pip install -r requirements.txt
```

### Running the Full Pipeline

Run each module in order from the project root:

```bash
conda activate f1_ranking
cd f1_driver_ranking

# 1. Pull race data from FastF1 (first run downloads to cache, ~20-40 min)
python -m src.data_pipeline

# 2. Engineer features and compute residuals
python -m src.features

# 3. Fit the Bayesian model (~5 min with warm cache)
python -m src.model

# 4. Run validation checks
python -m src.validation

# 5. Generate static visualizations
python -m src.visualizations

# 6. Generate interactive HTML visualizations
python -m src.interactive_visualizations
```

**Note on caching:** FastF1 caches session data locally to `data/raw/`. The first run downloads all 2014–2025 sessions and takes 20–40 minutes. Subsequent runs read from cache and complete in seconds. The cache folder is excluded from this repository due to its size.

---

## Stack

| Library | Purpose |
|---|---|
| `fastf1` | F1 timing data ingestion |
| `pymc` | Bayesian hierarchical model |
| `arviz` | MCMC diagnostics and forest plots |
| `pandas` | Feature engineering |
| `numpy` | Numerical utilities |
| `plotly` | Interactive HTML visualizations |
| `seaborn` | Static heatmap |
| `matplotlib` | Plot rendering |

---

## Known Limitations

**The Verstappen Paradox** — this metric measures value added relative to starting position. Drivers who dominate from pole generate near-zero residuals. This is a structural property of the approach, not a modeling error.

**Static driver effects** — one coefficient per driver across their entire career. Does not capture development, peak years, or decline.

**Teammate quality** — the TeamSeason Effect is estimated from both drivers' results. A driver paired with a weak teammate may appear stronger than they are.

**DNF classification complexity** — edge cases in status string classification exist despite manual auditing.

**No circuit or weather effects** — Monaco and Monza produce different position-change profiles. Wet races introduce unmodeled variance.

**Sample-size fragility** — drivers near the 20-race threshold carry wider uncertainty bands. Treat their rankings as directional.

---

## Version 2 — Planned Extensions

**Dual-Path Latent Skill Model** — treat qualifying delta (how much better did the driver qualify than the car's theoretical position) and race delta as two separate observation nodes drawing from the same latent driver skill parameter. This directly solves the Verstappen Paradox by crediting qualifying dominance as a skill expression.

**Time-varying driver effects** — a random walk prior on driver skill indexed by season, allowing the model to track development and decline over a career rather than assigning one static career coefficient.

---

## License

MIT License. Data sourced from the official F1 timing feed via FastF1.

**Repository:** [github.com/shanethakkar/f1_driver_ranking](https://github.com/shanethakkar/f1_driver_ranking)
