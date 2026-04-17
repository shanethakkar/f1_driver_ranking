# F1 Driver Rankings: Hybrid Era (2014–2025)

A Bayesian Hierarchical Model for ranking Formula 1 drivers by race performance, independent of car quality.

![Driver Rankings](outputs/driver_rankings.png)

---

## Overview

This project builds a principled statistical model to answer one of the most debated questions in motorsport: **who are the best F1 drivers, independent of the car they drove?**

Rather than using raw championship points or finishing positions — both of which are heavily influenced by constructor performance — this model uses a Bayesian hierarchical framework to isolate each driver's individual contribution to race outcomes after accounting for car performance, grid position, and season-level team effects.

The model produces **posterior probability distributions** for each driver's skill, not just point estimates. This means instead of saying "Hamilton is ranked #1," the model says "there is an 89% probability Hamilton's true driver effect is better than Verstappen's" — a fundamentally more honest and statistically rigorous claim.

---

## Methodology

### The Core Problem

In F1, race results conflate two things: the driver's skill and the car's performance. A naive ranking based on championship points would rank Adrian Newey as the greatest F1 driver of all time — he designed most of the dominant cars. Separating these two signals requires a model.

### The Outcome Variable: `finish_residual`

The key insight is to measure not where a driver finished, but **how much better or worse they finished than expected given their starting position**.

For each race, we compute:

```
finish_residual = finishing_position - expected_finish
```

Where `expected_finish` is the **empirical mean finishing position for that grid slot within that specific season**. This means a P7 in 2014 is benchmarked against 2014 P7 outcomes only — not blended with 2023 realities where the competitive order was completely different.

A **negative residual is good** — the driver finished better than their grid slot historically produces. A **positive residual is bad**.

This approach neutralizes two major biases:
- **Ceiling bias**: A driver starting P1 can only gain 0 places. Using raw position delta would penalize dominant drivers simply for qualifying well.
- **Era blending**: Pooling grid slot averages across 11 seasons would mix very different competitive landscapes into one misleading benchmark.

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

**Why StudentT likelihood?** F1 race residuals have fat tails — safety cars, first-lap incidents, and rain races create extreme outliers that would distort a Gaussian model. StudentT handles these robustly without discarding them.

**Why ZeroSumNormal on both effect sets?** Constraining both `Driver_Effect` and `TeamSeason_Effect` to sum to zero prevents the intercept and group effects from drifting against each other. Every driver comparison is expressed relative to the grid average driver. Every team comparison is relative to the average constructor-season. This makes all cross-driver comparisons fully interpretable.

**Why season-level team effects?** Red Bull in 2023 (arguably the most dominant car in F1 history) and Red Bull in 2019 are fundamentally different competitive entities. Collapsing them into one coefficient would be a significant distortion. Season-level indexing captures the year-by-year arc of each constructor.

### DNF Treatment

Driver-fault retirements (crashes, spins, collisions) are included in the model with an explicit penalty coefficient `β_dnf`. Mechanical retirements (engine failures, gearbox issues) are not penalized — a driver should not be punished for their car failing.

All status strings from FastF1 were manually audited and assigned to one of four categories:
- **Finished**: Completed the race (includes lapped cars)
- **Driver fault**: Collision, accident, spun off, collision damage
- **Mechanical**: Engine, gearbox, hydraulics, power unit, etc.
- **Ambiguous**: Retired, withdrew, did not start, disqualified — excluded from modeling (174 rows, ~3.4% of data)

---

## Key Findings

### Driver Rankings

Hamilton ranks first on this metric, followed by Perez and Verstappen. The ordering of PER above VER is a known structural property of the metric — see the **Verstappen Paradox** section below — not an error.

**Notable results:**
- **HAM** at the top reflects his career-long pattern of extracting more from the car than qualifying position suggested, particularly during seasons when Mercedes was not dominant
- **ALB** ranking highly reflects Alexander Albon's consistent over-performance of the Williams, which regularly qualifies below its race pace potential
- **KUB, SAR, MAZ** at the bottom — Kubica, Sargeant, and Mazepin consistently underperformed their grid slots across their careers
- Drivers with fewer than 20 races are excluded from the forest plot due to insufficient data for meaningful inference

### Constructor Dominance Arcs

The TeamSeason heatmap tells the story of Hybrid Era constructor performance more honestly than any points table:

![Team Season Heatmap](outputs/team_season_heatmap.png)

**Key patterns visible:**
- **Mercedes 2014 (-1.45)**: Immediate dominant entry into the hybrid era
- **Mercedes 2022 (-2.11)**: Their most dominant season relative to expectation — the darkest blue on the chart
- **Red Bull 2017 (-1.73) and 2022 (-1.93)**: Two distinct peaks of dominance across the era
- **Williams 2018–2024**: The sustained red streak tells the story of their multi-year decline
- **Haas 2023 (+2.90)**: The single worst team-season in the dataset
- **Alpine 2025 (+2.56)**: Their competitive collapse is immediately visible
- **McLaren's recovery**: The arc from +0.37 in 2019 through -1.04 in 2020 and partial recovery shows their rebuilding story

---

## The Verstappen Paradox

This model measures **race craft relative to qualifying expectation**, not absolute pace. This creates a known structural limitation: a driver who qualifies P1 and finishes P1 generates a residual near zero on those weekends — the model sees no "surprise" in that outcome.

Verstappen's dominant 2022–2024 seasons involved many weekends where he qualified on pole and finished first, generating near-zero residuals. This causes him to rank below drivers like Perez and Hamilton on this specific metric — not because he is worse, but because the metric cannot reward perfection from the front.

**This is acknowledged as a design characteristic, not a flaw.** The model is correctly measuring what it claims to measure: performance relative to grid position expectation. Reframing the output as "race craft and recovery performance" rather than "absolute skill" is the honest interpretation.

A theoretical fix — the Dual-Path Latent Skill Model — would treat qualifying position itself as a second observation drawn from the same latent driver skill parameter, crediting drivers for putting the car where it "doesn't belong" on the grid. This is documented as a potential Version 2 extension.

---

## Validation

### Convergence
All parameters show R-hat ≈ 1.0. No parameters exceeded the 1.05 threshold, confirming the MCMC chains found stable, consistent solutions.

### Posterior Predictive Check
Simulated residuals from the fitted model closely match the observed residual distribution:

![Posterior Predictive Check](outputs/posterior_predictive_check.png)

The slight over-dispersion on the right tail is expected — the model is appropriately uncertain about extreme positive residuals rather than over-fitting to them.

### Holdout RMSE
The model was trained on 2014–2024 data and evaluated on the fully held-out 2025 season:

| Model | RMSE |
|---|---|
| Bayesian Hierarchical Model | 3.114 |
| Naive baseline (predict residual = 0) | 3.146 |

The model beats the naive baseline on a completely unseen season containing new regulation changes, new rookies, and new team-season combinations. The margin is intentionally modest — F1 race outcomes contain substantial irreducible variance from safety cars, weather, and first-lap incidents that no driver skill model can predict.

---

## Data

**Source:** FastF1 API (official F1 timing data)

**Scope:** Formula 1 Hybrid Era, 2014–2025

**Coverage:**
- 5,105 raw driver-race observations
- 4,871 observations used in modeling (after excluding ambiguous DNF statuses)
- 234 observations excluded (ambiguous status strings)
- 46 drivers included in final rankings (≥20 race starts)

**Features used:**

| Feature | Description |
|---|---|
| `finishing_position` | Race finishing position (1–20) |
| `grid_position` | Qualifying result (1–20) |
| `expected_finish` | Mean finish for that grid slot within that season |
| `finish_residual` | `finishing_position - expected_finish` |
| `dnf_driver_fault` | 1 if crash/spin/collision caused retirement |
| `dnf_mechanical` | 1 if mechanical failure caused retirement |
| `team_season_id` | `constructor_id + "_" + season` composite key |

---

## Project Structure

```
f1_driver_ranking/
├── data/
│   └── raw/                  # FastF1 session cache
├── outputs/                  # All generated plots
│   ├── driver_rankings.png
│   ├── team_season_heatmap.png
│   └── posterior_predictive_check.png
├── scripts/
│   └── check_drivers.py      # Utility for per-driver stats
├── src/
│   ├── data_pipeline.py      # FastF1 ingestion (2014–2025)
│   ├── features.py           # Feature engineering + DNF classification
│   ├── model.py              # PyMC hierarchical model
│   ├── validation.py         # R-hat, PPC, holdout RMSE
│   └── visualizations.py     # Forest plot + heatmap
├── PLAN.md                   # Full model specification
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
pip install fastf1 arviz seaborn jupyter
```

### Running the Full Pipeline

Each module can be run independently. Run them in order:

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

# 5. Generate all visualizations
python -m src.visualizations
```

**Note on caching:** FastF1 caches session data locally to `data/raw/`. The first run downloads all 2014–2025 sessions and takes 20–40 minutes depending on your connection. Subsequent runs read from cache and complete in seconds.

### Checking Individual Drivers

```bash
python scripts/check_drivers.py
```

Edit the driver list in `scripts/check_drivers.py` to inspect any driver's raw stats — race count, mean grid position, mean finishing position, mean residual, and DNF rate.

---

## Stack

| Library | Version | Purpose |
|---|---|---|
| `fastf1` | Latest | F1 timing data ingestion |
| `pymc` | Latest | Bayesian hierarchical model |
| `arviz` | Latest | MCMC diagnostics and forest plots |
| `pandas` | Latest | Feature engineering |
| `numpy` | Latest | Numerical utilities |
| `seaborn` | Latest | TeamSeason heatmap |
| `matplotlib` | Latest | Plot rendering |

---

## Known Limitations

**1. The Verstappen Paradox**
Dominant drivers who regularly qualify and finish at the front generate near-zero residuals. The metric rewards race craft and recovery, not pole-to-win dominance. See the full discussion above.

**2. Static driver effects**
Each driver receives one coefficient across their entire career. A 2014 Alonso and a 2024 Alonso are treated as draws from the same latent skill — the model does not capture driver development, peak years, or decline. A time-varying extension using a random walk prior on driver skill is the natural next step.

**3. DNF classification noise**
FastF1 status strings required manual mapping. Ambiguous statuses (140 "Retired" rows in particular) were excluded rather than misclassified. Edge cases like "Puncture" and "Damage" involved judgment calls that a different analyst might assign differently.

**4. Season-specific benchmark sparsity**
Early rounds of each season have fewer races to average over, making the `expected_finish` benchmark noisier at the start of each year than at the end.

**5. No circuit or weather effects**
Monaco and Monza produce completely different position-change profiles. Safety car frequency, wet weather, and street circuit characteristics are unmodeled variance sources. These are absorbed into the StudentT's fat tails rather than being explicitly modeled.

---

## Potential Extensions

**Version 2 — Dual-Path Latent Skill Model**
Treat qualifying delta (how far a driver put the car from its theoretical grid position) and race delta (how much the driver moved relative to their starting slot) as two separate observation nodes both drawing from the same latent `Driver_Skill` parameter. This would credit Verstappen for his qualifying dominance and solve the structural ceiling problem.

**Time-varying driver effects**
Add a random walk prior on `Driver_Effect` indexed by season, allowing the model to track driver development and decline over time. Would require substantially more data per driver to estimate reliably.

**Circuit effects**
Add a `Circuit_Effect` term to account for track-specific variance in position changes. Particularly relevant for Monaco (low overtaking) vs. Bahrain (high overtaking).

---

## License

MIT License. Data sourced from the official F1 timing feed via FastF1.
