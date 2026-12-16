# Distribution-Free Conformal Prediction & Adaptive Risk Intervals (CQR)

An uncertainty quantification and risk modeling engine built with **Python**, **Scikit-Learn (Pinball Quantile Gradient Boosting)**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** that provides finite-sample coverage guarantees under severe heteroscedasticity and heavy-tailed risk regimes by comparing **Conformalized Quantile Regression (CQR)**, **Split Conformal Prediction (SCP)**, and uncalibrated quantile bands.

🚀 **Live Demo:** [Try the Conformal Prediction Risk Intervals App Here](https://oscar-conformal-risk.streamlit.app/)

## Modular Conformal Calibration & Risk Architecture
```mermaid
flowchart LR
    A["Heteroscedastic Risk Data<br/>Train • Calibration • Test Split"] --> B["Pinball Quantile Boosters<br/>Lower q̂_(α/2) & Upper q̂_(1-α/2)"]
    B --> C["Bidirectional Conformity Scores<br/>Eᵢ = max(q̂_low - Yᵢ, Yᵢ - q̂_high)"]
    C --> D["Finite-Sample Quantile q̂_CQR<br/>⌈(n + 1)(1 - α)⌉ / n Correction"]
    D --> E["Adaptive Risk Intervals<br/>Regime Coverage & Winkler Score"]
```

## Project Structure
* `src/heteroscedastic_data.py` — Generates synthetic heavy-tailed risk exposure datasets with state-dependent variance explosions across `Low-Risk Calm`, `Moderate Volatility`, and `High-Leverage Tail` regimes alongside configurable out-of-sample distribution shifts.
* `src/conformal_engine.py` — Trains gradient boosted point and pinball-loss quantile estimators on proper training splits, computes finite-sample conformal thresholds (`q̂_SCP` and `q̂_CQR`), benchmarks marginal and conditional coverage, interval width efficiency, and the **Winkler Interval Score**.
* `app.py` — Interactive Streamlit risk console with sliders for target confidence level ($1 - \alpha$), heteroscedasticity intensity, and out-of-sample volatility shift, rendering adaptive vs. constant-width intervals, regime-conditional coverage bars, conformity score histograms, and benchmark tables.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Distribution-Free Finite-Sample Guarantees:** Achieves exact marginal coverage $1 - \alpha$ without Gaussian or homoscedastic error assumptions via exchangeability-based quantile calibration.
* **Adaptive Interval Widths via CQR:** Widens prediction bands dynamically in high-leverage tail regimes while remaining tighter than constant-width Split Conformal Prediction in low-volatility regions, minimizing the composite **Winkler Score**.
* **Stress-Testing Under Distribution Shift:** Evaluates coverage degradation and conformal resilience when out-of-sample volatility scales beyond calibration conditions.

<img width="935" height="370" alt="image" src="https://github.com/user-attachments/assets/27a982f8-31ac-417a-9161-991978b17ec9" />
