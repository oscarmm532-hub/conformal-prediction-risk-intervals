import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from conformal_engine import run_conformal_prediction_benchmark
from heteroscedastic_data import generate_heteroscedastic_risk_dataset

st.set_page_config(
    page_title="Conformal Prediction Risk Intervals (CQR)", page_icon="🛡️", layout="wide"
)

st.title("🛡️ Distribution-Free Conformal Prediction & Adaptive Risk Intervals (CQR)")
st.markdown(
    "Uncertainty quantification engine built with **Python**, **Scikit-Learn (Pinball Quantile"
    " Gradient Boosting)**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** comparing"
    " **Conformalized Quantile Regression (CQR)**, **Split Conformal Prediction (SCP)**, and"
    " uncalibrated quantile bands under heteroscedastic tail risk."
)

with st.sidebar:
  st.header("Conformal Calibration Controls")
  target_cov = st.slider("Target Coverage Level (1 - α %)", 80, 98, 90, 2)
  alpha = 1.0 - (target_cov / 100.0)
  hetero = st.slider("Heteroscedasticity Intensity", 0.5, 3.0, 1.8, 0.1)
  shift_mult = st.slider("Out-of-Sample Volatility Shift (×)", 0.8, 1.6, 1.0, 0.05)
  n_samples = st.selectbox("Total Sample Size (Train / Cal / Test)", [2800, 3600, 4800], index=1)

df_data = generate_heteroscedastic_risk_dataset(
    n_samples=n_samples,
    heteroscedasticity=hetero,
    tail_shift_multiplier=shift_mult,
    seed=42,
)
res = run_conformal_prediction_benchmark(df_data, alpha=alpha, seed=42)
sum_df = res["summary_df"]
eval_df = res["eval_df"]

uncal_cov = float(sum_df.loc[0, "empirical_coverage_pct"])
scp_cov = float(sum_df.loc[1, "empirical_coverage_pct"])
cqr_cov = float(sum_df.loc[2, "empirical_coverage_pct"])
cqr_width = float(sum_df.loc[2, "mean_interval_width"])
scp_width = float(sum_df.loc[1, "mean_interval_width"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Target Finite-Sample Coverage", f"{target_cov:.1f}%")
m2.metric(
    "CQR Empirical Coverage",
    f"{cqr_cov:.2f}%",
    delta=f"{cqr_cov - target_cov:+.2f}% vs Target",
)
m3.metric(
    "Uncalibrated QR Coverage",
    f"{uncal_cov:.2f}%",
    delta=f"{uncal_cov - target_cov:+.2f}% Undercoverage",
    delta_color="inverse",
)
m4.metric(
    "CQR vs. SCP Mean Width",
    f"{cqr_width:.2f}",
    delta=f"{((cqr_width / scp_width) - 1.0)*100:+.1f}% Narrower Bands",
    delta_color="inverse",
)

col_band, col_reg = st.columns([1.2, 1.0])

with col_band:
  st.subheader("1. Adaptive CQR Bands vs. Constant-Width Split Conformal")
  sorted_eval = eval_df.sort_values("leverage_x").iloc[::3]  # Submuestreo limpio para visualizar

  fig1, ax1 = plt.subplots(figsize=(6.8, 4.3), dpi=150)
  ax1.scatter(
      sorted_eval["leverage_x"],
      sorted_eval["y_target"],
      color="#1e293b",
      alpha=0.45,
      s=14,
      label="Observed Test Risk Exposure (Y)",
  )
  ax1.fill_between(
      sorted_eval["leverage_x"],
      sorted_eval["cqr_lower"],
      sorted_eval["cqr_upper"],
      color="#10b981",
      alpha=0.28,
      label=f"CQR Adaptive Interval ({cqr_cov:.1f}% Cov)",
  )
  ax1.plot(
      sorted_eval["leverage_x"],
      sorted_eval["scp_upper"],
      color="#2563eb",
      linestyle="--",
      linewidth=1.5,
      label=f"Split Conformal Fixed Bounds ({scp_cov:.1f}% Cov)",
  )
  ax1.plot(
      sorted_eval["leverage_x"],
      sorted_eval["scp_lower"],
      color="#2563eb",
      linestyle="--",
      linewidth=1.5,
  )
  ax1.set_xlabel("Leverage / Risk Factor (X₀)")
  ax1.set_ylabel("Target Loss / Exposure (Y)")
  ax1.set_title(
      "Heteroscedastic Uncertainty Adaptation Across Risk Regimes",
      fontsize=10.5,
      fontweight="bold",
  )
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(fontsize=8.0, loc="upper left")
  plt.tight_layout()
  st.pyplot(fig1)

with col_reg:
  st.subheader("2. Conditional Coverage by Volatility Regime")
  reg_order = ["Low-Risk Calm", "Moderate Volatility", "High-Leverage Tail"]
  reg_grp = (
      eval_df.groupby("regime")[["uncal_covered", "scp_covered", "cqr_covered"]]
      .mean()
      .reindex(reg_order)
      * 100.0
  )

  fig2, ax2 = plt.subplots(figsize=(6.0, 4.3), dpi=150)
  x_pos = np.arange(len(reg_order))
  w = 0.26
  ax2.bar(
      x_pos - w,
      reg_grp["uncal_covered"],
      width=w,
      color="#ef4444",
      label="Uncalibrated QR",
  )
  ax2.bar(
      x_pos,
      reg_grp["scp_covered"],
      width=w,
      color="#2563eb",
      label="Split Conformal (SCP)",
  )
  ax2.bar(
      x_pos + w,
      reg_grp["cqr_covered"],
      width=w,
      color="#10b981",
      label="Conformalized QR (CQR)",
  )
  ax2.axhline(
      target_cov,
      color="#111827",
      linestyle="--",
      linewidth=1.7,
      label=f"Target Coverage ({target_cov}%)",
  )
  ax2.set_xticks(x_pos)
  ax2.set_xticklabels(["Low-Risk", "Moderate", "High-Leverage"], fontsize=9)
  ax2.set_ylabel("Empirical Coverage (%)")
  ax2.set_ylim(45, 105)
  ax2.set_title("Regime-Conditional Coverage Stability", fontsize=10.5, fontweight="bold")
  ax2.grid(axis="y", linestyle="--", alpha=0.35)
  ax2.legend(fontsize=8.0, loc="lower left")
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

col_hist, col_tbl = st.columns([1.0, 1.2])

with col_hist:
  st.subheader("3. CQR Calibration Conformity Scores Distribution")
  fig3, ax3 = plt.subplots(figsize=(6.0, 3.6), dpi=150)
  ax3.hist(res["cqr_scores"], bins=30, color="#7c3aed", alpha=0.75, edgecolor="#111827")
  ax3.axvline(
      res["q_hat_cqr"],
      color="#dc2626",
      linestyle="--",
      linewidth=2.0,
      label=f"Conformal Correction q̂_CQR = {res['q_hat_cqr']:+.2f}",
  )
  ax3.set_xlabel("Non-Conformity Score E_i = max(q̂_low - Y_i, Y_i - q̂_high)")
  ax3.set_ylabel("Calibration Set Frequency")
  ax3.set_title("Finite-Sample Conformal Quantile Threshold", fontsize=10.3, fontweight="bold")
  ax3.grid(True, linestyle="--", alpha=0.35)
  ax3.legend(fontsize=8.5)
  plt.tight_layout()
  st.pyplot(fig3)

with col_tbl:
  st.subheader("4. Out-of-Sample Coverage, Width & Winkler Score Benchmark")
  st.dataframe(sum_df.round(3), use_container_width=True, hide_index=True)
