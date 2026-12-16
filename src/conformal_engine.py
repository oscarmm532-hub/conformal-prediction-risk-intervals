import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

FEATURE_COLS = ["leverage_x", "liquidity_idx", "macro_stress", "sector_beta"]


def compute_winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
  """Calcula el Winkler Interval Score (penaliza tanto ancho excesivo como fallos de cobertura)."""
  width = upper - lower
  below_penalty = (2.0 / alpha) * np.maximum(0.0, lower - y_true)
  above_penalty = (2.0 / alpha) * np.maximum(0.0, y_true - upper)
  return float(np.mean(width + below_penalty + above_penalty))


def run_conformal_prediction_benchmark(
    df: pd.DataFrame,
    alpha: float = 0.10,
    seed: int = 42,
) -> dict:
  """Compara Regresión Cuantílica sin calibrar, Split Conformal (SCP) y CQR (Romano et al.)."""
  n_total = len(df)
  n_train = int(n_total * 0.48)
  n_cal = int(n_total * 0.24)

  train_df = df.iloc[:n_train].copy()
  cal_df = df.iloc[n_train : n_train + n_cal].copy()
  test_df = df.iloc[n_train + n_cal :].copy()

  X_train = train_df[FEATURE_COLS].to_numpy()
  y_train = train_df["y_target"].to_numpy()
  X_cal = cal_df[FEATURE_COLS].to_numpy()
  y_cal = cal_df["y_target"].to_numpy()
  X_test = test_df[FEATURE_COLS].to_numpy()
  y_test = test_df["y_target"].to_numpy()

  q_low_level = alpha / 2.0
  q_high_level = 1.0 - (alpha / 2.0)

  # 1. Modelos base entrenados únicamente en Proper Training Set
  mean_model = GradientBoostingRegressor(
      loss="squared_error", n_estimators=160, max_depth=4, learning_rate=0.06, random_state=seed
  )
  q_low_model = GradientBoostingRegressor(
      loss="quantile",
      alpha=q_low_level,
      n_estimators=180,
      max_depth=4,
      learning_rate=0.06,
      random_state=seed,
  )
  q_high_model = GradientBoostingRegressor(
      loss="quantile",
      alpha=q_high_level,
      n_estimators=180,
      max_depth=4,
      learning_rate=0.06,
      random_state=seed,
  )

  mean_model.fit(X_train, y_train)
  q_low_model.fit(X_train, y_train)
  q_high_model.fit(X_train, y_train)

  # Factor cuantil conformal de muestra finita: ceil((n_cal + 1) * (1 - alpha)) / n_cal
  n_c = len(y_cal)
  finite_sample_q_level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)

  # 2. Split Conformal Prediction (SCP) - ancho homocedástico constante
  cal_abs_res = np.abs(y_cal - mean_model.predict(X_cal))
  q_hat_scp = float(np.quantile(cal_abs_res, finite_sample_q_level, method="higher"))

  test_mean_pred = mean_model.predict(X_test)
  scp_lower = test_mean_pred - q_hat_scp
  scp_upper = test_mean_pred + q_hat_scp

  # 3. Uncalibrated Quantile Regression (QR) - sin corrección conformal
  uncal_lower = q_low_model.predict(X_test)
  uncal_upper = q_high_model.predict(X_test)
  # Garantizar ordenamiento válido lower <= upper
  uncal_low_clean = np.minimum(uncal_lower, uncal_upper)
  uncal_high_clean = np.maximum(uncal_lower, uncal_upper)

  # 4. Conformalized Quantile Regression (CQR) - adaptativo con garantía de muestra finita
  cal_q_low = q_low_model.predict(X_cal)
  cal_q_high = q_high_model.predict(X_cal)
  cqr_scores = np.maximum(cal_q_low - y_cal, y_cal - cal_q_high)
  q_hat_cqr = float(np.quantile(cqr_scores, finite_sample_q_level, method="higher"))

  cqr_lower = uncal_low_clean - q_hat_cqr
  cqr_upper = uncal_high_clean + q_hat_cqr

  # Evaluación en conjunto Test out-of-sample
  eval_df = test_df.copy()
  eval_df["uncal_lower"] = uncal_low_clean
  eval_df["uncal_upper"] = uncal_high_clean
  eval_df["uncal_covered"] = (
      (y_test >= uncal_low_clean) & (y_test <= uncal_high_clean)
  ).astype(int)
  eval_df["uncal_width"] = uncal_high_clean - uncal_low_clean

  eval_df["scp_lower"] = scp_lower
  eval_df["scp_upper"] = scp_upper
  eval_df["scp_covered"] = ((y_test >= scp_lower) & (y_test <= scp_upper)).astype(int)
  eval_df["scp_width"] = scp_upper - scp_lower

  eval_df["cqr_lower"] = cqr_lower
  eval_df["cqr_upper"] = cqr_upper
  eval_df["cqr_covered"] = ((y_test >= cqr_lower) & (y_test <= cqr_upper)).astype(int)
  eval_df["cqr_width"] = cqr_upper - cqr_lower

  summary_rows = [
      {
          "method": "Uncalibrated Quantile Reg.",
          "target_coverage_pct": (1.0 - alpha) * 100.0,
          "empirical_coverage_pct": eval_df["uncal_covered"].mean() * 100.0,
          "mean_interval_width": eval_df["uncal_width"].mean(),
          "winkler_score": compute_winkler_score(
              y_test, uncal_low_clean, uncal_high_clean, alpha
          ),
      },
      {
          "method": "Split Conformal (SCP)",
          "target_coverage_pct": (1.0 - alpha) * 100.0,
          "empirical_coverage_pct": eval_df["scp_covered"].mean() * 100.0,
          "mean_interval_width": eval_df["scp_width"].mean(),
          "winkler_score": compute_winkler_score(y_test, scp_lower, scp_upper, alpha),
      },
      {
          "method": "Conformalized Quantile Reg. (CQR)",
          "target_coverage_pct": (1.0 - alpha) * 100.0,
          "empirical_coverage_pct": eval_df["cqr_covered"].mean() * 100.0,
          "mean_interval_width": eval_df["cqr_width"].mean(),
          "winkler_score": compute_winkler_score(y_test, cqr_lower, cqr_upper, alpha),
      },
  ]

  return {
      "target_coverage_pct": round((1.0 - alpha) * 100.0, 1),
      "q_hat_scp": round(q_hat_scp, 3),
      "q_hat_cqr": round(q_hat_cqr, 3),
      "cqr_scores": cqr_scores,
      "summary_df": pd.DataFrame(summary_rows),
      "eval_df": eval_df,
  }
