import numpy as np
import pandas as pd


def generate_heteroscedastic_risk_dataset(
    n_samples: int = 3600,
    heteroscedasticity: float = 1.8,
    tail_shift_multiplier: float = 1.0,
    seed: int = 42,
) -> pd.DataFrame:
  """Genera datos de exposición al riesgo con heterocedasticidad no lineal y cambio de régimen."""
  rng = np.random.default_rng(seed)

  # Factor principal de apalancamiento/volatilidad X0 en [0, 10] + covariables auxiliares
  leverage_x = rng.uniform(0.5, 10.0, size=n_samples)
  liquidity_idx = rng.normal(0.0, 1.0, size=n_samples)
  macro_stress = rng.beta(2.0, 3.0, size=n_samples)
  sector_beta = rng.uniform(0.6, 1.6, size=n_samples)

  # Tendencia media no lineal mu(X)
  true_mean = (
      12.0
      + 2.4 * leverage_x
      + 5.5 * np.sin(0.65 * leverage_x)
      + 3.8 * macro_stress * sector_beta
      - 1.6 * liquidity_idx
  )

  # Desviación estándar local dependiente del estado sigma(X) (severa heterocedasticidad)
  # Zonas de calma (leverage bajo) vs. explosión de varianza en colas y picos armónicos
  local_sigma = (
      1.2
      + heteroscedasticity * (0.38 * (leverage_x ** 1.35) + 2.8 * (np.sin(0.75 * leverage_x) ** 2))
      + 1.9 * macro_stress
  )

  # Ruido de colas pesadas (Student-t df=4 escalada) para probar cobertura en eventos extremos
  t_noise = rng.standard_t(df=4.0, size=n_samples) / np.sqrt(2.0)

  # Aplica multiplicador de desplazamiento de distribución en el tercio final (test out-of-sample)
  shift_vec = np.ones(n_samples)
  test_start = int(n_samples * 0.72)
  shift_vec[test_start:] = tail_shift_multiplier

  y_target = true_mean + (local_sigma * shift_vec) * t_noise

  regime = np.where(
      leverage_x >= 7.0,
      "High-Leverage Tail",
      np.where(leverage_x >= 3.5, "Moderate Volatility", "Low-Risk Calm"),
  )

  return pd.DataFrame({
      "leverage_x": leverage_x,
      "liquidity_idx": liquidity_idx,
      "macro_stress": macro_stress,
      "sector_beta": sector_beta,
      "regime": regime,
      "true_mean": true_mean,
      "local_sigma": local_sigma * shift_vec,
      "y_target": y_target,
  })
