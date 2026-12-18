# ------------------
# Recipes for calibration scans (2027 file convention: calibrations are plain NNNN.nc scans)
# ------------------

import numpy as np
import xarray as xr

# Fit model written by Simple View MOKE into the fit_model attribute of a diode calibration
WEIGHTED_LINEAR_FIT = "voltage = m * waveplate_angle + b, weighted linear least squares with 1/error^2"


def process_passthrough(scan_type: str, data: xr.Dataset, **spice) -> xr.Dataset:
    """Field and fluence calibrations need no reduction: return the data with its attributes."""
    return data


def process_diode_calibration(scan_type: str, data: xr.Dataset, **spice) -> xr.Dataset:
    """Re-fit a diode calibration (one detector series) with the model named in its fit_model attribute."""
    fit_model = data.attrs.get("fit_model")
    if fit_model != WEIGHTED_LINEAR_FIT:
        raise ValueError(f"Unknown diode calibration fit model: {fit_model!r}")
    fit = linear_fit_weighted(data.waveplate_angle.values, data.voltage.values, data.voltage_error.values)
    return data.assign_attrs({f"fit_{key}": value for key, value in fit.items()})


def linear_fit_weighted(x, y, sigma) -> dict:
    """
    Weighted linear least-squares fit y = m * x + b with weights 1 / sigma², the same closed form as
    Simple View MOKE (functions.linear_fit_weighted), so a re-fit reproduces the stored fit_* attributes.
    Non-positive sigma entries are replaced by the smallest positive one (or 1 if there is none).

    Returns
    -------
    dict
        m, b, m_err, b_err, r_squared, chi2_red (NaN for fewer than 3 points), n
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    n = x.size
    if n < 2 or np.ptp(x) == 0:
        raise ValueError("At least 2 points with different x values are needed for a linear fit")
    positive = sigma[sigma > 0]
    sigma = np.where(sigma > 0, sigma, positive.min() if positive.size else 1.0)

    w = 1.0 / sigma**2
    s, sx, sy = w.sum(), (w * x).sum(), (w * y).sum()
    sxx, sxy = (w * x * x).sum(), (w * x * y).sum()
    delta = s * sxx - sx**2
    m = (s * sxy - sx * sy) / delta
    b = (sxx * sy - sx * sxy) / delta
    residuals = y - (m * x + b)
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {
        "m": float(m),
        "b": float(b),
        "m_err": float(np.sqrt(s / delta)),
        "b_err": float(np.sqrt(sxx / delta)),
        "r_squared": float(1 - (residuals**2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
        "chi2_red": float((w * residuals**2).sum() / (n - 2)) if n > 2 else float("nan"),
        "n": int(n),
    }
