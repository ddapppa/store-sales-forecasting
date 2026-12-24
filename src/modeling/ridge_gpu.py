"""
Regresi Ridge yang dihitung di GPU lewat CuPy, atau di prosesor lewat NumPy.

Rumusnya sama dengan sklearn.linear_model.Ridge. Data diringkas per potongan menjadi
matriks kecil (fitur x fitur), sehingga memori GPU yang dipakai tetap sedikit.
"""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin

try:
    import cupy
except ImportError:  # CuPy opsional, lihat requirements-gpu.txt
    cupy = None

CHUNK_ROWS = 200_000


class ChunkedRidge(RegressorMixin, BaseEstimator):
    """alpha: makin besar, makin kuat koefisien ditahan mendekati nol."""

    def __init__(self, alpha: float = 1.0, use_gpu: bool = False):
        self.alpha = alpha
        self.use_gpu = use_gpu

    def fit(self, x, y, sample_weight=None):
        xp = cupy if self.use_gpu and cupy is not None else np
        n_rows, n_features = x.shape
        gram = xp.zeros((n_features, n_features), dtype=xp.float64)
        cross = xp.zeros(n_features, dtype=xp.float64)
        x_sum = xp.zeros(n_features, dtype=xp.float64)
        y = np.asarray(y, dtype=np.float64)
        weight = np.ones(n_rows) if sample_weight is None else np.asarray(sample_weight, np.float64)
        total = float(weight.sum())
        if sparse.issparse(x):
            x = x.tocsr()
        for begin in range(0, n_rows, CHUNK_ROWS):
            part = x[begin : begin + CHUNK_ROWS]
            part = part.toarray() if sparse.issparse(part) else np.asarray(part)
            part = xp.asarray(part, dtype=xp.float64)
            target = xp.asarray(y[begin : begin + CHUNK_ROWS])
            weighted = part * xp.asarray(weight[begin : begin + CHUNK_ROWS])[:, None]
            gram += weighted.T @ part
            cross += weighted.T @ target
            x_sum += weighted.sum(axis=0)
        # Pusatkan data, supaya titik potong (intercept) tidak ikut ditahan.
        x_mean, y_mean = x_sum / total, float(y @ weight / total)
        gram -= total * xp.outer(x_mean, x_mean)
        cross -= total * x_mean * y_mean
        gram[xp.arange(n_features), xp.arange(n_features)] += self.alpha
        coefficients = xp.linalg.solve(gram, cross)
        intercept = y_mean - float(x_mean @ coefficients)
        self.coef_ = coefficients if xp is np else cupy.asnumpy(coefficients)
        self.intercept_ = intercept
        return self

    def predict(self, x):
        return np.asarray(x @ self.coef_).ravel() + self.intercept_
