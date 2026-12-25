"""
Regresi Ridge yang dihitung di GPU lewat CuPy, atau di prosesor lewat NumPy.

Rumusnya sama dengan sklearn.linear_model.Ridge. Data diringkas per potongan menjadi
matriks kecil (fitur x fitur), sehingga memori GPU yang dipakai tetap sedikit dan nilai
alpha lain bisa dicoba tanpa membaca ulang datanya.
"""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin

try:
    import cupy
except ImportError:  # CuPy opsional, lihat requirements-gpu.txt
    cupy = None

CHUNK_ROWS = 50_000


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
        self.summary_ = [part if xp is np else cupy.asnumpy(part) for part in (gram, cross, x_mean)]
        self.y_mean_ = y_mean
        return self.refit(self.alpha)

    def refit(self, alpha: float):
        """Hitung ulang koefisien untuk alpha lain dari ringkasan data yang sudah ada."""
        gram, cross, x_mean = self.summary_
        self.alpha = alpha
        self.coef_ = np.linalg.solve(gram + alpha * np.eye(len(gram)), cross)
        self.intercept_ = self.y_mean_ - float(x_mean @ self.coef_)
        return self

    def predict(self, x):
        return np.asarray(x @ self.coef_).ravel() + self.intercept_
