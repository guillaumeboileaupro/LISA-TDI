# SPDX-License-Identifier: GPL-3.0-only
"""Detectability of a known transient, and its effect if the model ignores it.

Everything acts on the real Fourier coordinates of a finite observation and
their exact covariance C. With h the coordinates of the transient and data
x = h + noise, a zero-mean Gaussian likelihood that ignores h is biased. The
biases are the averages over noise, to lowest order in h.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True,eq=False)
class NoiseLevelBias:
    """Shift and standard deviation of each noise parameter, in its own unit."""
    shift: np.ndarray
    sigma: np.ndarray

    @property
    def ratio(self):
        return self.shift/self.sigma


class WhitenedCovariance:
    """Cholesky factor of a covariance, after scaling to unit diagonal."""

    def __init__(self,covariance):
        c = self._symmetric(covariance)
        d = np.diag(c)
        if not np.all(d > 0.):
            raise ValueError("positive variances required")
        self._scale = 1/np.sqrt(d)
        try:
            factor = np.linalg.cholesky(c*self._scale[:,None]*self._scale)
        except np.linalg.LinAlgError as e:
            raise ValueError("positive definite covariance required") from e
        self._inverse = np.linalg.solve(factor,np.eye(len(c)))

    @staticmethod
    def _symmetric(matrix):
        c = np.asarray(matrix)
        if c.ndim != 2 or c.shape[0] != c.shape[1] or not len(c) or c.dtype.kind != "f" or not np.isfinite(c).all():
            raise ValueError("finite real square matrix required")
        d = np.sqrt(abs(np.diag(c)))
        if np.any(abs(c-c.T) > 1e-9*d[:,None]*d):
            raise ValueError("symmetric matrix required")
        return (c+c.T)/2

    def whiten(self,coordinates):
        h = np.asarray(coordinates)
        if h.shape != self._scale.shape or h.dtype.kind != "f" or not np.isfinite(h).all():
            raise ValueError("one finite real coordinate per covariance row required")
        return self._inverse@(self._scale*h)

    def snr(self,transient):
        """Matched-filter signal-to-noise ratio sqrt(h C^-1 h).

        It also bounds the bias of any single amplitude fitted in the same
        data with the other parameters fixed, in units of its sigma.
        """
        return float(np.linalg.norm(self.whiten(transient)))

    def amplitude_bias(self,transient,template):
        """Bias over sigma of the amplitude of a template fitted alone."""
        u,v = self.whiten(transient),self.whiten(template)
        norm = np.linalg.norm(v)
        if norm == 0.:
            raise ValueError("nonzero template required")
        return float(u@v/norm)

    def noise_level_bias(self,transient,derivatives):
        """Joint bias of noise parameters, given the derivatives dC/dtheta.

        The transient adds h h^T to the average of x x^T. Fisher matrix
        F_ij = tr(C^-1 C_i C^-1 C_j)/2, shift F^-1 [h C^-1 C_i C^-1 h]/2.
        """
        u = self.whiten(transient)
        w = []
        for derivative in derivatives:
            c = self._symmetric(derivative)
            if len(c) != len(u):
                raise ValueError("derivatives must match the covariance")
            w.append(self._inverse@(c*self._scale[:,None]*self._scale)@self._inverse.T)
        if not w:
            raise ValueError("at least one noise parameter required")
        fisher = np.array([[np.sum(a*b)/2 for b in w] for a in w])
        d = 1/np.sqrt(np.diag(fisher)) if np.all(np.diag(fisher) > 0.) else None
        if d is None or np.linalg.cond(fisher*d[:,None]*d) > 1e10:
            raise ValueError("noise parameters are not separately measurable")
        inverse = np.linalg.inv(fisher*d[:,None]*d)*d[:,None]*d
        return NoiseLevelBias(inverse@np.array([u@a@u/2 for a in w]),np.sqrt(np.diag(inverse)))
