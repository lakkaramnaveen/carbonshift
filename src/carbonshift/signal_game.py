"""Which signal will facilities choose? Accounting decides whether the herd returns (F43).

F41 showed that a coarse public code with random tie-breaks tames an uncapped fleet. It
is not self-enforcing by itself: when the fleet follows the 2-bit code, one facility
that switches to the precise signal lowers its own cost. This module asks what happens
when every facility chooses its signal from a published menu (precise, b-bit codes, a
'curtailed now' flag), and shows that the answer is set by how a facility is charged.

Population game. A share w_k of a fleet of mean load P follows menu item k, whose
mean-field profile is X_k (per unit; F41). The fleet draws L = P * sum_k w_k X_k.

* Consequential (marginal) accounting: a facility is charged the marginal emissions of
  its load, p_t = m_t * 1[L_t > C_t] (curtailed energy free, F24). Strategy k costs
  c_k(w) = (1/T) sum_t p_t X_{k,t}. This is a potential game (Monderer & Shapley 1996;
  Sandholm 2001): with Phi(w) = (1/P) sum_t m_t max(0, L_t - C_t), the fleet's own
  emissions, dPhi/dw_k = sum_t m_t 1[L_t > C_t] X_{k,t} = T c_k(w). Phi is convex in w,
  so every Nash equilibrium of the population game is a global minimiser of fleet
  emissions over mixtures of the menu, computable as one linear programme
  (``menu_equilibrium``).
* Location-based (average) accounting: a facility is charged the exogenous average
  signal a_t, so c_k = (1/T) sum_t a_t X_{k,t} does not depend on w. The precise
  signal minimises it over every feasible schedule, so it is (weakly) dominant and the
  unique strict equilibrium is the herd.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def fleet_cost(w: np.ndarray, X: np.ndarray, P: float, C: np.ndarray, m: np.ndarray) -> float:
    """Fleet emissions (t) when shares w of a fleet of mean load P (MW) follow profiles X (k x T, per unit)."""
    L = P * (np.asarray(w) @ X)
    return float((m * np.maximum(0.0, L - C)).sum() / 1000.0)


def marginal_costs(w: np.ndarray, X: np.ndarray, P: float, C: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per-strategy cost (g per kWh of mean load) under marginal accounting, p_t = m_t 1[L_t > C_t]."""
    L = P * (np.asarray(w) @ X)
    p = m * (L > C)
    return (X * p).mean(axis=1)


def menu_equilibrium(X: np.ndarray, P: float, C: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, float]:
    """Equilibrium of the marginal-accounting game = emission-minimising mixture (LP).

    min sum_t m_t u_t  s.t.  u_t >= P (X^T w)_t - C_t,  u >= 0,  sum w = 1,  w >= 0.
    Returns (w, fleet emissions in t).
    """
    X = np.asarray(X, dtype=float)
    k, T = X.shape
    A = sparse.hstack([sparse.csr_matrix(P * X.T), -sparse.identity(T, format="csr")], format="csr")
    res = linprog(np.concatenate([np.zeros(k), m]), A_ub=A, b_ub=C,
                  A_eq=np.concatenate([np.ones(k), np.zeros(T)])[None, :], b_eq=[1.0],
                  bounds=[(0, None)] * (k + T), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    w = np.clip(res.x[:k], 0, None)
    w /= w.sum()
    return w, fleet_cost(w, X, P, C, m)


def exploitability(w: np.ndarray, X: np.ndarray, P: float, C: np.ndarray, m: np.ndarray) -> float:
    """Largest gain (g/kWh of mean load) one facility gets by switching to the cheapest menu item."""
    c = marginal_costs(w, X, P, C, m)
    return float(np.asarray(w) @ c - c.min())


def replicator(X: np.ndarray, P: float, C: np.ndarray, m: np.ndarray, w0: np.ndarray | None = None,
               iters: int = 3000, eta: float = 0.5) -> np.ndarray:
    """Time-averaged exponential-weights (replicator) dynamics on the marginal-accounting game."""
    k = X.shape[0]
    w = np.ones(k) / k if w0 is None else np.asarray(w0, dtype=float) / np.sum(w0)
    avg = np.zeros(k)
    scale = float(np.max(m))
    for t in range(iters):
        c = marginal_costs(w, X, P, C, m)
        w = w * np.exp(-eta * (c - w @ c) / scale * 10 / np.sqrt(t + 1))
        w /= w.sum()
        avg += w
    return avg / iters
