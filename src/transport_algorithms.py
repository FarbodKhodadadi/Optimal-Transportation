
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable

import numpy as np
from scipy.linalg import lu_factor, lu_solve


@dataclass
class TransportResult:
    x: np.ndarray
    objective: float
    basis: list[int]
    iterations: int
    elapsed: float
    dual: np.ndarray | None
    reduced_costs: np.ndarray | None
    trace: list[dict]
    status: str


def build_reduced_lp(cost, supply, demand):
    """Build A,b,c after deleting the last retailer equation."""
    C = np.asarray(cost, dtype=float)
    s = np.asarray(supply, dtype=float)
    d = np.asarray(demand, dtype=float)
    if C.ndim != 2 or C.shape != (len(s), len(d)):
        raise ValueError("cost must have shape (len(supply), len(demand))")
    if np.any(s < -1e-12) or np.any(d < -1e-12):
        raise ValueError("supplies and demands must be nonnegative")
    if not np.isclose(s.sum(), d.sum(), atol=1e-9, rtol=1e-9):
        raise ValueError("transportation problem must be balanced")
    m, n = C.shape
    A = np.zeros((m + n - 1, m * n), dtype=float)
    for i in range(m):
        for j in range(n):
            k = i * n + j
            A[i, k] = 1.0
            if j < n - 1:
                A[m + j, k] = 1.0
    b = np.r_[s, d[:-1]]
    return A, b, C.ravel(), C


def build_full_matrix(cost):
    """Return the full (m+n)-row equality matrix for residual reporting."""
    C = np.asarray(cost, dtype=float)
    m, n = C.shape
    A = np.zeros((m + n, m * n), dtype=float)
    for i in range(m):
        for j in range(n):
            k = i * n + j
            A[i, k] = 1.0
            A[m + j, k] = 1.0
    return A


def _complete_basis(x, cost=None, preferred='index'):
    """Extend positive-flow edges to a spanning-tree basis using zero edges."""
    X = np.asarray(x, dtype=float)
    m, n = X.shape
    parent = list(range(m + n))
    rank = [0] * (m + n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        return True

    basis = []
    for i, j in zip(*np.where(X > 1e-10)):
        k = int(i * n + j)
        if not union(int(i), int(m + j)):
            raise ValueError("positive-flow edges contain a cycle; plan is not a basic flow")
        basis.append(k)

    basis_set = set(basis)
    candidates = [k for k in range(m * n) if k not in basis_set]
    if preferred == 'cost' and cost is not None:
        flat_cost = np.asarray(cost, dtype=float).ravel()
        candidates.sort(key=lambda k: (flat_cost[k], k))
    else:
        candidates.sort()
    for k in candidates:
        i, j = divmod(k, n)
        if union(i, m + j):
            basis.append(k)
            if len(basis) == m + n - 1:
                break
    if len(basis) != m + n - 1:
        raise ValueError("could not complete a spanning-tree basis")
    return basis


def northwest_corner(cost, supply, demand):
    C = np.asarray(cost, dtype=float)
    s = np.asarray(supply, dtype=float).copy()
    d = np.asarray(demand, dtype=float).copy()
    m, n = C.shape
    if not np.isclose(s.sum(), d.sum()):
        raise ValueError("NW corner requires a balanced problem")
    X = np.zeros((m, n), dtype=float)
    i = j = 0
    tol = 1e-12
    while i < m and j < n:
        q = min(s[i], d[j])
        X[i, j] = q
        s[i] -= q
        d[j] -= q
        row_done = s[i] <= tol
        col_done = d[j] <= tol
        if row_done and col_done:
            i += 1
            j += 1
        elif row_done:
            i += 1
        elif col_done:
            j += 1
        else:
            raise RuntimeError("NW corner numerical progress failure")
    basis = _complete_basis(X, C, preferred='index')
    return X, basis


def least_cost_initial(cost, supply, demand):
    C = np.asarray(cost, dtype=float)
    s = np.asarray(supply, dtype=float).copy()
    d = np.asarray(demand, dtype=float).copy()
    m, n = C.shape
    if not np.isclose(s.sum(), d.sum()):
        raise ValueError("least-cost initialization requires a balanced problem")
    X = np.zeros((m, n), dtype=float)
    active_rows = set(range(m))
    active_cols = set(range(n))
    tol = 1e-12
    while active_rows and active_cols:
        candidates = [(C[i, j], i * n + j, i, j)
                      for i in active_rows for j in active_cols]
        _, _, i, j = min(candidates)
        q = min(s[i], d[j])
        X[i, j] += q
        s[i] -= q
        d[j] -= q
        row_done = s[i] <= tol
        col_done = d[j] <= tol
        if row_done:
            active_rows.remove(i)
        if col_done:
            active_cols.remove(j)
    if np.max(np.abs(s)) > 1e-8 or np.max(np.abs(d)) > 1e-8:
        raise RuntimeError("least-cost initialization did not balance all rows/columns")
    basis = _complete_basis(X, C, preferred='cost')
    return X, basis


def _validate_basis(A, b, basis, tol=1e-8):
    M, N = A.shape
    if len(basis) != M or len(set(basis)) != M:
        raise ValueError(f"basis must contain exactly {M} unique variable indices")
    if min(basis) < 0 or max(basis) >= N:
        raise ValueError("basis variable index out of range")
    B = A[:, basis]
    try:
        xB = np.linalg.solve(B, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError("basis matrix is singular") from exc
    if np.min(xB) < -tol:
        raise ValueError("provided basis is not primal feasible")
    return xB


def revised_simplex(cost, supply, demand, initial_basis, *, tol=1e-9,
                    max_iter=100000, time_limit=60.0, store_trace=True):
    """Primal revised simplex with LU solves and Bland's entering/leaving rules."""
    start = perf_counter()
    A, b, c, C = build_reduced_lp(cost, supply, demand)
    basis = [int(k) for k in initial_basis]
    _validate_basis(A, b, basis, tol=1e-7)
    trace = []
    pivots = 0
    status = 'optimal'
    y = r = None
    x = np.zeros_like(c)
    x_current = np.zeros_like(c)
    for it in range(max_iter + 1):
        if perf_counter() - start > time_limit:
            status = 'time_limit'
            break
        B = A[:, basis]
        try:
            lu, piv = lu_factor(B)
            xB = lu_solve((lu, piv), b)
            y = lu_solve((lu, piv), c[basis], trans=1)
        except Exception as exc:
            raise RuntimeError(f"basis solve failed at iteration {it}") from exc
        xB[np.abs(xB) < tol] = 0.0
        if np.min(xB) < -1e-7:
            raise RuntimeError(f"primal feasibility lost: min basic value={np.min(xB)}")
        r = c - A.T @ y
        x_current[:] = 0.0
        x_current[basis] = xB
        basis_set = set(basis)
        nonbasic = [j for j in range(len(c)) if j not in basis_set]
        neg = [j for j in nonbasic if r[j] < -tol]
        obj = float(c[basis] @ xB)
        rec = {
            'iteration': it, 'basis': basis.copy(), 'basic_values': xB.copy(),
            'reduced_costs': r.copy(), 'objective': obj,
            'entering': None, 'leaving': None, 'theta': None
        }
        if store_trace:
            trace.append(rec)
        if not neg:
            break
        if it == max_iter:
            status = 'iteration_limit'
            break
        entering = min(neg)  # Bland: smallest-index improving variable
        dB = -lu_solve((lu, piv), A[:, entering])
        candidates = [(float(xB[k] / (-dB[k])), int(basis[k]), k)
                      for k in range(len(basis)) if dB[k] < -tol]
        if not candidates:
            status = 'unbounded'
            break
        theta_min = min(v[0] for v in candidates)
        tie_tol = tol * max(1.0, abs(theta_min))
        tied = [v for v in candidates if v[0] <= theta_min + tie_tol]
        theta, leaving_var, leaving_pos = min(tied, key=lambda q: q[1])
        rec.update({'entering': entering, 'leaving': leaving_var,
                    'theta': float(theta), 'direction_basic': dB.copy()})
        basis[leaving_pos] = entering
        pivots += 1
    else:
        status = 'iteration_limit'
    x[:] = x_current
    elapsed = perf_counter() - start
    return TransportResult(x.reshape(C.shape), float(c @ x), basis,
                           pivots,
                           elapsed, y.copy() if y is not None else None,
                           r.copy() if r is not None else None, trace, status)


def _tree_potentials(cost, basis, tol=1e-9):
    C = np.asarray(cost, dtype=float)
    m, n = C.shape
    nodes = m + n
    adj = [[] for _ in range(nodes)]
    for k in basis:
        i, j = divmod(int(k), n)
        rnode = m + j
        adj[i].append((rnode, int(k)))
        adj[rnode].append((i, int(k)))
    u = np.full(m, np.nan)
    v = np.full(n, np.nan)
    u[0] = 0.0
    stack = [0]
    seen = {0}
    while stack:
        node = stack.pop()
        for nxt, k in adj[node]:
            if nxt in seen:
                continue
            i, j = divmod(k, n)
            if node < m:  
                v[j] = C[i, j] - u[i]
            else:         
                u[i] = C[i, j] - v[j]
            seen.add(nxt)
            stack.append(nxt)
    if len(seen) != nodes or np.isnan(u).any() or np.isnan(v).any():
        raise ValueError("basis edges do not form a connected spanning tree")
    return u, v


def _tree_path(cost_shape, basis, start_node, end_node):
    m, n = cost_shape
    adj = [[] for _ in range(m + n)]
    for k in basis:
        i, j = divmod(int(k), n)
        a, b = i, m + j
        adj[a].append((b, int(k)))
        adj[b].append((a, int(k)))
    parent = {start_node: (None, None)}
    queue = [start_node]
    for node in queue:
        if node == end_node:
            break
        for nxt, edge in adj[node]:
            if nxt not in parent:
                parent[nxt] = (node, edge)
                queue.append(nxt)
    if end_node not in parent:
        raise ValueError("basis tree path does not exist")
    path = []
    node = end_node
    while node != start_node:
        prev, edge = parent[node]
        path.append(edge)
        node = prev
    path.reverse()
    return path


def modi(cost, supply, demand, initial_plan, initial_basis, *, accelerated=False,
         tol=1e-9, max_iter=100000, time_limit=60.0, store_trace=True):
    """Graph-based MODI. accelerated=True uses Bland-compatible early-stop pricing."""
    start = perf_counter()
    C = np.asarray(cost, dtype=float)
    s = np.asarray(supply, dtype=float)
    d = np.asarray(demand, dtype=float)
    m, n = C.shape
    X = np.asarray(initial_plan, dtype=float).copy()
    basis = [int(k) for k in initial_basis]
    A, b, c, _ = build_reduced_lp(C, s, d)
    _validate_basis(A, b, basis, tol=1e-7)
    if X.shape != (m, n) or np.min(X) < -1e-8:
        raise ValueError("initial plan has invalid shape or negative entries")
    if not (np.allclose(X.sum(axis=1), s) and np.allclose(X.sum(axis=0), d)):
        raise ValueError("initial plan is not feasible")
    X[np.abs(X) < tol] = 0.0
    trace = []
    pivots = 0
    status = 'optimal'
    u = v = reduced = None
    for it in range(max_iter + 1):
        if perf_counter() - start > time_limit:
            status = 'time_limit'
            break
        u, v = _tree_potentials(C, basis)
        basis_set = set(basis)
        reduced = C - u[:, None] - v[None, :]
        flat_r = reduced.ravel()
        entering = None
        if accelerated:
            for k in range(m * n):
                if k not in basis_set and flat_r[k] < -tol:
                    entering = k
                    break
        else:
            neg = [k for k in range(m * n)
                   if k not in basis_set and flat_r[k] < -tol]
            if neg:
                entering = min(neg)  
        obj = float(np.sum(C * X))
        rec = {'iteration': it, 'basis': basis.copy(),
               'objective': obj, 'u': u.copy(), 'v': v.copy(),
               'reduced_costs': reduced.copy(), 'entering': entering,
               'leaving': None, 'theta': None}
        if store_trace:
            trace.append(rec)
        if entering is None:
            break
        if it == max_iter:
            status = 'iteration_limit'
            break
        i, j = divmod(entering, n)
        path = _tree_path((m, n), basis, i, m + j)
        cycle = [(entering, +1)]
        for q, edge in enumerate(path):
            cycle.append((edge, -1 if q % 2 == 0 else +1))
        minus = [(k, int(sign)) for k, sign in cycle if sign < 0]
        ratios = [(float(X[divmod(k, n)]), k) for k, _ in minus]
        theta_min = min(value for value, _ in ratios)
        tie_tol = tol * max(1.0, abs(theta_min))
        tied = [k for value, k in ratios if value <= theta_min + tie_tol]
        leaving = min(tied)  
        for k, sign in cycle:
            ii, jj = divmod(k, n)
            X[ii, jj] += sign * theta_min
            if abs(X[ii, jj]) < tol:
                X[ii, jj] = 0.0
        if np.min(X) < -1e-7:
            raise RuntimeError("MODI update produced negative shipment")
        leaving_pos = basis.index(leaving)
        basis[leaving_pos] = entering
        if store_trace:
            rec.update({'leaving': leaving, 'theta': float(theta_min),
                        'cycle': cycle})
        pivots += 1
    elapsed = perf_counter() - start
    return TransportResult(X, float(np.sum(C * X)), basis,
                           pivots,
                           elapsed, None,
                           reduced.ravel().copy() if reduced is not None else None,
                           trace, status)


def residuals(cost, supply, demand, x, dual_reduced):
    """Project's primal/dual/gap residuals using full equality convention."""
    C = np.asarray(cost, dtype=float)
    s = np.asarray(supply, dtype=float)
    d = np.asarray(demand, dtype=float)
    X = np.asarray(x, dtype=float)
    yred = np.asarray(dual_reduced, dtype=float)
    m, n = C.shape
    yfull = np.r_[yred[:m], yred[m:], 0.0]
    A_full = build_full_matrix(C)
    b_full = np.r_[s, d]
    xf = X.ravel()
    primal = float(np.max(np.abs(A_full @ xf - b_full)))
    nonneg = float(np.max(np.maximum(-xf, 0.0)))
    dual = float(np.max(np.maximum(A_full.T @ yfull - C.ravel(), 0.0)))
    primal_obj = float(C.ravel() @ xf)
    dual_obj = float(b_full @ yfull)
    gap = abs(primal_obj - dual_obj) / max(1.0, abs(primal_obj), abs(dual_obj))
    return {'epsilon_p': primal, 'epsilon_n': nonneg, 'epsilon_d': dual,
            'epsilon_g': float(gap), 'primal_objective': primal_obj,
            'dual_objective': dual_obj, 'dual_full': yfull}


def make_random_instance(m, n, seed, supply_scale=20, cost_high=100):
    rng = np.random.default_rng(int(seed))
    W = rng.integers(0, supply_scale + 1, size=(m, n), dtype=np.int64)
    for i in range(m):
        if W[i].sum() == 0:
            W[i, int(rng.integers(n))] = 1
    for j in range(n):
        if W[:, j].sum() == 0:
            W[int(rng.integers(m)), j] = 1
    s = W.sum(axis=1).astype(float)
    d = W.sum(axis=0).astype(float)
    C = rng.integers(1, cost_high + 1, size=(m, n)).astype(float)
    return C, s, d, W
