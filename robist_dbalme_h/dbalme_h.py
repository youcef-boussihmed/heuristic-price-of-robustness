import numpy as np
import math
from numba import njit

from .normal_distribution import _norm_ppf
from .profit_model import _expected_unmet, latent_params, _update_demands, compute_profit


@njit(cache=True)
def _compute_critical_ratios(lambda_val, profit_coeffs, loss_coeffs, b, n):
    """Critical ratio of each product for a given capacity multiplier."""
    cr = np.zeros(n)
    for i in range(n):
        den = loss_coeffs[i]
        num = profit_coeffs[i] - b[i] * lambda_val
        if den > 0.0 and num > 0.0:
            ratio = num / den
            if ratio > 1.0:
                ratio = 1.0
            cr[i] = ratio
    return cr


@njit(cache=True)
def _compute_quantities(mu_demands, sigma_demands, critical_ratios, n):
    q = np.zeros(n)
    for i in range(n):
        if critical_ratios[i] > 0.0:
            z = _norm_ppf(critical_ratios[i])
            qi = mu_demands[i] + sigma_demands[i] * z
            if qi > 0.0:
                q[i] = qi
    return q


@njit(cache=True)
def _calculate_used_space(lambda_val, mu_demands, sigma_demands,
                          profit_coeffs, loss_coeffs, b, n):
    cr = _compute_critical_ratios(lambda_val, profit_coeffs, loss_coeffs, b, n)
    q = _compute_quantities(mu_demands, sigma_demands, cr, n)
    space = 0.0
    for i in range(n):
        space += q[i] * b[i]
    return space


@njit(cache=True)
def _find_optimal_lambda(mu_demands, sigma_demands, profit_coeffs, loss_coeffs,
                         b, shelf_space, n):
    lambda_min = 0.0
    used = _calculate_used_space(lambda_min, mu_demands, sigma_demands,
                                 profit_coeffs, loss_coeffs, b, n)

    if used <= shelf_space:
        return (lambda_min, lambda_min)

    mean_pc = 0.0
    for i in range(n):
        mean_pc += profit_coeffs[i]
    mean_pc /= n

    lambda_max = min(1000.0, (used / shelf_space) * mean_pc)

    while _calculate_used_space(lambda_max, mu_demands, sigma_demands,
                                profit_coeffs, loss_coeffs, b, n) > shelf_space:
        lambda_max *= 2.0

    epsilon = 2.220446049250313e-16
    while lambda_max - lambda_min > 2.0 * epsilon * max(1.0, lambda_max):
        mid = (lambda_min + lambda_max) * 0.5
        used = _calculate_used_space(mid, mu_demands, sigma_demands,
                                     profit_coeffs, loss_coeffs, b, n)
        if used > shelf_space:
            lambda_min = mid
        else:
            lambda_max = mid

    return (lambda_min, lambda_max)


@njit(cache=True)
def _correct_marginal_quantities(lambda_min, lambda_max, mu_demands, sigma_demands,
                                  profit_coeffs, loss_coeffs, b, shelf_space, n):
    cr_max = _compute_critical_ratios(lambda_max, profit_coeffs, loss_coeffs, b, n)
    q_max = _compute_quantities(mu_demands, sigma_demands, cr_max, n)
    used_max = 0.0
    for i in range(n):
        used_max += q_max[i] * b[i]

    cr_min = _compute_critical_ratios(lambda_min, profit_coeffs, loss_coeffs, b, n)
    q_min = _compute_quantities(mu_demands, sigma_demands, cr_min, n)

    n_marginals = 0
    marginals = np.empty(n, dtype=np.int64)
    for i in range(n):
        if q_min[i] > 0.0 and q_max[i] == 0.0:
            marginals[n_marginals] = i
            n_marginals += 1

    x_opt = np.zeros(n, dtype=np.int64)

    if lambda_min == lambda_max or n_marginals == 0:
        for i in range(n):
            x_opt[i] = 1 if q_max[i] > 0.0 else 0
        return q_max, x_opt

    epsilon = 2.220446049250313e-16
    log_t_max = math.log(epsilon * max(1.0, lambda_max))

    log_t_min = 2.0 * log_t_max
    used = used_max
    for m in range(n_marginals):
        i = marginals[m]
        log_cr_i = math.log(b[i]) + log_t_min - math.log(loss_coeffs[i])
        z_i = _norm_ppf(log_cr_i, log_input=True)
        q_i = max(0.0, mu_demands[i] + sigma_demands[i] * z_i)
        used += q_i * b[i]
    while used > shelf_space:
        log_t_min *= 2.0
        used = used_max
        for m in range(n_marginals):
            i = marginals[m]
            log_cr_i = math.log(b[i]) + log_t_min - math.log(loss_coeffs[i])
            z_i = _norm_ppf(log_cr_i, log_input=True)
            q_i = max(0.0, mu_demands[i] + sigma_demands[i] * z_i)
            used += q_i * b[i]

    while abs(log_t_max - log_t_min) > epsilon * max(1.0, abs(log_t_min)):
        log_t_mid = (log_t_min + log_t_max) * 0.5
        used = used_max
        for m in range(n_marginals):
            i = marginals[m]
            log_cr_i = math.log(b[i]) + log_t_mid - math.log(loss_coeffs[i])
            z_i = _norm_ppf(log_cr_i, log_input=True)
            q_i = max(0.0, mu_demands[i] + sigma_demands[i] * z_i)
            used += q_i * b[i]
        if used > shelf_space:
            log_t_max = log_t_mid
        else:
            log_t_min = log_t_mid

    q_opt = q_max.copy()
    for m in range(n_marginals):
        i = marginals[m]
        log_cr_i = math.log(b[i]) + log_t_min - math.log(loss_coeffs[i])
        z_i = _norm_ppf(log_cr_i, log_input=True)
        q_i = max(0.0, mu_demands[i] + sigma_demands[i] * z_i)
        q_opt[i] = q_i

    for i in range(n):
        x_opt[i] = 1 if q_opt[i] > 0.0 else 0

    return q_opt, x_opt


@njit(cache=True)
def solve_phase1(mu, sigma, r, c, v, s, b, sub_rates, shelf_space,
                 tolerance, max_iterations):
    """Phase I of DBALME-H: continuous quantities, alternating a bisection on the capacity multiplier with an update of
    the effective demand."""
    n = len(mu)
    profit_coeffs = r - c + s
    loss_coeffs = r - v + s
    mu_lat_base, sigma_lat_base = latent_params(mu, sigma)

    q_prev = np.zeros(n)
    mu_demands = mu.copy()
    sigma_demands = sigma.copy()

    q_history = np.empty((max_iterations, n))
    n_stored = 0

    best_q = np.zeros(n)
    best_x = np.zeros(n, dtype=np.int64)
    best_max_diff = 1e300
    has_best = False

    q_opt = np.zeros(n)
    x_opt = np.zeros(n, dtype=np.int64)
    max_diff = 1e300

    for k in range(max_iterations):
        mu_lat, sigma_lat = latent_params(mu_demands, sigma_demands)
        lambda_min, lambda_max = _find_optimal_lambda(mu_lat, sigma_lat,
                                                       profit_coeffs, loss_coeffs,
                                                       b, shelf_space, n)

        q_opt, x_opt = _correct_marginal_quantities(
            lambda_min, lambda_max, mu_lat, sigma_lat,
            profit_coeffs, loss_coeffs, b, shelf_space, n)

        max_diff = 0.0
        for i in range(n):
            d = abs(q_opt[i] - q_prev[i])
            if d > max_diff:
                max_diff = d

        if max_diff < tolerance:
            break

        cycle = False
        for h in range(n_stored):
            match = True
            for i in range(n):
                if q_history[h, i] != q_opt[i]:
                    match = False
                    break
            if match:
                cycle = True
                break
        if cycle:
            break

        for i in range(n):
            q_history[n_stored, i] = q_opt[i]
        n_stored += 1

        used_floor = 0.0
        for i in range(n):
            used_floor += math.floor(q_opt[i]) * b[i]

        if used_floor <= shelf_space and max_diff <= best_max_diff:
            for i in range(n):
                best_q[i] = q_opt[i]
                best_x[i] = x_opt[i]
            best_max_diff = max_diff
            has_best = True

        mu_demands, sigma_demands = _update_demands(q_opt, x_opt, mu, sigma, mu_lat_base, sigma_lat_base, sub_rates)

        for i in range(n):
            q_prev[i] = q_opt[i]

    converged = max_diff < tolerance

    if not converged and has_best:
        q_opt = best_q
        x_opt = best_x

    return q_opt, x_opt, converged


@njit(cache=True)
def solve_phase1_traced(mu, sigma, r, c, v, s, b, sub_rates, shelf_space,
                        tolerance, max_iterations):
    n = len(mu)
    profit_coeffs = r - c + s
    loss_coeffs = r - v + s
    mu_lat_base, sigma_lat_base = latent_params(mu, sigma)

    q_prev = np.zeros(n)
    mu_demands = mu.copy()
    sigma_demands = sigma.copy()

    q_history = np.empty((max_iterations, n))
    n_stored = 0

    best_q = np.zeros(n)
    best_x = np.zeros(n, dtype=np.int64)
    best_max_diff = 1e300
    has_best = False

    q_opt = np.zeros(n)
    x_opt = np.zeros(n, dtype=np.int64)
    max_diff = 1e300

    lam_lo = np.empty(max_iterations)
    lam_hi = np.empty(max_iterations)
    diff_hist = np.empty(max_iterations)
    q_hist = np.empty((max_iterations, n))
    mu_hist = np.empty((max_iterations, n))
    sigma_hist = np.empty((max_iterations, n))
    n_iter = 0
    stop_reason = 2

    for k in range(max_iterations):
        mu_lat, sigma_lat = latent_params(mu_demands, sigma_demands)
        lambda_min, lambda_max = _find_optimal_lambda(mu_lat, sigma_lat,
                                                       profit_coeffs, loss_coeffs,
                                                       b, shelf_space, n)
        q_opt, x_opt = _correct_marginal_quantities(
            lambda_min, lambda_max, mu_lat, sigma_lat,
            profit_coeffs, loss_coeffs, b, shelf_space, n)

        max_diff = 0.0
        for i in range(n):
            d = abs(q_opt[i] - q_prev[i])
            if d > max_diff:
                max_diff = d

        lam_lo[k] = lambda_min
        lam_hi[k] = lambda_max
        diff_hist[k] = max_diff
        for i in range(n):
            q_hist[k, i] = q_opt[i]
            mu_hist[k, i] = mu_demands[i]
            sigma_hist[k, i] = sigma_demands[i]
        n_iter = k + 1

        if max_diff < tolerance:
            stop_reason = 0
            break

        cycle = False
        for h in range(n_stored):
            match = True
            for i in range(n):
                if q_history[h, i] != q_opt[i]:
                    match = False
                    break
            if match:
                cycle = True
                break
        if cycle:
            stop_reason = 1
            break

        for i in range(n):
            q_history[n_stored, i] = q_opt[i]
        n_stored += 1

        used_floor = 0.0
        for i in range(n):
            used_floor += math.floor(q_opt[i]) * b[i]

        if used_floor <= shelf_space and max_diff <= best_max_diff:
            for i in range(n):
                best_q[i] = q_opt[i]
                best_x[i] = x_opt[i]
            best_max_diff = max_diff
            has_best = True

        mu_demands, sigma_demands = _update_demands(q_opt, x_opt, mu, sigma, mu_lat_base, sigma_lat_base, sub_rates)

        for i in range(n):
            q_prev[i] = q_opt[i]

    converged = max_diff < tolerance

    if not converged and has_best:
        q_opt = best_q
        x_opt = best_x

    return (q_opt, x_opt, converged, n_iter, stop_reason,
            lam_lo[:n_iter], lam_hi[:n_iter], diff_hist[:n_iter],
            q_hist[:n_iter], mu_hist[:n_iter], sigma_hist[:n_iter])


@njit(cache=True)
def solve_phase2(q_continuous, x_continuous, mu, sigma, mu_lat, sigma_lat, r, c, v, s, b, sub_rates, shelf_space,
                 marginal):
    """Phase II of DBALME-H: rounds the quantities down, then adds at most one unit per product within the remaining
    capacity, in decreasing order of fractional part or, with the alternative rule, of the marginal profit of the
    next unit while it is positive."""
    n = len(q_continuous)

    q_int = np.empty(n, dtype=np.int64)
    for i in range(n):
        q_int[i] = int(math.floor(q_continuous[i]))

    used = 0.0
    for i in range(n):
        used += q_int[i] * b[i]
    remaining = shelf_space - used

    if not marginal:
        neg_frac = np.empty(n)
        for i in range(n):
            neg_frac[i] = -(q_continuous[i] - math.floor(q_continuous[i]))
        sorted_idx = np.argsort(neg_frac)
        for idx in range(n):
            j = sorted_idx[idx]
            if q_continuous[j] > 0.0 and b[j] <= remaining:
                q_int[j] += 1
                remaining -= b[j]
    else:
        mu_d, sigma_d = _update_demands(q_continuous, x_continuous, mu, sigma, mu_lat, sigma_lat, sub_rates)
        neg_gain = np.zeros(n)
        for j in range(n):
            if q_continuous[j] > 0.0:
                gain = 0.0
                for k in range(2):
                    qi = float(q_int[j] + 1 - k)
                    if qi <= 0.0:
                        p = -s[j] * mu_d[j]
                    else:
                        expected_unmet = _expected_unmet(qi, mu_d[j], sigma_d[j])
                        expected_sales = mu_d[j] - expected_unmet
                        expected_leftover = qi - expected_sales
                        p = (-qi * c[j] + expected_sales * r[j]
                             + expected_leftover * v[j] - expected_unmet * s[j])
                    gain += p if k == 0 else -p
                neg_gain[j] = -gain
        sorted_idx = np.argsort(neg_gain, kind='mergesort')
        for idx in range(n):
            j = sorted_idx[idx]
            if q_continuous[j] <= 0.0:
                continue
            if neg_gain[j] >= 0.0:
                break
            if b[j] <= remaining:
                q_int[j] += 1
                remaining -= b[j]

    x_int = np.empty(n, dtype=np.int64)
    for i in range(n):
        x_int[i] = 1 if q_int[i] > 0 else 0

    return q_int, x_int


class DBALMEH:
    """DBALME-H heuristic of Hübner, Kuhn and Kühn (2016) for one substitution matrix.

    Phase I computes continuous quantities: it alternates a bisection on the capacity multiplier with an update of
    the effective demand, until the quantities are stable. Phase II rounds them to integers within the capacity.
    ROUNDING selects the Phase II rule: 'fractional' is the rule of the main design, 'marginal' the alternative rule
    of the supplement.
    """
    def __init__(self, products, shelf_space, substitution_rates, tolerance=1e-3, max_iterations=100):
        self.products = products
        self.shelf_space = shelf_space
        self.substitution_rates = substitution_rates
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.n_products = len(products)

        self.r = np.array([p['r'] for p in products])
        self.c = np.array([p['c'] for p in products])
        self.v = np.array([p['v'] for p in products])
        self.s = np.array([p['s'] for p in products])
        self.mu = np.array([p['mu'] for p in products])
        self.sigma = np.array([p['sigma'] for p in products])
        self.b = np.array([p['b'] for p in products])
        self.mu_lat, self.sigma_lat = latent_params(self.mu, self.sigma)

        self._validate_parameters()

    def _validate_parameters(self):
        if not np.all(self.r >= self.c):
            raise ValueError("All products must have r >= c")
        if not np.all(self.mu > 0):
            raise ValueError("All products must have mu > 0")
        if not np.all(self.sigma > 0):
            raise ValueError("All products must have sigma > 0")
        if not np.all(self.b > 0):
            raise ValueError("All products must have b > 0")

    ROUNDING = 'fractional'

    def solve(self, return_continuous=False):
        q_continuous, x_continuous, converged = solve_phase1(
            self.mu, self.sigma, self.r, self.c, self.v, self.s, self.b,
            self.substitution_rates, self.shelf_space,
            self.tolerance, self.max_iterations)
        q_integer, x_integer = solve_phase2(
            q_continuous, x_continuous, self.mu, self.sigma, self.mu_lat, self.sigma_lat,
            self.r, self.c, self.v, self.s, self.b, self.substitution_rates, self.shelf_space,
            DBALMEH.ROUNDING == 'marginal')
        q_float = q_integer.astype(np.float64)
        x_float = x_integer.astype(np.float64)
        profit = compute_profit(
            q_float, x_float, self.mu, self.sigma, self.mu_lat, self.sigma_lat,
            self.r, self.c, self.v, self.s, self.b,
            self.substitution_rates, self.tolerance)

        if not return_continuous:
            return q_integer, x_integer, profit, converged

        return {
            'q_integer': q_integer,
            'x_integer': x_integer,
            'profit': profit,
            'q_continuous': q_continuous,
            'x_continuous': x_continuous,
            'converged': converged
        }

    STOP_REASONS = ('converged', 'cycle', 'max_iterations')

    def trace_phase1(self):
        out = solve_phase1_traced(
            self.mu, self.sigma, self.r, self.c, self.v, self.s, self.b,
            self.substitution_rates, self.shelf_space, self.tolerance, self.max_iterations)
        q_c, x_c, conv, n_iter, reason, lam_lo, lam_hi, diff, q_h, mu_h, sig_h = out
        return {'q_continuous': q_c, 'x_continuous': x_c, 'converged': bool(conv),
                'n_iterations': int(n_iter), 'stop_reason': self.STOP_REASONS[int(reason)],
                'lambda_min': lam_lo, 'lambda_max': lam_hi, 'max_diff': diff,
                'q': q_h, 'mu_star': mu_h, 'sigma_star': sig_h}

    def _calculate_profit(self, q, x, substitution_rates=None):
        if substitution_rates is None:
            substitution_rates = self.substitution_rates
        q_f = np.asarray(q, dtype=np.float64)
        x_f = np.asarray(x, dtype=np.float64)
        return compute_profit(
            q_f, x_f, self.mu, self.sigma, self.mu_lat, self.sigma_lat,
            self.r, self.c, self.v, self.s, self.b,
            substitution_rates, self.tolerance)
