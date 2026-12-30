import math
import numpy as np
from numba import njit, prange

from .normal_distribution import _norm_pdf, _norm_sf, _norm_cdf


def _build_latent_table():
    zs = np.arange(-30.0, 10.0 + 1e-9, 0.05)
    logs = np.empty_like(zs)
    for k, z in enumerate(zs):
        cdf = 0.5 * math.erfc(-z * 0.7071067811865476)
        pdf = math.exp(-0.5 * z * z) * 0.3989422804014327
        m = pdf / cdf
        logs[k] = math.log(cdf) + 2.0 * math.log(z + m) - math.log(1.0 + z * z + z * m)
    return zs, logs


_LATENT_Z_GRID, _LATENT_LOGRHO_GRID = _build_latent_table()


@njit(cache=True)
def _latent_scalar(mu, sigma):
    """Latent parameters of a normal demand censored at zero, such that the censored demand has the given mean and
    standard deviation."""
    if mu <= 0.0 or sigma <= 1e-12:
        return mu, sigma
    rho = mu * mu / (mu * mu + sigma * sigma)
    if rho >= 0.9900990099009901:
        return mu, sigma
    log_rho = math.log(rho)
    if log_rho <= _LATENT_LOGRHO_GRID[0]:
        z = _LATENT_Z_GRID[0]
    else:
        k = np.searchsorted(_LATENT_LOGRHO_GRID, log_rho) - 1
        if k >= len(_LATENT_Z_GRID) - 1:
            k = len(_LATENT_Z_GRID) - 2
        lo = _LATENT_Z_GRID[k]
        hi = _LATENT_Z_GRID[k + 1]
        z = lo + (hi - lo) * (log_rho - _LATENT_LOGRHO_GRID[k]) / (_LATENT_LOGRHO_GRID[k + 1] - _LATENT_LOGRHO_GRID[k])
        for _ in range(30):
            cdf = _norm_cdf(z)
            m = _norm_pdf(z) / cdf
            a = z + m
            bb = 1.0 + z * z + z * m
            gz = cdf * a * a / bb
            if gz < rho:
                lo = z
            else:
                hi = z
            dg = 2.0 * cdf * a * (bb - a * a) / (bb * bb)
            z_new = z - (gz - rho) / dg
            if abs(z_new - z) <= 1e-14 * max(1.0, abs(z)):
                z = z_new
                break
            if z_new < lo or z_new > hi:
                z_new = 0.5 * (lo + hi)
            z = z_new
    st = mu / (z * _norm_cdf(z) + _norm_pdf(z))
    return z * st, st


@njit(cache=True)
def _expected_unmet(qi, mui, sigi):
    mt, st = _latent_scalar(mui, sigi)
    if st > 1e-10:
        z = (qi - mt) / st
        return st * (_norm_pdf(z) - z * _norm_sf(z))
    return 0.0


@njit(cache=True)
def latent_params(mu, sigma):
    n = len(mu)
    mu_t = np.empty(n)
    sigma_t = np.empty(n)
    for i in range(n):
        mu_t[i], sigma_t[i] = _latent_scalar(mu[i], sigma[i])
    return mu_t, sigma_t


@njit(cache=True)
def _update_demands(q, x, mu, sigma, mu_lat, sigma_lat, sub_rates):
    """Mean and standard deviation of the effective demand of each product: base demand, plus the demand substituted
    from unstocked products and from the missed sales of stocked products."""
    n = len(mu)

    mu_d = np.empty(n)
    sigma_sq_d = np.empty(n)
    for i in range(n):
        mu_d[i] = mu[i]
        sigma_sq_d[i] = sigma[i] * sigma[i]

    has_sub = False
    for i in range(n):
        if has_sub:
            break
        for j in range(n):
            if sub_rates[i, j] > 0.0:
                has_sub = True
                break
    if not has_sub:
        sigma_d = np.empty(n)
        for i in range(n):
            sigma_d[i] = math.sqrt(sigma_sq_d[i])
        return mu_d, sigma_d

    n_listed = 0
    n_unlisted = 0
    for i in range(n):
        if x[i] > 0:
            n_listed += 1
        else:
            n_unlisted += 1

    listed_idx = np.empty(n_listed, dtype=np.int64)
    unlisted_idx = np.empty(n_unlisted, dtype=np.int64)
    li = 0
    ui = 0
    for i in range(n):
        if x[i] > 0:
            listed_idx[li] = i
            li += 1
        else:
            unlisted_idx[ui] = i
            ui += 1

    if n_unlisted > 0:
        for j in range(n):
            mu_acc = 0.0
            sq_acc = 0.0
            for ii in range(n_unlisted):
                i_idx = unlisted_idx[ii]
                if i_idx == j:
                    continue
                beta = sub_rates[i_idx, j]
                if beta > 0.0:
                    mu_acc += beta * mu[i_idx]
                    sq_acc += beta * beta * (sigma[i_idx] * sigma[i_idx])
            mu_d[j] += mu_acc
            sigma_sq_d[j] += sq_acc

    if n_listed > 0:
        unmet = np.zeros(n_listed)
        s_star = np.zeros(n_listed)
        valid = np.zeros(n_listed, dtype=np.int64)

        for jj in range(n_listed):
            j = listed_idx[jj]
            base_mu_j = mu_lat[j]
            base_sigma_j = sigma_lat[j]

            if base_sigma_j > 1e-10:
                z = (q[j] - base_mu_j) / base_sigma_j
                if z < -10.0:
                    z = -10.0
                elif z > 10.0:
                    z = 10.0

                pdf_z = _norm_pdf(z)
                sf_z = _norm_sf(z)

                u = base_sigma_j * (pdf_z - z * sf_z)
                jn = (1.0 + z * z) * sf_z - z * pdf_z

                unmet[jj] = u
                base_sigma_sq_j = base_sigma_j * base_sigma_j
                ss = base_sigma_sq_j * jn
                if ss < 1e-10:
                    ss = 1e-10
                s_star[jj] = ss

                if u > 1e-10:
                    valid[jj] = 1

        for j in range(n):
            mu_acc = 0.0
            sq_acc = 0.0
            for ii in range(n_listed):
                if listed_idx[ii] == j:
                    continue
                if valid[ii] == 0:
                    continue
                i_idx = listed_idx[ii]
                beta = sub_rates[i_idx, j]
                if beta > 0.0:
                    mu_acc += beta * unmet[ii]
                    sq_acc += beta * beta * s_star[ii]
            mu_d[j] += mu_acc
            sigma_sq_d[j] += sq_acc

    for i in range(n):
        if mu_d[i] < 1e-10:
            mu_d[i] = 1e-10
        if sigma_sq_d[i] < 1e-10:
            sigma_sq_d[i] = 1e-10

    sigma_d = np.empty(n)
    for i in range(n):
        sigma_d[i] = math.sqrt(sigma_sq_d[i])

    for i in range(n):
        if not (math.isfinite(mu_d[i]) and math.isfinite(sigma_d[i])):
            return mu.copy(), sigma.copy()

    return mu_d, sigma_d


@njit(cache=True)
def _compute_demands_for_profit(q, x, mu, sigma, mu_lat, sigma_lat, sub_rates, tolerance, max_iter):
    n = len(mu)
    mu_d, sigma_d = _update_demands(q, x, mu, sigma, mu_lat, sigma_lat, sub_rates)

    for iteration in range(1, max_iter):
        prev_mu = mu_d.copy()
        prev_sigma = sigma_d.copy()
        mu_d, sigma_d = _update_demands(q, x, mu, sigma, mu_lat, sigma_lat, sub_rates)

        max_diff = 0.0
        for i in range(n):
            dm = abs(mu_d[i] - prev_mu[i])
            ds = abs(sigma_d[i] - prev_sigma[i])
            d = dm if dm > ds else ds
            if d > max_diff:
                max_diff = d

        if max_diff < tolerance:
            break

    return mu_d, sigma_d


@njit(cache=True)
def compute_profit(q, x, mu, sigma, mu_lat, sigma_lat, r, c, v, s, b, sub_rates, tolerance, max_demand_iter=20):
    """Expected profit of a solution under a substitution matrix."""
    mu_d, sigma_d = _compute_demands_for_profit(q, x, mu, sigma, mu_lat, sigma_lat, sub_rates,
                                                 tolerance, max_demand_iter)
    total_profit = 0.0
    n = len(mu)
    for i in range(n):
        if x[i] <= 0:
            total_profit -= s[i] * mu_d[i]
            continue

        qi = float(q[i])
        mui = mu_d[i]
        sigi = sigma_d[i]

        expected_unmet = _expected_unmet(qi, mui, sigi)

        expected_sales = mui - expected_unmet
        expected_leftover = qi - expected_sales

        total_profit += (-qi * c[i] + expected_sales * r[i]
                         + expected_leftover * v[i] - expected_unmet * s[i])

    return total_profit


@njit(parallel=True, cache=True)
def compute_profit_batch(q, x, mu, sigma, mu_lat, sigma_lat, r, c, v, s, b,
                         sub_rates_3d, tolerance, max_demand_iter=20):
    M = sub_rates_3d.shape[0]
    profits = np.empty(M)
    for m in prange(M):
        profits[m] = compute_profit(q, x, mu, sigma, mu_lat, sigma_lat, r, c, v, s, b,
                                    sub_rates_3d[m], tolerance, max_demand_iter)
    return profits


@njit(cache=True)
def compute_profit_multi_solutions(q_batch, x_batch, mu, sigma, mu_lat, sigma_lat, r, c, v, s, b,
                                   sub_rates, tolerance, max_demand_iter=20):
    M = q_batch.shape[0]
    profits = np.empty(M)
    for m in range(M):
        profits[m] = compute_profit(q_batch[m], x_batch[m], mu, sigma, mu_lat, sigma_lat, r, c, v, s, b,
                                    sub_rates, tolerance, max_demand_iter)
    return profits


@njit(cache=True)
def _profit_with_buffers(q, x, mu, sigma, mu_lat, sigma_lat, r, c, v, s, b, sub_rates,
                         buf_mu_d, buf_sigma_sq_d, buf_sigma_d,
                         buf_listed, buf_unlisted, buf_unmet, buf_sstar, buf_valid):
    n = len(mu)

    for i in range(n):
        buf_mu_d[i] = mu[i]
        buf_sigma_sq_d[i] = sigma[i] * sigma[i]

    n_listed = 0
    n_unlisted = 0
    for i in range(n):
        if x[i] > 0:
            buf_listed[n_listed] = i
            n_listed += 1
        else:
            buf_unlisted[n_unlisted] = i
            n_unlisted += 1

    has_shortage = False
    for i in range(n):
        if s[i] > 0.0:
            has_shortage = True
            break

    if n_unlisted > 0:
        if has_shortage:
            for j in range(n):
                mu_acc = 0.0
                sq_acc = 0.0
                for ii in range(n_unlisted):
                    i_idx = buf_unlisted[ii]
                    if i_idx == j:
                        continue
                    beta_val = sub_rates[i_idx, j]
                    if beta_val > 0.0:
                        mu_acc += beta_val * mu[i_idx]
                        sq_acc += beta_val * beta_val * (sigma[i_idx] * sigma[i_idx])
                buf_mu_d[j] += mu_acc
                buf_sigma_sq_d[j] += sq_acc
        else:
            for jj in range(n_listed):
                j = buf_listed[jj]
                mu_acc = 0.0
                sq_acc = 0.0
                for ii in range(n_unlisted):
                    i_idx = buf_unlisted[ii]
                    if i_idx == j:
                        continue
                    beta_val = sub_rates[i_idx, j]
                    if beta_val > 0.0:
                        mu_acc += beta_val * mu[i_idx]
                        sq_acc += beta_val * beta_val * (sigma[i_idx] * sigma[i_idx])
                buf_mu_d[j] += mu_acc
                buf_sigma_sq_d[j] += sq_acc

    if n_listed > 0:
        for jj in range(n_listed):
            buf_unmet[jj] = 0.0
            buf_sstar[jj] = 0.0
            buf_valid[jj] = 0

            j = buf_listed[jj]
            base_mu_j = mu_lat[j]
            base_sigma_j = sigma_lat[j]

            if base_sigma_j > 1e-10:
                z = (q[j] - base_mu_j) / base_sigma_j
                if z < -10.0:
                    z = -10.0
                elif z > 10.0:
                    z = 10.0

                pdf_z = _norm_pdf(z)
                sf_z = _norm_sf(z)

                u = base_sigma_j * (pdf_z - z * sf_z)
                jn = (1.0 + z * z) * sf_z - z * pdf_z

                buf_unmet[jj] = u
                base_sigma_sq_j = base_sigma_j * base_sigma_j
                ss = base_sigma_sq_j * jn
                if ss < 1e-10:
                    ss = 1e-10
                buf_sstar[jj] = ss

                if u > 1e-10:
                    buf_valid[jj] = 1

        if has_shortage:
            for j in range(n):
                mu_acc = 0.0
                sq_acc = 0.0
                for ii in range(n_listed):
                    if buf_listed[ii] == j:
                        continue
                    if buf_valid[ii] == 0:
                        continue
                    i_idx = buf_listed[ii]
                    beta_val = sub_rates[i_idx, j]
                    if beta_val > 0.0:
                        mu_acc += beta_val * buf_unmet[ii]
                        sq_acc += beta_val * beta_val * buf_sstar[ii]
                buf_mu_d[j] += mu_acc
                buf_sigma_sq_d[j] += sq_acc
        else:
            for jj in range(n_listed):
                j = buf_listed[jj]
                mu_acc = 0.0
                sq_acc = 0.0
                for ii in range(n_listed):
                    if buf_listed[ii] == j:
                        continue
                    if buf_valid[ii] == 0:
                        continue
                    i_idx = buf_listed[ii]
                    beta_val = sub_rates[i_idx, j]
                    if beta_val > 0.0:
                        mu_acc += beta_val * buf_unmet[ii]
                        sq_acc += beta_val * beta_val * buf_sstar[ii]
                buf_mu_d[j] += mu_acc
                buf_sigma_sq_d[j] += sq_acc

    if has_shortage:
        for i in range(n):
            sq = buf_sigma_sq_d[i]
            if sq < 1e-10:
                sq = 1e-10
            buf_sigma_d[i] = math.sqrt(sq)
            if buf_mu_d[i] < 1e-10:
                buf_mu_d[i] = 1e-10
    else:
        for jj in range(n_listed):
            i = buf_listed[jj]
            sq = buf_sigma_sq_d[i]
            if sq < 1e-10:
                sq = 1e-10
            buf_sigma_d[i] = math.sqrt(sq)
            if buf_mu_d[i] < 1e-10:
                buf_mu_d[i] = 1e-10

    total_profit = 0.0
    for i in range(n):
        if x[i] <= 0:
            total_profit -= s[i] * buf_mu_d[i]
            continue
        qi = float(q[i])
        mui = buf_mu_d[i]
        sigi = buf_sigma_d[i]
        expected_unmet = _expected_unmet(qi, mui, sigi)
        expected_sales = mui - expected_unmet
        expected_leftover = qi - expected_sales
        total_profit += (-qi * c[i] + expected_sales * r[i]
                         + expected_leftover * v[i] - expected_unmet * s[i])

    return total_profit


def allocate_eval_buffers(n):
    return {
        'beta': np.empty((n, n), dtype=np.float64),
        'mu_d': np.empty(n, dtype=np.float64),
        'sigma_sq_d': np.empty(n, dtype=np.float64),
        'sigma_d': np.empty(n, dtype=np.float64),
        'listed': np.empty(n, dtype=np.int64),
        'unlisted': np.empty(n, dtype=np.int64),
        'unmet': np.empty(n, dtype=np.float64),
        'sstar': np.empty(n, dtype=np.float64),
        'valid': np.empty(n, dtype=np.int64),
    }
