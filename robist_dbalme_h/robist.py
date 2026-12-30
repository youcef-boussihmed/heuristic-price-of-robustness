import math
import numpy as np
import time
from scipy.stats import chi2
from numba import njit
from tqdm import tqdm

from .dbalme_h import DBALMEH
from .profit_model import latent_params, compute_profit, compute_profit_batch, compute_profit_multi_solutions, _profit_with_buffers, allocate_eval_buffers


@njit(cache=True)
def _beta_from_theta(theta, x_ref, delta, out):
    """Substitution matrix implied by a parameter vector of the multinomial logit model; each row sums to 1 - delta."""
    n = x_ref.shape[0]
    p = x_ref.shape[1]
    e = np.empty(n)
    total = 0.0
    for j in range(n):
        v = 0.0
        for k in range(p):
            v += x_ref[j, k] * theta[k]
        e[j] = math.exp(v)
        total += e[j]
    for i in range(n):
        scale = (1.0 - delta) / (total - e[i])
        for j in range(n):
            out[i, j] = e[j] * scale
        out[i, i] = 0.0


@njit(cache=True)
def _draw_theta(theta_hat, L, z, u, theta):
    """Draws one parameter vector in the uncertainty set: independent standard normal coordinates truncated to [-z, z],
    along the principal axes of the estimated covariance matrix."""
    p = len(theta_hat)
    for k in range(p):
        x = np.random.standard_normal()
        while x < -z or x > z:
            x = np.random.standard_normal()
        u[k] = x
    for k in range(p):
        v = theta_hat[k]
        for l in range(p):
            v += L[k, l] * u[l]
        theta[k] = v


@njit(cache=True)
def generate_theta_scenarios(all_scenarios, x_ref, theta_hat, L, z, delta, seed):
    M = all_scenarios.shape[0]
    p = len(theta_hat)
    thetas = np.empty((M, p))
    u = np.empty(p)
    np.random.seed(seed)
    for m in range(M):
        _draw_theta(theta_hat, L, z, u, thetas[m])
        _beta_from_theta(thetas[m], x_ref, delta, all_scenarios[m])
    return thetas


@njit(cache=True)
def evaluate_online_theta(
    q_batch, x_batch, mu, sigma, mu_lat, sigma_lat, r, c, v, s, b,
    x_ref, theta_hat, L, z, delta, M, seed, tolerance,
    buf_beta, buf_mu_d, buf_sigma_sq_d, buf_sigma_d,
    buf_listed, buf_unlisted, buf_unmet, buf_sstar, buf_valid):
    n_sols = q_batch.shape[0]
    p = len(theta_hat)
    theta = np.empty(p)
    u = np.empty(p)
    profits = np.empty((n_sols, M))
    np.random.seed(seed)
    for m in range(M):
        _draw_theta(theta_hat, L, z, u, theta)
        _beta_from_theta(theta, x_ref, delta, buf_beta)
        for s_idx in range(n_sols):
            profits[s_idx, m] = _profit_with_buffers(
                q_batch[s_idx], x_batch[s_idx],
                mu, sigma, mu_lat, sigma_lat, r, c, v, s, b, buf_beta,
                buf_mu_d, buf_sigma_sq_d, buf_sigma_d,
                buf_listed, buf_unlisted, buf_unmet, buf_sstar, buf_valid)
    return profits


NOM_ID = -1


def _solution_key(q):
    return np.rint(np.asarray(q)).astype(np.int64).tobytes()


def compute_zeta(kappa: float, dataset_size: int) -> float:
    return chi2.ppf(1 - kappa, df=1) / dataset_size


def compute_certificate(p_hat: float, zeta: float) -> float:
    """Lower confidence bound on the probability that a profit threshold is met, from the share of scenarios that meet it."""
    if p_hat <= 0:
        return 0.0
    return max(p_hat - np.sqrt(p_hat * (1 - p_hat) * zeta), 0.0)


def compute_m_min(dataset_size: int, epsilon: float, kappa: float) -> int:
    """Smallest number of scenarios that must meet a threshold for it to be certified at level 1 - epsilon."""
    target = 1 - epsilon
    zeta = compute_zeta(kappa, dataset_size)

    h = np.arange(1, dataset_size + 1)
    p_hat = h / dataset_size
    gamma = np.maximum(p_hat - np.sqrt(p_hat * (1 - p_hat) * zeta), 0.0)

    mask = gamma >= target
    if np.any(mask):
        return int(h[mask][0])
    return dataset_size


class ROBISTOptimizer:
    """ROBIST procedure of Starreveld, Jin, den Hertog and Laeven (2026), with DBALME-H as the solver of each scenario.

    Scenarios are substitution matrices drawn from the uncertainty set on the parameters of the multinomial logit
    model. Three independent sets are used: the training set to generate candidates, the validation set to select
    one, and the test set to certify the selected solution.

    The run returns the nominal solution (N), the robust solution (R), the candidate with the highest profit at the
    estimated matrix (bestnom, C) and, with multistart, the two solutions of the random multi-start (ms, P and
    msrob, PR).
    """
    def __init__(self, products, shelf_space, substitution_rates_nominal, theta_params,
                 epsilon=0.05, kappa=0.01, t_max=200,
                 upsilon=0.01, M_train=1000, M_eval=1000,
                 omega_min=None,
                 tolerance=1e-3, seed=None,
                 eval_config=None,
                 verbose=False,
                 multistart=False,
                 substitution_delta=0.4,
                 multistart_stream=1):
        self.theta_params = theta_params
        self.delta = float(substitution_delta)
        self.products = products
        self.shelf_space = shelf_space
        self.beta_nominal = substitution_rates_nominal.copy()
        n = len(products)
        self.n = n
        self.tolerance = tolerance

        self._mu = np.array([p['mu'] for p in products], dtype=np.float64)
        self._sigma = np.array([p['sigma'] for p in products], dtype=np.float64)
        self._mu_lat, self._sigma_lat = latent_params(self._mu, self._sigma)
        self._r = np.array([p['r'] for p in products], dtype=np.float64)
        self._c = np.array([p['c'] for p in products], dtype=np.float64)
        self._v = np.array([p['v'] for p in products], dtype=np.float64)
        self._s = np.array([p['s'] for p in products], dtype=np.float64)
        self._b = np.array([p['b'] for p in products], dtype=np.float64)

        self.epsilon = epsilon
        self.kappa = kappa
        self.t_max = t_max
        self.upsilon = upsilon
        self.omega_min = omega_min if omega_min is not None else max(3, math.ceil(self.n / 5))
        self.eval_config = eval_config
        self.multistart = multistart
        self.multistart_stream = int(multistart_stream)

        self.verbose = verbose

        self.M_train = M_train
        self.M_eval = M_eval

        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._train_seed = int(self._rng.integers(0, 2**31))
        self._valid_seed = int(self._rng.integers(0, 2**31))

        self._zeta_train = compute_zeta(kappa, self.M_train)

        self._all_scenarios = None
        self._nominal_scenario = self.beta_nominal.copy()

        self._eval_bufs = allocate_eval_buffers(self.n)

        self._sol_cache = {}
        self._cont_cache = {}
        self._converged_cache = {}
        self._cross_cache = {}
        self._dtrain_cache = {}
        self._key_cache = {}
        self._cross_by_key = {}
        self._dtrain_by_key = {}

        self._n_solves = 0
        self._n_evals = 0
        self._n_dtrain_evals = 0
        self._cache_hits = {'sol': 0, 'cross': 0, 'dtrain': 0}

    def _generate_mc_scenarios(self):
        n = self.n
        all_scenarios = np.empty((self.M_train, n, n))

        tp = self.theta_params
        self._train_thetas = generate_theta_scenarios(all_scenarios, tp['x_ref'], tp['hat'], tp['L'], tp['z'], self.delta, self._train_seed)

        self._all_scenarios = all_scenarios

    def _get_scenario(self, scenario_id):
        if scenario_id == NOM_ID:
            return self._nominal_scenario
        return self._all_scenarios[scenario_id]

    def _solve_scenario(self, scenario_id):
        if scenario_id in self._sol_cache:
            self._cache_hits['sol'] += 1
            return self._sol_cache[scenario_id]

        beta = self._get_scenario(scenario_id)
        model = DBALMEH(self.products, self.shelf_space, beta, self.tolerance)
        res = model.solve(return_continuous=True)
        q, x, converged = res['q_integer'], res['x_integer'], res['converged']
        self._sol_cache[scenario_id] = (q, x)
        self._cont_cache[scenario_id] = (res['q_continuous'], res['x_continuous'])
        self._key_cache[scenario_id] = _solution_key(q)
        self._converged_cache[scenario_id] = converged
        self._n_solves += 1
        return (q, x)

    def _evaluate_profit(self, sol_id, beta_id):
        key = (sol_id, beta_id)
        if key in self._cross_cache:
            self._cache_hits['cross'] += 1
            return self._cross_cache[key]
        kkey = (self._key_cache[sol_id], beta_id)
        if kkey in self._cross_by_key:
            self._cross_cache[key] = self._cross_by_key[kkey]
            self._cache_hits['cross'] += 1
            return self._cross_cache[key]

        q, x = self._sol_cache[sol_id]
        beta = self._get_scenario(beta_id)
        profit = compute_profit(
            np.asarray(q, dtype=np.float64),
            np.asarray(x, dtype=np.float64),
            self._mu, self._sigma, self._mu_lat, self._sigma_lat,
            self._r, self._c, self._v, self._s, self._b,
            beta, self.tolerance)
        self._cross_cache[key] = profit
        self._cross_by_key[kkey] = profit
        self._n_evals += 1
        return profit

    def _evaluate_on_dataset(self, q, x, scenarios):
        q_f = np.asarray(q, dtype=np.float64)
        x_f = np.asarray(x, dtype=np.float64)

        if isinstance(scenarios, list):
            scenarios_3d = np.array(scenarios)
        else:
            scenarios_3d = np.ascontiguousarray(scenarios)

        profits = compute_profit_batch(
            q_f, x_f, self._mu, self._sigma, self._mu_lat, self._sigma_lat,
            self._r, self._c, self._v, self._s, self._b,
            scenarios_3d, self.tolerance)
        self._n_evals += len(scenarios_3d)
        return profits

    def _evaluate_solutions_on_one(self, solutions, beta):
        n_sols = len(solutions)
        q_batch = np.empty((n_sols, self.n), dtype=np.float64)
        x_batch = np.empty((n_sols, self.n), dtype=np.float64)
        for i, (q, x) in enumerate(solutions):
            q_batch[i] = q
            x_batch[i] = x

        beta_2d = np.asarray(beta, dtype=np.float64)
        profits = compute_profit_multi_solutions(
            q_batch, x_batch, self._mu, self._sigma, self._mu_lat, self._sigma_lat,
            self._r, self._c, self._v, self._s, self._b,
            beta_2d, self.tolerance)
        self._n_evals += n_sols
        return profits

    def _fill_cross_for_new(self, omega, new_id):
        self._solve_scenario(new_id)
        q_new, x_new = self._sol_cache[new_id]

        key_new = self._key_cache[new_id]
        missing = []
        for lid in omega:
            kkey = (key_new, lid)
            if kkey in self._cross_by_key:
                self._cross_cache[(new_id, lid)] = self._cross_by_key[kkey]
                self._cache_hits['cross'] += 1
            else:
                missing.append(lid)
        if missing:
            row_profits = self._evaluate_on_dataset(q_new, x_new, [self._get_scenario(lid) for lid in missing])
            for lid, p in zip(missing, row_profits):
                self._cross_cache[(new_id, lid)] = p
                self._cross_by_key[(key_new, lid)] = p

        beta_new = self._get_scenario(new_id)
        is_dtrain = 0 <= new_id < self.M_train
        needs_eval_lids = []

        for lid in omega:
            if lid == new_id:
                continue
            if (lid, new_id) in self._cross_cache:
                self._cache_hits['cross'] += 1
            elif (self._key_cache[lid], new_id) in self._cross_by_key:
                self._cross_cache[(lid, new_id)] = self._cross_by_key[(self._key_cache[lid], new_id)]
                self._cache_hits['cross'] += 1
            elif is_dtrain and lid in self._dtrain_cache:
                self._cross_cache[(lid, new_id)] = self._dtrain_cache[lid][new_id]
                self._cache_hits['dtrain'] += 1
            else:
                needs_eval_lids.append(lid)

        if needs_eval_lids:
            first_by_key = {}
            for lid in needs_eval_lids:
                first_by_key.setdefault(self._key_cache[lid], lid)
            uniq = list(first_by_key.values())
            profits = self._evaluate_solutions_on_one([self._sol_cache[lid] for lid in uniq], beta_new)
            for lid, profit in zip(uniq, profits):
                self._cross_by_key[(self._key_cache[lid], new_id)] = profit
            for lid in needs_eval_lids:
                self._cross_cache[(lid, new_id)] = self._cross_by_key[(self._key_cache[lid], new_id)]

    def _minimax_step(self, omega):
        """Candidate with the highest minimum profit over the active set, and that minimum."""
        for lid in omega:
            self._solve_scenario(lid)

        for li in omega:
            for lj in omega:
                if (li, lj) not in self._cross_cache:
                    self._evaluate_profit(li, lj)

        k = len(omega)
        cross_matrix = np.array(
            [[self._cross_cache[(omega[i], omega[j])] for j in range(k)]
             for i in range(k)]
        )

        score_per_sol = cross_matrix.min(axis=1)

        best_idx = score_per_sol.argmax()
        return omega[best_idx], score_per_sol[best_idx]

    def _certificate_step(self, l_star, rho_t, zeta):
        """Certificate of a candidate on the training set, and the training scenarios on which it falls below its threshold."""
        q, x = self._sol_cache[l_star]

        key = self._key_cache[l_star]
        if l_star in self._dtrain_cache:
            dtrain_profits = self._dtrain_cache[l_star]
            self._cache_hits['dtrain'] += 1
        elif key in self._dtrain_by_key:
            dtrain_profits = self._dtrain_by_key[key]
            self._dtrain_cache[l_star] = dtrain_profits
            self._cache_hits['dtrain'] += 1
        else:
            dtrain_scenarios = self._all_scenarios[:self.M_train]
            dtrain_profits = self._evaluate_on_dataset(q, x, dtrain_scenarios)
            self._dtrain_cache[l_star] = dtrain_profits
            self._dtrain_by_key[key] = dtrain_profits
            self._n_dtrain_evals += self.M_train

        satisfied = dtrain_profits >= rho_t
        p_hat = float(np.mean(satisfied))
        gamma_hat = compute_certificate(p_hat, zeta)

        violated = np.where(~satisfied)[0].tolist()

        return gamma_hat, violated, p_hat

    def _update_omega(self, omega, gamma_hat, violated, rng):
        """Adds to the active set a scenario drawn among the violated ones, or removes one drawn at random, depending on
        the certificate."""
        target = 1 - self.epsilon
        iota = rng.uniform()

        at_floor = len(omega) <= self.omega_min

        should_add = at_floor or \
                     (gamma_hat <= target and iota > self.upsilon) or \
                     (gamma_hat > target and iota < self.upsilon)

        if should_add:
            omega_set = set(omega)

            if not violated:
                return omega, 'none'
            candidates = [v for v in violated if v not in omega_set]

            if not candidates:
                return omega, 'none'

            new_id = rng.choice(candidates)

            omega_new = omega + [new_id]
            self._fill_cross_for_new(omega_new, new_id)
            return omega_new, 'add'

        else:
            to_remove = rng.choice(omega)
            omega_new = [lid for lid in omega if lid != to_remove]
            return omega_new, 'remove'

    def _selection_step(self, candidates):
        """Certified threshold of each candidate on the validation set; returns the candidate with the highest one."""
        m_min = compute_m_min(self.M_eval, self.epsilon, self.kappa)
        n_cands = len(candidates)

        keys = [_solution_key(cand['solution'][0]) for cand in candidates]
        uniq_index = {}
        for k in keys:
            uniq_index.setdefault(k, len(uniq_index))
        n_uniq = len(uniq_index)
        q_batch = np.empty((n_uniq, self.n), dtype=np.float64)
        x_batch = np.empty((n_uniq, self.n), dtype=np.float64)
        for cand, k in zip(candidates, keys):
            q_batch[uniq_index[k]], x_batch[uniq_index[k]] = cand['solution']

        eb = self._eval_bufs
        tp = self.theta_params
        profits = evaluate_online_theta(
            q_batch, x_batch, self._mu, self._sigma, self._mu_lat, self._sigma_lat,
            self._r, self._c, self._v, self._s, self._b,
            tp['x_ref'], tp['hat'], tp['L'], tp['z'], self.delta, self.M_eval, self._valid_seed, self.tolerance,
            eb['beta'], eb['mu_d'], eb['sigma_sq_d'], eb['sigma_d'],
            eb['listed'], eb['unlisted'], eb['unmet'], eb['sstar'], eb['valid'])

        rho_uniq = np.empty(n_uniq)
        for u in range(n_uniq):
            rho_uniq[u] = np.partition(profits[u], -m_min)[-m_min] \
                if m_min <= self.M_eval else profits[u].min()
        rho_stars = np.empty(n_cands)
        for i, k in enumerate(keys):
            rho_stars[i] = rho_uniq[uniq_index[k]]
            candidates[i]['rho_star_valid'] = rho_stars[i]

        best_idx = rho_stars.argmax()
        return candidates[best_idx], rho_stars[best_idx], m_min

    def _multistart_step(self, q_nom, x_nom, nominal_profit, n_new=None):
        """Random multi-start: runs DBALME-H on freshly drawn scenarios, as many as entered the active set during the
        generation, and keeps the solution with the highest profit at the estimated matrix and the one with the
        highest certified threshold on the validation set."""
        t0 = time.time()
        n_new = len(self._sol_cache) - 1 if n_new is None else int(n_new)
        ms_seed = int(np.random.default_rng([self.seed, self.multistart_stream]).integers(0, 2**31))
        scenarios = np.empty((n_new, self.n, self.n))
        tp = self.theta_params
        ms_thetas = generate_theta_scenarios(scenarios, tp['x_ref'], tp['hat'], tp['L'], tp['z'], self.delta, ms_seed)
        cands = [{'iteration': -1, 'solution': (q_nom, x_nom), 'l_star': NOM_ID, 'gamma_hat': None, 'rho_t': None}]
        converged = [bool(self._converged_cache.get(NOM_ID, False))]
        profit_nominal = [float(nominal_profit)]
        continuous = [self._cont_cache[NOM_ID]]
        for m in range(n_new):
            model = DBALMEH(self.products, self.shelf_space, scenarios[m], self.tolerance)
            res = model.solve(return_continuous=True)
            q, x = res['q_integer'], res['x_integer']
            cands.append({'iteration': -1, 'solution': (q, x), 'l_star': m, 'gamma_hat': None, 'rho_t': None})
            converged.append(bool(res['converged']))
            profit_nominal.append(float(compute_profit(
                np.asarray(q, dtype=np.float64), np.asarray(x, dtype=np.float64),
                self._mu, self._sigma, self._mu_lat, self._sigma_lat, self._r, self._c, self._v, self._s, self._b,
                self._nominal_scenario, self.tolerance)))
            continuous.append((res['q_continuous'], res['x_continuous']))
        profit_nominal = np.array(profit_nominal)
        i_ms = int(np.argmax(profit_nominal))
        best_rob, _, _ = self._selection_step(cands)
        i_msrob = next(i for i, c in enumerate(cands) if c is best_rob)

        def own_profit(i):
            if i == 0:
                return float(nominal_profit)
            q, x = cands[i]['solution']
            return float(compute_profit(
                np.asarray(q, dtype=np.float64), np.asarray(x, dtype=np.float64),
                self._mu, self._sigma, self._mu_lat, self._sigma_lat, self._r, self._c, self._v, self._s, self._b,
                scenarios[i - 1], self.tolerance))

        def pick(i):
            return {'index': i, 'scenario_id': int(cands[i]['l_star']), 'solution': cands[i]['solution'],
                    'continuous': continuous[i], 'profit_nominal': float(profit_nominal[i]),
                    'profit_own': own_profit(i), 'converged': converged[i],
                    'rho_star_valid': float(cands[i]['rho_star_valid'])}

        return {
            'seed': ms_seed, 'n_new': n_new, 'time': time.time() - t0,
            'pool': {
                'scenario_id': np.array([c['l_star'] for c in cands], dtype=np.int64),
                'converged': np.array(converged),
                'profit_nominal': profit_nominal,
                'rho_star_valid': np.array([c['rho_star_valid'] for c in cands], dtype=np.float64),
                'q': np.array([np.asarray(c['solution'][0]) for c in cands]),
                'theta': np.vstack((np.asarray(self.theta_params['hat'])[None, :], ms_thetas)),
            },
            'ms': pick(i_ms),
            'msrob': pick(i_msrob),
        }

    @staticmethod
    def _compute_eval_metrics(profits, M, epsilon, kappa, names):
        m_min = compute_m_min(M, epsilon, kappa)

        def rho_star(p):
            return float(np.partition(p, -m_min)[-m_min]) if m_min <= len(p) else float(p.min())

        out = {'nom_rho_star': rho_star(profits[0])}
        for i, name in enumerate(names, start=1):
            out[f'{name}_rho_star'] = rho_star(profits[i])
        out['m_min'] = m_min
        return out

    def _certification_step(self, q_star, x_star, q_nom, x_nom, eval_config, extra_solutions=()):
        """Certified thresholds of the nominal, robust and additional solutions on the test set."""
        names = ['rob'] + [name for name, _, _ in extra_solutions]
        n_sol = 1 + len(names)
        q_batch = np.empty((n_sol, self.n), dtype=np.float64)
        x_batch = np.empty((n_sol, self.n), dtype=np.float64)
        q_batch[0], x_batch[0] = q_nom, x_nom
        q_batch[1], x_batch[1] = q_star, x_star
        for i, (_, q_extra, x_extra) in enumerate(extra_solutions, start=2):
            q_batch[i], x_batch[i] = q_extra, x_extra

        eb = self._eval_bufs

        eval_results = {}
        for ec in eval_config:
            profits = evaluate_online_theta(
                q_batch, x_batch, self._mu, self._sigma, self._mu_lat, self._sigma_lat,
                self._r, self._c, self._v, self._s, self._b,
                ec['x_ref'], ec['hat'], ec['L'], ec['z'], self.delta, ec['M'], ec['seed'], self.tolerance,
                eb['beta'], eb['mu_d'], eb['sigma_sq_d'], eb['sigma_d'],
                eb['listed'], eb['unlisted'], eb['unmet'], eb['sstar'], eb['valid'])

            eval_results[ec['name']] = self._compute_eval_metrics(
                profits, ec['M'], self.epsilon, self.kappa, names=names)
            eval_results[ec['name']]['profits'] = np.array(profits, dtype=np.float64, copy=True)
            eval_results[ec['name']]['solution_names'] = ['nom'] + names

        return eval_results

    def _build_result(self, q_star, x_star, q_nom, x_nom, nominal_profit,
                      nominal_converged, robust_converged, n_non_converged,
                      rho_star_valid, m_min_valid, eval_results,
                      selected_iteration, candidates, history, total_time,
                      n_omega_history=None, robust_profit_on_own=None,
                      robust_scenario_id=None, pool=None, bestnom=None,
                      continuous_solutions=None, phase1_traces=None, multistart=None):
        guarantee = (f"With confidence {1 - self.kappa:.0%}, "
                     f"P(Pi >= rho*) >= {1 - self.epsilon:.0%}")

        return {
            'solution': (q_star, x_star),
            'guarantee': guarantee,

            'nominal_solution': (q_nom, x_nom),
            'nominal_profit': nominal_profit,
            'robust_profit': robust_profit_on_own,
            'nominal_converged': nominal_converged,
            'robust_converged': robust_converged,
            'n_non_converged': n_non_converged,

            'selected_iteration': selected_iteration,
            'rho_star_valid': rho_star_valid,
            'M_min_valid': m_min_valid,
            'M_eval': self.M_eval,

            'eval_results': eval_results,

            'history': history,

            'metrics': {
                'total_time': total_time,
                'n_solves': self._n_solves,
                'n_evals': self._n_evals,
                'n_dtrain_evals': self._n_dtrain_evals,
                'cache_hits': self._cache_hits.copy(),
            },

            'candidates': candidates,
            'n_omega_history': n_omega_history,
            'robust_scenario_id': robust_scenario_id,
            'pool': pool,
            'bestnom': bestnom,
            'continuous_solutions': continuous_solutions,
            'phase1_traces': phase1_traces,
            'multistart': multistart,
        }

    def solve(self) -> dict:
        """Runs the procedure.

        Generation: at each iteration, the candidate is the solution with the highest minimum profit over the active
        set; its certificate is computed on the training set, and a scenario is added to the active set or removed
        from it.
        Selection: the candidate with the highest certified threshold on the validation set is the robust solution.
        Certification: the certified thresholds of all solutions are computed on the test set.
        """
        start_time = time.time()

        if self.verbose:
            print("=" * 60)
            print("ROBIST-DBALME-H")
            print("=" * 60)
            print(f"  n={self.n}, M_train={self.M_train}, M_eval={self.M_eval}")
            print(f"  epsilon={self.epsilon}, kappa={self.kappa}, "
                  f"t_max={self.t_max}, upsilon={self.upsilon}, "
                  f"omega_min={self.omega_min}")

        if self.verbose:
            print("\n[Init] Sampling the training scenarios...")
        self._generate_mc_scenarios()

        if self.verbose:
            print("[Init] Solving the nominal scenario...")
        self._solve_scenario(NOM_ID)
        q_nom, x_nom = self._sol_cache[NOM_ID]

        nominal_profit = self._evaluate_profit(NOM_ID, NOM_ID)

        omega = [NOM_ID]
        candidates = []
        last_l_star = None
        omega_history = {NOM_ID}

        history = {
            'gamma_hat': [],
            'rho_t': [],
            'omega_size': [],
            'action': [],
            'minimax_idx': [],
            'p_hat': [],
            'n_violated': [],
        }

        zeta = self._zeta_train

        if self.verbose:
            print(f"\n[Loop] Starting ({self.t_max} iterations)...")

        iter_pbar = tqdm(range(self.t_max), desc="ROBIST",
                         unit="iter", ncols=100)

        for t in iter_pbar:
            l_star, rho_t = self._minimax_step(omega)

            gamma_hat, violated, p_hat = self._certificate_step(l_star, rho_t, zeta)

            if l_star != last_l_star:
                candidates.append({
                    'iteration': t,
                    'solution': self._sol_cache[l_star],
                    'l_star': l_star,
                    'gamma_hat': gamma_hat,
                    'rho_t': rho_t,
                })
                last_l_star = l_star

            history['gamma_hat'].append(gamma_hat)
            history['rho_t'].append(rho_t)
            history['omega_size'].append(len(omega))
            history['minimax_idx'].append(l_star)
            history['p_hat'].append(p_hat)
            history['n_violated'].append(len(violated))

            omega, action = self._update_omega(
                omega, gamma_hat, violated, self._rng)
            omega_history.update(omega)
            history['action'].append(action)

            if self.verbose:
                iter_pbar.set_postfix({
                    'gamma': f'{gamma_hat:.3f}',
                    'rho': f'{rho_t:.1f}',
                    '|O|': len(omega),
                    'act': action[0] if action != 'none' else '-',
                    'cand': len(candidates),
                })

        iter_pbar.close()

        if self.verbose:
            print(f"\n[Loop] Done. {len(candidates)} candidates, "
                  f"{len(omega_history)} scenarios entered the active set.")

        if self.verbose:
            print(f"\n[Selection] Evaluating {len(candidates)} candidates "
                  f"on the validation set ({self.M_eval} scenarios)...")
        best_candidate, rho_star_valid, m_min_valid = self._selection_step(candidates)

        q_star, x_star = best_candidate['solution']
        selected_iteration = best_candidate['iteration']

        bestnom_candidate = max(candidates,
                                key=lambda c: self._evaluate_profit(c['l_star'], NOM_ID))
        q_best, x_best = bestnom_candidate['solution']


        multistart = None
        ms_extra = []
        if self.multistart:
            multistart = self._multistart_step(q_nom, x_nom, nominal_profit)
            ms_extra = [('ms', *multistart['ms']['solution']), ('msrob', *multistart['msrob']['solution'])]

        if self.verbose:
            print(f"  Selected candidate: iteration {selected_iteration}, "
                  f"rho*_valid={rho_star_valid:.2f}")

        eval_cfg = self.eval_config
        if eval_cfg is None:
            test_seed = int(self._rng.integers(0, 2**31))
            tp = self.theta_params
            eval_cfg = [{'name': 'optim_type', 'x_ref': tp['x_ref'],
                         'hat': tp['hat'], 'L': tp['L'], 'z': tp['z'], 'M': self.M_eval, 'seed': test_seed}]
        else:
            for ec in eval_cfg:
                if 'seed' not in ec:
                    ec['seed'] = int(self._rng.integers(0, 2**31))

        if self.verbose:
            print(f"\n[Certification] Evaluating on the test set "
                  f"({self.M_eval} scenarios)...")

        eval_results = self._certification_step(
            q_star, x_star, q_nom, x_nom, eval_cfg,
            extra_solutions=[('bestnom', q_best, x_best)] + ms_extra)

        total_time = time.time() - start_time

        if self.verbose:
            print(f"\n{'=' * 60}")
            print("RESULTS")
            print(f"{'=' * 60}")
            print(f"  Nominal profit       : {nominal_profit:.2f}")
            print(f"  rho* (validation)    : {rho_star_valid:.2f}")
            for ename, em in eval_results.items():
                print(f"  [{ename}] rho*_nom={em['nom_rho_star']:.2f}  "
                      f"rho*_rob={em['rob_rho_star']:.2f}")
            print(f"  Selected iteration   : {selected_iteration}")
            print(f"  DBALME-H runs        : {self._n_solves}")
            print(f"  Total time           : {total_time:.1f}s")
            print(f"{'=' * 60}")

        nominal_converged = self._converged_cache.get(NOM_ID, False)
        l_star_id = best_candidate['l_star']
        robust_converged = self._converged_cache.get(l_star_id, False)
        robust_profit_on_own = self._cross_cache.get((l_star_id, l_star_id))
        candidate_ids = [c['l_star'] for c in candidates]
        n_non_converged = sum(1 for cid in candidate_ids
                              if not self._converged_cache.get(cid, False))

        pool_ids = sorted(self._sol_cache.keys())
        cand_set = set(candidate_ids)
        pool = {
            'scenario_id': np.array(pool_ids, dtype=np.int64),
            'converged': np.array([bool(self._converged_cache.get(i, False)) for i in pool_ids]),
            'profit_nominal': np.array([self._evaluate_profit(i, NOM_ID) for i in pool_ids], dtype=np.float64),
            'in_candidates': np.array([i in cand_set for i in pool_ids]),
            'q': np.array([np.asarray(self._sol_cache[i][0]) for i in pool_ids]),
            'theta': (np.array([np.asarray(self.theta_params['hat']) if i == NOM_ID else self._train_thetas[i] for i in pool_ids], dtype=np.float64)),
        }
        bestnom = {
            'scenario_id': bestnom_candidate['l_star'],
            'solution': (q_best, x_best),
            'profit_nominal': self._evaluate_profit(bestnom_candidate['l_star'], NOM_ID),
            'profit_own': self._cross_cache.get((bestnom_candidate['l_star'], bestnom_candidate['l_star'])),
            'converged': self._converged_cache.get(bestnom_candidate['l_star'], False),
            'iteration': bestnom_candidate['iteration'],
        }
        phase1_traces = {}
        for sid in [NOM_ID] + sorted(cand_set - {NOM_ID}):
            if not self._converged_cache.get(sid, False):
                model = DBALMEH(self.products, self.shelf_space, self._get_scenario(sid), self.tolerance)
                phase1_traces[sid] = model.trace_phase1()
        continuous_solutions = {
            'nominal': self._cont_cache[NOM_ID],
            'robust': self._cont_cache[l_star_id],
            'bestnom': self._cont_cache[bestnom_candidate['l_star']],
        }

        return self._build_result(
            q_star, x_star, q_nom, x_nom, nominal_profit,
            nominal_converged, robust_converged, n_non_converged,
            rho_star_valid, m_min_valid, eval_results,
            selected_iteration, candidates, history, total_time,
            n_omega_history=len(omega_history),
            robust_profit_on_own=robust_profit_on_own,
            robust_scenario_id=l_star_id,
            pool=pool,
            bestnom=bestnom,
            continuous_solutions=continuous_solutions,
            phase1_traces=phase1_traces,
            multistart=multistart,
        )
