import json
import sys
import numpy as np
import time

from datetime import datetime
from pathlib import Path

PROJECT_PATH = Path(__file__).resolve().parent
if str(PROJECT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_PATH))
from robist_dbalme_h.instance_loader import make_instance, SALVAGE_NESTED

PRODUCTS_DIR = PROJECT_PATH / "instances"
SUBSTITUTIONS_DIR = PROJECT_PATH / "instances"
PRODUCTS_PATH = PRODUCTS_DIR / "can_catfd_gourmet_sup_prem_(gr_products.csv"
SUBSTITUTIONS_PATH = SUBSTITUTIONS_DIR / "can_catfd_gourmet_sup_prem_(gr_mnl_substitutions.csv"


CONFIG = {
    'eval_M': 1000,

    'substitution_delta': 0.4,
    'theta_coverage': 0.99,

    'capacity_factors': [0.3, 0.45, 0.6, 0.75, 0.9],
    'instances': 1,

    'cost_range': (0.6, 0.95),
    'salvage_range': SALVAGE_NESTED,
    'products_dir': 'instances',

    'tolerance': 1e-3,
    'rounding': 'fractional',

    'epsilon': 0.05,
    'kappa': 0.01,
    't_max': 500,
    'upsilon': 0.01,
    'M_train': 1000,
    'omega_min': 1,

    'base_seed': 5000,
    'seed_step': 101,
    'cost_seed_offset': 0,

    'multistart': True,
}


Z_MARGINAL_99 = 2.5758293035489004


RUN_TIMESTAMP = None


def begin_run():
    global RUN_TIMESTAMP
    RUN_TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
    return RUN_TIMESTAMP


def run_timestamp():
    return RUN_TIMESTAMP or begin_run()


def preload_csv_data(products_path, substitutions_path):
    from robist_dbalme_h.instance_loader import load_instance_from_csv

    products, substitution_rates, _, _ = load_instance_from_csv(
        products_file=products_path,
        substitutions_file=substitutions_path,
        capacity_factor=1.0,
        impute_sigma=False,
        no_purchase_delta=CONFIG['substitution_delta'],
    )
    base_products = [{'r': p['r'], 'mu': p['mu'], 'sigma': p['sigma'], 'b': p['b']}
                     for p in products]
    theta = None
    theta_file = Path(substitutions_path).with_name(Path(substitutions_path).name.replace('_mnl_substitutions.csv', '_mnl_theta.npz'))
    if theta_file.exists():
        import pandas as pd
        z = np.load(theta_file)
        ids_csv = pd.read_csv(products_path)
        ids_csv = ids_csv.loc[ids_csv['mean_demand'] > 0, 'product_id'].values
        if len(ids_csv) != len(z['product_id']) or not np.array_equal(ids_csv, z['product_id']):
            raise ValueError(f'{theta_file.name}: product order differs from the products file')
        x_ref = np.ascontiguousarray(z['x_ref'], dtype=np.float64)
        hat = np.ascontiguousarray(z['theta_hat'], dtype=np.float64)
        cov = np.asarray(z['cov'], dtype=np.float64)
        cov = (cov + cov.T) / 2
        evals, evecs = np.linalg.eigh(cov)
        if evals.min() < -1e-12 * evals.max():
            raise ValueError(f'{theta_file.name}: covariance matrix is not positive semidefinite (eigenvalue {evals.min():.3e})')
        L = np.ascontiguousarray(evecs * np.sqrt(np.clip(evals, 0.0, None))[None, :])
        from scipy.stats import norm
        K = int(x_ref.shape[1])
        z_box = float(norm.ppf((1 + CONFIG['theta_coverage'] ** (1 / K)) / 2))
        zq = Z_MARGINAL_99
        se = np.sqrt(np.diag(cov))
        theta = {'hat': hat, 'L': L, 'z': z_box, 'se': se,
                 'lo': np.ascontiguousarray(hat - zq * se), 'hi': np.ascontiguousarray(hat + zq * se),
                 'x_ref': x_ref, 'variables': [str(v) for v in z['variables']], 'p': int(x_ref.shape[1])}
        from robist_dbalme_h.robist import _beta_from_theta
        beta_check = np.empty((x_ref.shape[0], x_ref.shape[0]))
        _beta_from_theta(hat, x_ref, float(CONFIG['substitution_delta']), beta_check)
        err = float(np.abs(beta_check - substitution_rates).max())
        if err > 1e-8:
            raise ValueError(f'{theta_file.name}: the matrix computed from the estimated parameters differs from the CSV matrix (max gap {err:.2e})')
    return {
        'theta': theta,
        'base_products': base_products,
        'substitution_rates': substitution_rates,
        'total_mean_demand': sum(p['mu'] for p in products),
        'n': len(products),
        'nonzero_substitutions': int(np.count_nonzero(substitution_rates)),
    }


def _build_eval_config(base_data, config, seed_rng):
    tp = base_data['theta']
    eval_M = config['eval_M']
    return [{'name': 'real', 'x_ref': tp['x_ref'], 'hat': tp['hat'], 'L': tp['L'],
             'z': tp['z'], 'M': eval_M, 'seed': int(seed_rng.integers(0, 2**31))}]


def build_optimizer(base_data, seed, config, alpha, **overrides):
    from robist_dbalme_h.robist import ROBISTOptimizer

    products, shelf_space = make_instance(
        base_data, seed + config['cost_seed_offset'], alpha,
        cost_range=config['cost_range'], salvage_range=config['salvage_range']
    )
    substitution_rates = base_data['substitution_rates']
    if base_data.get('theta') is None:
        raise ValueError("file <category>_mnl_theta.npz not found")
    theta_params = base_data['theta']

    eval_seed_rng = np.random.default_rng(seed + 99)
    eval_config = _build_eval_config(base_data, config, eval_seed_rng)

    optimizer = ROBISTOptimizer(
        products=products,
        shelf_space=shelf_space,
        substitution_rates_nominal=substitution_rates,
        theta_params=theta_params,
        epsilon=config['epsilon'],
        kappa=config['kappa'],
        t_max=config['t_max'],
        upsilon=config['upsilon'],
        M_train=config['M_train'],
        M_eval=config['eval_M'],
        tolerance=config['tolerance'],
        seed=seed,
        eval_config=eval_config,
        omega_min=config.get('omega_min'),
        verbose=False,
        multistart=config.get('multistart', False),
        substitution_delta=config['substitution_delta'],
        **overrides,
    )
    return optimizer, products, shelf_space


def run_single_robist_test(base_data, seed, config, alpha):
    from robist_dbalme_h.dbalme_h import DBALMEH

    start_time = time.time()
    DBALMEH.ROUNDING = config.get('rounding', 'fractional')
    optimizer, products, shelf_space = build_optimizer(base_data, seed, config, alpha)
    theta_params = optimizer.theta_params
    substitution_rates = base_data['substitution_rates']
    n = base_data['n']

    robist_result = optimizer.solve()
    robist_time = time.time() - start_time

    q_rob, x_rob = robist_result['solution']
    q_nom, x_nom = robist_result['nominal_solution']
    nominal_profit = robist_result['nominal_profit']

    b = np.array([p['b'] for p in products])
    nominal_used_space = float(np.sum(q_nom * b))
    robust_used_space = float(np.sum(q_rob * b))

    model = DBALMEH(products, shelf_space, substitution_rates, config['tolerance'])
    robust_profit_on_nominal = model._calculate_profit(q_rob, x_rob, substitution_rates)
    por = ((nominal_profit - robust_profit_on_nominal) / nominal_profit * 100
           if nominal_profit != 0 else 0.0)

    bestnom = robist_result['bestnom']
    q_best, x_best = bestnom['solution']
    bestnom_used_space = float(np.sum(q_best * b))
    bestnom_profit_on_nominal = model._calculate_profit(q_best, x_best, substitution_rates)
    por_bestnom = ((nominal_profit - bestnom_profit_on_nominal) / nominal_profit * 100
                   if nominal_profit != 0 else 0.0)

    cont = dict(robist_result['continuous_solutions'])
    bestnom_r = robist_result['bestnom']
    named = {
        'nominal': (q_nom, x_nom, -1, robist_result['nominal_converged'], nominal_profit, nominal_profit),
        'robust': (q_rob, x_rob, robist_result['robust_scenario_id'], robist_result['robust_converged'],
                   robust_profit_on_nominal, robist_result['robust_profit']),
        'bestnom': (bestnom_r['solution'][0], bestnom_r['solution'][1], bestnom_r['scenario_id'],
                    bestnom_r['converged'], bestnom_r['profit_nominal'], bestnom_r['profit_own']),
    }
    ms_metrics = {'n_multistart': None, 'multistart_time': None}
    multistart = robist_result['multistart']
    if multistart is not None:
        ms_metrics = {'n_multistart': int(multistart['n_new'] + 1), 'multistart_time': float(multistart['time'])}
        for key in ('ms', 'msrob'):
            sel = multistart[key]
            q_s, x_s = sel['solution']
            p_nom = model._calculate_profit(q_s, x_s, substitution_rates)
            named[key] = (q_s, x_s, sel['scenario_id'], sel['converged'], p_nom, sel['profit_own'])
            cont[key] = sel['continuous']
            ms_metrics.update({
                f'{key}_scenario_id': sel['scenario_id'], f'{key}_converged': bool(sel['converged']),
                f'{key}_profit_on_nominal': float(p_nom), f'{key}_used_space': float(np.sum(q_s * b)),
                f'{key}_rho_star_valid': sel['rho_star_valid'],
                f'PoR_{key}': ((nominal_profit - p_nom) / nominal_profit * 100 if nominal_profit != 0 else 0.0),
            })
    solutions_detail = {}
    for name, (q_i, x_i, sid, conv, p_nom, p_own) in named.items():
        q_c, x_c = cont[name]
        solutions_detail[name] = {
            'scenario_id': sid, 'converged': bool(conv),
            'profit_nominal': float(p_nom), 'profit_own': (None if p_own is None else float(p_own)),
            'q_integer': np.asarray(q_i), 'x_integer': np.asarray(x_i),
            'q_continuous': np.asarray(q_c), 'x_continuous': np.asarray(x_c),
            'integer_state': _effective_demands(q_i, x_i, products, substitution_rates),
            'continuous_state': _effective_demands(q_c, x_c, products, substitution_rates),
        }
    traces = dict(robist_result['phase1_traces'])
    product_params = {k: np.array([p[k] for p in products], dtype=np.float64)
                      for k in ('r', 'c', 'v', 's', 'mu', 'sigma', 'b')}

    n_distinct_solutions = len(set(robist_result['history']['minimax_idx']))
    n_omega_history = robist_result.get('n_omega_history', n_distinct_solutions)

    result = {
        'config': {
            'n_products': n,
            'shelf_space': shelf_space,
            'alpha': alpha,
            'seed': seed,
            'nonzero_substitutions': base_data['nonzero_substitutions'],
        },
        'robist_result': robist_result,
        'quality_metrics_robist': {
            'nominal_profit': nominal_profit,
            'robust_profit': robist_result['robust_profit'],
            'nominal_converged': robist_result['nominal_converged'],
            'robust_converged': robist_result['robust_converged'],
            'n_non_converged': robist_result['n_non_converged'],
            'PoR': por,
            'nominal_used_space': nominal_used_space,
            'robust_used_space': robust_used_space,
            'n_distinct_solutions': n_distinct_solutions,
            'n_omega_history': n_omega_history,
            'n_pool': int(len(robist_result['pool']['scenario_id'])),
            'robust_scenario_id': robist_result.get('robust_scenario_id'),
            'robust_profit_on_nominal': float(robust_profit_on_nominal),
            'bestnom_scenario_id': bestnom['scenario_id'],
            'bestnom_converged': bool(bestnom['converged']),
            'bestnom_profit_on_nominal': float(bestnom_profit_on_nominal),
            'bestnom_used_space': bestnom_used_space,
            'PoR_bestnom': por_bestnom,
            **ms_metrics,
            'theta_hat': float(theta_params['hat'][0]),
            'theta_lo': float(theta_params['lo'][0]),
            'theta_hi': float(theta_params['hi'][0]),
            'n_theta': theta_params['p'],
        },
        'eval_results': robist_result['eval_results'],
        'computational_metrics': {
            'total_time': robist_time,
        },
        'solutions_detail': solutions_detail,
        'product_params': product_params,
        'theta_params': theta_params,
        'phase1_traces': traces,
        'multistart': multistart,
    }

    return result


def _effective_demands(q, x, products, beta):
    from robist_dbalme_h.profit_model import _update_demands, latent_params
    mu = np.array([p['mu'] for p in products], dtype=np.float64)
    sigma = np.array([p['sigma'] for p in products], dtype=np.float64)
    mu_star, sigma_star = _update_demands(np.ascontiguousarray(q, dtype=np.float64),
                                          np.ascontiguousarray(x, dtype=np.float64),
                                          mu, sigma, *latent_params(mu, sigma),
                                          np.ascontiguousarray(beta, dtype=np.float64))
    return np.asarray(mu_star), np.asarray(sigma_star)


def save_results_csv(all_results, config, output_dir=None):
    import pandas as pd

    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "output" / "results"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in all_results:
        cfg = r['config']
        qm = r['quality_metrics_robist']
        cm = r['computational_metrics']
        n = cfg['n_products']

        row = {
            'n_products': n,
            'alpha': cfg['alpha'],
            'delta': 'real',
            'optimization_mode': 'theta',
            'seed': cfg['seed'],
            'cost_range': str(config['cost_range']),
            'salvage_range': str(config['salvage_range']),
            'shelf_space': cfg['shelf_space'],
            'nonzero_substitutions': cfg['nonzero_substitutions'],
            'nominal_converged': qm['nominal_converged'],
            'robust_converged': qm['robust_converged'],
            'n_non_converged': qm['n_non_converged'],
            'total_time': cm['total_time'],
            'nominal_profit': qm['nominal_profit'],
            'robust_profit': qm['robust_profit'],
            'nominal_used_space': qm['nominal_used_space'],
            'robust_used_space': qm['robust_used_space'],
            'PoR': qm['PoR'],
            'PoR_bestnom': qm['PoR_bestnom'],
            'robust_profit_on_nominal': qm['robust_profit_on_nominal'],
            'bestnom_profit_on_nominal': qm['bestnom_profit_on_nominal'],
            'bestnom_used_space': qm['bestnom_used_space'],
            'bestnom_converged': qm['bestnom_converged'],
            'PoR_ms': qm.get('PoR_ms'), 'PoR_msrob': qm.get('PoR_msrob'),
            'ms_profit_on_nominal': qm.get('ms_profit_on_nominal'), 'msrob_profit_on_nominal': qm.get('msrob_profit_on_nominal'),
            'ms_used_space': qm.get('ms_used_space'), 'msrob_used_space': qm.get('msrob_used_space'),
            'ms_converged': qm.get('ms_converged'), 'msrob_converged': qm.get('msrob_converged'),
            'ms_rho_star_valid': qm.get('ms_rho_star_valid'), 'msrob_rho_star_valid': qm.get('msrob_rho_star_valid'),
            'multistart_time': qm.get('multistart_time'),
            'theta_hat': qm.get('theta_hat'), 'theta_lo': qm.get('theta_lo'), 'theta_hi': qm.get('theta_hi'), 'n_theta': qm.get('n_theta'),
            'robust_scenario_id': qm.get('robust_scenario_id'),
            'bestnom_scenario_id': qm['bestnom_scenario_id'],
            'n_distinct_solutions': qm['n_distinct_solutions'],
            'n_omega_history': qm.get('n_omega_history', qm['n_distinct_solutions']),
            'n_pool': qm['n_pool'],
            'ms_scenario_id': qm.get('ms_scenario_id'), 'msrob_scenario_id': qm.get('msrob_scenario_id'),
            'n_multistart': qm.get('n_multistart'),
            'candidate_pool': 'l_star',
            'selection_criterion': 'min',
            'violation_strategy': 'RV',
            't_max': config['t_max'],
            'M_train': config['M_train'],
            'M_eval': config['eval_M'],
            'epsilon': config['epsilon'],
            'kappa': config['kappa'],
        }

        first_mmin = None
        for eval_type, ev in r.get('eval_results', {}).items():
            for metric, value in ev.items():
                if metric in ('profits', 'solution_names'):
                    continue
                if metric == 'm_min':
                    if first_mmin is None:
                        first_mmin = value
                    continue
                row[f'{metric}_{eval_type}'] = value
        row['m_min'] = first_mmin

        rows.append(row)

    df = pd.DataFrame(rows)

    robist_params = ['robust_scenario_id', 'bestnom_scenario_id', 'n_distinct_solutions',
                     'n_omega_history', 'n_pool', 'ms_scenario_id', 'msrob_scenario_id', 'n_multistart',
                     'candidate_pool',
                     'selection_criterion', 'violation_strategy', 't_max',
                     'M_train', 'M_eval', 'epsilon', 'kappa']
    eval_prefixes = ['nom_rho_star', 'rob_rho_star', 'bestnom_rho_star', 'ms_rho_star', 'msrob_rho_star'
    ]
    head_cols = [c for c in df.columns if c not in robist_params
                 and not any(c.startswith(f'{m}_') for m in eval_prefixes)
                 and c not in ('m_min',)]
    eval_cols_set = {c for c in df.columns if any(c.startswith(f'{m}_') for m in eval_prefixes)}
    eval_cols = []
    eval_types = []
    for c in df.columns:
        for p in eval_prefixes:
            if c.startswith(f'{p}_'):
                et = c[len(p) + 1:]
                if et not in eval_types:
                    eval_types.append(et)
    for et in eval_types:
        for p in eval_prefixes:
            col = f'{p}_{et}'
            if col in eval_cols_set:
                eval_cols.append(col)
    param_cols = [c for c in robist_params if c in df.columns]
    mmin_col = ['m_min'] if 'm_min' in df.columns else []

    df = df[head_cols + eval_cols + mmin_col + param_cols]
    filename = _make_filename(config, all_results)
    df.to_csv(output_dir / filename, index=False)
    _save_run_config(output_dir / filename, config, all_results, len(df.columns))
    print(f"\nResults written to {output_dir / filename}")


def _make_filename(config, all_results):
    category = PRODUCTS_PATH.stem.replace('_products', '')
    n = all_results[0]['config']['n_products']
    alphas_str = '-'.join(map(str, config['capacity_factors']))
    timestamp = run_timestamp()
    return f"{timestamp}_{category}_n{n}_theta_{_cost_label(config)}_a{alphas_str}_i{config['instances']}.csv"


def save_solutions_h5(result, output_dir=None, config=None):
    import h5py

    config = config or CONFIG
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "output" / "solutions"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = result['config']
    qm = result['quality_metrics_robist']
    pool = result['robist_result']['pool']
    path = output_dir / (Path(_make_filename(config, [result])).stem + '.h5')
    with h5py.File(path, 'a') as h5:
        g = h5.create_group(f"seed{cfg['seed']}_a{cfg['alpha']}")
        g.attrs['seed'] = int(cfg['seed'])
        g.attrs['alpha'] = float(cfg['alpha'])
        g.attrs['n_products'] = int(cfg['n_products'])
        g.attrs['shelf_space'] = float(cfg['shelf_space'])
        g.attrs['cost_range'] = str(config['cost_range'])
        g.attrs['salvage_range'] = str(config['salvage_range'])
        g.attrs['nominal_profit'] = float(qm['nominal_profit'])
        g.attrs['nominal_converged'] = bool(qm['nominal_converged'])
        g.attrs['robust_scenario_id'] = int(qm['robust_scenario_id'])
        g.attrs['robust_converged'] = bool(qm['robust_converged'])
        g.attrs['bestnom_scenario_id'] = int(qm['bestnom_scenario_id'])
        g.attrs['bestnom_converged'] = bool(qm['bestnom_converged'])
        p = g.create_group('pool')
        p.create_dataset('scenario_id', data=pool['scenario_id'])
        p.create_dataset('converged', data=pool['converged'])
        p.create_dataset('profit_nominal', data=pool['profit_nominal'])
        p.create_dataset('in_candidates', data=pool['in_candidates'])
        p.create_dataset('q', data=np.rint(pool['q']).astype(np.int32), compression='gzip')
        if pool.get('theta') is not None:
            p.create_dataset('theta', data=pool['theta'])
        if qm.get('theta_hat') is not None:
            g.attrs['theta_hat'] = float(qm['theta_hat']); g.attrs['theta_lo'] = float(qm['theta_lo']); g.attrs['theta_hi'] = float(qm['theta_hi'])
            tp = result['theta_params']
            tg = g.create_group('theta')
            tg.create_dataset('hat', data=tp['hat']); tg.create_dataset('lo', data=tp['lo']); tg.create_dataset('hi', data=tp['hi'])
            tg.create_dataset('L', data=tp['L']); tg.attrs['z'] = float(tp['z']); tg.attrs['delta'] = float(config['substitution_delta'])
            tg.create_dataset('variables', data=np.array(tp['variables'], dtype='S64'))
        pp = g.create_group('product_params')
        for key, arr in result['product_params'].items():
            pp.create_dataset(key, data=arr)
        ev = result['eval_results']
        for name, sol in result['solutions_detail'].items():
            sg = g.create_group(f'solutions/{name}')
            sg.attrs['scenario_id'] = -2 if sol['scenario_id'] is None else int(sol['scenario_id'])
            sg.attrs['converged'] = sol['converged']
            sg.attrs['profit_nominal'] = sol['profit_nominal']
            if sol['profit_own'] is not None:
                sg.attrs['profit_own'] = sol['profit_own']
            sg.create_dataset('q_integer', data=np.rint(sol['q_integer']).astype(np.int32))
            sg.create_dataset('x_integer', data=np.rint(sol['x_integer']).astype(np.int8))
            sg.create_dataset('q_continuous', data=sol['q_continuous'].astype(np.float64))
            sg.create_dataset('x_continuous', data=sol['x_continuous'].astype(np.float64))
            sg.create_dataset('mu_star_integer', data=sol['integer_state'][0])
            sg.create_dataset('sigma_star_integer', data=sol['integer_state'][1])
            sg.create_dataset('mu_star_continuous', data=sol['continuous_state'][0])
            sg.create_dataset('sigma_star_continuous', data=sol['continuous_state'][1])
            row = {'nominal': 'nom', 'robust': 'rob',
                   'bestnom': 'bestnom', 'ms': 'ms', 'msrob': 'msrob'}[name]
            for et, em in ev.items():
                sg.create_dataset(f'profit_test/{et}', data=em['profits'][em['solution_names'].index(row)])
        if result['multistart'] is not None:
            ms = result['multistart']
            mg = g.create_group('multistart')
            mg.attrs['seed'] = int(ms['seed'])
            mg.attrs['n_new'] = int(ms['n_new'])
            mg.attrs['time'] = float(ms['time'])
            for key in ('scenario_id', 'converged', 'profit_nominal', 'rho_star_valid'):
                mg.create_dataset(key, data=ms['pool'][key])
            if ms['pool'].get('theta') is not None:
                mg.create_dataset('theta', data=ms['pool']['theta'])
            mg.create_dataset('q', data=np.rint(ms['pool']['q']).astype(np.int32), compression='gzip')
        for sid, tr in result['phase1_traces'].items():
            _write_trace(g.create_group(f'pool/trace/{sid}'), tr)
        for name, sol in result['solutions_detail'].items():
            sid = sol['scenario_id']
            if sid is not None and sid in result['phase1_traces']:
                g[f'solutions/{name}/trace'] = g[f'pool/trace/{sid}']
            elif 'trace' in sol:
                _write_trace(g.create_group(f'solutions/{name}/trace'), sol['trace'])
        hist = result['robist_result']['history']
        hg = g.create_group('history')
        for key, values in hist.items():
            if key == 'action':
                hg.create_dataset(key, data=np.array(values, dtype='S8'))
            else:
                hg.create_dataset(key, data=np.asarray(values))
    return path


def _write_trace(tg, tr):
    tg.attrs['n_iterations'] = tr['n_iterations']
    tg.attrs['stop_reason'] = tr['stop_reason']
    tg.attrs['converged'] = tr['converged']
    for key in ('lambda_min', 'lambda_max', 'max_diff', 'q', 'mu_star', 'sigma_star'):
        tg.create_dataset(key, data=np.asarray(tr[key]))


def _cost_label(config):
    lo, hi = config['cost_range']
    return f"c{lo:.2f}-{hi:.2f}"


def _save_run_config(csv_path, config, all_results, n_columns):
    category = PRODUCTS_PATH.stem.replace('_products', '')
    payload = {
        'results_file': csv_path.name,
        'category': category,
        'n_products': int(all_results[0]['config']['n_products']),
        'n_instances': len(all_results),
        'n_columns': int(n_columns),
        'date': datetime.now().isoformat(timespec='seconds'),
        'config': {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.items()},
    }
    json_path = csv_path.with_name(f"config_{csv_path.stem[:15]}_{category}.json")
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding='utf-8')


def print_result_line(result):
    cfg = result['config']
    qm = result['quality_metrics_robist']
    cm = result['computational_metrics']
    ev = result.get('eval_results', {})
    conv = "C" if qm['nominal_converged'] and qm['robust_converged'] else "NC"

    real = ev['real']
    d_rho = real['rob_rho_star'] - real['nom_rho_star']
    print(f"  seed={cfg['seed']:5d}  {conv:2s}  PoR={qm['PoR']:+6.2f}%  "
          f"rho*_R - rho*_N = {d_rho:+8.3f}  "
          f"sols={qm['n_distinct_solutions']:2d}/{qm.get('n_omega_history', '?')}  "
          f"{cm['total_time']:.0f}s")


if __name__ == '__main__':
    print("=" * 70)
    print("ROBIST-DBALME-H")
    print(f"  Capacity levels: {CONFIG['capacity_factors']}")
    print(f"  Instances per capacity level: {CONFIG['instances']}")
    print(f"  Test scenarios: {CONFIG['eval_M']}")
    print("=" * 70)

    base_data = preload_csv_data(PRODUCTS_PATH, SUBSTITUTIONS_PATH)
    print(f"  n={base_data['n']}, nonzero substitution rates={base_data['nonzero_substitutions']}")

    begin_run()
    all_results = []

    for alpha in CONFIG['capacity_factors']:
        print(f"\n--- ALPHA = {alpha} ---")
        for i in range(CONFIG['instances']):
            seed = CONFIG['base_seed'] + i * CONFIG['seed_step']
            result = run_single_robist_test(base_data, seed, CONFIG, alpha)
            all_results.append(result)
            save_solutions_h5(result)
            print_result_line(result)

    save_results_csv(all_results, CONFIG)

    for alpha in CONFIG['capacity_factors']:
        pors = [r['quality_metrics_robist']['PoR'] for r in all_results if r['config']['alpha'] == alpha]
        if len(pors) > 1:
            por_q = np.percentile(pors, [25, 50, 75])
            print(f"\nalpha={alpha} ({len(pors)} instances)  PoR: {por_q[1]:.2f}% [{por_q[0]:.2f}%; {por_q[2]:.2f}%]")

    print("\nDone.")
