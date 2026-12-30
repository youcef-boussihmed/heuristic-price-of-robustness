# Code and data for "How heuristic search shapes the price of robustness in assortment and inventory planning under uncertain substitution"

This repository contains the code, the instances and the results of the numerical experiments of the paper:

> Y. Boussihmed and R. Alikhani. How heuristic search shapes the price of robustness in assortment and inventory planning under uncertain substitution.

The code implements two existing methods and combines them:

- the DBALME-H heuristic for the capacitated assortment problem with stochastic demand and substitution, from A. Hübner, H. Kuhn and S. Kühn (2016). An efficient algorithm for capacitated assortment planning with stochastic demand and substitution. *European Journal of Operational Research*, 250(2), 505-520.
- the ROBIST algorithm, from J. Starreveld, G. Jin, D. den Hertog and R. J. A. Laeven (2026). ROBIST: Robust optimization by iterative scenario sampling and statistical testing. *Computers & Operations Research*, 185, 107260.

## Contents

- `run_experiments.py`: runs the experiments for one product category. The category and the settings are set at the top of the file.
- `robist_dbalme_h/profit_model.py`: expected profit under stochastic demand and substitution.
- `robist_dbalme_h/dbalme_h.py`: the DBALME-H heuristic.
- `robist_dbalme_h/robist.py`: the ROBIST procedure applied to DBALME-H.
- `robist_dbalme_h/instance_loader.py`: reads the instance files and draws the costs.
- `robist_dbalme_h/normal_distribution.py`: standard normal functions for compiled code, equivalent to `scipy.stats.norm`. The quantile follows the Cephes `ndtri` algorithm used by SciPy.
- `instances/`: the eleven product categories. For each category, `_products.csv` gives the price, the mean and the standard deviation of weekly demand of each product, `_mnl_substitutions.csv` the estimated substitution shares, which the code rescales so that each row sums to 1 − δ, and `_mnl_theta.npz` the estimated parameters of the multinomial logit model and their covariance matrix.
- `results/`: the results reported in the paper, one file per category and one row per instance (5 capacity levels, 50 seeds). `main` is the main design, `relaxed_costs` the wider cost range, `delta_0.25` and `delta_0.55` the two other no-purchase shares, and `alternative_rounding` the alternative rounding rule.

In the result files, the prefixes `nom`, `rob`, `bestnom`, `ms` and `msrob` refer to the solutions N, R, C, P and PR of the paper. The profit at the estimated substitution matrix is given by `nominal_profit` for the solution N and by the columns ending in `_profit_on_nominal` for the others; the columns ending in `_rho_star_real` give the certified threshold on the test set. The columns starting with `PoR` are percentages of the nominal profit; the PoR of the paper, in profit units, is `nominal_profit - robust_profit_on_nominal`.

## Data

The instances are derived from the dunnhumby dataset "The Complete Journey", available at https://www.dunnhumby.com/source-files/. The original dataset is not included. Product identifiers are replaced by the position of the product in the category, starting from 0.

## Requirements

Python 3.10 or later, with numpy, pandas, scipy, numba, tqdm and h5py.

## Usage

```
python run_experiments.py
```

The results are written to `output/`. The paper uses 50 instances per capacity level (`'instances': 50`). The other designs use `'cost_range': (0.1, 0.6)`, `'substitution_delta': 0.25` or `0.55`, and `'rounding': 'marginal'`.
