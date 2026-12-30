import copy

import numpy as np
import pandas as pd

SALVAGE_NESTED = 'U(0,c)'


def make_instance(base_data, seed, alpha, cost_range=(0.60, 0.95), salvage_range=SALVAGE_NESTED):
    """Draws the unit cost and the salvage value of each product from the seed, and sets the shelf capacity to alpha
    times the total mean demand."""
    products = copy.deepcopy(base_data['base_products'])
    rng = np.random.RandomState(seed)
    nested = salvage_range == SALVAGE_NESTED
    for p in products:
        cost_ratio = rng.uniform(cost_range[0], cost_range[1])
        p['c'] = cost_ratio * p['r']
        if nested:
            p['v'] = rng.uniform(0.0, p['c'])
        else:
            salvage_ratio = rng.uniform(salvage_range[0], salvage_range[1])
            p['v'] = salvage_ratio * p['r']
        p['s'] = 0.0
    shelf_space = alpha * base_data['total_mean_demand']
    return products, shelf_space


def load_instance_from_csv(products_file, substitutions_file,
                           capacity_factor=0.9,
                           impute_sigma=True,
                           no_purchase_delta=None):
    print("Loading instance from CSV files...")

    df_products = pd.read_csv(products_file)

    required_cols = ['product_id', 'mean_demand', 'std_demand', 'price']
    missing_cols = [col for col in required_cols if col not in df_products.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in {products_file}: {missing_cols}")

    initial_count = len(df_products)
    print(f"   Products read: {initial_count}")

    df_products_filtered = df_products[df_products['mean_demand'] > 0].copy()

    valid_sigma_mask = (df_products_filtered['std_demand'] > 0) & (df_products_filtered['mean_demand'] > 0)
    missing_sigma_mask = df_products_filtered['std_demand'] <= 0
    if not impute_sigma and missing_sigma_mask.any():
        raise ValueError(f"{int(missing_sigma_mask.sum())} product(s) with std_demand <= 0 in {products_file} "
                         "(no imputation requested)")
    sigma_replaced = missing_sigma_mask.sum()

    if sigma_replaced > 0:
        cv_pooled = (df_products_filtered.loc[valid_sigma_mask, 'std_demand']
                     / df_products_filtered.loc[valid_sigma_mask, 'mean_demand']).median()
        imputed_sigma = cv_pooled * df_products_filtered.loc[missing_sigma_mask, 'mean_demand']
        df_products_filtered.loc[missing_sigma_mask, 'std_demand'] = imputed_sigma
        print(f"   {sigma_replaced} product(s) with std_demand <= 0: imputed (pooled CV = {cv_pooled:.4f})")

    filtered_count = initial_count - len(df_products_filtered)

    if filtered_count > 0:
        print(f"   {filtered_count} product(s) removed (mean_demand <= 0)")
        print(f"   Products kept: {len(df_products_filtered)}")

    if len(df_products_filtered) == 0:
        raise ValueError("No valid product after filtering")

    df_products = df_products_filtered

    products = []
    product_id_to_index = {}

    for idx, row in df_products.iterrows():
        product_id = row['product_id']

        products.append({
            'r': row['price'],
            'mu': row['mean_demand'],
            'sigma': row['std_demand'],
            'b': 1.0
        })

        product_id_to_index[product_id] = len(products) - 1

    n = len(products)

    df_substitutions = pd.read_csv(substitutions_file)

    required_sub_cols = ['substitute', 'product', 'ratio', 'substitute_demand', 'type']
    missing_sub_cols = [col for col in required_sub_cols if col not in df_substitutions.columns]
    if missing_sub_cols:
        raise ValueError(f"Missing columns in {substitutions_file}: {missing_sub_cols}")

    print(f"   Substitution rows read: {len(df_substitutions)}")

    initial_sub_count = len(df_substitutions)
    df_substitutions = df_substitutions[df_substitutions['type'] == 'substitution'].copy()
    filtered_sub_count = initial_sub_count - len(df_substitutions)

    for col in ['substitute', 'product']:
        df_substitutions[col] = pd.to_numeric(df_substitutions[col], errors='coerce')

    if filtered_sub_count > 0:
        print(f"   Substitution rows kept: {len(df_substitutions)}")

    substitution_rates = np.zeros((n, n))

    df_valid = df_substitutions[
        (df_substitutions['substitute'].isin(product_id_to_index.keys())) &
        (df_substitutions['product'].isin(product_id_to_index.keys())) &
        (df_substitutions['substitute_demand'] > 0)
        ].copy()

    substitutions_ignored = len(df_substitutions) - len(df_valid)

    if len(df_valid) > 0:
        df_valid['i'] = df_valid['product'].map(product_id_to_index)
        df_valid['j'] = df_valid['substitute'].map(product_id_to_index)

        rates_nominal = df_valid['ratio'].astype(float).values
        rates_nominal = np.where(rates_nominal > 1.0, rates_nominal / 100.0, rates_nominal)
        rates_nominal = np.clip(rates_nominal, 0.0, 1.0)

        indices_i = df_valid['i'].values
        indices_j = df_valid['j'].values
        substitution_rates[indices_i, indices_j] = rates_nominal

        substitutions_applied = len(df_valid)
    else:
        substitutions_applied = 0

    print(f"   Substitution rates set: {substitutions_applied}")
    if substitutions_ignored > 0:
        print(f"   Substitution rows ignored: {substitutions_ignored} (unknown product or invalid data)")

    row_sums = substitution_rates.sum(axis=1)
    if no_purchase_delta is not None:
        factor = np.where(row_sums > 0, (1.0 - no_purchase_delta) / np.where(row_sums > 0, row_sums, 1.0), 0.0)
        substitution_rates *= factor[:, np.newaxis]
        print(f"   Rows scaled to sum to 1 - delta = {1 - no_purchase_delta:.2f} (row sums in the CSV: "
              f"min={row_sums.min():.4f}, max={row_sums.max():.4f})")
    else:
        overflow_mask = row_sums > 1.0
        normalized_rows = overflow_mask.sum()
        if normalized_rows > 0:
            overflow_sums = row_sums[overflow_mask]
            print(f"   Normalization: {normalized_rows} rows with a sum above 1")
            print(f"      Row sums: min={overflow_sums.min():.6f}, max={overflow_sums.max():.6f}, "
                  f"mean={overflow_sums.mean():.6f}")
            substitution_rates[overflow_mask] /= row_sums[overflow_mask, np.newaxis]

    total_mean_demand = sum(p['mu'] for p in products)
    shelf_space = capacity_factor * total_mean_demand

    print(f"   Capacity: S = {capacity_factor} x {total_mean_demand:.1f} = {shelf_space:.1f}")

    metadata = {
        'source': 'real_data_csv',
        'products_file': products_file,
        'substitutions_file': substitutions_file,
        'n_products': n,
        'n_products_initial': initial_count,
        'n_products_filtered': filtered_count,
        'total_mean_demand': total_mean_demand,
        'shelf_space': shelf_space,
        'capacity_factor': capacity_factor,
        'n_substitutions': substitutions_applied,
        'substitution_density': substitutions_applied / (n * (n - 1)) if n > 1 else 0,
    }

    print(f"Instance loaded: {n} products, {substitutions_applied} substitution rates\n")

    return products, substitution_rates, shelf_space, metadata