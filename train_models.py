"""
Nested spatial block cross-validation (3 km UTM blocks) for Dosemealti land valuation.
Compares Ridge (linear baseline), Random Forest, XGBoost, and LightGBM on log(unit_tl_m2).

Input:  regression_dataset.csv
Output: model_comparison.csv, best_model.joblib, oof_predictions.csv,
        oof_predictions.gpkg, shap_summary.png
"""

import inspect
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


TR_MAP = str.maketrans('ğĞüÜşŞıİöÖçÇ', 'gGuUsSiIoOcC')


def sanitize_col(name: str) -> str:
    """Convert column names to ASCII alphanumeric + underscores (prevents LightGBM JSON errors)."""
    cleaned = name.translate(TR_MAP)
    cleaned = re.sub(r'[^A-Za-z0-9_]+', '_', cleaned).strip('_')
    return cleaned


def make_group_kfold(n_splits: int, shuffle: bool = False, random_state: int = 42):
    """Compatible with both scikit-learn <1.6 and >=1.6."""
    sig = inspect.signature(GroupKFold.__init__)
    if 'shuffle' in sig.parameters:
        return GroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state if shuffle else None)
    return GroupKFold(n_splits=n_splits)


def main():
    d = pd.read_csv('regression_dataset.csv', dtype={'ilan_no': str})

    # Distinguish "unspecified" (0.0 on zoned plots) from "unzoned agricultural" (0.0 on Tarla/Bag-Bahce)
    ag_mask = d['imar_durumu'].isin(['Tarla', 'Bağ-Bahçe'])
    for col in ['kaks_emsal', 'gabari_m']:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors='coerce')
            d.loc[(~ag_mask) & (d[col] == 0), col] = np.nan

    # Drop IDs, leakage columns, raw target/coords, and non-feature metadata
    drop_cols = [
        'ilan_no', 'ilan_tarihi', 'url', 'mahalle', 'fiyat_tl', 'unit_tl_m2',
        'kimden', 'toplayan', 'veri_kontrol', 'latitude', 'longitude', 'x', 'y',
    ]
    X_raw = d.drop(columns=drop_cols, errors='ignore')
    X = pd.get_dummies(X_raw, columns=['imar_durumu', 'tapu_durumu'], dtype=int)
    X.columns = [sanitize_col(c) for c in X.columns]

    # Verify all feature columns are strictly numeric
    non_num = X.select_dtypes(exclude=[np.number]).columns.tolist()
    assert not non_num, f"Non-numeric columns left in X: {non_num}"

    # Fill missing values with -1 for tree models (cleanly separates unspecified zoned=-1 from ag=0)
    X_trees = X.fillna(-1)
    y = np.log(d['unit_tl_m2'].values)

    # 3 km spatial blocks in UTM 36N
    blocks = (d['x'] // 3000).astype(int).astype(str) + '_' + (d['y'] // 3000).astype(int).astype(str)
    outer = make_group_kfold(n_splits=5, shuffle=True, random_state=42)

    print(f"Dataset: {len(d)} parcels | {X.shape[1]} features | {blocks.nunique()} spatial 3 km blocks")
    for fold_idx, (_, te) in enumerate(outer.split(X, y, blocks), start=1):
        print(f"  Outer fold {fold_idx}: n={len(te):3d} | mean={d['unit_tl_m2'].iloc[te].mean():,.0f} TL/m2")

    # Define linear baseline + 3 tree ensembles
    ridge_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', Ridge()),
    ])

    models = {
        'Ridge (Baseline)': (
            ridge_pipe,
            {'model__alpha': [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]},
            X,  # keep NaN for median imputer inside pipeline
        ),
        'Random Forest': (
            RandomForestRegressor(random_state=42, n_jobs=1),
            {'n_estimators': [300, 600], 'max_depth': [None, 8, 14],
             'min_samples_leaf': [1, 2, 4], 'max_features': [0.3, 0.5, 0.8]},
            X_trees,
        ),
        'XGBoost': (
            XGBRegressor(random_state=42, n_jobs=1),
            {'n_estimators': [200, 400, 700], 'max_depth': [2, 3, 4, 6],
             'learning_rate': [0.01, 0.03, 0.08], 'subsample': [0.7, 0.9],
             'colsample_bytree': [0.5, 0.8], 'min_child_weight': [1, 3, 6]},
            X_trees,
        ),
        'LightGBM': (
            LGBMRegressor(random_state=42, n_jobs=1, verbose=-1, subsample_freq=1),
            {'n_estimators': [200, 400, 700], 'num_leaves': [7, 15, 31],
             'learning_rate': [0.01, 0.03, 0.08], 'min_child_samples': [5, 10, 20],
             'subsample': [0.7, 0.9], 'colsample_bytree': [0.5, 0.8]},
            X_trees,
        ),
    }

    def run_search(model, grid):
        n_combos = int(np.prod([len(v) for v in grid.values()]))
        return RandomizedSearchCV(
            model,
            grid,
            n_iter=min(20, n_combos),
            cv=make_group_kfold(n_splits=4, shuffle=False),
            scoring='neg_mean_squared_error',
            random_state=42,
            n_jobs=-1,
        )

    rows = []
    oof_store = {}
    for name, (model, grid, X_in) in models.items():
        pred_log = np.zeros(len(y))
        for tr, te in outer.split(X_in, y, blocks):
            s = run_search(model, grid).fit(X_in.iloc[tr], y[tr], groups=blocks.iloc[tr])
            pred_log[te] = s.predict(X_in.iloc[te])

        pred_tl = np.exp(pred_log)
        actual_tl = d['unit_tl_m2'].values
        oof_store[name] = (pred_log, pred_tl)

        rows.append({
            'model': name,
            'R2': r2_score(actual_tl, pred_tl),
            'RMSE_TL_m2': mean_squared_error(actual_tl, pred_tl) ** 0.5,
            'MAE_TL_m2': mean_absolute_error(actual_tl, pred_tl),
            'R2_log': r2_score(y, pred_log),
            'median_abs_pct_error': np.median(np.abs(pred_tl / actual_tl - 1)) * 100,
            'within_15pct': np.mean(np.abs(pred_tl / actual_tl - 1) <= 0.15) * 100,
        })
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows).sort_values('RMSE_TL_m2').round(3)
    table.to_csv('model_comparison.csv', index=False)
    print("\n=== Nested Spatial CV Model Comparison ===")
    print(table.to_string(index=False))

    # Refit best model on full dataset
    best_name = table['model'].iloc[0]
    best_model_proto, best_grid, X_best = models[best_name]
    s = run_search(best_model_proto, best_grid).fit(X_best, y, groups=blocks)

    joblib.dump(
        {
            'model': s.best_estimator_,
            'features': list(X_best.columns),
            'name': best_name,
            'log_target': True,
            'zoned_zero_as_minus1': best_name != 'Ridge (Baseline)',
        },
        'best_model.joblib',
    )
    print(f"\nBEST MODEL: {best_name} | params: {s.best_params_}")

    # Save out-of-fold predictions & residuals for QGIS mapping and residual Moran's I
    best_pred_log, best_pred_tl = oof_store[best_name]
    oof_df = d[['ilan_no', 'mahalle', 'imar_durumu', 'alan_m2', 'latitude', 'longitude', 'x', 'y']].copy()
    oof_df['actual_tl_m2'] = d['unit_tl_m2'].round(2)
    oof_df['pred_tl_m2'] = np.round(best_pred_tl, 2)
    oof_df['residual_tl_m2'] = np.round(oof_df['actual_tl_m2'] - oof_df['pred_tl_m2'], 2)
    oof_df['log_residual'] = np.round(y - best_pred_log, 4)
    oof_df['abs_pct_error'] = np.round(np.abs(best_pred_tl / d['unit_tl_m2'] - 1) * 100, 2)
    oof_df.to_csv('oof_predictions.csv', index=False, encoding='utf-8')

    oof_gdf = gpd.GeoDataFrame(
        oof_df,
        geometry=gpd.points_from_xy(oof_df['x'], oof_df['y']),
        crs=32636,
    )
    oof_gdf.to_file('oof_predictions.gpkg', driver='GPKG')
    print("Saved oof_predictions.csv & oof_predictions.gpkg")

    # SHAP explainability plot (for best tree model; falls back to best tree if Ridge wins)
    if best_name == 'Ridge (Baseline)':
        tree_name = table[table['model'] != 'Ridge (Baseline)']['model'].iloc[0]
        tree_proto, tree_grid, X_tree = models[tree_name]
        tree_est = run_search(tree_proto, tree_grid).fit(X_tree, y, groups=blocks).best_estimator_
        sv = shap.TreeExplainer(tree_est).shap_values(X_tree)
        shap_X = X_tree
    else:
        sv = shap.TreeExplainer(s.best_estimator_).shap_values(X_best)
        shap_X = X_best

    shap.summary_plot(sv, shap_X, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig('shap_summary.png', dpi=200)
    print("Saved shap_summary.png")


if __name__ == '__main__':
    main()
