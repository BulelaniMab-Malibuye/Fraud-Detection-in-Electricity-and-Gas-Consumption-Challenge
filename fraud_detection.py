import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")

client_train = pd.read_csv('/mnt/user-data/uploads/client_train.csv')
client_test = pd.read_csv('/mnt/user-data/uploads/client_test.csv')

def agg_invoices_chunked(filepath, chunksize=200000):
    agg_dict = {}
    chunk_num = 0
    for chunk in pd.read_csv(filepath, low_memory=False, chunksize=chunksize):
        chunk_num += 1
        if chunk_num % 5 == 0:
            print(f"  chunk {chunk_num}...")
        chunk['counter_statue'] = pd.to_numeric(chunk['counter_statue'], errors='coerce').fillna(0).astype(np.int8)
        chunk['is_elec'] = (chunk['counter_type'] == 'ELEC').astype(np.int8)
        chunk['total_cons'] = (chunk['consommation_level_1'].astype(np.int32) +
                               chunk['consommation_level_2'].astype(np.int32) +
                               chunk['consommation_level_3'].astype(np.int32) +
                               chunk['consommation_level_4'].astype(np.int32))
        chunk['index_diff'] = (chunk['new_index'] - chunk['old_index']).astype(np.int32)
        for cid, grp in chunk.groupby('client_id'):
            tc = grp['total_cons'].values
            idiff = grp['index_diff'].values
            if cid not in agg_dict:
                agg_dict[cid] = [0,0,-999999,999999,0,0,0,0,0,0,set(),set(),0,0,0,0,0,0]
            d = agg_dict[cid]
            d[0] += tc.sum()
            d[1] += (tc.astype(np.int64) ** 2).sum()
            d[2] = max(d[2], tc.max())
            d[3] = min(d[3], tc.min())
            d[4] += len(grp)
            d[5] += grp['months_number'].sum()
            d[6] += idiff.sum()
            d[7] += (idiff.astype(np.int64) ** 2).sum()
            d[8] += (grp['counter_statue'] != 0).sum()
            d[9] += (grp['reading_remarque'] != 0).sum()
            d[10].update(grp['tarif_type'].unique())
            d[11].update(grp['counter_number'].unique())
            d[12] += grp['is_elec'].sum()
            d[13] += grp['counter_coefficient'].sum()
            d[14] += grp['consommation_level_1'].sum()
            d[15] += grp['consommation_level_2'].sum()
            d[16] += grp['consommation_level_3'].sum()
            d[17] += grp['consommation_level_4'].sum()
        del chunk
    print(f"  {len(agg_dict)} clients aggregated")
    rows = []
    for cid, d in agg_dict.items():
        n = d[4]
        avg_c = d[0] / n
        std_c = np.sqrt(max(d[1]/n - avg_c**2, 0))
        avg_i = d[6] / n
        std_i = np.sqrt(max(d[7]/n - avg_i**2, 0))
        sc = d[0]
        rows.append({
            'client_id': cid,
            'invoice_count': n,
            'avg_cons': avg_c, 'std_cons': std_c,
            'max_cons': d[2], 'min_cons': d[3], 'sum_cons': sc,
            'avg_months': d[5]/n,
            'avg_idiff': avg_i, 'std_idiff': std_i,
            'bad_statue': d[8], 'bad_reading': d[9],
            'bad_statue_ratio': d[8]/n, 'bad_reading_ratio': d[9]/n,
            'n_tarif': len(d[10]), 'n_counter': len(d[11]),
            'elec_ratio': d[12]/n, 'avg_coeff': d[13]/n,
            'l1_ratio': d[14]/(sc+1), 'l2_ratio': d[15]/(sc+1),
            'l3_ratio': d[16]/(sc+1), 'l4_ratio': d[17]/(sc+1),
            'cons_cv': std_c/(avg_c+1),
            'idiff_cv': std_i/(abs(avg_i)+1),
        })
    return pd.DataFrame(rows)

print("Aggregating train invoices...")
train_inv = agg_invoices_chunked('/mnt/user-data/uploads/invoice_train.csv')
print("Aggregating test invoices...")
test_inv = agg_invoices_chunked('/mnt/user-data/uploads/invoice_test.csv')

ref_date = pd.Timestamp('2019-12-31')
for df in [client_train, client_test]:
    df['creation_date'] = pd.to_datetime(df['creation_date'], dayfirst=True, errors='coerce')
    df['client_age_days'] = (ref_date - df['creation_date']).dt.days
    df['creation_year'] = df['creation_date'].dt.year

train = client_train.merge(train_inv, on='client_id', how='left')
test = client_test.merge(test_inv, on='client_id', how='left')
del train_inv, test_inv, client_train, client_test

drop_cols = ['client_id', 'creation_date', 'target']
feat_cols = [c for c in train.columns if c not in drop_cols]
X = train[feat_cols].fillna(-1)
y = train['target'].fillna(0)
X_test = test[feat_cols].fillna(-1)

print(f"\nFeatures: {len(feat_cols)}")
print(f"Train: {len(X)}, Test: {len(X_test)}")
print(f"Fraud rate: {y.mean():.4f} ({int(y.sum())} fraud)")

params = {
    'objective': 'binary', 'metric': 'auc',
    'learning_rate': 0.05, 'num_leaves': 63,
    'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 5,
    'reg_alpha': 0.1, 'reg_lambda': 1.0,
    'scale_pos_weight': (y == 0).sum() / (y == 1).sum(),
    'verbose': -1, 'n_jobs': 2,
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))
cv_aucs = []
last_model = None

print("\nTraining 5-fold CV LightGBM...")
for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    dtrain = lgb.Dataset(X.iloc[tr_idx], label=y.iloc[tr_idx])
    dval = lgb.Dataset(X.iloc[val_idx], label=y.iloc[val_idx], reference=dtrain)
    model = lgb.train(
        params, dtrain, num_boost_round=1000, valid_sets=[dval],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(999)]
    )
    oof_preds[val_idx] = model.predict(X.iloc[val_idx])
    test_preds += model.predict(X_test) / 5
    fold_auc = roc_auc_score(y.iloc[val_idx], oof_preds[val_idx])
    cv_aucs.append(fold_auc)
    last_model = model
    print(f"  Fold {fold+1}: AUC = {fold_auc:.4f}  (best iter: {model.best_iteration})")

oof_auc = roc_auc_score(y, oof_preds)
print(f"\nOOF AUC:  {oof_auc:.4f}")
print(f"Mean CV:  {np.mean(cv_aucs):.4f} +/- {np.std(cv_aucs):.4f}")

sub = pd.DataFrame({'client_id': test['client_id'], 'target': test_preds})
sub.to_csv('/home/claude/submission.csv', index=False)
print(f"\nSubmission saved: {len(sub)} rows")
print(sub.head())

imp = pd.DataFrame({'feature': feat_cols, 'importance': last_model.feature_importance('gain')}).sort_values('importance', ascending=False)
print("\nTop 20 Features:")
print(imp.head(20).to_string())
imp.to_csv('/home/claude/feature_importance.csv', index=False)
