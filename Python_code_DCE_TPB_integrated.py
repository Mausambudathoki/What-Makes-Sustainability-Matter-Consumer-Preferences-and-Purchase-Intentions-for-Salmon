"""Salmon consumer preferences: panel mixed logit verification

Author and responsible researcher: Dr Mausam Budhathoki
Companion code for the article:
Environmental Information and Consumer Preferences for Salmon:
Integrating the Theory of Planned Behaviour and Discrete Choice Modelling.

Scope: full-sample integrated and environmental attribute interaction models
(M2 and M3), design diagnostics, respondent-robust inference, and comparison
with stored 256-draw estimates. Cross-validation and the original R analyses
are not executed by this script.

Run: Python_code_DCE_TPB_integrated.py
Keep DCE_TPB_integrated_final.xlsx in the same directory as this script,
or specify another dataset location using --data. See README.txt.
"""

# Limit numerical-library threads before importing NumPy or SciPy.
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(key, '1')
import argparse
import json
import time
import platform
import hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import scipy
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc, chi2, norm
from scipy.optimize import minimize

# 1. Model variables and parameter ordering
# The first ten columns are product attributes and the opt-out indicator.
# The final two BASE columns are psychological interactions.
BASE = [
    'organic',
    'wild',
    'eco_label',
    'nudge',
    'low_carbon',
    'medium_carbon',
    'price10',
    'position2',
    'position3',
    'optout',
    'trust_eco',
    'int_low'
]
RANDOM = ['organic', 'eco_label', 'nudge', 'low_carbon', 'medium_carbon']
PSY = ['ATT_z', 'SN_z', 'PBC_z', 'TRUST_z', 'INT_z']
PAIRS = [(a, b) for a in ('organic', 'wild', 'eco_label', 'nudge') for b in ('low_carbon', 'medium_carbon')]
EXTRA = [a + '_x_' + b for a, b in PAIRS]
NR = len(RANDOM)
RIDX = [BASE.index(a) for a in RANDOM]


# 2. Input validation and panel construction


def require(ok, msg):
    """Raise a clear error if an input or numerical validation fails."""
    if not ok:
        raise ValueError(msg)


def prepare(df, empirical):
    """Validate long-format choice data and construct respondent-by-task arrays.

    X has dimensions (respondents, tasks, alternatives, regressors).
    Y contains one chosen-alternative indicator per alternative. Prices
    are centred at 180 DKK/kg internally, leaving the opt-out at zero."""
    df = df.copy()
    required = ['id', 'choice_id', 'chosen', 'price'] + BASE[:10] + PSY
    require(set(required) <= set(df), f'Missing columns: {set(required) - set(df)}')
    require(not df[required].drop(columns='price').isna().any().any(), 'Missing inputs')
    nums = list(dict.fromkeys(['chosen', 'price'] + BASE[:10] + PSY))
    for a in nums:
        df[a] = pd.to_numeric(df[a], errors='raise')
    require(np.isfinite(df[nums].drop(columns='price').to_numpy()).all(), 'Nonfinite inputs')
    for a in ['chosen'] + [a for a in BASE[:10] if a != 'price10']:
        require(df[a].isin([0, 1]).all(), f'Invalid binary {a}')
        df[a] = df[a].astype(int)
    out = df.optout.eq(1)
    require(df.price.isna().equals(out), 'Price missingness must match opt-out')
    require(
        np.allclose(df.loc[~out, 'price10'], df.loc[~out, 'price'] / 10),
        'Price scale mismatch'
    )
    require(
        (df.loc[out, BASE[:6] + ['position2', 'position3', 'price10']] == 0).all().all(),
        'Nonzero opt-out attributes'
    )
    for a, b in [('organic', 'wild'), ('eco_label', 'nudge'), ('low_carbon', 'medium_carbon')]:
        require((df[a] + df[b] <= 1).all(), f'Overlapping levels {a}, {b}')
    require((df.position2 + df.position3 + df.optout <= 1).all(), 'Invalid position coding')
    df['position'] = 1 + df.position2 + 2 * df.position3 + 3 * df.optout
    g = df.groupby(['id', 'choice_id']).agg(
        rows=('chosen', 'size'),
        chosen=('chosen', 'sum'),
        positions=('position', 'nunique')
    )
    require(((g.rows == 4) & (g.chosen == 1) & (g.positions == 4)).all(), 'Invalid choice sets')
    require((df.groupby('id')[PSY].nunique() == 1).all().all(), 'Scores vary within respondent')
    counts = df.groupby('id').size()
    require(counts.nunique() == 1, 'Expected balanced panel')
    n = len(counts)
    t = int(counts.iloc[0] // 4)
    if empirical:
        require((n, t, len(g)) == (352, 12, 4224), 'Unexpected empirical sample')
        require(df.loc[~out, 'price'].isin([150, 170, 190, 210]).all(), 'Unexpected price')
    df = df.sort_values(['id', 'choice_id', 'position']).reset_index(drop=True)
    df['price10'] = np.where(df.optout == 1, 0.0, df.price10 - 18.0)
    df['trust_eco'] = df.TRUST_z * df.eco_label
    df['int_low'] = df.INT_z * df.low_carbon
    for a, b in PAIRS:
        df[a + '_x_' + b] = df[a] * df[b]
    x = df[BASE + EXTRA].to_numpy(float).reshape(n, t, 4, -1)
    y = df.chosen.to_numpy(float).reshape(n, t, 4)
    if empirical:
        require(
            (np.diff(x[:, :, :3, BASE.index('price10')], axis=2) > 0).all(),
            'Nonascending prices'
        )
    print(f'Validated {n} respondents, {n * t} choice tasks.', flush=True)
    return (df, x, y)


# 3. Experimental-design diagnostics


def audit(df, x, out, empirical):
    """Export the implemented design, attribute frequencies and matrix ranks.

    Within-task differences include the opt-out alternative. Full column
    rank is not evidence that price and position are independently randomised."""
    raw = x[:, :, :, :10].reshape(-1, 4, 10)
    _, idx = np.unique(raw.reshape(len(raw), -1), axis=0, return_index=True)
    idx = np.sort(idx)
    ii = (idx[:, None] * 4 + np.arange(3)).ravel()
    p = df.iloc[ii].copy()
    p['production'] = np.where(
        p.organic == 1,
        'organic',
        np.where(p.wild == 1, 'wild', 'conventional')
    )
    p['label'] = np.where(p.eco_label == 1, 'eco', np.where(p.nudge == 1, 'visual', 'none'))
    p['carbon'] = np.where(
        p.low_carbon == 1,
        'low',
        np.where(p.medium_carbon == 1, 'medium', 'high')
    )
    keys = ['production', 'label', 'carbon', 'price']
    p['design_index'] = np.repeat(np.arange(1, len(idx) + 1), 3)
    p['profile_occurrences'] = p.groupby(keys)['position'].transform('size')
    cols = ['design_index', 'position'] + keys + ['profile_occurrences'] + [a for a in [
        'block',
        'design_set',
        'current_set',
        'production_method',
        'label_presentation',
        'carbon_footprint_label'
    ] if a in p]
    p[cols].to_csv(out / 'design_profile_slots.csv', index=False)
    p.loc[p.profile_occurrences > 1, cols].to_csv(out / 'repeated_design_profiles.csv', index=False)
    pd.DataFrame([dict(
        choice_designs=len(idx),
        product_slots=len(p),
        unique_profiles=len(p[keys].drop_duplicates())
    )]).to_csv(out / 'design_counts.csv', index=False)
    tabs = []
    for a in ['production', 'label', 'carbon', 'price']:
        v = pd.crosstab(p[a], p.position).reindex(columns=[1, 2, 3], fill_value=0)
        v['total'] = v.sum(1)
        v = v.reset_index().rename(columns={a: 'level'})
        v.insert(0, 'attribute', a)
        tabs.append(v)
    pd.concat(tabs, ignore_index=True).to_csv(out / 'design_balance.csv', index=False)
    for a in ['production', 'label']:
        pd.crosstab(p[a], p.carbon).to_csv(out / f'{a}_carbon_support.csv')
    if empirical:
        require(len(idx) == 24 and len(p) == 72, 'Unexpected number of choice designs/slots')
    ranks = []
    for label, k in [('integrated', len(BASE)), ('interaction', len(BASE) + len(EXTRA))]:
        a = (x[:, :, 1:, :k] - x[:, :, :1, :k]).reshape(-1, k)
        s = np.linalg.svd(a, compute_uv=False)
        r = np.linalg.matrix_rank(a)
        ranks.append(dict(model=label, rank=int(r), columns=k, condition_number=s[0] / s[-1]))
        require(r == k, f'{label} rank deficient')
    pd.DataFrame(ranks).to_csv(out / 'design_rank.csv', index=False)
    print(
        f'Design: {len(idx)} sets, {len(p)} slots, {len(p[keys].drop_duplicates())} distinct profiles.',
        flush=True
    )
    print(
        'Original reference-design efficiency statistic not recomputed: reference design unavailable.',
        flush=True
    )


# 4. Simulation draws and panel likelihood


def draws_at(n):
    """Generate common scrambled Sobol draws transformed to standard normals."""
    require(n > 0 and n & n - 1 == 0, 'Sobol draws must be a power of two')
    return ndtri(np.clip(
        qmc.Sobol(NR, scramble=True, seed=2027).random_base2(int(np.log2(n))),
        1e-12,
        1 - 1e-12
    ))

class Panel:
    """Simulated panel log-likelihood with independent normal coefficients.

    The likelihood integrates the product of conditional choice probabilities
    over draws held constant across tasks for each respondent.
    """

    def __init__(self, x, y, z, batch):
        self.x = x
        self.y = y
        self.z = z
        self.k = x.shape[-1]
        self.batch = batch
        self.xr = x[:, :, :, RIDX].copy()

    def scores(self, b, individual=False):
        """Return the negative log-likelihood and gradient, or individual scores."""
        k = self.k
        sig = np.exp(b[k:])
        z = self.z
        N = len(self.x)
        lls = []
        scores = []
        for start in range(0, N, self.batch):
            end = min(start + self.batch, N)
            X = self.x[start:end]
            R = self.xr[start:end]
            Y = self.y[start:end]
            u = (
                np.einsum('ntak,k->nta', X, b[:k])[:, :, None, :]
                + np.einsum('ntaj,dj->ntda', R, z * sig, optimize=True)
            )
            lp = u - logsumexp(u, axis=-1, keepdims=True)
            joint = np.einsum('ntda,nta->nd', lp, Y)
            # Integrate the joint respondent likelihood using log-sum-exp.
            lognorm = logsumexp(joint, axis=1, keepdims=True)
            w = np.exp(joint - lognorm)
            v = (Y[:, :, None, :] - np.exp(lp)) * w[:, None, :, None]
            fixed = np.einsum('nta,ntak->nk', v.sum(2), X, optimize=True)
            random = np.einsum(
                'ntaj,ntaj->nj',
                np.einsum('ntda,dj->ntaj', v, z, optimize=True),
                R
            ) * sig
            lls.append(lognorm.ravel() - np.log(len(z)))
            scores.append(np.column_stack((fixed, random)))
        ll = np.concatenate(lls)
        S = np.concatenate(scores)
        return (ll, S) if individual else (-ll.sum(), -S.sum(0))

    def __call__(self, b):
        return self.scores(b)


# 5. Parameter names, optimisation and inference


def parnames(k):
    """Return coefficient names in the same order as the optimisation vector."""
    return (BASE + EXTRA)[:k] + ['log_sd_' + a for a in RANDOM]


def holm(p):
    """Adjust a vector of p-values using Holm’s step-down procedure."""
    o = np.argsort(p)
    a = np.empty_like(p)
    a[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return a


def gradient_check(obj, b):
    """Compare analytical scores with central finite-difference derivatives."""
    _, g = obj(b)
    E = np.eye(len(b)) * 1e-06
    ng = np.array([(obj(b + e)[0] - obj(b - e)[0]) / 2e-06 for e in E])
    err = float(np.max(abs(g - ng) / (1 + abs(ng))))
    require(err < 1e-05, f'Gradient failed: {err}')
    return err


def fit(obj, starts, maxiter):
    """Fit the simulated likelihood from the supplied starting vectors.

    Standard deviations are estimated on the log scale. The best successful
    optimisation is selected and its diagnostics are retained."""
    bounds = [(None, None)] * obj.k + [(np.log(0.001), np.log(4.0))] * NR
    fs = []
    t = time.perf_counter()
    for st in starts:
        f = minimize(
            obj,
            st,
            jac=True,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-06, 'maxls': 40, 'maxcor': 20}
        )
        fs.append(f)
        print(
            f'  start {len(fs)}: NLL={f.fun:.6f}, success={f.success}, max |gradient|={np.max(abs(f.jac)):.4g}',
            flush=True
        )
    good = [f for f in fs if f.success and np.isfinite(f.fun) and np.isfinite(f.x).all()]
    require(bool(good), 'No successful optimisation')
    f = min(good, key=lambda q: q.fun)
    hits = [
        i for i,
        (l, u) in enumerate(bounds) if l is not None and (abs(f.x[i] - l) < 1e-05 or abs(f.x[i] - u) < 1e-05)
    ]
    return (
        f,
        dict(
            seconds=time.perf_counter() - t,
            success=bool(f.success),
            nll=float(f.fun),
            max_abs_gradient=float(np.max(abs(f.jac))),
            bound_indices=json.dumps(hits),
            start_nlls=json.dumps([float(q.fun) for q in fs]),
            successful_starts=len(good),
            message=str(f.message)
        )
    )


def inference(obj, f, info, label, out):
    """Compute observed information and respondent-level sandwich covariance.

    Return estimates to the original price parameterisation and transform
    standard deviations back to their natural scale. Withhold inference
    if the numerical diagnostics fail."""
    b = f.x
    k = obj.k
    names = parnames(k)
    N = len(obj.x)
    report = b.copy()
    report[BASE.index('optout')] += 18 * b[BASE.index('price10')]
    report[k:] = np.exp(b[k:])
    names = names[:k] + ['sd_' + a for a in RANDOM]
    ans = pd.DataFrame({'model': label, 'parameter': names, 'estimate': report})
    if json.loads(info['bound_indices']) or info['max_abs_gradient'] > 0.05:
        info['inference'] = 'withheld: parameter bound or insufficient score convergence'
        return (ans, None)
    print(
        f'{label}: calculating observed information and respondent sandwich covariance',
        flush=True
    )
    H = np.empty((len(b), len(b)))
    for j in range(len(b)):
        h = 0.0001 * max(1.0, abs(b[j]))
        e = np.zeros(len(b))
        e[j] = h
        H[:, j] = (obj(b + e)[1] - obj(b - e)[1]) / (2 * h)
        if (j + 1) % 5 == 0 or j + 1 == len(b):
            print(f'  Hessian columns {j + 1}/{len(b)}', flush=True)
    info['hessian_relative_asymmetry'] = float(np.linalg.norm(H - H.T) / max(np.linalg.norm(H), 1e-15))
    H = (H + H.T) / 2
    eig = np.linalg.eigvalsh(H)
    info['min_information_eigenvalue'] = float(eig[0])
    info['information_condition_number'] = float(eig[-1] / eig[0]) if eig[0] > 0 else None
    if eig[0] <= 1e-07 or info['hessian_relative_asymmetry'] > 0.0001:
        info['inference'] = 'withheld: unstable observed information'
        return (ans, None)
    Hi = np.linalg.inv(H)
    ll, S = obj.scores(b, individual=True)
    require(
        np.allclose(S.sum(0), -f.jac, atol=1e-05),
        'Individual scores do not sum to objective gradient'
    )
    # Respondent-level sandwich covariance with finite-cluster adjustment.
    V = Hi @ (S.T @ S) @ Hi * N / (N - 1)
    V = (V + V.T) / 2
    # ASC_original = ASC_centred + 18 * beta_price. Transform covariance too.
    J = np.eye(len(b))
    J[BASE.index('optout'), BASE.index('price10')] = 18.0
    report = J @ b
    report[k:] = np.exp(b[k:])
    J[k:, k:] = np.diag(report[k:])
    Vo = J @ V @ J.T
    Ho = J @ Hi @ J.T
    se = np.sqrt(np.maximum(np.diag(Vo), 0))
    mse = np.sqrt(np.maximum(np.diag(Ho), 0))
    require(np.isfinite(se).all() and (se > 0).all(), 'Invalid robust SE')
    p = 2 * norm.sf(abs(report / se))
    names = names[:k] + ['sd_' + a for a in RANDOM]
    ans = pd.DataFrame(dict(
        model=label,
        parameter=names,
        estimate=report,
        robust_se=se,
        model_se=mse,
        robust_z=report / se,
        robust_p=p,
        robust_ci_low=report - 1.95996398454 * se,
        robust_ci_high=report + 1.95996398454 * se,
        model_p=2 * norm.sf(abs(report / mse))
    ))
    ans['p_holm_interactions'] = np.nan
    ans['model_p_holm_interactions'] = np.nan
    if k > len(BASE):
        ans.loc[len(BASE):k - 1, 'p_holm_interactions'] = holm(p[len(BASE):k])
        ans.loc[len(BASE):k - 1, 'model_p_holm_interactions'] = holm(ans.loc[len(BASE):k - 1, 'model_p'].to_numpy())
    # A zero standard deviation is a nonregular null; omit ordinary Wald p-values.
    ans.loc[k:, ['robust_z', 'robust_p', 'model_p']] = np.nan
    info['inference'] = 'observed information, respondent sandwich G/(G-1)'
    np.savez(
        out / f'{label}_covariance.npz',
        centered_parameters=b,
        information=H,
        centered_robust_cov=V,
        report_robust_cov=Vo,
        report_model_cov=Ho
    )
    return (ans, Vo)

# 6. Archived 256-draw estimates
# These are warm starts and stability benchmarks, not imposed final estimates.
# The empirical likelihood is checked at these values before re-estimation.
PREV_M2 = {
    'organic': 0.3100480828803483,
    'wild': 0.1957183277025716,
    'eco_label': 0.1566162638184627,
    'nudge': 0.1078689641015162,
    'low_carbon': 0.4107825094688707,
    'medium_carbon': 0.2153286161821467,
    'price10': -0.0085444496892929,
    'position2': -0.2316747071561422,
    'position3': -0.792799584468807,
    'optout': -1.5400564602178648,
    'trust_eco': 0.1072792624583778,
    'int_low': 0.1780956286255961,
    'log_sd_organic': -0.5249802777173714,
    'log_sd_eco_label': -0.0785936256161694,
    'log_sd_nudge': -0.3527925833846444,
    'log_sd_low_carbon': -0.4216157230565546,
    'log_sd_medium_carbon': -0.6386389968006537
}
PREV_M3 = {
    'organic': 0.5368422067745033,
    'wild': 0.3765012088240966,
    'eco_label': 0.0019412203207304,
    'nudge': -0.1696688884300968,
    'low_carbon': 0.4738832729374178,
    'medium_carbon': 0.1540532559131377,
    'price10': -0.0024498417212886,
    'position2': -0.2691782586306424,
    'position3': -0.8265584858774837,
    'optout': -1.528997518532884,
    'trust_eco': 0.102356645620279,
    'int_low': 0.1816970018805155,
    'organic_x_low_carbon': -0.3101494531927985,
    'organic_x_medium_carbon': -0.1023913733580128,
    'wild_x_low_carbon': -0.3360219318931246,
    'wild_x_medium_carbon': 0.0005808820435039,
    'eco_label_x_low_carbon': 0.2756590905663041,
    'eco_label_x_medium_carbon': 0.0132495200643404,
    'nudge_x_low_carbon': 0.3447703922570005,
    'nudge_x_medium_carbon': 0.3220875407456561,
    'log_sd_organic': -0.5289995765864448,
    'log_sd_eco_label': -0.0792224112566603,
    'log_sd_nudge': -0.3874603517358043,
    'log_sd_low_carbon': -0.3960209751690567,
    'log_sd_medium_carbon': -0.6269527665165878
}
PREV_NLL = {'M2': 4959.4379150448085, 'M3': 4949.702385421553}
PREV_INTERACTION = [
    {
        'parameter': 'organic_x_low_carbon',
        'estimate': -0.3101494531927985,
        'se': 0.1553798970811742,
        'p_holm': 0.2296304619706564
    },
    {
        'parameter': 'organic_x_medium_carbon',
        'estimate': -0.1023913733580128,
        'se': 0.1454817647243923,
        'p_holm': 1.0
    },
    {
        'parameter': 'wild_x_low_carbon',
        'estimate': -0.3360219318931246,
        'se': 0.1509206707962357,
        'p_holm': 0.1609847504975025
    },
    {
        'parameter': 'wild_x_medium_carbon',
        'estimate': 0.0005808820435039,
        'se': 0.1456316513342258,
        'p_holm': 1.0
    },
    {
        'parameter': 'eco_label_x_low_carbon',
        'estimate': 0.2756590905663041,
        'se': 0.1579446793800356,
        'p_holm': 0.3237383952640121
    },
    {
        'parameter': 'eco_label_x_medium_carbon',
        'estimate': 0.0132495200643404,
        'se': 0.1698329708245943,
        'p_holm': 1.0
    },
    {
        'parameter': 'nudge_x_low_carbon',
        'estimate': 0.3447703922570005,
        'se': 0.1204079083203451,
        'p_holm': 0.0335346205105838
    },
    {
        'parameter': 'nudge_x_medium_carbon',
        'estimate': 0.3220875407456561,
        'se': 0.1416721671808028,
        'p_holm': 0.1609847504975025
    }
]


# 7. Optional synthetic smoke test


def make_synthetic():
    """Generate artificial data for a small smoke test, not empirical inference."""
    rng = np.random.default_rng(611)
    rows = []
    for n in range(100):
        psy = rng.normal(size=5)
        random = rng.normal(0, 0.8, 5)
        for t in range(8):
            prices = np.sort(rng.choice([150, 170, 190, 210], 3, replace=False))
            local = []
            utilities = []
            for j in range(4):
                row = dict(
                    id=n,
                    choice_id=f'{n}_{t}',
                    chosen=0,
                    price=prices[j] if j < 3 else np.nan,
                    price10=prices[j] / 10 if j < 3 else 0.0,
                    position2=int(j == 1),
                    position3=int(j == 2),
                    optout=int(j == 3)
                )
                row.update(dict(zip(PSY, psy)))
                for a, b in [
                    ('organic', 'wild'),
                    ('eco_label', 'nudge'),
                    ('low_carbon', 'medium_carbon')
                ]:
                    c = int(rng.integers(0, 3)) if j < 3 else 0
                    row[a] = int(c == 1)
                    row[b] = int(c == 2)
                u = (
                    -1.5 if j == 3 else
                    0.25 * row['organic'] + 0.4 * row['low_carbon']
                    - 0.15 * (row['price10'] - 18)
                    - 0.2 * row['position2'] - 0.6 * row['position3']
                    + 0.2 * psy[-1] * row['low_carbon']
                    + sum((random[i] * row[a] for i, a in enumerate(RANDOM)))
                )
                local.append(row)
                utilities.append(u)
            pr = np.exp(utilities - logsumexp(utilities))
            local[rng.choice(4, p=pr)]['chosen'] = 1
            rows.extend(local)
    return pd.DataFrame(rows)


# 8. Execution and output generation


def main():
    """Read command-line settings, fit the two models and export results."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--data',
        default=str(Path(__file__).resolve().parent / 'DCE_TPB_integrated_final.xlsx')
    )
    ap.add_argument('--sheet', default='Sheet 1')
    ap.add_argument('--draws', type=int, default=2048)
    ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--maxiter', type=int, default=800)
    ap.add_argument('--out')
    ap.add_argument('--smoke-test', action='store_true')
    args = ap.parse_args()
    if args.smoke_test:
        args.draws = 32
    require(args.batch > 0, 'Invalid batch size')
    z = draws_at(args.draws)
    out = Path(args.out or 'salmon_final_verification_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    raw = make_synthetic() if args.smoke_test else pd.read_excel(
        args.data,
        sheet_name=args.sheet,
        engine='openpyxl',
        dtype={'choice_id': str}
    )
    df, X, Y = prepare(raw, not args.smoke_test)
    audit(df, X, out, not args.smoke_test)
    N, T = Y.shape[:2]
    np.save(out / 'normal_draws.npy', z)
    manifest = dict(
        args=vars(args),
        respondents=N,
        tasks=N * T,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        draw_seed=2027,
        price_center=18.0,
        scores='Existing full-sample TPB scores; no questionnaire-item refit or score-estimation uncertainty propagated',
        BIC='Task count (original manuscript convention) and respondent-count sensitivity',
        inference='Respondent sandwich G/(G-1); common scrambled Sobol draws; exploratory interactions; Holm across eight terms',
        original_reference_design='Unavailable; 98.16% statistic not verified'
    )
    if not args.smoke_test:
        manifest['workbook_sha256'] = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    rng = np.random.default_rng(127)
    di = []
    tables = []
    fits = {}
    covs = {}
    for label, k, prior in [('M2', len(BASE), PREV_M2), ('M3', len(BASE) + len(EXTRA), PREV_M3)]:
        x = X[:, :, :, :k]
        par = (
            np.array([prior[a] for a in parnames(k)])
            if not args.smoke_test
            else np.r_[np.zeros(k), np.full(NR, np.log(0.6))]
        )
        err = gradient_check(
            Panel(x[:4], Y[:4], z[:16], args.batch),
            par + rng.normal(0, 0.03, len(par))
        )
        print(f'{label} gradient check: {err:.3g}', flush=True)
        if not args.smoke_test:
            old = Panel(x, Y, draws_at(256), args.batch)(par)[0]
            print(
                f'{label} previous 256-draw NLL: {old:.6f} (reference {PREV_NLL[label]:.6f})',
                flush=True
            )
            require(
                abs(old - PREV_NLL[label]) < 0.001,
                'Previous likelihood not reproduced; inspect data or draw versions before refitting'
            )
        obj = Panel(x, Y, z, args.batch)
        starts = [par]
        if label == 'M3':
            b = fits['M2'].x
            # Embed M2 within M3 by setting all new interaction terms to zero.
            nested = np.r_[b[:len(BASE)], np.zeros(len(EXTRA)), b[len(BASE):]]
            require(abs(obj(nested)[0] - fits['M2'].fun) < 1e-06, 'Nested likelihood mismatch')
            starts.append(nested)
        print(f'Fitting {label} with {len(z)} draws', flush=True)
        f, info = fit(obj, starts, args.maxiter)
        info.update(model=label, draws=len(z), gradient_check=err)
        fits[label] = f
        pd.DataFrame({'parameter': parnames(k), 'estimate': f.x}).to_csv(out / f'{label}_internal_coefficients.csv', index=False)
        di.append(info)
        pd.DataFrame(di).to_csv(out / 'diagnostics.csv', index=False)
        tab, V = inference(obj, f, info, label, out)
        tab.to_csv(out / f'{label}_parameters.csv', index=False)
        covs[label] = V
        tables.append(tab)
        pd.DataFrame(di).to_csv(out / 'diagnostics.csv', index=False)
    params = pd.concat(tables, ignore_index=True)
    params.to_csv(out / 'all_parameters.csv', index=False)
    if not args.smoke_test:
        prior_rows = []
        for m, prior in [('M2', PREV_M2), ('M3', PREV_M3)]:
            for name, v in prior.items():
                if name.startswith('log_sd_'):
                    name = name[4:]
                    v = float(np.exp(v))
                elif name == 'optout':
                    v += 18 * prior['price10']
                prior_rows.append(dict(model=m, parameter=name, estimate_256=v))
        stable = params[['model', 'parameter', 'estimate']].merge(
            pd.DataFrame(prior_rows),
            on=['model', 'parameter'],
            validate='one_to_one'
        )
        stable['change'] = stable.estimate - stable.estimate_256
        stable.to_csv(out / 'simulation_stability.csv', index=False)
    ft = pd.DataFrame([
        dict(
            model=m,
            parameters=len(f.x),
            loglikelihood=-f.fun,
            AIC=2 * f.fun + 2 * len(f.x),
            BIC_tasks=2 * f.fun + len(f.x) * np.log(N * T),
            BIC_respondents=2 * f.fun + len(f.x) * np.log(N)
        )
        for m, f in fits.items()
    ])
    ft.to_csv(out / 'model_fit.csv', index=False)
    lr = 2 * (fits['M2'].fun - fits['M3'].fun)
    require(lr >= -1e-05, 'Extended fit worse than nested model')
    valid = all((covs[m] is not None for m in ['M2', 'M3']))
    test = dict(LR=max(lr, 0.0), df=8, nominal_LR_p=chi2.sf(max(lr, 0.0), 8) if valid else np.nan)
    if covs['M3'] is not None:
        k0 = len(BASE)
        k1 = k0 + len(EXTRA)
        b = fits['M3'].x[k0:k1]
        V = covs['M3'][k0:k1, k0:k1]
        if np.linalg.eigvalsh(V)[0] > 0:
            w = float(b @ np.linalg.solve(V, b))
            test.update(robust_Wald=w, robust_Wald_df=8, robust_Wald_p=chi2.sf(w, 8))
    pd.DataFrame([test]).to_csv(out / 'joint_interaction_tests.csv', index=False)
    it = params[(params.model == 'M3') & params.parameter.isin(EXTRA)].copy()
    if not args.smoke_test:
        prev = pd.DataFrame(PREV_INTERACTION).rename(columns={
            'estimate': 'estimate_256',
            'se': 'model_se_256',
            'p_holm': 'model_p_holm_256'
        })
        it = it.merge(prev, on='parameter', validate='one_to_one')
        it['estimate_change'] = it.estimate - it.estimate_256
    it.to_csv(out / 'interaction_verification.csv', index=False)
    print('\nFINAL MODEL FIT\n' + ft.to_string(index=False), flush=True)
    print('\nJOINT INTERACTION TESTS\n' + pd.DataFrame([test]).to_string(index=False), flush=True)
    print('\nINTERACTION VERIFICATION\n' + it.to_string(index=False), flush=True)
    print('\nCompleted:', out.resolve(), flush=True)

if __name__ == '__main__':
    main()
