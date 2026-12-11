"""
Resampling, Model Selection and Regularization with Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_data
import pandas as pd
from sklearn.datasets import load_diabetes

def load_data():
    # TODO: load_diabetes(as_frame=True); return (X DataFrame, y Series)
    dataset = load_diabetes(as_frame = True)
    X : pd.DataFrame = dataset.data
    y : pd.Series = dataset.target
    return X,y

def describe_data(X, y):
    # TODO: {'n', 'p', 'features', 'y_mean' rounded to 2}
    n,p = X.shape
    return {
        "n" : int(n),
        "p" : int(p),
        "features" : list(X.columns),
        "y_mean" : round(float(y.mean()),2)
    }

# Step 2 - train_test
from sklearn.model_selection import train_test_split

def train_test(X, y, test_size=0.25, random_state=0):
    # TODO: train_test_split; return (X_train, X_test, y_train, y_test)
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = test_size,random_state = random_state)
    return X_train,X_test,y_train,y_test

# Step 3 - validation_set_curve
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

def poly_model(degree):
    # TODO: PolynomialFeatures(degree) -> LinearRegression
    return make_pipeline(PolynomialFeatures(degree = degree), LinearRegression())

def validation_set_curve(X, y, feature, degrees, random_state):
    # TODO: 50/50 split of X[[feature]]; {degree: validation MSE rounded to 1 decimal}
    X_sub,X_val,y_sub,y_val = train_test_split(X[[feature]],y,test_size = 0.5, random_state = random_state)
    curve : dict[int,float] = {}
    for degree in degrees:
        model = poly_model(degree)
        model.fit(X_sub,y_sub)
        preds = model.predict(X_val)
        mse = mean_squared_error(y_val,preds)
        curve[degree] = round(float(mse),1)
    return curve
def curve_spread(X, y, feature, degrees, seeds):
    # TODO: per degree, max - min of the validation MSE across seeds, rounded to 1 decimal
    degree_list = list(degrees)
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("seeds must not be empty.")
    curves = [
        validation_set_curve(X,y,feature = feature, degrees = degree_list , random_state = seed)
        for seed in seed_list
    ]
    spread : dict[int,float] = {}
    for degree in degree_list:
        values = [curve[degree] for curve in curves]
        spread[degree] = round(float(max(values) - min(values)),1)
    return spread

# Step 4 - cv_mse
import numpy as np
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_score
from sklearn.metrics import mean_squared_error
def cv_mse(estimator, X, y, k=5, random_state=0):
    # TODO: shuffled KFold; cross_val_score with neg MSE; return (mean, se) rounded to 2 decimals
    if k < 2:
        raise ValueError("k must be at least 2 to compute sample standard error.")
    kf = KFold(n_splits = k , shuffle = True , random_state = random_state)
    scores = cross_val_score(estimator,X,y,cv = kf,scoring = "neg_mean_squared_error")
    fold_mses = -scores
    mean_mse = float(np.mean(fold_mses))
    se = float(np.std(fold_mses,ddof = 1)) / np.sqrt(k)
    return mean_mse,se
def loocv_mse(estimator, X, y):
    # TODO: LeaveOneOut; mean squared error over held-out points, rounded to 2 decimals
    loo = LeaveOneOut()
    y_arr = np.asarray(y)
    held_out_preds = np.empty_like(y_arr,dtype = float)
    for train_idx,test_idx in loo.split(X,y):
        if isinstance(X,pd.DataFrame):
            X_tr,X_te = X.iloc[train_idx],X.iloc[test_idx]
        else:
            X_tr,X_te = X[train_idx],X[test_idx]
        y_tr = y.iloc[train_idx] if isinstance(y,pd.Series) else y_arr[train_idx]
        estimator.fit(X_tr,y_tr)
        held_out_preds[test_idx] = estimator.predict(X_te)
    mse = mean_squared_error(y_arr,held_out_preds)
    return round(float(mse),2)

# Step 5 - cv_spread_by_k
import numpy as np

def cv_spread_by_k(estimator, X, y, ks, seeds):
    # TODO: {k: (mean of cv estimate over seeds, std ddof=1 over seeds)} rounded to 1 decimal
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("seeds must not be Empty")
    result = {}
    for k in ks:
        means = [
            cv_mse(estimator,X,y,k=k,random_state = seed)[0]
            for seed in seed_list
        ]
        mean_val = float(np.mean(means))
        std_val = float(np.std(means,ddof = 1)) if len(means) > 1 else 0.0
        result[k] = (round(mean_val, 1), round(std_val, 1))
    return result
def compare_with_loocv(estimator, X, y, ks, seeds):
    # TODO: {'loocv': loocv_mse(...), 'kfold': cv_spread_by_k(...)}
    return {
        "loocv" : loocv_mse(estimator,X,y),
        "kfold" : cv_spread_by_k(estimator,X,y,ks = ks, seeds = seeds)
    }

# Step 6 - bootstrap_coefficients
import numpy as np
from sklearn.linear_model import LinearRegression

def bootstrap_coefficients(X, y, n_boot=200, random_state=0):
    # TODO: rng.integers(0, n, n) per replicate; fit LinearRegression on the resample; (n_boot, p) coefs
    X_arr = np.asarray(X,dtype = float)
    y_arr = np.asarray(y,dtype = float)
    n,p = X_arr.shape
    rng = np.random.default_rng(random_state)
    coef = np.empty((n_boot,p),dtype = float)
    for b in range(n_boot):
        idx = rng.integers(0,n,n)
        model = LinearRegression()
        model.fit(X_arr[idx],y_arr[idx])
        coef[b] = model.coef_
    return coef

def bootstrap_se(coefs):
    # TODO: std over replicates (ddof=1), rounded to 2 decimals
    se = np.std(coefs,ddof = 1,axis = 0)
    return np.round(se,2)

def ols_standard_errors(X, y):
    # TODO: sqrt(sigma2 * diag((A^T A)^-1)) without the intercept entry, rounded to 2 decimals
    X_arr = np.asarray(X,dtype = float)
    y_arr = np.asarray(y,dtype = float)
    n,p = X_arr.shape
    if n <=p+1:
        raise ValueError("n must be greater than p + 1 to estimate residual variance.")
    A = np.column_stack([np.ones(n,dtype = float),X_arr])
    beta,_,_,_ = np.linalg.lstsq(A,y_arr,rcond = None)
    residuals = y_arr - A @ beta
    rss = float(np.sum(residuals ** 2))
    sigma2_hat = rss / (n - p - 1)

    cov_beta = sigma2_hat * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov_beta)[1:])
    return np.round(se,2)

# Step 7 - stepwise_path
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression

def select_features(X, y, k, direction, cv):
    # TODO: SequentialFeatureSelector with neg MSE scoring; return the selected column names
    n_features = X.shape[1]
    if not(1 <= k <= n_features):
        raise ValueError(f"k must be between 1 and {n_features} , get{k}")
    if k == n_features:
        return list(X.columns)
    selector = SequentialFeatureSelector(estimator=LinearRegression(),n_features_to_select=k,cv=cv,scoring="neg_mean_squared_error")
    selector.fit(X,y)
    mask = selector.get_support()
    return list(X.columns[mask])


def stepwise_path(X, y, direction, cv):
    # TODO: {k: selected features} for k = 1..p-1, plus k = p -> all columns
    all_cols = list(X.columns)
    p = len(all_cols)
    path = {}
    for k in range(1,p):
        path[k] = select_features(X,y,k=k,direction=direction,cv=cv)
    path[p] = all_cols
    return path

# Step 8 - score_path
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

def score_path(X, y, path, cv):
    # TODO: (sizes, means, ses) with neg MSE cross_val_score on X[path[k]] per size
    sizes = sorted(path.keys())
    means = []
    ses = []
    for k in sizes:
        cols = path[k]
        neg_mean_squared_error = cross_val_score(estimator=LinearRegression(),X = X[cols],y = y,cv = cv, scoring="neg_mean_squared_error",)
        mse_scores = -neg_mean_squared_error
        n_folds = len(mse_scores)

        mean_mse = float(np.mean(mse_scores))
        se_mse = float(np.std(mse_scores,ddof=1)/np.sqrt(n_folds))
        means.append(round(mean_mse,1))
        ses.append(round(se_mse,1))
    return sizes,means,ses

def best_size(sizes, means):
    # TODO: the size with the smallest mean
    if not sizes or len(sizes) != len(means):
        raise ValueError("sizes and means must be non-empty and of equal length")
    best_indx = int(np.argmin(means))
    return sizes[best_indx]

# Step 9 - one_se_rule
import numpy as np


def one_se_rule(values, means, ses, prefer="smaller"):
    # TODO: threshold = best mean + its se; among values with mean <= threshold return min or max per prefer
    if not (len(values) == len(means) == len(ses)) or len(values) == 0:
        raise ValueError("values, means, and ses must be non-empty and of equal length.")
    if prefer not in ("smaller", "larger"):
        raise ValueError("prefer must be smaller or larger")

    i_min = min(range(len(means)), key=lambda i: means[i])
    threshold = means[i_min] + ses[i_min]
    eligible = [val for val, m in zip(values, means) if m <= threshold]
    if not eligible:
        eligible = [values[i_min]]

    return min(eligible) if prefer == "smaller" else max(eligible)


def choose_subset(X, y, direction, cv):
    path = stepwise_path(X, y, direction, cv)
    sizes, means, ses = score_path(X, y, path, cv)

    size_min = best_size(sizes, means)
    size_1se = one_se_rule(sizes, means, ses, prefer="smaller")
    features_1se = path[size_1se]

    return size_min, size_1se, features_1se

# Step 10 - ridge_path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def ridge_model(alpha):
    # TODO: StandardScaler -> Ridge(alpha)
    return make_pipeline(StandardScaler(),Ridge(alpha = alpha))

def ridge_path(X, y, alphas):
    # TODO: (len(alphas), p) coefficient matrix from fitted models
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    coefs = []
    for alpha in alphas:
        model = ridge_model(alpha)
        model.fit(X_arr,y_arr)
        ridge_coef = model.named_steps["ridge"].coef_
        coefs.append(np.ravel(ridge_coef))
    if not coefs:
        p = X_arr.shape[1] if X_arr.ndim == 2 else 0
        return np.empty((0,p),dtype = float)
    return np.vstack(coefs)




def coef_norms(path):
    # TODO: L2 norm per row, rounded to 2 decimals
    path_arr = np.asarray(path,dtype = float)
    norm = np.linalg.norm(path_arr,ord = 2 , axis = 1)
    return np.round(norm,2)

# Step 11 - cv_curve
import numpy as np
from sklearn.model_selection import cross_val_score


def cv_curve(make_model, X, y, values, cv):
    means = []
    ses = []

    for value in values:
        model = make_model(value)
        scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error")
        scores_arr = np.asarray(scores, dtype=float)
        n = scores_arr.size

        mean_score = float(np.mean(scores_arr))
        se_score = float(np.std(scores_arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

        means.append(round(mean_score, 1))
        ses.append(round(se_score, 1))

    return means, ses


def choose_penalty(make_model, X, y, values, cv):
    """Return (value_min, value_1se) using CV MSE and the one-SE rule."""
    values_list = list(values)
    means, ses = cv_curve(make_model, X, y, values_list, cv)

    best_idx = int(np.argmin(means))
    value_min = values_list[best_idx]
    value_1se = one_se_rule(values_list, means, ses, prefer="larger")

    return value_min, value_1se

# Step 12 - lasso_path
import numpy as np
from sklearn.linear_model import Lasso, LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def lasso_model(alpha):
    # TODO: StandardScaler -> Lasso(alpha, max_iter=20000)
    return make_pipeline(StandardScaler(), Lasso(alpha=alpha, max_iter=20000))
def lasso_path(X, y, alphas):
    # TODO: coefficient matrix over alphas
    coefs = []
    for alpha in alphas:
        model = lasso_model(alpha)
        model.fit(X,y)
        coefs.append(model.named_steps["lasso"].coef_)
    return np.asarray(coefs)

def nonzero_features(coef, names, tol=1e-8):
    # TODO: names with |coef| > tol
    coef_array = np.asarray(coef)
    return [name for name,val in zip(names,coef_array) if abs(val)>tol]

def lasso_cv(X, y, cv):
    # TODO: StandardScaler -> LassoCV(cv, max_iter=20000, random_state=0); return (alpha_ rounded 4, nonzero names)
    model = make_pipeline(StandardScaler(),LassoCV(cv = cv,max_iter=20000,random_state=0))
    model.fit(X,y)
    lasso = model.named_steps["lassocv"]
    alpha = round(float(lasso.alpha_),4)
    names = list(X.columns) if hasattr(X,"columns") else list(range(X.shape[1]))
    selected = nonzero_features(lasso.coef_,names)
    return alpha,selected

# Step 13 - pcr_model
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def pcr_model(n_components):
    # TODO: StandardScaler -> PCA(n_components) -> LinearRegression
    return make_pipeline(StandardScaler(),PCA(n_components=n_components),LinearRegression())

def explained_variance(X):
    # TODO: cumulative explained variance ratio of a full PCA on scaled X, rounded to 3 decimals
    pipe = make_pipeline(StandardScaler(),PCA())
    pipe.fit(X)
    pca = pipe.named_steps["pca"]
    return np.round(np.cumsum(pca.explained_variance_ratio_),3)

def pcr_curve(X, y, cv):
    # TODO: (components 1..p, means, ses) via cv_curve
    p = X.shape[1]
    components = list(range(1,p+1))
    means,ses = cv_curve(pcr_model,X,y,components,cv)
    return components,means,ses

# Step 14 - pls_model
import numpy as np
from sklearn.cross_decomposition import PLSRegression


def pls_model(n_components):
    return PLSRegression(n_components=n_components, scale=True)


def pls_curve(X, y, cv):
    p = X.shape[1]
    components = list(range(1, p + 1))
    means, ses = cv_curve(pls_model, X, y, components, cv)
    return components, means, ses


def pls_predict(model, X):
    return np.asarray(model.predict(X)).ravel()


def best_components(components, means, ses):
    i_min = min(range(len(means)), key=lambda i: means[i])
    m_min = components[i_min]
    m_1se = one_se_rule(components, means, ses, prefer="smaller")
    return m_min, m_1se

# Step 15 - fit_all
import numpy as np
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def fit_all(X, y, cv, alphas):
    # TODO: {'ols', 'forward_1se', 'ridge_1se', 'lasso_cv', 'pcr_1se', 'pls_1se'} -> (fitted model, features, setting)
    all_features = list(X.columns) if hasattr(X,"columns") else list(range(X.shape[1]))
    ols_model = LinearRegression().fit(X[all_features],y)

    _,size_1se,features_1se = choose_subset(X,y,"forward",cv)
    fwd_features = list(features_1se)
    forward_model = LinearRegression().fit(X[fwd_features],y)

    _,alpha_1se = choose_penalty(ridge_model,X,y,alphas,cv)
    ridge_fitted = ridge_model(alpha_1se).fit(X[all_features],y)

    lasso_pipeline = make_pipeline(StandardScaler(),
    LassoCV(cv=cv, max_iter=20000, random_state=0),).fit(X[all_features], y)
    lasso_alpha = round(float(lasso_pipeline.named_steps["lassocv"].alpha_),4)

    pcr_comps,pcr_means,pcr_ses = pcr_curve(X,y,cv)
    _,pcr_n_1se = best_components(pcr_comps,pcr_means,pcr_ses)
    pcr_fitted = pcr_model(pcr_n_1se).fit(X[all_features],y)

    pls_comps,pls_means,pls_ses = pls_curve(X,y,cv)
    _,pls_n_1se = best_components(pls_comps,pls_means,pls_ses)
    pls_fitted = pls_model(pls_n_1se).fit(X[all_features],y)

    return {
        "ols": (ols_model, all_features, None),
        "forward_1se": (forward_model, fwd_features, size_1se),
        "ridge_1se": (ridge_fitted, all_features, alpha_1se),
        "lasso_cv": (lasso_pipeline, all_features, lasso_alpha),
        "pcr_1se": (pcr_fitted, all_features, pcr_n_1se),
        "pls_1se": (pls_fitted, all_features, pls_n_1se),
    }

# Step 16 - test_report
import numpy as np


def _select_test_cols(X_test, features):
    if hasattr(X_test, "columns"):
        return X_test[list(features)]
    return X_test[:, list(features)]


def _nonzero_feature_count(name, model, features, setting):
    if name == "lasso_cv":
        lasso = getattr(model, "named_steps", {}).get("lassocv", model)
        coef = np.asarray(lasso.coef_).ravel()
        return int(np.count_nonzero(coef))
    if name == "forward_1se":
        return int(setting)
    return len(features)


def test_report(models, X_test, y_test):
    # TODO: name -> {'rmse', 'n_features', 'setting'} using each model's own features list
    y_true = np.asarray(y_test, dtype=float).ravel()
    report = {}
    for name, (model, features, setting) in models.items():
        X_sub = _select_test_cols(X_test, features)
        preds = np.asarray(model.predict(X_sub), dtype=float).ravel()
        rmse = float(np.sqrt(np.mean((y_true - preds) ** 2)))
        n_features = _nonzero_feature_count(name, model, features, setting)
        report[name] = {
            "rmse": round(rmse, 1),
            "n_features": n_features,
            "setting": setting,
        }
    return report


def best_method(report):
    # TODO: name with the smallest rmse
    return min(report.items(), key=lambda item: item[1]["rmse"])[0]


def format_table(report):
    # TODO: lines sorted by rmse, formatted as specified
    sorted_items = sorted(report.items(), key=lambda item: item[1]["rmse"])
    lines = []
    for name, info in sorted_items:
        rmse = float(info["rmse"])
        n = int(info["n_features"])
        setting = info["setting"]
        lines.append(f"{name:12s} rmse={rmse:6.1f} features={n:2d} setting={setting}")
    return lines

