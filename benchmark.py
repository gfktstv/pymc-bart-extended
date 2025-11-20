import json
import time

import numpy as np
import pandas as pd
import arviz as az
import pymc as pm
import pymc_bart_extended as pmb
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score, f1_score, accuracy_score
from sklearn.datasets import load_breast_cancer, make_friedman1, make_moons, fetch_california_housing, load_diabetes
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings("ignore")


# def count_y_ratio_in_hdi(y_test, y_pred):
#     hdi_intervals = az.hdi(y_pred, hdi_prob=0.95).mu.values
#     within_hdi = [hdi[0] <= y <= hdi[1] for y, hdi in zip(y_test, hdi_intervals)]
    
#     return float(sum(within_hdi)/len(y_test))
    
def calculate_coverage(y_test, lower, upper):
    return float(np.mean((y_test >= lower) & (y_test <= upper)))


def fit_bart_and_evaluate(bart_model, X_train, y_train, X_test, y_test,
                          m, draws, tune, chains):
    
    classification = len(np.unique(y_test)) == 2
    if classification:
        with pm.Model() as model:
            start_time = time.time()
            X_data = pm.MutableData("X", X_train)
            mu = bart_model("mu", X=X_data, Y=y_train, m=m)
            p = pm.Deterministic("p", pm.math.sigmoid(mu))
            pm.Bernoulli("y_obs", p=p, observed=y_train)

            idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1)
            train_time = time.time() - start_time
        
        with model:
            pm.set_data({"X": X_test})
            ppc = pm.sample_posterior_predictive(idata, var_names=["p"])
            y_pred = ppc.posterior_predictive["p"]
            y_pred_point = (y_pred.mean(axis=(0, 1)) > 0.5).astype(int)

        accuracy = accuracy_score(y_test, y_pred_point)
        f1 = f1_score(y_test, y_pred_point)

        metrics = {
            "train_time": train_time,
            "Accuracy": accuracy,
            "F1-score": f1,
        }
    else:
        with pm.Model() as model:
            start_time = time.time()
            X_data = pm.MutableData("X_data", X_train)
            y_data = pm.MutableData("y_data", y_train)
            mu = bart_model("mu", X=X_data, Y=y_train, m=m)
            sigma = pm.HalfNormal("sigma", 1)
            pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_data, shape=y_data.shape)

            idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1)
            train_time = time.time() - start_time

            with model:
                pm.set_data({
                        "X_data": X_test,
                        "y_data": np.zeros(len(X_test)) 
                    })
                ppc = pm.sample_posterior_predictive(idata, var_names=["mu", "y_obs"])

            mu_samples = ppc.posterior_predictive["mu"]
            y_pred_point = mu_samples.mean(axis=(0, 1))
            
            y_obs_samples = ppc.posterior_predictive["y_obs"]
            q_lower = y_obs_samples.quantile(0.025, dim=["chain", "draw"]).values
            q_upper = y_obs_samples.quantile(0.975, dim=["chain", "draw"]).values

            metrics = {
                "train_time": train_time,
                "RMSE": root_mean_squared_error(y_test, y_pred_point),
                "MAE": mean_absolute_error(y_test, y_pred_point),
                "R2": r2_score(y_test, y_pred_point),
                "Coverage_95": calculate_coverage(mu_samples, q_lower, q_upper)
            }

    return metrics, y_pred_point, idata, model


def friedman_function_test(bart_model, m=20, draws=20, tune=20, chains=1):
    np.random.seed(42)
    X, y  = make_friedman1(n_samples=1000)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    metrics, y_pred, idata, model = fit_bart_and_evaluate(
        bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
    )
    return metrics, y_pred, idata, model

def moons_test(bart_model, m=20, draws=20, tune=20, chains=1):
    np.random.seed(42)
    X, y  = make_moons(n_samples=200, noise=0.2)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    metrics, y_pred, idata, model = fit_bart_and_evaluate(
        bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
    )
    return metrics, y_pred, idata, model

def sin_test(bart_model, m=20, draws=20, tune=20, chains=1):
    rng = np.random.default_rng(42)
    X_train = rng.uniform(-np.pi, np.pi, size=100)[:, np.newaxis]
    y_train = np.sin(X_train).ravel() + rng.normal(0, 0.1, size=100)
    X_test = np.linspace(-np.pi, np.pi, 200)[:, np.newaxis]
    y_test = np.sin(X_test).ravel()

    metrics, y_pred, idata, model = fit_bart_and_evaluate(
        bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
    )
    return metrics, y_pred, idata, model


def cancer_test(bart_model, m=20, draws=20, tune=20, chains=1):
    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    metrics, y_pred, idata, model = fit_bart_and_evaluate(
        bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
    )
    return metrics, y_pred, idata, model

def CSGO_test(bart_model, m=20, draws=20, tune=20, chains=1):
    CSGO_df = pd.read_csv("data/CSGO_df.csv")
    y = CSGO_df["winnerSide"]
    X = CSGO_df.drop(columns=["winnerSide"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    metrics, y_pred, idata, model = fit_bart_and_evaluate(
        bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
    )
    return metrics, y_pred, idata, model

# def disease_test(bart_model, m=20, draws=20, tune=20, chains=1):
#     disease_df = pd.read_csv("data/heart_disease_health_indicators_BRFSS2015.csv")
#     y = disease_df["HeartDiseaseorAttack"]
#     X = disease_df.drop(columns=["HeartDiseaseorAttack"])
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.3, random_state=42
#     )
#     metrics, y_pred, idata, model = fit_bart_and_evaluate(
#         bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
#     )
#     return metrics, y_pred, idata, model

def raisin_test(bart_model, m=20, draws=20, tune=20, chains=1):
    raisin_df = pd.read_csv("data/Raisin_Dataset.csv")
    y = raisin_df["Class"].map({raisin_df["Class"].unique()[0]: 0,
                               raisin_df["Class"].unique()[1]: 1})
    X = raisin_df.drop(columns=["Class"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    metrics, y_pred, idata, model = fit_bart_and_evaluate(
        bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
    )
    return metrics, y_pred, idata, model



def california_test(bart_model, m=20, draws=20, tune=20, chains=1):
    california = fetch_california_housing()
    X = california.data
    y = california.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    metrics, y_pred, idata, model = fit_bart_and_evaluate(
        bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
    )
    return metrics, y_pred, idata, model

def diabetes_test(bart_model, m=20, draws=20, tune=20, chains=1):
    diabetes = load_diabetes()
    X = diabetes.data
    y = diabetes.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    metrics, y_pred, idata, model = fit_bart_and_evaluate(
        bart_model, X_train, y_train, X_test, y_test, m, draws, tune, chains
    )
    return metrics, y_pred, idata, model


datasets = {
    "friedman": friedman_function_test,
    "sin": sin_test, 
    "cancer": cancer_test,
    "csgo": CSGO_test,
    "california": california_test,
    "moons": moons_test,
    "diabetes": diabetes_test,
    "raisin": raisin_test
    # "disease": disease_test
}
models = {
    "BART": pmb.BART,
    "BARTOnCatboostTrees": pmb.BARTOnCatboostTrees
}

def evaluate(filename, chains=2, draws=1000, tune=200, m=200):
    logs = {}
    logs["model_params"] = {
        "chains": chains,
        "draws": draws,
        "tune": tune,
        "m": m
    }
    for dataset_name, dataset_func in datasets.items():
        print(dataset_name)
        logs[dataset_name] = {}
        for model_name, model in models.items():
            try:
                metrics, _, _, _ = dataset_func(model, chains=chains, draws=draws, tune=tune, m=m)
                logs[dataset_name][model_name] = metrics
            except Exception as e:
                print(f"Частичные результаты теста сохранены в logs/partial_{filename}.json")
                with open(f"logs/partial_{filename}.json", "w") as f:
                    json.dump(logs, f, indent=4)
                    
                raise
            
            print(logs[dataset_name])
                    
        # if "HDI_freq" in logs[dataset_name]["BARTOnCatboostTrees"].keys():          
        #     hdi_freq_catboost = logs[dataset_name]["BARTOnCatboostTrees"]["HDI_freq"]
        #     hdi_freq_original = logs[dataset_name]["BART"]["HDI_freq"] + 1e-10
        #     logs[dataset_name]["HDI_freq_ratio"] = hdi_freq_catboost/hdi_freq_original
            
        #     print(logs[dataset_name]["HDI_freq_ratio"])
        if "Coverage_95" in logs[dataset_name]["BARTOnCatboostTrees"].keys():          
            coverage_catboost = logs[dataset_name]["BARTOnCatboostTrees"]["Coverage_95"]
            coverage_original = logs[dataset_name]["BART"]["Coverage_95"] + 1e-10
            logs[dataset_name]["Coverage_95_ratio"] = coverage_catboost/coverage_original
            
            print(logs[dataset_name]["Coverage_95_ratio"])
            
    with open(f"logs/{filename}.json", "w") as f:
        json.dump(logs, f, indent=4)
        
    return logs