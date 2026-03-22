from sklearn.preprocessing import StandardScaler, PowerTransformer
import pandas as pd
from sklearn.model_selection import train_test_split
import mlflow
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import GridSearchCV
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models import infer_signature
import joblib
import json
import os


def scale_frame(frame):
    df = frame.copy()
    X, y = df.drop(columns=['price']), df['price']
    scaler = StandardScaler()
    power_trans = PowerTransformer()
    X_scale = scaler.fit_transform(X.values)
    Y_scale = power_trans.fit_transform(y.values.reshape(-1, 1))
    joblib.dump(scaler, "scaler.pkl")
    return X_scale, Y_scale, power_trans


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


def train(**kwargs):
    """Таск 3: Обучение модели SGDRegressor с GridSearchCV."""
    df = pd.read_csv("./df_clear.csv")
    X, Y, power_trans = scale_frame(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, Y, test_size=0.3, random_state=42
    )

    params = {
        'alpha': [0.0001, 0.001, 0.01, 0.05],
        'l1_ratio': [0.05, 0.1, 0.2],
        "penalty": ["l1", "l2", "elasticnet"],
        "loss": ['squared_error', 'huber'],
        "fit_intercept": [False, True],
    }

    mlflow.set_experiment("diamonds price prediction")
    with mlflow.start_run() as run:
        lr = SGDRegressor(random_state=42, max_iter=1000)
        clf = GridSearchCV(lr, params, cv=3, n_jobs=4)
        clf.fit(X_train, y_train.reshape(-1))
        best = clf.best_estimator_

        joblib.dump(best, "best_model.pkl")
        joblib.dump(power_trans, "power_trans.pkl")

        mlflow.log_param("alpha", best.alpha)
        mlflow.log_param("l1_ratio", best.l1_ratio)
        mlflow.log_param("penalty", best.penalty)
        mlflow.log_param("loss", best.loss)
        mlflow.log_param("fit_intercept", best.fit_intercept)

        predictions = best.predict(X_train)
        signature = infer_signature(X_train, predictions)
        mlflow.sklearn.log_model(best, "model", signature=signature)

        run_id = run.info.run_id

    ti = kwargs.get('ti')
    if ti:
        ti.xcom_push(key='mlflow_run_id', value=run_id)

    print(f"Model trained. MLflow run_id: {run_id}")
    return run_id


def validate(**kwargs):
    """Таск 4: Валидация — RMSE, MAE, R² на val-выборке."""
    ti = kwargs.get('ti')

    best = joblib.load("best_model.pkl")
    power_trans = joblib.load("power_trans.pkl")

    df = pd.read_csv("./df_clear.csv")
    X, Y, _ = scale_frame(df)
    _, X_val, _, y_val = train_test_split(X, Y, test_size=0.3, random_state=42)

    y_pred = best.predict(X_val)
    y_price_pred = power_trans.inverse_transform(y_pred.reshape(-1, 1))
    y_val_real = power_trans.inverse_transform(y_val)

    rmse, mae, r2 = eval_metrics(y_val_real, y_price_pred)
    print(f"Validation — RMSE: {rmse:.2f}, MAE: {mae:.2f}, R2: {r2:.4f}")

    run_id = ti.xcom_pull(key='mlflow_run_id', task_ids='train_cars') if ti else None
    if run_id:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)
    else:
        mlflow.set_experiment("diamonds price prediction")
        with mlflow.start_run():
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)

    metrics = {"rmse": rmse, "mae": mae, "r2": r2}
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def save_artifacts(**kwargs):
    """Таск 5: Сохранение всех артефактов в папку artifacts/."""
    os.makedirs("artifacts", exist_ok=True)

    files_to_save = [
        ("best_model.pkl", "artifacts/best_model.pkl"),
        ("power_trans.pkl", "artifacts/power_trans.pkl"),
        ("scaler.pkl", "artifacts/scaler.pkl"),
        ("metrics.json", "artifacts/metrics.json"),
        ("df_clear.csv", "artifacts/df_clear.csv"),
    ]

    for src, dst in files_to_save:
        if os.path.exists(src):
            import shutil
            shutil.copy2(src, dst)
            print(f"Saved: {src} -> {dst}")
        else:
            print(f"Warning: {src} not found, skipping.")

    if os.path.exists("metrics.json"):
        with open("metrics.json") as f:
            metrics = json.load(f)
        print("\n=== Final Metrics ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

    print("\nAll artifacts saved to ./artifacts/")
