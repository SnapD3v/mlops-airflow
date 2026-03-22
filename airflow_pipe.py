import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from train_model import train, validate, save_artifacts


# Загрузка датасета Diamonds
def download_data(**kwargs):
    url = 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv'
    df = pd.read_csv(url)
    df.to_csv("diamonds.csv", index=False)
    print(f"Downloaded diamonds dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df.head())
    return df.shape


# Очистка и предобработка
def clear_data(**kwargs):
    """
    Очистка датасета:
    - Удаление физически невозможных значений
    - Кодирование категориальных признаков
    """
    df = pd.read_csv("diamonds.csv")
    initial_len = len(df)

    cat_columns = ['cut', 'color', 'clarity']

    # Размеры бриллианта не могут быть 0
    df = df[df['x'] > 0]
    df = df[df['y'] > 0]
    df = df[df['z'] > 0]

    # Выбросы по размерам (физически невозможные значения)
    df = df[df['y'] < 20]
    df = df[df['z'] < 20]

    # Цена должна быть положительной
    df = df[df['price'] > 0]

    # Глубина в разумных пределах (50–80%)
    df = df[(df['depth'] > 50) & (df['depth'] < 80)]

    df = df.reset_index(drop=True)

    # Порядковое кодирование категорий
    # cut: Fair < Good < Very Good < Premium < Ideal
    # color: D (лучший) ... J (худший)
    # clarity: I1 < SI2 < SI1 < VS2 < VS1 < VVS2 < VVS1 < IF
    ordinal = OrdinalEncoder(
        categories=[
            ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal'],
            ['J', 'I', 'H', 'G', 'F', 'E', 'D'],
            ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF'],
        ]
    )
    df[cat_columns] = ordinal.fit_transform(df[cat_columns])

    df.to_csv('df_clear.csv', index=False)
    print(f"Data cleaned: {initial_len} -> {len(df)} rows ({initial_len - len(df)} removed)")
    return len(df)


# Определение DAG
default_args = {
    'owner': 'airflow',
    'retries': 1,
    'retry_delay': timedelta(minutes=1),
}

dag_cars = DAG(
    dag_id="train_pipe",
    default_args=default_args,
    start_date=datetime(2025, 2, 3),
    concurrency=4,
    schedule_interval=timedelta(minutes=5),
    max_active_runs=1,
    catchup=False,
    description="Diamonds price prediction: download → clean → train → validate → save",
)

# Таски
download_task = PythonOperator(
    python_callable=download_data,
    task_id="download_cars",
    dag=dag_cars,
)

clear_task = PythonOperator(
    python_callable=clear_data,
    task_id="clear_cars",
    dag=dag_cars,
)

train_task = PythonOperator(
    python_callable=train,
    task_id="train_cars",
    dag=dag_cars,
)

validate_task = PythonOperator(
    python_callable=validate,
    task_id="validate_cars",
    dag=dag_cars,
)

save_task = PythonOperator(
    python_callable=save_artifacts,
    task_id="save_artifacts",
    dag=dag_cars,
)

# Порядок выполнения
download_task >> clear_task >> train_task >> validate_task >> save_task
