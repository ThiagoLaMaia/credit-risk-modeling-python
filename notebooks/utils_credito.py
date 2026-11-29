"""Funções de apoio reutilizadas nos notebooks 04 e 05.

Os notebooks 01 a 03 fazem cada passo de forma explícita, para fins didáticos.
Este módulo apenas empacota esses mesmos passos para não repeti-los.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DADOS = Path(__file__).resolve().parent.parent / "dados"


def limpar(cr_loan: pd.DataFrame) -> pd.DataFrame:
    """Mesma limpeza do notebook 01: outliers e dados faltantes."""
    df = cr_loan.copy()
    df = df[~(df["person_emp_length"] > 60)]
    df = df[~(df["person_age"] > 100)]
    df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].median())
    df = df.dropna(subset=["loan_int_rate"])
    return df.reset_index(drop=True)


def carregar_limpa() -> pd.DataFrame:
    """Lê cr_loan_clean.csv (gerado no notebook 01) ou recria a partir da base bruta."""
    caminho = DADOS / "cr_loan_clean.csv"
    if caminho.exists():
        return pd.read_csv(caminho)
    df = limpar(pd.read_csv(DADOS / "cr_loan2.csv"))
    df.to_csv(caminho, index=False)
    return df


def preparar(cr_loan_clean: pd.DataFrame) -> pd.DataFrame:
    """One-hot encoding das variáveis categóricas (notebook 02)."""
    cred_num = cr_loan_clean.select_dtypes(include="number")
    cred_str = cr_loan_clean.select_dtypes(exclude="number")
    cred_str_onehot = pd.get_dummies(cred_str, dtype=int)
    return pd.concat([cred_num, cred_str_onehot], axis=1)


def dividir(cr_loan_prep: pd.DataFrame, test_size: float = 0.4, seed: int = 123):
    """Separa X/y e treino/teste com a mesma semente usada nos notebooks."""
    X = cr_loan_prep.drop("loan_status", axis=1)
    y = cr_loan_prep[["loan_status"]]
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def ks_gini(y_true, prob):
    """Estatística KS e índice Gini (métricas clássicas de bancos)."""
    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(np.ravel(y_true), prob)
    ks = float(np.max(tpr - fpr))
    gini = 2 * roc_auc_score(np.ravel(y_true), prob) - 1
    return ks, gini
