import numpy as np
import pandas as pd

def calculate_topsis(df_norm, weights):
    """
    Oblicza ranking metodą TOPSIS.
    df_norm: DataFrame ze znormalizowanymi danymi (wszystko jako KOSZT).
    weights: tablica numpy z wagami (sum = 1).
    """
    # 1. Ważenie macierzy
    mat_weighted = df_norm * weights
    
    # 2. Wyznaczanie punktów odniesienia (MIN/MAX)
    # Ponieważ dane wejściowe są typu KOSZT: PIS = MIN, NIS = MAX
    PIS = mat_weighted.min()
    NIS = mat_weighted.max()
    
    # 3. Odległości Euklidesowe
    d_pos = np.sqrt(((mat_weighted - PIS)**2).sum(axis=1))
    d_neg = np.sqrt(((mat_weighted - NIS)**2).sum(axis=1))
    
    # 4. Współczynnik R
    # Zabezpieczenie przed dzieleniem przez zero
    denominator = d_pos + d_neg
    scores = np.divide(d_neg, denominator, out=np.zeros_like(d_neg), where=denominator!=0)
    
    return scores