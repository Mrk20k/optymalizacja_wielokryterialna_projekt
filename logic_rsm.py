import numpy as np
import pandas as pd

def calculate_rsm(df_norm, weights, ref_points_indices):
    """
    Oblicza ranking metodą Zbiorów Odniesienia (RSM) w wersji uproszczonej.
    
    ref_points_indices: słownik {indeks_wiersza: 'klasa'}
      - 'aspiration': Punkt do którego dążymy (Klasa 1)
      - 'status_quo': Punkt którego unikamy (Klasa 2)
    """
    scores = []
    
    # Konwersja danych do macierzy ważonej
    mat_weighted = df_norm * weights
    
    # Wyciągamy wektory punktów odniesienia z macierzy
    # Tworzymy listy wektorów dla punktów aspiracji i status quo
    aspirations = []
    reservations = [] # status quo
    
    for idx, typ in ref_points_indices.items():
        vec = mat_weighted.iloc[idx].values
        if typ == 'aspiration':
            aspirations.append(vec)
        else:
            reservations.append(vec)
            
    # Jeśli użytkownik nie wybrał punktów, zwracamy zera
    if not aspirations and not reservations:
        return np.zeros(len(df_norm))

    # Główna pętla obliczeń
    for i in range(len(mat_weighted)):
        u = mat_weighted.iloc[i].values
        
        # 1. Znajdź najbliższy punkt aspiracji (d+)
        dist_to_asp = np.inf
        if aspirations:
            dists = [np.linalg.norm(u - asp) for asp in aspirations]
            dist_to_asp = min(dists)
            
        # 2. Znajdź najbliższy punkt status quo (d-)
        dist_to_res = np.inf
        if reservations:
            dists = [np.linalg.norm(u - res) for res in reservations]
            dist_to_res = min(dists)
            
        # 3. Logika Scoringu RSM (Uproszczona)
        # Jeśli mamy oba typy punktów:
        if aspirations and reservations:
            # Klasyczny wzór TOPSIS-owy, ale względem lokalnych punktów
            score = dist_to_res / (dist_to_asp + dist_to_res)
        
        # Jeśli mamy tylko punkty aspiracji (dążymy do nich)
        elif aspirations:
            # Im mniejsza odległość, tym lepiej (odwracamy skalę np. 1/(1+d))
            score = 1 / (1 + dist_to_asp)
            
        # Jeśli mamy tylko punkty status quo (uciekamy od nich)
        elif reservations:
            # Im większa odległość, tym lepiej
            score = 1 - (1 / (1 + dist_to_res))
            
        scores.append(score)
        
    return np.array(scores)