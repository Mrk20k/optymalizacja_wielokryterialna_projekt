import numpy as np
import pandas as pd

def calculate_sp_cs(df_norm, weights, ref_points_indices):
    """
    Metoda SP-CS (Safety Principle).
    Opiera się na rzutowaniu punktów na odcinek (krzywą szkieletową)
    łączący punkt Aspiracji z punktem Status Quo.
    """
    # 1. Ważenie macierzy
    mat_weighted = df_norm * weights
    
    # 2. Rozdzielenie punktów
    aspirations = []
    reservations = []
    
    for idx, typ in ref_points_indices.items():
        vec = mat_weighted.iloc[idx].values
        if typ == 'aspiration':
            aspirations.append(vec)
        else:
            reservations.append(vec)
            
    if not aspirations or not reservations:
        return None

    scores = []
    
    # 3. Główna pętla
    for i in range(len(mat_weighted)):
        u = mat_weighted.iloc[i].values
        
        # Szukamy MINIMUM (bo w SP-CS im mniej tym lepiej)
        best_local_score = np.inf
        
        for A in aspirations:
            for B in reservations:
                # Wektor V (Oś): Od A do B
                V = B - A
                len_sq = np.dot(V, V)
                
                if len_sq < 1e-9: continue
                
                # Wektor W: Od A do U
                W = u - A
                
                # Rzutowanie (parametr t)
                t = np.dot(W, V) / len_sq
                t_clamped = max(0, min(1, t)) # Ograniczenie do odcinka
                
                # Punkt rzutu P
                P = A + (t_clamped * V)
                
                # Odległość Czebyszewa (Max różnica współrzędnych)
                dist_chebyshev = np.max(np.abs(u - P))
                
                # Wynik = Parametr t + Odległość
                current_score = t + dist_chebyshev
                
                if current_score < best_local_score:
                    best_local_score = current_score
        
        scores.append(best_local_score)
        
    return np.array(scores)