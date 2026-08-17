import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import NMF
import warnings
import os
import math
warnings.filterwarnings('ignore')
FILE_MB = 'MB.xlsx'
FILE_MP = 'MP.xlsx'
FILE_MC = 'MC.xlsx'
ATT_EPOCHS = 500
ATT_LR = 0.05
def load_and_normalize(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    df = pd.read_excel(filepath, header=0)
    matrix = df.values.astype(np.float64)
    min_val = np.min(matrix)
    max_val = np.max(matrix)
    if max_val - min_val < 1e-9:
        norm_matrix = matrix
    else:
        norm_matrix = (matrix - min_val) / (max_val - min_val)
    return df.index.tolist(), df.columns.tolist(), norm_matrix
def get_topsis_critic_weights(matrices):
    n_matrices = len(matrices)
    flat_data = []
    for m in matrices:
        flat_data.append(m.flatten())
    df = pd.DataFrame(np.array(flat_data).T, columns=[f'M{i}' for i in range(n_matrices)])
    std_dev = df.std().values
    corr_matrix = df.corr().values
    conflict = np.sum(1 - corr_matrix, axis=1)
    info_content = std_dev * conflict
    w_critic = info_content / np.sum(info_content)
    return w_critic / np.sum(w_critic)
def get_attention_weights_classic(matrices, d_model=None):
    tensors = [torch.tensor(m, dtype=torch.float32) for m in matrices]
    n = len(tensors)
    flat_tensors = [t.mean(dim=1) for t in tensors]
    input_dim = flat_tensors[0].shape[0] 
    if d_model is None:
        d_model = max(input_dim // 4, 16)
    W_q = nn.Parameter(torch.randn(input_dim, d_model) * 0.01)
    W_k = nn.Parameter(torch.randn(input_dim, d_model) * 0.01)
    W_v = nn.Parameter(torch.randn(input_dim, d_model) * 0.01)
    optimizer = torch.optim.Adam([W_q, W_k, W_v], lr=ATT_LR)
    X = torch.stack(flat_tensors)
    print(f"Training Classic Attention for {ATT_EPOCHS} epochs...")
    print(f"  Input feature dim: {input_dim}, Model dim (d_model): {d_model}")
    for epoch in range(ATT_EPOCHS):
        optimizer.zero_grad()
        Q = X @ W_q
        K = X @ W_k
        V = X @ W_v
        query = Q.mean(dim=0, keepdim=True)
        scores = torch.matmul(query, K.T) / math.sqrt(d_model)
        weights = torch.softmax(scores.squeeze(), dim=0)
        fused = torch.zeros_like(tensors[0])
        for i in range(n):
            fused += weights[i] * tensors[i]
        fused_feat = fused.mean(dim=1)
        fused_feat_norm = fused_feat / (torch.norm(fused_feat) + 1e-9)
        pos_loss = torch.tensor(0.0)
        for ft in flat_tensors:
            ft_norm = ft / (torch.norm(ft) + 1e-9)
            pos_loss = pos_loss + torch.dot(fused_feat_norm, ft_norm)
        pos_loss = pos_loss / n
        neg_loss = torch.tensor(0.0)
        pair_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                ni = flat_tensors[i] / (torch.norm(flat_tensors[i]) + 1e-9)
                nj = flat_tensors[j] / (torch.norm(flat_tensors[j]) + 1e-9)
                neg_loss = neg_loss + torch.dot(ni, nj)
                pair_count += 1
        neg_loss = neg_loss / pair_count
        loss = -pos_loss + 0.5 * neg_loss
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            print(f"  Epoch [{epoch+1}/{ATT_EPOCHS}], "
                  f"Loss: {loss.item():.6f}, "
                  f"Weights: {weights.detach().numpy()}")
    with torch.no_grad():
        Q = X @ W_q
        K = X @ W_k
        query = Q.mean(dim=0, keepdim=True)
        scores = torch.matmul(query, K.T) / math.sqrt(d_model)
        final_weights = torch.softmax(scores.squeeze(), dim=0).numpy()
    return final_weights
def save_upper_triangular(df_index, df_cols, matrix, filename):
    df_out = pd.DataFrame(matrix, index=df_index, columns=df_cols)
    mask = np.tri(len(df_index), k=-1, dtype=bool)
    matrix[mask] = 0
    df_out.to_excel(filename)
    print(f"Saved: {filename}")
def main():
    print("Loading and Normalizing Data...")
    idx, cols, mat_b = load_and_normalize(FILE_MB)
    _, _, mat_p = load_and_normalize(FILE_MP)
    _, _, mat_c = load_and_normalize(FILE_MC)
    matrices = [mat_b, mat_p, mat_c]
    names = ['MB', 'MP', 'MC']
    results = {}
    print("\n1. Calculating TOPSIS-CRITIC Weights...")
    w_topsis = get_topsis_critic_weights(matrices)
    print(f"  Weights: {dict(zip(names, w_topsis))}")
    fused_topsis = sum(w * m for w, m in zip(w_topsis, matrices))
    results['TOPSIS_CRITIC'] = fused_topsis
    print("\n2. Training Attention Mechanism...")
    w_att = get_attention_weights_classic(matrices)
    print(f"  Weights: {dict(zip(names, w_att))}")
    fused_att = sum(w * m for w, m in zip(w_att, matrices))
    results['Attention'] = fused_att    
    print("Done!")
if __name__ == "__main__":
    main()