import os
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (normalized_mutual_info_score, adjusted_rand_score)
from collections import Counter
import warnings
warnings.filterwarnings('ignore')
NETWORK_DIR = './'
KW_FILE = 'KW.xlsx'
ANSWER_FILE = 'Answer.txt'
NUM_NETWORKS = 6
NPMI_WINDOW = 10
NPMI_TOP_N = 10
def load_kw_mapping(filepath):
    df = pd.read_excel(filepath)
    idx_to_word = {}
    word_to_idx = {}
    for _, row in df.iterrows():
        idx = int(row['No'])
        word = str(row['word']).strip()
        idx_to_word[idx] = word
        word_to_idx[word] = idx
    return idx_to_word, word_to_idx
def load_ground_truth(filepath):
    word_to_true_label = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('\t')
            if len(parts) < 2:
                parts = line.split()
            word = parts[0].strip()
            label = int(parts[1].strip())
            word_to_true_label[word] = label
    return word_to_true_label
def build_graph_from_matrix(matrix, idx_to_word):
    G = nx.Graph()
    n = matrix.shape[0]
    for i in range(n):
        if i in idx_to_word:
            G.add_node(i, word=idx_to_word[i])
        else:
            G.add_node(i, word=f'node_{i}')
    for i in range(n):
        for j in range(i + 1, n):
            weight = matrix[i, j]
            if weight > 0:
                G.add_edge(i, j, weight=weight)
    return G
def louvain_community_detection(G, seed=80):
    communities = nx.community.louvain_communities(G, seed=seed)
    node_to_community = {}
    for comm_id, comm_nodes in enumerate(communities):
        for node in comm_nodes:
            node_to_community[node] = comm_id
    return node_to_community
def align_labels(true_labels, pred_labels, num_true_topics):
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    num_pred_topics = len(set(pred_labels))
    contingency = np.zeros((num_true_topics, num_pred_topics), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        if t < num_true_topics and p < num_pred_topics:
            contingency[t, p] += 1
    row_ind, col_ind = linear_sum_assignment(-contingency)
    pred_to_true = {}
    for r, c in zip(row_ind, col_ind):
        pred_to_true[c] = r
    aligned_pred = np.array([pred_to_true.get(p, -1) for p in pred_labels])
    return aligned_pred

def compute_npmi(word_list, idx_to_word, matrix, top_n=NPMI_TOP_N, window=NPMI_WINDOW):
    n = matrix.shape[0]
    word_freq = {}
    for idx, word in idx_to_word.items():
        if idx < n:
            freq = np.sum(matrix[idx, :] > 0)
            word_freq[word] = max(freq, 1)
    total_docs = n
    pair_cooccur = {}
    for i in range(n):
        for j in range(i + 1, n):
            if matrix[i, j] > 0:
                w_i = idx_to_word.get(i, f'node_{i}')
                w_j = idx_to_word.get(j, f'node_{j}')
                pair = tuple(sorted([w_i, w_j]))
                pair_cooccur[pair] = pair_cooccur.get(pair, 0) + 1
    npmi_values = []
    words = word_list[:top_n]
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            w_i, w_j = words[i], words[j]
            pair = tuple(sorted([w_i, w_j]))
            cooccur_count = pair_cooccur.get(pair, 0)
            p_ij = (cooccur_count + 1e-10) / total_docs
            p_i = (word_freq.get(w_i, 1) + 1e-10) / total_docs
            p_j = (word_freq.get(w_j, 1) + 1e-10) / total_docs
            pmi = np.log(p_ij / (p_i * p_j + 1e-10) + 1e-10)
            npmi = pmi / (-np.log(p_ij + 1e-10) + 1e-10)
            npmi = np.clip(npmi, -1, 1)
            npmi_values.append(npmi)
    if len(npmi_values) == 0:
        return 0.0
    return np.mean(npmi_values)
def evaluate_network(network_file, idx_to_word, word_to_true_label, num_true_topics):
    network_name = os.path.basename(network_file)
    print(f"\n{'='*60}")
    print(f"Processing: {network_name}")
    print(f"{'='*60}")
    matrix = pd.read_excel(network_file, header=None).values.astype(np.float64)
    n = matrix.shape[0]
    print(f" Matrix size: {n} x {n}")
    G = build_graph_from_matrix(matrix, idx_to_word)
    node_to_community = louvain_community_detection(G)
    num_communities = len(set(node_to_community.values()))
    valid_nodes = []
    true_labels = []
    pred_labels = []
    for node_idx in range(n):
        word = idx_to_word.get(node_idx, f'node_{node_idx}')
        if word in word_to_true_label and node_idx in node_to_community:
            valid_nodes.append(node_idx)
            true_labels.append(word_to_true_label[word])
            pred_labels.append(node_to_community[node_idx])
    print(f" Effective nodes: {len(valid_nodes)}")
    if len(valid_nodes) == 0:
        print(" ⚠️ No valid nodes; skipping.")
        return None
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    aligned_pred = align_labels(true_labels, pred_labels, num_true_topics)
    nmi = normalized_mutual_info_score(true_labels, aligned_pred)
    ari = adjusted_rand_score(true_labels, aligned_pred)
    print(f"\n 📊 Results:")
    print(f" {'─'*40}")
    print(f" NMI: {nmi:.4f}")
    print(f" ARI: {ari:.4f}")
    return {
        'network': network_name,
        'nmi': nmi,
        'ari': ari,
    }
def main():
    idx_to_word, word_to_idx = load_kw_mapping(KW_FILE)
    word_to_true_label = load_ground_truth(ANSWER_FILE)
    num_true_topics = len(set(word_to_true_label.values()))
    all_results = []
    for i in range(1, NUM_NETWORKS + 1):
        network_file = os.path.join(NETWORK_DIR, f'Network{i}.xlsx')
        if not os.path.exists(network_file):
            print(f"\n⚠️ File not found: {network_file}，Passing")
            continue
        result = evaluate_network(
            network_file,
            idx_to_word,
            word_to_true_label,
            num_true_topics
        )
        if result is not None:
            all_results.append(result)
if __name__ == "__main__":
    main()