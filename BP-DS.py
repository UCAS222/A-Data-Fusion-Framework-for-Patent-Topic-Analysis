import warnings
warnings.filterwarnings("ignore")
import logging
logger = logging.getLogger()
logger.setLevel(logging.CRITICAL)
import random
import numpy as np
import torch
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
np.set_printoptions(precision=4, suppress=True, floatmode='fixed')
random.seed(11)
np.random.seed(11)
torch.manual_seed(11)
def cal_confusion(X_train, X_test, Y_train, Y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    mlp = MLPClassifier(
        solver='adam', alpha=1e-5, hidden_layer_sizes=(10, 5),
        max_iter=200, random_state=11
    )
    mlp.fit(X_train_scaled, Y_train)
    proba = mlp.predict_proba(X_test_scaled)
    y_pred = mlp.predict(X_test_scaled)
    cm_raw = confusion_matrix(Y_test, y_pred)
    col_sum = cm_raw.sum(axis=0, keepdims=True)
    col_sum = np.where(col_sum == 0, 1e-6, col_sum)
    cm_norm = cm_raw / col_sum
    return proba, cm_raw, cm_norm
def split_data_indi(df):
    columns_to_scale = ['Frequency', 'TFIDF', 'CFMS', 'IG', 'TI', 'WSI', 'KB', 'GR']
    train_df, test_df = train_test_split(df, test_size=0.3, shuffle=True, random_state=11)
    word_train = train_df['Unnamed: 0'].tolist()
    word_test = test_df['Unnamed: 0'].tolist()
    trainX = train_df[columns_to_scale]
    trainy = train_df['Class']
    testX = test_df[columns_to_scale]
    testy = test_df['Class']
    return {
        'word_train': word_train, 'word_test': word_test,
        'trainX': trainX, 'trainy': trainy,
        'testX': testX, 'testy': testy
    }
def rectify_prob(cm_norm, prob_vector):
    weighted = np.array([cm_norm[i][i] * prob_vector[i] for i in range(len(prob_vector))])
    total = weighted.sum()
    if total == 0:
        return np.ones_like(weighted) / len(weighted)
    return weighted / total
def ds_combine(m1, m2, m3):
    n = len(m1)
    common = sum(m1[i] * m2[i] * m3[i] for i in range(n))
    K = 1.0 - common
    if K <= 0:
        K = 1e-12
    combined = np.array([m1[i] * m2[i] * m3[i] / K for i in range(n)])
    return combined / combined.sum()
if __name__ == '__main__':
    df1 = pd.read_excel('TermsDistribution.xlsx', sheet_name='MB', header=1)
    df2 = pd.read_excel('TermsDistribution.xlsx', sheet_name='MC', header=1)
    df3 = pd.read_excel('TermsDistribution.xlsx', sheet_name='MP', header=1)
    split1 = split_data_indi(df1)
    rs1, c1_raw, c1_norm = cal_confusion(split1['trainX'], split1['testX'], split1['trainy'], split1['testy'])
    print("confusion_matrix 1")
    print(c1_raw)
    w1 = c1_norm
    print(w1)
    y1 = np.trace(w1)
    print(y1 / 4)
    split2 = split_data_indi(df2)
    rs2, c2_raw, c2_norm = cal_confusion(split2['trainX'], split2['testX'], split2['trainy'], split2['testy'])
    print("confusion_matrix 2")
    print(c2_raw)
    w2 = c2_norm
    print(w2)
    y2 = np.trace(w2)
    print(y2 / 4)
    split3 = split_data_indi(df3)
    rs3, c3_raw, c3_norm = cal_confusion(split3['trainX'], split3['testX'], split3['trainy'], split3['testy'])
    print("confusion_matrix 3")
    print(c3_raw)
    w3 = c3_norm
    print(w3)
    y3 = np.trace(w3)
    print(y3 / 4)
    word_test1 = split1['word_test']
    word_test2 = split2['word_test']
    word_test3 = split3['word_test']
    common_set = set(word_test1) & set(word_test2) & set(word_test3)
    pos1 = {w: i for i, w in enumerate(word_test1)}
    pos2 = {w: i for i, w in enumerate(word_test2)}
    pos3 = {w: i for i, w in enumerate(word_test3)}
    print(f"{len(common_set)}")
    for word in word_test1:
        if word not in common_set:
            continue
        p1 = pos1[word]
        p2 = pos2[word]
        p3 = pos3[word]
        prob_mb = rs1[p1]
        prob_mc = rs2[p2]
        prob_mp = rs3[p3]
        m1 = rectify_prob(w1, prob_mb)
        m2 = rectify_prob(w2, prob_mc)
        m3 = rectify_prob(w3, prob_mp)
        m1_disc = m1 * (y1 / 4)
        m2_disc = m2 * (y2 / 4)
        m3_disc = m3 * (y3 / 4)
        m1_disc = m1_disc / (m1_disc.sum() + 1e-12)
        m2_disc = m2_disc / (m2_disc.sum() + 1e-12)
        m3_disc = m3_disc / (m3_disc.sum() + 1e-12)
        fused = ds_combine(m1_disc, m2_disc, m3_disc)
        print(word)
        print(f"MB: {prob_mb}")
        print(f"MC: {prob_mc}")
        print(f"MP: {prob_mp}")
        print(fused)