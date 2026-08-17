# -*- coding: utf-8 -*-
import pandas as pd
import nltk
import numpy as np
import re
from collections import defaultdict
import math
import os
import shutil
import openpyxl
import time
import sys
from nltk.tokenize import MWETokenizer
print('Importing data...')
inputpath = "Data.xlsx"
outputpath = "Result1.xlsx"
wb0 = openpyxl.load_workbook(inputpath)
i = 0
j = 0
k = 0
fm = []
fmname = []
for name in wb0.sheetnames:
    if name == 'IPC':
        fm4 = pd.read_excel(inputpath, sheet_name="IPC")
        j = 1
    elif name == 'Year':
        fm5 = pd.read_excel(inputpath, sheet_name="Year")
        k = 1
    else:
        i = 1
        fm.append(pd.read_excel(inputpath, sheet_name=name))
        fmname.append(name)
if i == 0:
    print("No text data detected! Please put the data into the data.xlsx file correctly.")
    time.sleep(10)
    sys.exit()
if j == 0:
    print("Please put the IPC data into the data.xlsx file and name it  as 'IPC' correctly.")
    time.sleep(10)
    sys.exit()
if k == 0:
    print("Please put the Year data into the data.xlsx file and name it  as 'Year' correctly.")
    time.sleep(10)
    sys.exit()
wpt = nltk.WordPunctTokenizer()
kb = pd.read_excel("Terms.xlsx", sheet_name="Sheet1")
kb1 = []
for column in kb:
    kb1 =list(kb[column].values)
kb = kb.values.tolist()
for i in range(len(kb)):
    kb[i] = re.split(r'\s+', kb[i][0])
def normalize_document(doc):
    doc = str(doc).lower()
    return doc
def cmfs_feature_select(list_words):
    sent_keyword_list = []
    word_frequency = defaultdict(int)
    word_frequency_list = []
    for word_list in list_words:
        doc_frequency = defaultdict(int)
        for i in word_list:
            if len(i) > 1:
                doc_frequency[i] += 1
                word_frequency[i] += 1
        word_tf = {}
        for i in doc_frequency:
            word_tf[i] = doc_frequency[i] / sum(doc_frequency.values())
        sent_keyword_list.append(word_tf)
        word_frequency_list.append(doc_frequency)
    return sent_keyword_list, word_frequency, word_frequency_list
def TI_feature_select(list_words, list_ipc):
    word_frequency = defaultdict(int)
    word_ipc = defaultdict(list)
    word_ipccount = defaultdict(int)
    word_ti = defaultdict()
    k = -1
    for word_list in list_words:
        k += 1
        for i in word_list:
            if len(i) > 1:
                word_frequency[i] += 1
                for j in list_ipc[k]:
                    word_ipc[i].append(j)
    for key in word_ipc:
        word_ipc[key] = list(set(word_ipc[key]))
        if np.nan in word_ipc[key]:
            word_ipc[key].remove(np.nan)
        word_ipc[key].sort()
        word_ipccount[key] = len(word_ipc[key])
        word_ti[key] = word_ipccount[key] * math.log(word_frequency[key])
    return word_frequency, word_ipc, word_ipccount, word_ti
def Kleinberg_feature_select(list_words, list_year):
    list_2020 = []
    word_2020 = []
    word_frequency = defaultdict(int)
    word_count = defaultdict(int)
    word_kb = defaultdict()
    k = -1
    for word_list in list_words:
        k += 1
        if list_year[k] > (max(list_year) - 1):
            list_2020.extend(word_list)
            word_2020.append(word_list)
    list_2020 = list(set(list_2020))
    for list_key in list_2020:
        if len(list_key) > 1:
            for word_key in word_2020:
                if list_key in word_key:
                    word_count[list_key] += 1
    for list_key in list_2020:
        if len(list_key) > 1:
            for word_list in list_words:
                if list_key in word_list:
                    word_frequency[list_key] += 1
    for list_key in list_2020:
        if len(list_key) > 1:
            word_kb[list_key] = word_count[list_key] * math.log(
                (word_count[list_key] / len(list_2020)) / (word_frequency[list_key] / len(list_words))) + (
                                        len(list_2020) - word_count[list_key]) * math.log(
                (1 - word_count[list_key] / len(list_2020)) / (1 - word_frequency[list_key] / len(list_words)))
    return word_frequency, word_count, word_kb
def export_excel(export, name, column):
    pf = pd.DataFrame.from_dict(list(export.items()))
    pf.columns = ['Word', column]
    pf = pf.sort_values(by=[column], ascending=False)
    pf.fillna(' ', inplace=True)
    file_path = pd.ExcelWriter('answer/' + name)
    pf.to_excel(file_path, na_rep='', index=False)
    file_path.close()
def cmfs_feature_calculate(text_list):
    features = cmfs_feature_select(text_list)
    feature1 = features[0]
    feature2 = features[1]
    feature3 = {}
    feature5 = features[2]
    for i in feature2:
        feature3[i] = feature2[i] / sum(feature2.values())
    feature4 = []
    for f1_list in feature1:
        j = 0
        for i in f1_list:
            j += feature3[i]
        feature4.append(j)
    sum0 = 0
    for value in feature2.values():
        if isinstance(value, int):
            sum0 += value
    word_cmfs = defaultdict(int)
    doc_cmfs_list = []
    j = -1
    for f1_list in feature1:
        j += 1
        doc_cmfs = {}
        sum1 = 0
        for value in f1_list.values():
            sum1 += value                
        for i in f1_list:
            doc_cmfs[i] = ((f1_list[i] + 1) ** 2) / ((feature3[i] + len(feature1)) * (feature4[j] + len(feature2)))
            word_cmfs[i] += feature5[j][i] / feature2[i] * doc_cmfs[i]
        doc_cmfs_list.append(doc_cmfs)
    return word_cmfs,feature2
def TI_feature_calculate(text_list):
    features = TI_feature_select(text_list, fm4.values)
    return features
def export_excel2(feature, name):
    feature1 = feature[1]
    feature2 = feature[3]
    fs1 = np.array(list(feature1.items()), dtype=object)
    fs2 = np.array(list(feature2.items()), dtype=object)
    fs3 = np.hstack((fs2, fs1))
    fs4 = np.delete(fs3, 2, axis=1)
    fs4 = fs4.tolist()
    pf = pd.DataFrame.from_dict(fs4)
    pf.columns = ['Word', 'TI', 'IPC']
    pf = pf.sort_values(by=['TI'], ascending=False)
    pf.fillna(' ', inplace=True)
    file_path = pd.ExcelWriter('answer/' + name)
    pf.to_excel(file_path, na_rep='', index=False)
    file_path.close()
def Kleinberg_feature_calculate(norm_fm):
    features = Kleinberg_feature_select(text_list, fm5.values)
    feature1 = features[2]
    return feature1
if not os.path.exists('answer/'):
    os.mkdir('answer/')
normalize_corpus = np.vectorize(normalize_document)
norm_fm = []
for fm1 in fm:
    norm_fm.append(normalize_corpus(fm1))
norm_fm4 = normalize_corpus(fm4)
norm_fm5 = normalize_corpus(fm5)
i = -1
for norm_fm1 in norm_fm:
    list(norm_fm1)
    i = i + 1
list(norm_fm4)
list(norm_fm5)
aa = norm_fm[0]
text_list = []
tokenizer = MWETokenizer(kb, separator = ' ')
ttt = []
for i in norm_fm:
    for j in i:
        text_list0=tokenizer.tokenize(nltk.word_tokenize(j[0]))
        ttt.append(text_list0)         
        text_list1 = []      
        for k in text_list0:
            if k in kb1:
                text_list1.append(k)   
        text_list.append(text_list1)   
print('Calculating CMFS...')
word_cmfs1 = cmfs_feature_calculate(text_list)
export_excel(word_cmfs1[0], fmname[0] + '-CMFS.xlsx', 'CMFS')
export_excel(word_cmfs1[1], fmname[0] + '-Frequency.xlsx', 'Frequency')
print('Calculating TI...')
feature1 = TI_feature_calculate(text_list)
export_excel2(feature1, fmname[0] + '-TI.xlsx')
print('Calculating Kleinberg Weight...')
word_kb1 = Kleinberg_feature_calculate(text_list)
export_excel(word_kb1, fmname[0] + '-KB.xlsx', 'KB Weight')
print('Exporting results...')
excel_path = 'answer'
write_path = outputpath
for file in os.listdir(excel_path):
    if ('.xlsx' in file):
        file_path = os.path.join(excel_path, file)
        df = pd.read_excel(file_path)
        columns = list(df.columns)
        value = [str] * len(columns)
        str_convert = dict(zip(columns, value))
        df = pd.read_excel(file_path, converters=str_convert)
        keys = list(df.keys())
        values = df.values.tolist()
        sheet_name = file.replace('.xlsx', '')
        if os.path.exists(write_path):
            wb = openpyxl.load_workbook(write_path)
        else:
            wb = openpyxl.Workbook()
        if sheet_name in wb.sheetnames:
            del wb[sheet_name]
        wb.create_sheet(title=sheet_name, index=0)
        wb[sheet_name].append(keys)
        for value in values:
            wb[sheet_name].append(value)
        for name in wb.sheetnames:
            ws = wb[name]
            if ws.cell(1, 1).value == None:
                del ws
        if 'Sheet' in wb.sheetnames:
            del wb['Sheet']
        wb.save(write_path)
shutil.rmtree('answer')
print('Export successfully! Please go to the "Result1.xlsx" file in the root directory of the software to view it.')
time.sleep(10)
sys.exit()