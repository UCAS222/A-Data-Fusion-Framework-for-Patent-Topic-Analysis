# -*- coding: utf-8 -*-
import pandas as pd
import nltk
import numpy as np
import re
from collections import defaultdict
import os
import openpyxl
import time
import sys
from nltk.tokenize import MWETokenizer
print('Importing data...')
inputpath = "Data.xlsx"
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
wb2 = openpyxl.load_workbook("Keywords.xlsx")
fm3 = []
fmname3 = []
for name in wb2.sheetnames:
    fm3.append(pd.read_excel("Keywords.xlsx", sheet_name=name))
    fmname3.append(name)
kwb2=fm3[0]
kwbb=list(np.ravel(kwb2))
kwb2 = list(set(kwbb))
kwb2.sort(key=kwbb.index)
def normalize_document(doc):
    doc = str(doc).lower()
    return doc
def calculate_average(numbers):
    return sum([num for num in numbers]) / len(numbers)
def tfidf_feature_select(list_words):
    word_frequency = defaultdict(int)
    word_ave = defaultdict()
    word_doc_frequency = defaultdict(list)
    word_doc_p = defaultdict(list)
    word_doc_tfidf = defaultdict(list)
    word_info = defaultdict(list)
    word_infoave = defaultdict(float)
    for word_list in list_words:
        doc_frequency = defaultdict(int)
        for i in word_list:
            if len(i) > 1:
                word_frequency[i] += 1
                doc_frequency[i] += 1
        for i in doc_frequency:
            word_doc_frequency[i].append(doc_frequency[i])
            word_doc_p[i].append(doc_frequency[i]/sum(doc_frequency.values()))
    for i in word_doc_frequency:
        for j in word_doc_frequency[i]:
            word_doc_tfidf[i].append(j*np.log(974/len(word_doc_frequency[i])))
    for i in  word_doc_tfidf:
        word_ave[i] = calculate_average( word_doc_tfidf[i])
    sumfre = sum(word_frequency.values())
    for i in word_doc_p:
        for j in word_doc_p[i]:
            word_info[i].append((-word_frequency[i]/sumfre*np.log(word_frequency[i]/sumfre))-(-j*np.log(j)))
    for i in  word_info:
        word_infoave[i] = calculate_average( word_info[i])
    return word_ave,word_infoave
def SWI_feature_select(list_words, list_ipc):
    word_ipc = defaultdict(lambda: defaultdict(int))
    word_ipc_ipcbisum = defaultdict(float)
    k = -1
    for word_list in list_words:
        k += 1
        for i in word_list:
            if len(i) > 1:
                for j in list_ipc[k]:
                    word_ipc[i][j] += 1
    for i in word_ipc:
        for j in word_ipc[i]:
            word_ipc_ipcbisum[i] += -word_ipc[i][j]/sum(word_ipc[i].values())*np.log(word_ipc[i][j]/sum(word_ipc[i].values()))
    return  word_ipc_ipcbisum
def Growth_feature_select(list_words, list_year):
    wordrat = defaultdict(float)
    wordyearfre = defaultdict(lambda: defaultdict(int))
    k = -1
    for word_list in list_words:
        k += 1
        for i in word_list:
            wordyearfre[i][list_year[k][0]] += 1
    for i in wordyearfre:
        a = wordyearfre[i]
        keys_list = list(a.keys())
        for j in keys_list:
            if a[j-1]>0:
                rat = (a[j]-a[j-1])/a[j-1]
                if rat > wordrat[i]:
                    wordrat[i] = rat
    return wordrat
def export_excel(export, name, column):
    pf = pd.DataFrame.from_dict(list(export.items()))
    pf.columns = ['Word', column]
    pf = pf.sort_values(by=[column], ascending=False)
    pf.fillna('', inplace=True)
    file_path = pd.ExcelWriter('answer/' + name)
    pf.to_excel(file_path, na_rep='', index=False)
    file_path.close()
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
print('Calculating tfidf...')
word_tfidf1 =tfidf_feature_select(text_list)
export_excel(word_tfidf1[0], fmname[0] + '-tfidf.xlsx', 'CMFS')
export_excel(word_tfidf1[1], fmname[0] + '-info.xlsx', 'Info')
print('Calculating SWI...')
feature1 = SWI_feature_select(text_list,fm4.values)
export_excel(feature1, fmname[0] + '-SWI.xlsx','WSI')
print('Calculating Growth Weight...')
word_kb1 = Growth_feature_select(text_list,fm5.values)
export_excel(word_kb1, fmname[0] + '-Rate.xlsx', 'Rat')
print('Exporting results...')