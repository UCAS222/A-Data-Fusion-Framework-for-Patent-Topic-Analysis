# -*- coding: utf-8 -*-
import pandas as pd
import nltk
import numpy as np
import re
from collections import defaultdict
import openpyxl
from nltk.tokenize import MWETokenizer
print('Importing data...')
inputpath1 = "Data.xlsx"
inputpath3 = "Keywords.xlsx"
wb0 = openpyxl.load_workbook(inputpath1)
fm1 = []
fm2 = []
fmname1 = []
fmname2 = []
timecut = [2000,2022]
for name in wb0.sheetnames:
    datatotal = pd.read_excel(inputpath1, sheet_name=name)
    for i in range(0,len(timecut)-1):
        data1 = datatotal[(datatotal["Year"] > timecut[i]) & (datatotal["Year"] <= timecut[i+1])]
        fm1.append(data1[['text']])
        fmname1.append(str(timecut[i]+1) + "-" + str(timecut[i+1]))
kb = pd.read_excel("Terms.xlsx", sheet_name="Sheet1")
kb1 = []
for column in kb:
    kb1 =list(kb[column].values)
kb = kb.values.tolist()
for i in range(len(kb)):
    kb[i] = re.split(r'\s+', kb[i][0])
wb2 = openpyxl.load_workbook(inputpath3)
fm3 = []
fmname3 = []
for name in wb2.sheetnames:
    fm3.append(pd.read_excel(inputpath3, sheet_name=name))
    fmname3.append(name)
wpt = nltk.WordPunctTokenizer()
stop_words = nltk.corpus.stopwords.words('english')
kwb2=fm3[0]
kwbb=list(np.ravel(kwb2))
kwb2 = list(set(kwbb))
kwb2.sort(key=kwbb.index)
def normalize_document(doc):
    doc = str(doc).lower()
    return doc
def mb_calculate(list_words,list_key):
    edge = len(list_key)
    matrix = np.zeros((edge, edge))
    for word_list in list_words:
        docc = 0
        word_frequency = defaultdict(int)
        for i in word_list:
            print(i)
            if i in list_key:
                docc += 1
                print(docc)
                word_frequency[i] += 1
                print(word_frequency[i])       
        for row in range(0, len(matrix)):
            for col in range(row+1, len(matrix)):
                if word_frequency[list_key[row]]>0 and word_frequency[list_key[col]]>0:
                        matrix[row,col] = matrix[row,col] + ((word_frequency[list_key[row]] + word_frequency[list_key[col]])/docc)                             
    return matrix
def export_excel(export, name):
    writer = pd.ExcelWriter(name)
    export = pd.DataFrame(export)
    export.to_excel(writer, 'Sheet1', index=False)
    writer.close()
normalize_corpus = np.vectorize(normalize_document)
norm_fm = []
for fm11 in fm1:
    norm_fm.append(normalize_corpus(fm11))
for norm_fm1 in norm_fm:
    list(norm_fm1)
textTotal = []
tokenizer = MWETokenizer(kb, separator = ' ')
ttt = []
for i in norm_fm:
    text_list = []
    for j in i:
        text_list0=tokenizer.tokenize(nltk.word_tokenize(j[0]))
        ttt.append(text_list0)         
        text_list1 = []      
        for k in text_list0:
            if k in kb1:
                text_list1.append(k)   
        text_list.append(text_list1)  
    textTotal.append(text_list)
for i in range(0,len(textTotal)):
    word_MB = mb_calculate(textTotal[i],kwb2)
    export_excel(word_MB, fmname1[i] + '-MB.xlsx')