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
inputpath2 = "Keywords.xlsx"
wb0 = openpyxl.load_workbook(inputpath1)
fm1 = []
fm4 = []
fmname1 = []
timecut = [2000,2022]
for name in wb0.sheetnames:
    datatotal = pd.read_excel(inputpath1, sheet_name=name)
    for i in range(0,len(timecut)-1):
        data1 = datatotal[(datatotal["Year"] > timecut[i]) & (datatotal["Year"] <= timecut[i+1])]
        fm1.append(data1[['text']])
        fm4.append(data1[['citing']])
        fmname1.append(str(timecut[i]+1) + "-" + str(timecut[i+1]))  
kb = pd.read_excel("Terms.xlsx", sheet_name="Sheet1")
kb1 = []
for column in kb:
    kb1 =list(kb[column].values)
kb = kb.values.tolist()
for i in range(len(kb)):
    kb[i] = re.split(r'\s+', kb[i][0])
wb1 = openpyxl.load_workbook(inputpath2)
fm2 = []
fmname2 = []
for name in wb1.sheetnames:
    fm2.append(pd.read_excel(inputpath2, sheet_name=name))
    fmname2.append(name)
fm3 = []
for i in fm4:
    fm3.append((i.values).tolist())
#分列
CiteTotal = []
for i in fm3:
    Cite = []
    for j in i:
        for k in j:
            if k == 0:
                Cite.append(k) 
            else:
                Cite.append(k.split(' | '))    
    CiteTotal.append(Cite)           
wpt = nltk.WordPunctTokenizer()
stop_words = nltk.corpus.stopwords.words('english')
kwb1=fm2[0]
kwbb=list(np.ravel(kwb1))
kwb1 = list(set(kwbb))
kwb1.sort(key=kwbb.index)
def normalize_document(doc):
    doc = str(doc).lower()
    return doc
def mc_calculate(list_words,list_key,Citing):
    edge = len(list_key)
    matrix = np.zeros((edge, edge))
    nn = -1
    CitingWordFre = defaultdict(lambda: defaultdict(int))
    WordCitingFresum = defaultdict(lambda: defaultdict(int))
    listfre = []
    listword2 = []
    for word_list in list_words:
        lf=0
        wl = []
        for i in word_list:
            if i in list_key:
                lf += 1
                wl.append(i)
        listfre.append(lf)
        listword2.append(list(set(wl)))
    for word_list in listword2:
        nn +=1
        for i in word_list:
            if i in list_key:
                if Citing[nn] != 0:
                    for k in Citing[nn]:
                        WordCitingFresum[i][k]+= listfre[nn]
    nn = -1
    for word_list in list_words:
        nn +=1
        lf=0
        for i in word_list:
            if i in list_key:
                for j in word_list:
                    if j in list_key:
                        matrix[list_key.index(i),list_key.index(j)] = -1  
                if Citing[nn] != 0 and Citing[nn] !='0':
                    for k in Citing[nn]:
                        CitingWordFre[k][i] += 1
    for A in range(0, edge):
        for B in range (A, edge):
            if matrix[A,B] != -1:
                dij = 0
                for ACi, AFresum in WordCitingFresum[list_key[A]].items():
                    for BCi, BFresum in WordCitingFresum[list_key[B]].items():
                        if ACi == BCi:
                            An = CitingWordFre[ACi][list_key[A]]
                            Bn = CitingWordFre[BCi][list_key[B]]
                            Nc = AFresum + BFresum                      
                            dij += (An+Bn)/Nc
                            if dij != 0:
                                print('dij')
                                print(dij)                                                               
                matrix[A,B] = dij          
    for A in range(0, edge):
        for B in range (0, edge):
            if matrix[A,B] == -1:
                matrix[A,B] = 0  
    return matrix
def export_excel(export, name):
    writer = pd.ExcelWriter(name)
    export = pd.DataFrame(export)
    export.to_excel(writer, 'Sheet1',index=False)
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
    word_MC = mc_calculate(textTotal[i],kwb1,CiteTotal[i])
    export_excel(word_MC, fmname1[i] + '-MC.xlsx')
print(word_MC)