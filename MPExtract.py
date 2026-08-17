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
        fm4.append(data1[['author']])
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
AuthorTotal = []
for i in fm3:
    Author = []
    for j in i:
        for k in j:
            if k == 0:
                Author.append(k) 
            else:
                Author.append(str(k).split(' | '))        
    AuthorTotal.append(Author)
wpt = nltk.WordPunctTokenizer()
stop_words = nltk.corpus.stopwords.words('english')
kwb1=fm2[0]
kwbb=list(np.ravel(kwb1))
kwb1 = list(set(kwbb))
kwb1.sort(key=kwbb.index)
def normalize_document(doc):
    doc = str(doc).lower()
    return doc
def mp_calculate(list_words,list_key,Authorlist):
    edge = len(list_key)
    matrix = np.zeros((edge, edge))
    AuthorlistEX1 = []
    for t in Authorlist:
        if t!=0 and t!='0':
            for Au in t:
                AuthorlistEX1.append(Au)
    AuthorlistEX = list(set(AuthorlistEX1))
    edge2 = len(AuthorlistEX)
    matrix2 = np.zeros((edge2, edge2))
    nn = -1
    AuthorWordFre = defaultdict(lambda: defaultdict(int))
    WordAuthorIndex = defaultdict(lambda: defaultdict(list))
    WordAuthorIndex2 = defaultdict(lambda: defaultdict(list))
    for word_list in list_words:
        nn +=1
        print(nn)
        if Authorlist[nn]!=0 and Authorlist[nn]!='0':
            for k in range(0,len(Authorlist[nn])):
                for i in word_list:
                    if i in list_key:
                        for j in word_list:
                            if j in list_key:
                                matrix[list_key.index(i),list_key.index(j)] = -1
                        WordAuthorIndex[i][Authorlist[nn][k]].append(nn)
                        AuthorWordFre[Authorlist[nn][k]][i] += 1
                for l in range(k+1, len(Authorlist[nn])):
                    for m in word_list:
                        if m in list_key:
                            matrix2[AuthorlistEX.index(Authorlist[nn][k]),AuthorlistEX.index(Authorlist[nn][l])] += 1
        else:
            for i in word_list:
                    if i in list_key:
                        for j in word_list:
                            if j in list_key:
                                matrix[list_key.index(i),list_key.index(j)] = -1
    for k, v in WordAuthorIndex.items():
        for nk, nv in v.items():
            WordAuthorIndex2[k][nk] = list(set(nv)) 
    for C in AuthorWordFre:
        for D in AuthorWordFre[C]:
            for E in AuthorWordFre[C]:
                matrix[list_key.index(D),list_key.index(E)] = -1  
    print (matrix[list_key.index('organic polymer'),list_key.index('monosaccharide')])
    for A in range(0, edge):
        for B in range (A, edge):
            if matrix[A,B] != -1:
                dij = 0
                for AAu, AList in WordAuthorIndex2[list_key[A]].items():
                    for BAu, BList in WordAuthorIndex2[list_key[B]].items():
                        if matrix2[AuthorlistEX.index(AAu),AuthorlistEX.index(BAu)] > 0:
                            An = 0
                            AN = 0
                            Bn = 0
                            BN = 0
                            for Aindex in AList:
                                for word in list_words[Aindex]:
                                    if word == list_key[A]:
                                        An += 1
                                    AN += 1
                            for Bindex in BList:
                                for word in list_words[Bindex]:
                                    if word == list_key[B]:
                                        Bn += 1
                                    BN += 1
                            dij += An*matrix2[AuthorlistEX.index(AAu),AuthorlistEX.index(BAu)]/(AN*AN)+Bn*matrix2[AuthorlistEX.index(AAu),AuthorlistEX.index(BAu)]/(BN*BN) 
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
    word_MP = mp_calculate(textTotal[i],kwb1,AuthorTotal[i])
    export_excel(word_MP, fmname1[i] + '-MP.xlsx')
print(word_MP)