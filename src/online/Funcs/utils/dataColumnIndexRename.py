#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   dataColumnIndexRename.py
@Time    :   2025/06/21 15:53:02
@Author  :   勾子瑭
@desc    :   用来将 data 的 index 和 columns 重命名
'''

# here put the import lib
import copy

def dataColumnIndexRename(data):
    temp = copy.deepcopy(data)
    for k,v in temp.items():
        if not hasattr(v, "columns") or not hasattr(v, "index"):
            continue
        if len(v.columns) == 0 or len(v.index) == 0:
            continue
        columns = v.columns
        if type(columns[0])==str and "_N" in columns[0]:
            v.columns = v.columns.map(lambda x : int(x.split("_N")[1]))

        index = v.index
        if type(index[0])==str and "H" in index[0]:
            v.index = v.index.map(lambda x : int(x.split("H")[1]))

    return temp
