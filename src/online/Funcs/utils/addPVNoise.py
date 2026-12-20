#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   addPVNoise.py
@Time    :   2025/07/05 22:22:04
@Author  :   勾子瑭
@Desc    :   用来添加不同的光伏白噪声方法
'''

import pandas as pd
import numpy as np

def add_normal_noise(data, noise_level=0.1):
    """
    添加加性白噪声 (Addictive White Noise)
    :param data: 原始发电功率数据
    :param noise_level: 噪声水平(标准差比例)
    :return: 添加噪声后的数据
    """
    noise = np.random.normal(0, noise_level, len(data))
    noisy_data = data + noise
    return noisy_data

def add_multiplicative_noise(data, noise_level=0.05, seed_base=42):
    """
    添加乘性高斯噪声 (Multiplicative Gaussian Noise)
    保证每一列的噪声模式不同，但可以通过 seed_base 复现。

    :param data: pandas Series (单列数据)
    :param noise_level: 相对标准差 (0.05 代表 5% 波动)
    :param seed_base: 主程序传入的基础随机种子
    :return: 添加噪声后的非负数据
    """
    # 1. 获取列的标识符 (处理 data.name 可能是字符串的情况)
    try:
        col_id = int(data.name)
    except (ValueError, TypeError):
        # 如果列名是字符串(如 'PV_1'), 使用哈希值取正
        col_id = abs(hash(data.name)) % 1000000

    # 2. 结合基础种子和列ID生成唯一的种子
    # 这样可以保证不同列的噪声不同，但整体是固定的
    col_seed = int(seed_base + col_id)

    # 3. 创建独立的随机数生成器 (不影响全局状态)
    rng = np.random.default_rng(col_seed)

    # 4. 生成噪声并计算
    # 均值为1，标准差为 noise_level
    noise = 1 + rng.normal(0, noise_level, len(data))
    noisy_data = data * noise

    # 5. 物理约束：光伏功率不能为负
    return np.maximum(0, noisy_data)
