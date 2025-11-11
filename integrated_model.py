import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging
from typing import Dict, List, Tuple, Optional
import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def set_chinese_font():
    font_path = "C:/Windows/Fonts/msyh.ttc"
    if os.path.exists(font_path):
        zh_font = fm.FontProperties(fname=font_path)
        plt.rcParams['font.family'] = zh_font.get_name()
        plt.rcParams['axes.unicode_minus'] = False
        print(f"已设置中文字体: {zh_font.get_name()}")
    else:
        print("警告：未找到微软雅黑字体 'C:/Windows/Fonts/msyh.ttc'，中文可能无法正常显示。")

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)
set_chinese_font()

class MuskingumRouting(nn.Module):