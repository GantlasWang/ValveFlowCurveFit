import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import label
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


def data_load(table_name):
    dir_str = "../../data/" + table_name
    df_all_sheets = pd.read_excel(dir_str, sheet_name=None)['Sheet1']
    selected_columns = df_all_sheets.iloc[:, [1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16]]


    return selected_columns

    # 选择第6列和第9列
    # selected_columns = df_singleGV.iloc[:, [5, 8]]  # 索引从0开始
