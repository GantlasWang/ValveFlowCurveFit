import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import label
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


def data_load(table_name, sheet_index):
    dir_str = "../../data/" + table_name
    df_all_sheets = pd.read_excel(dir_str, sheet_name=None)

    sheet_name = list(df_all_sheets.keys())[sheet_index]

    if sheet_index == 1:
        df_singleGV = df_all_sheets[sheet_name]
        selected_columns = df_singleGV[['GV1~4指令', '实际流量']]

    else:
        df_multiGV = df_all_sheets[sheet_name]
        selected_columns = df_multiGV[['GV1、2指令','GV3指令','GV4指令', '实际流量']]

    return selected_columns

    # 选择第6列和第9列
    # selected_columns = df_singleGV.iloc[:, [5, 8]]  # 索引从0开始
