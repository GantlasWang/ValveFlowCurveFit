import pandas as pd
import matplotlib.pyplot as plt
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
        selected_columns = df_multiGV[['zonghe','GV1','GV2', 'GV3', 'p_gaopai', 't_gaopai',
                                       'p_tiaojie', 't_tiaojie']]

    return selected_columns







