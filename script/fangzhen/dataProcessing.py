import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import pandas as pd


def flow_calculate(df):
    # 满负荷下
    # 调节级压力 16.66
    # 调节级温度 511.11
    # 高排压力 4.18
    # 高排温度 324.4

    df['flow'] = np.sqrt(
        (df['p_tiaojie'] ** 2 - df['p_gaopai'] ** 2) /
        (16.66 ** 2 - 4.18 ** 2)
    ) * np.sqrt(
        (511.11 + 273.15) /
        (df['t_tiaojie'] + 273.15)
    ) * 100



def data_enhance(df):
    flow_new = np.linspace(0, df['flow'].min(), 200)  # 从 0 到 56 均匀递增
    gv3_new = np.linspace(0, df['GV3'].min(), 200)  # 从 0 到 43 均匀递增
    zonghe_new = np.linspace(0, df['zonghe'].min(), 200)  # 从 0 到 43 均匀递增

    df_new = pd.DataFrame(0, index=range(200), columns=df.columns)
    df_new['flow'] = flow_new
    df_new['GV3'] = gv3_new
    df_new['zonghe'] = zonghe_new
    df_result = pd.concat([df, df_new], ignore_index=True)
    return df_result



def data_process(df, valve_mode):
    flow_calculate(df)
    df = data_enhance(df)
    if valve_mode == 'multi':
        return df[['zonghe', 'GV1', 'GV2', 'GV3', 'flow']]
    else :
        return df[['zonghe', 'GV1', 'flow']]






