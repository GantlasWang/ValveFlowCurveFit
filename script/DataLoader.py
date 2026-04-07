import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import label
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

df = pd.read_excel('../data/suizhong_1_exp.xls', sheet_name='多阀', usecols='B,C,D,E,F,G,M')

# print(df.head())
# print(df['MW'])
# print(df.describe())

# x:流量指令 Y:实际流量
x = df.iloc[:,1]
y = df.iloc[:,-1]

plt.figure(figsize = (8,8))
plt.plot(x,y,
         label = '流量特性曲线',
         color = 'black',
         marker = 'o',
         linestyle = '-',
         linewidth = 2,
         markersize = 5,
         )

# 参考线
x_min, x_max = min(x), max(x)
y_min, y_max = min(y), max(y)
center_x = (x_min + x_max) / 2
center_y = (y_min + y_max) / 2
plt.axline((center_x, center_y), slope=1,
           color='red',
           linestyle='--',
           linewidth=2,
           label='斜率为1参考线')


plt.title('流量特性曲线', fontsize = 15)
plt.xlabel('流量指令', fontsize = 15)
plt.ylabel('实际流量', fontsize = 15)
plt.grid(True, alpha = 0.5)
plt.legend(loc = 'best')

plt.tight_layout()
plt.show()

