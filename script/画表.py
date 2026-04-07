import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体（解决中文显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

# 创建数据
x1 = np.array([0,29.76,51.50,59.50,62.95,65.15,67.05,67.65,68.25,68.85,69.75,71.25,72.85,76.25,100])  # x轴数据：1到10
y1 = np.array([0,9.090,16.36,21.82,27.27,32.73,38.18,40.00,41.82,43.64,47.27,54.55,65.45,80.00,80])  # 第一条线的y值

x2 = np.array([59.50,69.75,71.18,74.95,78.11,79.02,80.14,80.83,82.20,84.95,89.08,91.90,96.98,100])
y2 = np.array([0.000,4.000,5.450,10.91,16.36,18.18,20.00,21.82,25.45,32.73,43.64,54.55,80.00,80.0])  # 第二条线的y值

x3 = np.array([80.14, 85.66, 90.74, 94.61, 96.98, 97.41, 97.91, 98.74, 99.37, 100])
y3 = np.array([0.000, 5.450, 12.73, 23.64, 34.55, 40.00, 49.00, 65.00, 80.00, 80.00])

# 创建图形和坐标轴
plt.figure(figsize=(10, 6))  # 设置图形大小

# 绘制折线图
plt.plot(x1, y1, marker='o', linewidth=2, label='数据线1')  # 带圆点标记的线
plt.plot(x2, y2, marker='s', linewidth=2, label='数据线2')  # 带方形标记的线
plt.plot(x3, y3, marker='s', linewidth=2, label='数据线2')  # 带方形标记的线

# 添加标题和标签
plt.title('示例折线图', fontsize=16)
plt.xlabel('X轴标签', fontsize=12)
plt.ylabel('Y轴标签', fontsize=12)

# 添加图例
plt.legend()

# 设置网格
plt.grid(True, linestyle='--', alpha=0.7)

# 设置坐标轴范围
plt.xlim(0, 100)
plt.ylim(0, 100)

# 显示图形
plt.tight_layout()  # 自动调整子图参数
plt.show()








