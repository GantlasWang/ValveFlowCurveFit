import numpy as np
import torch
import matplotlib.pyplot as plt

from dataLoaderExp import data_load
from dataProcessing import DataProcessor
from nnetwork import MonotonicNetwork
from trainModel import Trainer
from selectOptimalPoints import select_key_points


def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 生成或加载数据
    # x, y = generate_sample_data()
    data_original = data_load("benxi_1_exp.xls", 1)

    x = data_original.iloc[:, 1].to_numpy()
    y = data_original.iloc[:, 0].to_numpy()

    # x = np.concatenate(([0.0, 0.5], x))
    # y = np.concatenate(([0.0, 2.2], y))

    # 2. 初始化数据处理器、模型、训练器和关键点选择器
    data_processor = DataProcessor()
    model = MonotonicNetwork([128, 256, 512, 256, 128], 0.03)
    trainer = Trainer(model, data_processor, device)

    # 3. 训练模型
    print("开始训练模型...")
    trainer.train(x, y, epochs=2000, lr=0.0003)

    # 4. 生成平滑预测曲线
    x_smooth = np.linspace(0, 100, 1000)
    x_smooth_scaled = data_processor.transform_x(x_smooth)
    x_smooth_tensor = torch.FloatTensor(x_smooth_scaled).to(device)
    model.eval()
    with torch.no_grad():
        y_smooth_pred_scaled = model(x_smooth_tensor.unsqueeze(1)).cpu().numpy().flatten()
    y_smooth_pred = data_processor.inverse_transform_y(y_smooth_pred_scaled)

    # 5. 选择关键点
    print("选择关键点...")
    key_x, key_y = select_key_points(x, y, n_points=14)

    # 6. 可视化结果
    plt.figure(figsize=(6, 12))

    # 原始数据
    plt.subplot(2, 1, 1)
    plt.scatter(x, y, alpha=0.6, label='原始数据', color='lightblue')
    plt.plot(x_smooth, y_smooth_pred, 'r-', linewidth=2, label='神经网络拟合')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.title('神经网络拟合结果')
    plt.grid(True, alpha=0.3)

    # 关键点选择结果
    plt.subplot(2, 1, 2)
    plt.scatter(x, y, alpha=0.3, label='原始数据', color='lightblue')
    plt.plot(x_smooth, y_smooth_pred, 'r-', linewidth=1, label='拟合曲线', alpha=0.7)
    plt.scatter(key_x, key_y, color='red', s=50, zorder=5, label='选中关键点')
    plt.plot(key_x, key_y, 'g--', linewidth=2, label='关键点连线')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.title('关键点选择结果 (14个点)')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # 打印选中的关键点
    print("\n选中的14个关键点:")
    for i, (xi, yi) in enumerate(zip(key_x, key_y)):
        print(f"点 {i + 1:2d}: x = {xi:6.2f}, y = {yi:6.2f}")


if __name__ == "__main__":
    main()