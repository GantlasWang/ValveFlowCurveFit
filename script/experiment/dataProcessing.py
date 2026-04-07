import numpy as np
import torch
from sklearn.preprocessing import StandardScaler


def enhance_data(x, y, n_augment = 800):
    """数据增强，特别关注x接近100的稀疏区域"""
    enhanced_x = []
    enhanced_y = []

    # 1. 原始数据
    enhanced_x.extend(x)
    enhanced_y.extend(y)

    # 2. 高密度区域增强 (x > 95)
    high_density_mask = x > 95
    if np.sum(high_density_mask) > 1:
        high_x = x[high_density_mask]
        high_y = y[high_density_mask]

        # 在高密度区域插值
        for _ in range(n_augment // 2):
            idx = np.random.randint(0, len(high_x) - 1)
            alpha = np.random.random()
            new_x = high_x[idx] + alpha * (high_x[idx + 1] - high_x[idx])
            new_y = high_y[idx] + alpha * (high_y[idx + 1] - high_y[idx])
            enhanced_x.append(new_x)
            enhanced_y.append(new_y)

    # 3. 噪声增强
    for _ in range(n_augment // 4):
        idx = np.random.randint(0, len(x))
        noise_x = np.random.normal(0, 0.05)
        noise_y = np.random.normal(0, 0.5)
        enhanced_x.append(x[idx] + noise_x)
        enhanced_y.append(y[idx] + noise_y)

    # 4. 边界增强 (x接近100)
    for _ in range(n_augment // 4):
        # 在98-100区间均匀采样
        new_x = 98 + np.random.random() * 2
        # 使用现有数据的趋势进行外推
        mask = x > 95
        if np.sum(mask) > 2:
            coeffs = np.polyfit(x[mask], y[mask], 2)
            new_y = np.polyval(coeffs, new_x)
            enhanced_x.append(new_x)
            enhanced_y.append(new_y)

    # 5. 曲线前端最小二乘法扩展
    x_front = x[:20]
    y_front = y[:20]
    A = np.vstack([x_front, np.ones(len(x_front))]).T
    k, b = np.linalg.lstsq(A, y_front, rcond=None)[0]
    x_min = np.min(x_front)
    x_front_generated = np.linspace(0.5, x_min, 600, endpoint=False)
    y_front_generated = np.maximum(k * x_front_generated + b, 0.1)
    enhanced_x.extend(x_front_generated)
    enhanced_y.extend(y_front_generated)

    return np.array(enhanced_x), np.array(enhanced_y)


class DataProcessor:
    def __init__(self):
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

    def prepare_data(self, x, y, enhance = True):
        """数据预处理"""
        if enhance:
            x, y = enhance_data(x, y)

        # 标准化
        x_scaled = self.x_scaler.fit_transform(x.reshape(-1, 1)).flatten()
        y_scaled = self.y_scaler.fit_transform(y.reshape(-1, 1)).flatten()

        return (torch.FloatTensor(x_scaled),
                torch.FloatTensor(y_scaled))

    def inverse_transform_y(self, y_scaled):
        """将标准化的y转换回原始尺度"""
        return self.y_scaler.inverse_transform(y_scaled.reshape(-1, 1)).flatten()

    def transform_x(self, x):
        """将x转换为标准化后的x"""
        return self.x_scaler.transform(x.reshape(-1, 1)).flatten()

    def inverse_transform_x(self, x_scaled):
        """将标准化的x转换回原始尺度"""
        return self.x_scaler.inverse_transform(x_scaled.reshape(-1, 1)).flatten()