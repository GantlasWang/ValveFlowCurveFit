import numpy as np
from scipy.optimize import differential_evolution


def select_key_points(original_x, original_y, n_points = 12) :
    """使用差分进化算法选择关键点"""

    def objective_function(selected_indices):
        """目标函数：最小化拟合曲线与关键点连线的差异"""
        # 将连续索引转换为整数索引
        indices = np.sort(np.clip(selected_indices.astype(int), 0, len(original_x) - 1))
        indices = np.unique(indices)  # 去除重复索引

        if len(indices) != n_points:
            return 1e6  # 惩罚点数不正确的情况

        # 获取选中的点
        selected_x = original_x[indices]
        selected_y = original_y[indices]

        # 在选中的点之间进行线性插值
        interpolated_y = np.interp(original_x, selected_x, selected_y)

        # 计算与原始数据的差异
        mse = np.mean((original_y - interpolated_y) ** 2)

        # 添加平滑性惩罚（避免点过于集中）
        x_distances = np.diff(selected_x)
        if np.any(x_distances < 0.1):  # 如果点之间距离太小
            mse += 10.0

        return mse

    # 使用差分进化算法优化
    bounds = [(0, len(original_x) - 1)] * n_points
    result = differential_evolution(
        objective_function,
        bounds,
        strategy='best1bin',
        maxiter=1000,
        popsize=15,
        tol=1e-6,
        mutation=(0.5, 1),
        recombination=0.7
    )

    # 获取最优解
    best_indices = np.sort(np.clip(result.x.astype(int), 0, len(original_x) - 1))
    best_indices = np.unique(best_indices)

    # 如果点数不足，补充点
    while len(best_indices) < n_points:
        # 在覆盖最差的区域添加点
        all_indices = set(range(len(original_x)))
        missing_indices = list(all_indices - set(best_indices))
        if missing_indices:
            best_indices = np.append(best_indices, missing_indices[0])
        else:
            break

    best_indices = np.sort(best_indices[:n_points])

    return original_x[best_indices], original_y[best_indices]



