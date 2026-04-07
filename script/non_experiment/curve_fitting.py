import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from config import config

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class ValveCurveFitter:
    """阀门流量特性曲线拟合器 - 基于单个阀门LSTM模型"""
    
    def __init__(self, valve_predictor, data_preprocessor):
        """
        初始化拟合器
        Args:
            valve_predictor: 阀门流量预测器
            data_preprocessor: 数据预处理器
        """
        self.valve_predictor = valve_predictor
        self.data_preprocessor = data_preprocessor
        self.valve_curves = {}  # 存储每个阀门的拟合曲线
        
    def fit_single_valve_curve(self, valve_id, typical_steam_params=None):
        """
        拟合单个阀门的流量特性曲线
        Args:
            valve_id: 阀门编号 (0-3)
            typical_steam_params: 典型蒸汽参数，如果为None则使用平均值
        """
        if typical_steam_params is None:
            # 使用归一化后的典型值（中间值）
            typical_steam_params = [0.5, 0.5]
        
        # 生成阀门开度测试数据（0-100%）
        valve_openings_normalized = np.linspace(0.01, 1, 100).reshape(-1, 1)
        
        # 预测每个开度下的流量贡献
        predicted_flows = []
        
        for opening in valve_openings_normalized:
            # 使用LSTM预测该阀门在当前开度下的流量贡献
            flow_pred = self.valve_predictor.predict_single_valve(
                valve_id=valve_id,
                steam_params=typical_steam_params,
                valve_opening=opening
            )
            predicted_flows.append(flow_pred)

        # ----------------------------------------到这---------------------------------------------
        # ----------------------------------------到这---------------------------------------------
        # ----------------------------------------到这---------------------------------------------
        # ----------------------------------------到这---------------------------------------------
        # ----------------------------------------到这---------------------------------------------

        predicted_flows = np.array(predicted_flows)
        
        # 反归一化得到实际流量
        actual_flow = self.data_preprocessor.inverse_transform_flow(
            predicted_flows.reshape(-1, 1)
        ).flatten()
        
        # 拟合多项式曲线（3次多项式通常足够描述阀门特性）
        poly_model = Pipeline([
            ('poly', PolynomialFeatures(degree=3)),
            ('linear', LinearRegression())
        ])
        
        # 使用归一化开度进行拟合
        poly_model.fit(valve_openings_normalized, actual_flow)
        
        # 计算拟合优度
        predicted_by_poly = poly_model.predict(valve_openings_normalized)
        r_squared = 1 - np.sum((actual_flow - predicted_by_poly) ** 2) / np.sum((actual_flow - np.mean(actual_flow)) ** 2)
        
        # 存储拟合结果
        self.valve_curves[f'valve_{valve_id+1}'] = {
            'openings': valve_openings_normalized.flatten(),
            'flows': actual_flow,
            'poly_model': poly_model,
            'r_squared': r_squared,
            'coefficients': poly_model.named_steps['linear'].coef_
        }
        
        print(f"阀门 {valve_id+1} 曲线拟合完成，R² = {r_squared:.4f}")
        
        return self.valve_curves[f'valve_{valve_id+1}']
    
    def fit_all_valves_curves(self, typical_steam_params=None):
        """拟合所有阀门的流量特性曲线"""
        if typical_steam_params is None:
            typical_steam_params = [0.5, 0.5]
        
        for valve_id in range(4):
            print(f"拟合阀门 {valve_id+1} 的流量特性曲线...")
            self.fit_single_valve_curve(valve_id, typical_steam_params)
    
    def plot_valve_curves(self, save_path='valve_characteristic_curves.png'):
        """绘制所有阀门的流量特性曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, (valve_name, curve_data) in enumerate(self.valve_curves.items()):
            ax = axes[i]
            openings = curve_data['openings'] * 100  # 转换为百分比
            flows = curve_data['flows']
            
            # 绘制原始数据点
            ax.scatter(openings, flows, alpha=0.6, label='LSTM预测值', s=20)
            
            # 绘制拟合曲线
            poly_model = curve_data['poly_model']
            openings_smooth = np.linspace(0, 100, 200)
            openings_smooth_normalized = openings_smooth / 100
            flows_smooth = poly_model.predict(openings_smooth_normalized.reshape(-1, 1))
            
            ax.plot(openings_smooth, flows_smooth, 'r-', label='拟合曲线', linewidth=2)
            
            ax.set_xlabel('阀门开度 (%)', fontsize=12)
            ax.set_ylabel('流量贡献 (%)', fontsize=12)
            ax.set_title(f'{valve_name.upper()} 流量特性曲线 (R² = {curve_data["r_squared"]:.4f})', fontsize=14)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_valve_flow(self, valve_id, opening):
        """
        获取指定阀门在指定开度下的流量贡献
        Args:
            valve_id: 阀门编号 (0-3)
            opening: 阀门开度 (0-1)
        Returns:
            预测的流量贡献
        """
        if f'valve_{valve_id+1}' not in self.valve_curves:
            raise ValueError(f"阀门 {valve_id+1} 的曲线尚未拟合")
        
        poly_model = self.valve_curves[f'valve_{valve_id+1}']['poly_model']
        return poly_model.predict([[opening]])[0]

if __name__ == "__main__":
    print("阀门曲线拟合器测试")