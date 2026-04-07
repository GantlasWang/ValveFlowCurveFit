import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from config import config

class ValveManager:
    """阀门管理器 - 处理顺序阀运行和重叠度"""
    
    def __init__(self, valve_curves):
        """
        初始化阀门管理器
        Args:
            valve_curves: 阀门曲线拟合器
        """
        self.valve_curves = valve_curves
        
        # 默认的重叠度参数（可以根据实际情况调整）
        # 格式: [阀门1开始开度, 阀门1结束开度, 阀门2开始开度, ...]
        self.overlap_params = {
            'valve_1': {'start': 0.0, 'end': 0.3},    # 阀门1在0-30%区间开启
            'valve_3': {'start': 0.0, 'end': 0.3},    # 阀门3与阀门1同步开启
            'valve_2': {'start': 0.25, 'end': 0.55},  # 阀门2在25-55%区间开启
            'valve_4': {'start': 0.5, 'end': 0.8}     # 阀门4在50-80%区间开启
        }
        
    def valve_management_function(self, total_valve_position, valve_id):
        """
        阀门管理函数：根据总阀位计算单个阀门开度
        Args:
            total_valve_position: 总阀位 (0-1)
            valve_id: 阀门编号 (0-3)
        Returns:
            单个阀门开度 (0-1)
        """
        valve_name = f'valve_{valve_id+1}'
        params = self.overlap_params[valve_name]
        start, end = params['start'], params['end']
        
        total_pos = total_valve_position
        
        if total_pos < start:
            return 0.0
        elif total_pos > end:
            return 1.0
        else:
            # 线性插值计算阀门开度
            return (total_pos - start) / (end - start)
    
    def calculate_total_flow(self, total_valve_position):
        """
        计算给定总阀位下的总流量
        Args:
            total_valve_position: 总阀位 (0-1)
        Returns:
            总流量预测值
        """
        total_flow = 0
        
        for valve_id in range(4):
            # 计算当前阀门开度
            valve_opening = self.valve_management_function(total_valve_position, valve_id)
            
            # 计算该阀门的流量贡献
            valve_flow = self.valve_curves.get_valve_flow(valve_id, valve_opening)
            total_flow += valve_flow
        
        return total_flow
    
    def plot_valve_management_functions(self, save_path='valve_management_functions.png'):
        """绘制阀门管理函数"""
        total_positions = np.linspace(0, 1, 100)
        
        plt.figure(figsize=(12, 8))
        
        for valve_id in range(4):
            valve_openings = [self.valve_management_function(pos, valve_id) for pos in total_positions]
            plt.plot(total_positions * 100, np.array(valve_openings) * 100, 
                    label=f'阀门 {valve_id+1}', linewidth=2)
        
        plt.xlabel('综合阀位 (%)', fontsize=12)
        plt.ylabel('阀门开度 (%)', fontsize=12)
        plt.title('阀门管理函数 - 顺序阀运行', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 100)
        plt.ylim(0, 100)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_flow_vs_valve_position(self, save_path='flow_vs_valve_position.png'):
        """绘制总流量与综合阀位的关系"""
        total_positions = np.linspace(0, 1, 100)
        total_flows = [self.calculate_total_flow(pos) for pos in total_positions]
        
        # 理想线性关系
        ideal_flows = np.linspace(0, max(total_flows), 100)
        
        plt.figure(figsize=(10, 8))
        
        # 绘制实际关系
        plt.plot(total_positions * 100, total_flows, 'b-', label='实际流量', linewidth=3)
        
        # 绘制理想线性关系
        plt.plot(total_positions * 100, ideal_flows, 'r--', label='理想线性关系', linewidth=2)
        
        plt.xlabel('综合阀位 (%)', fontsize=12)
        plt.ylabel('总流量 (%)', fontsize=12)
        plt.title('总流量 vs 综合阀位', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 100)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # 计算线性度误差
        linearity_error = self.calculate_linearity_error(total_positions, total_flows)
        print(f"线性度误差: {linearity_error:.4f}")
        
        return linearity_error
    
    def calculate_linearity_error(self, positions, flows):
        """计算流量-阀位关系的线性度误差"""
        # 计算与理想线性关系的均方根误差
        max_flow = max(flows)
        ideal_flows = positions * max_flow
        
        mse = np.mean((np.array(flows) - ideal_flows) ** 2)
        rmse = np.sqrt(mse)
        
        # 归一化误差
        normalized_error = rmse / max_flow
        
        return normalized_error
    
    def set_overlap_parameters(self, new_params):
        """设置新的重叠度参数"""
        self.overlap_params = new_params

if __name__ == "__main__":
    print("阀门管理器测试")