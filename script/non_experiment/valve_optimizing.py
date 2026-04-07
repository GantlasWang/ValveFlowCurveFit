import numpy as np
from scipy.optimize import differential_evolution
from config import config
from script.non_experiment.valve_management import ValveManager


class ValveOptimizer:
    """阀门重叠度优化器"""
    
    def __init__(self, valve_curves):
        """
        初始化优化器
        Args:
            valve_curves: 阀门曲线拟合器
        """
        self.valve_curves = valve_curves
        self.valve_manager = None
        
    def objective_function(self, x):
        """
        目标函数：最小化流量-阀位关系的非线性误差
        Args:
            x: 优化参数 [v1_start, v1_end, v3_start, v3_end, v2_start, v2_end, v4_start, v4_end]
        Returns:
            目标函数值（线性度误差）
        """
        # 解析参数
        overlap_params = {
            'valve_1': {'start': x[0], 'end': x[1]},
            'valve_3': {'start': x[2], 'end': x[3]},
            'valve_2': {'start': x[4], 'end': x[5]},
            'valve_4': {'start': x[6], 'end': x[7]}
        }
        
        # 创建阀门管理器
        self.valve_manager = ValveManager(self.valve_curves)
        self.valve_manager.set_overlap_parameters(overlap_params)
        
        # 计算线性度误差
        total_positions = np.linspace(0, 1, 50)
        total_flows = [self.valve_manager.calculate_total_flow(pos) for pos in total_positions]
        
        linearity_error = self.valve_manager.calculate_linearity_error(total_positions, total_flows)
        
        # 添加约束惩罚项
        penalty = 0
        
        # 约束1: 开始位置必须小于结束位置
        for i in range(0, 8, 2):
            if x[i] >= x[i+1]:
                penalty += 100 * (x[i] - x[i+1] + 0.01) ** 2
        
        # 约束2: 阀门1和3应该同时开始和结束
        sync_penalty = (x[0] - x[2]) ** 2 + (x[1] - x[3]) ** 2
        penalty += 10 * sync_penalty
        
        # 约束3: 合理的开启顺序
        if x[1] > x[4]:  # 阀门1应该在阀门2之前开始开启
            penalty += 50 * (x[1] - x[4]) ** 2
        
        if x[5] > x[6]:  # 阀门2应该在阀门4之前开始开启
            penalty += 50 * (x[5] - x[6]) ** 2
        
        return linearity_error + penalty
    
    def optimize_overlap(self, bounds=None):
        """
        优化阀门重叠度参数
        Args:
            bounds: 参数边界
        Returns:
            优化结果
        """
        if bounds is None:
            # 默认参数边界
            bounds = [
                (0.0, 0.2),    # v1_start
                (0.2, 0.4),    # v1_end
                (0.0, 0.2),    # v3_start
                (0.2, 0.4),    # v3_end
                (0.2, 0.4),    # v2_start
                (0.4, 0.6),    # v2_end
                (0.4, 0.6),    # v4_start
                (0.6, 0.8)     # v4_end
            ]
        
        print("开始优化阀门重叠度参数...")
        
        # 使用差分进化算法进行优化
        result = differential_evolution(
            self.objective_function,
            bounds,
            strategy='best1bin',
            maxiter=100,
            popsize=15,
            tol=1e-6,
            mutation=(0.5, 1),
            recombination=0.7,
            disp=True
        )
        
        print(f"优化完成！最优目标函数值: {result.fun:.6f}")
        print(f"最优参数: {result.x}")
        
        # 创建最优参数的阀门管理器
        optimal_params = {
            'valve_1': {'start': result.x[0], 'end': result.x[1]},
            'valve_3': {'start': result.x[2], 'end': result.x[3]},
            'valve_2': {'start': result.x[4], 'end': result.x[5]},
            'valve_4': {'start': result.x[6], 'end': result.x[7]}
        }
        
        optimal_manager = ValveManager(self.valve_curves)
        optimal_manager.set_overlap_parameters(optimal_params)
        
        return optimal_manager, result

if __name__ == "__main__":
    print("阀门优化器测试")