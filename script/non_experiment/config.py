"""
汽轮机高调阀流量特性优化系统配置文件
集中管理所有参数，方便调整和优化
"""

import torch

# ================================
# 基础配置
# ================================
class BaseConfig:
    """基础配置类"""
    
    # 随机种子
    SEED = 42
    
    # 设备配置
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 数据文件路径
    DATA_FILE_PATH = '../../data/suizhong_1_nonexp.xlsx'  # 请替换为实际数据文件路径
    
    # 输出目录
    OUTPUT_DIR = 'output'
    MODEL_DIR = 'models'
    
    # 是否使用模拟数据（当没有真实数据时）
    USE_SIMULATED_DATA = False

# ================================
# 数据预处理配置
# ================================
class DataConfig:
    """数据预处理配置"""
    
    # 序列长度（LSTM时间步长）
    SEQUENCE_LENGTH = 60
    
    # 测试集比例
    TEST_SIZE = 0.2
    
    # 批量大小
    BATCH_SIZE = 128
    
    # 是否打乱数据
    SHUFFLE = True
    
    # 模拟数据参数（当USE_SIMULATED_DATA为True时使用）
    SIMULATED_DATA = {
        'N_SAMPLES': 10000,  # 样本数量
        'NOISE_LEVEL': 0.02,  # 噪声水平
        # 阀门流量特性系数（用于生成模拟数据）
        'VALVE_COEFFICIENTS': [0.3, 0.25, 0.25, 0.2],
        'VALVE_EXPONENTS': [2.0, 1.5, 1.8, 2.2]
    }

# ================================
# LSTM模型配置
# ================================
class ModelConfig:
    """LSTM模型配置"""
    
    # 单个阀门模型配置
    SINGLE_VALVE_MODEL = {
        'INPUT_SIZE': 3,  # 输入特征维度（2个蒸汽参数 + 1个阀门开度）
        'HIDDEN_SIZE': 64,
        'NUM_LAYERS': 2,
        'OUTPUT_SIZE': 1,  # 输出流量预测值
        'DROPOUT': 0.2
    }
    
    # 多阀门模型配置（备用）
    MULTI_VALVE_MODEL = {
        'INPUT_SIZE': 7,  # 输入特征维度（3个蒸汽参数 + 4个阀门开度）
        'HIDDEN_SIZE': 128,
        'NUM_LAYERS': 3,
        'OUTPUT_SIZE': 1,
        'DROPOUT': 0.3
    }

# ================================
# 训练配置
# ================================
class TrainingConfig:
    """模型训练配置"""
    
    # 训练轮数
    NUM_EPOCHS = 100
    
    # 学习率
    LEARNING_RATE = 0.001
    
    # 权重衰减（L2正则化）
    WEIGHT_DECAY = 1e-5
    
    # 梯度裁剪
    GRAD_CLIP = 1.0
    
    # 学习率调度器参数
    SCHEDULER = {
        'PATIENCE': 5,  # 等待轮数
        'FACTOR': 0.5,  # 学习率衰减因子
        'MIN_LR': 1e-6  # 最小学习率
    }
    
    # 早停参数
    EARLY_STOPPING = {
        'PATIENCE': 15,  # 早停等待轮数
        'DELTA': 1e-4    # 最小改进量
    }

# ================================
# 阀门曲线拟合配置
# ================================
class CurveFittingConfig:
    """阀门曲线拟合配置"""
    
    # 拟合点数
    NUM_FITTING_POINTS = 100
    
    # 多项式拟合阶数
    POLY_DEGREE = 3
    
    # 典型蒸汽参数（归一化值）
    TYPICAL_STEAM_PARAMS = [0.5, 0.5, 0.5]
    
    # 曲线平滑点数
    SMOOTH_POINTS = 200

# ================================
# 阀门管理配置
# ================================
class ValveManagementConfig:
    """阀门管理配置"""
    
    # 初始重叠度参数（基于顺序阀运行特性）
    INITIAL_OVERLAP_PARAMS = {
        'valve_1': {'start': 0.0, 'end': 0.3},    # 阀门1在0-30%区间开启
        'valve_3': {'start': 0.0, 'end': 0.3},    # 阀门3与阀门1同步开启
        'valve_2': {'start': 0.25, 'end': 0.55},  # 阀门2在25-55%区间开启
        'valve_4': {'start': 0.5, 'end': 0.8}     # 阀门4在50-80%区间开启
    }
    
    # 阀门测试点数
    TEST_POINTS = 100

# ================================
# 优化配置
# ================================
class OptimizationConfig:
    """阀门重叠度优化配置"""
    
    # 优化算法参数边界
    PARAMETER_BOUNDS = [
        (0.0, 0.2),    # v1_start
        (0.2, 0.4),    # v1_end
        (0.0, 0.2),    # v3_start
        (0.2, 0.4),    # v3_end
        (0.2, 0.4),    # v2_start
        (0.4, 0.6),    # v2_end
        (0.4, 0.6),    # v4_start
        (0.6, 0.8)     # v4_end
    ]
    
    # 差分进化算法参数
    DIFFERENTIAL_EVOLUTION = {
        'STRATEGY': 'best1bin',
        'MAXITER': 100,
        'POPSIZE': 15,
        'TOL': 1e-6,
        'MUTATION': (0.5, 1),
        'RECOMBINATION': 0.7,
        'DISP': True
    }
    
    # 约束惩罚权重
    PENALTY_WEIGHTS = {
        'ORDER_VIOLATION': 100,   # 顺序违反惩罚
        'SYNC_VIOLATION': 10,     # 同步违反惩罚
        'SEQUENCE_VIOLATION': 50  # 开启顺序违反惩罚
    }

# ================================
# 可视化配置
# ================================
class VisualizationConfig:
    """可视化配置"""
    
    # 图形尺寸
    FIGURE_SIZE = {
        'SMALL': (10, 6),
        'MEDIUM': (12, 8),
        'LARGE': (15, 12)
    }
    
    # DPI设置
    DPI = 300
    
    # 字体大小
    FONT_SIZES = {
        'TITLE': 14,
        'AXIS': 12,
        'LEGEND': 10,
        'TICK': 10
    }
    
    # 颜色配置
    COLORS = {
        'VALVE_1': '#1f77b4',  # 蓝色
        'VALVE_2': '#ff7f0e',  # 橙色
        'VALVE_3': '#2ca02c',  # 绿色
        'VALVE_4': '#d62728',  # 红色
        'ACTUAL': '#1f77b4',   # 蓝色
        'FITTED': '#d62728',   # 红色
        'IDEAL': '#ff7f0e'     # 橙色
    }
    
    # 输出图片文件
    OUTPUT_IMAGES = {
        'TRAINING_HISTORY': 'training_history.png',
        'VALVE_CURVES': 'valve_characteristic_curves.png',
        'MANAGEMENT_FUNCTIONS': 'valve_management_functions.png',
        'FLOW_VS_POSITION': 'flow_vs_valve_position.png',
        'INITIAL_FLOW': 'initial_flow_characteristic.png',
        'OPTIMIZED_FLOW': 'optimized_flow_characteristic.png',
        'INITIAL_MANAGEMENT': 'initial_valve_management.png',
        'OPTIMIZED_MANAGEMENT': 'optimized_valve_management.png'
    }

# ================================
# 日志配置
# ================================
class LoggingConfig:
    """日志配置"""
    
    # 日志级别
    LOG_LEVEL = 'INFO'
    
    # 日志格式
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # 是否保存训练日志
    SAVE_TRAINING_LOG = True
    
    # 日志文件路径
    LOG_FILE = 'valve_optimization.log'

# ================================
# 配置汇总
# ================================
class Config:
    """总配置类，汇总所有配置"""
    
    # 基础配置
    BASE = BaseConfig()
    
    # 数据配置
    DATA = DataConfig()
    
    # 模型配置
    MODEL = ModelConfig()
    
    # 训练配置
    TRAINING = TrainingConfig()
    
    # 曲线拟合配置
    CURVE_FITTING = CurveFittingConfig()
    
    # 阀门管理配置
    VALVE_MANAGEMENT = ValveManagementConfig()
    
    # 优化配置
    OPTIMIZATION = OptimizationConfig()
    
    # 可视化配置
    VISUALIZATION = VisualizationConfig()
    
    # 日志配置
    LOGGING = LoggingConfig()

# 创建全局配置实例
config = Config()

# 打印配置摘要
def print_config_summary():
    """打印配置摘要"""
    print("=" * 50)
    print("汽轮机高调阀优化系统配置摘要")
    print("=" * 50)
    print(f"设备: {config.BASE.DEVICE}")
    print(f"数据文件: {config.BASE.DATA_FILE_PATH}")
    print(f"序列长度: {config.DATA.SEQUENCE_LENGTH}")
    print(f"LSTM隐藏层大小: {config.MODEL.SINGLE_VALVE_MODEL['HIDDEN_SIZE']}")
    print(f"训练轮数: {config.TRAINING.NUM_EPOCHS}")
    print(f"学习率: {config.TRAINING.LEARNING_RATE}")
    print("=" * 50)

# 测试代码
if __name__ == "__main__":
    print_config_summary()