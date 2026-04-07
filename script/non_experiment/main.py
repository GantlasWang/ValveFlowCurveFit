import os
import torch
import numpy as np
from data_preprocessing import DataPreprocessor
from lstm_models import create_valve_predictor
from train import train_all_valves, load_trained_models
from curve_fitting import ValveCurveFitter
from valve_management import ValveManager
from valve_optimizing import ValveOptimizer
from config import config, print_config_summary

def main():
    """主函数"""
    print("汽轮机高调阀流量特性优化系统")
    print_config_summary()
    
    # 设置随机种子
    torch.manual_seed(config.BASE.SEED)
    np.random.seed(config.BASE.SEED)
    
    # 创建输出目录
    os.makedirs(config.BASE.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.BASE.MODEL_DIR, exist_ok=True)
    
    # 第一步：数据预处理
    print("\n第一步：数据预处理")
    print("-" * 30)
    
    preprocessor = DataPreprocessor()
    
    if not config.BASE.USE_SIMULATED_DATA:
        # 使用真实数据
        processed_data, MW_max, MW_min = preprocessor.load_and_preprocess(
            config.BASE.DATA_FILE_PATH
        )
    else:
        # 使用模拟数据
        print("注意: 使用模拟数据进行演示，实际使用时请替换为真实数据")
        n_samples = config.DATA.SIMULATED_DATA['N_SAMPLES']
        steam_features = np.random.rand(n_samples, 3)
        valve_openings = np.random.rand(n_samples, 4)
        
        # 基于配置参数生成模拟流量数据
        coefficients = config.DATA.SIMULATED_DATA['VALVE_COEFFICIENTS']
        exponents = config.DATA.SIMULATED_DATA['VALVE_EXPONENTS']
        noise_level = config.DATA.SIMULATED_DATA['NOISE_LEVEL']
        
        flow_targets = sum(
            valve_openings[:, i] ** exponents[i] * coefficients[i] 
            for i in range(4)
        ) + np.random.normal(0, noise_level, n_samples)
        flow_targets = flow_targets.reshape(-1, 1)
        
        processed_data = {
            'steam_features': steam_features,
            'valve_openings': valve_openings,
            'flow_targets': flow_targets
        }
    
    # 为每个阀门创建数据集
    valve_datasets = preprocessor.create_single_valve_datasets(
        processed_data,
        sequence_length=config.DATA.SEQUENCE_LENGTH,
        test_size=config.DATA.TEST_SIZE
    )
    print("数据预处理完成")
    
    # 第二步：创建和训练LSTM模型
    print("\n第二步：训练单个阀门LSTM模型")
    print("-" * 30)
    
    valve_predictor = create_valve_predictor()

    # ____________________以上ok_____________________

    # 检查是否有已训练的模型
    if all(os.path.exists(os.path.join(config.BASE.MODEL_DIR, f'valve_{i+1}_best.pth')) for i in range(4)):
        print("发现已训练的模型，加载中...")
        load_trained_models(valve_predictor, config.BASE.MODEL_DIR, config.BASE.DEVICE)
    else:
        print("训练新的LSTM模型...")
        trainers = train_all_valves(
            valve_predictor, 
            valve_datasets, 
            num_epochs=config.TRAINING.NUM_EPOCHS, 
            save_dir=config.BASE.MODEL_DIR
        )
        print("所有阀门模型训练完成！")
    
    # 第三步：拟合阀门流量特性曲线
    print("\n第三步：拟合阀门流量特性曲线")
    print("-" * 30)
    
    curve_fitter = ValveCurveFitter(valve_predictor, preprocessor)
    curve_fitter.fit_all_valves_curves(MW_max, MW_min)
    curve_fitter.plot_valve_curves()
    
    # 第四步：阀门管理和优化
    print("\n第四步：阀门管理和优化")
    print("-" * 30)
    
    # 创建初始阀门管理器
    initial_manager = ValveManager(curve_fitter)
    print("初始阀门管理函数:")
    initial_linearity_error = initial_manager.plot_flow_vs_valve_position()
    initial_manager.plot_valve_management_functions()
    
    # 优化阀门重叠度
    print("\n开始优化阀门重叠度...")
    optimizer = ValveOptimizer(curve_fitter)
    optimal_manager, optimization_result = optimizer.optimize_overlap()
    
    print(f"\n优化结果:")
    print(f"初始线性度误差: {initial_linearity_error:.6f}")
    print(f"优化后线性度误差: {optimization_result.fun:.6f}")
    print(f"改进: {(initial_linearity_error - optimization_result.fun) / initial_linearity_error * 100:.2f}%")
    
    # 绘制优化后的结果
    optimal_manager.plot_flow_vs_valve_position()
    optimal_manager.plot_valve_management_functions()
    
    # 保存优化结果
    print("\n优化完成！结果已保存为图片文件。")
    
    # 输出建议的重叠度参数
    print("\n建议的阀门重叠度参数:")
    for valve_name, params in optimal_manager.overlap_params.items():
        print(f"{valve_name}: 开始 {params['start']*100:.1f}%, 结束 {params['end']*100:.1f}%")

if __name__ == "__main__":
    main()