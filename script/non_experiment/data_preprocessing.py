import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from config import config

class SingleValveDataset(Dataset):
    """单个阀门的数据集类"""
    
    def __init__(self, steam_features, valve_openings, flow_targets, valve_idx, sequence_length=60):
        """
        初始化单个阀门数据集
        Args:
            steam_features: 蒸汽参数 [主蒸汽压力, 主蒸汽温度]
            valve_openings: 所有阀门开度
            flow_targets: 实际流量目标值
            valve_idx: 当前建模的阀门索引 (0-3)
            sequence_length: LSTM序列长度
        """
        # 只使用当前阀门的开度，其他阀门开度不作为输入
        self.features = np.column_stack([
            steam_features,  # 蒸汽参数
            valve_openings[:, valve_idx:valve_idx+1]  # 当前阀门开度
        ])
        self.targets = flow_targets
        self.sequence_length = sequence_length
        
    def __len__(self):
        return len(self.features) - self.sequence_length
    
    def __getitem__(self, idx):
        """获取一个时间序列样本"""
        end_idx = idx + self.sequence_length
        feature_seq = self.features[idx:end_idx]
        target = self.targets[end_idx - 1]  # 使用序列最后一个时间点的目标值
        
        return torch.FloatTensor(feature_seq), torch.FloatTensor([target])

def SP_value_calculate(df):
    full_dir_str = "../../data/" + "suizhong_1_nonexp_fullload.xlsx"
    full_df = pd.read_excel(full_dir_str, sheet_name=None)['suizhong_1_nonexp_fullload']

    # selected_columns = df.iloc[:, [1, 2, 3, 4, 5, 6]]
    # for col in selected_columns:
    #     df[col] = pd.to_numeric(df[col].str.strip(), errors='coerce')

    # 获取额定工况下，主汽压力、调节级压力、高排压力（左右的平均值）、高排温度的额定值
    filtered_df = full_df[(full_df['实发功率'] >= 879.50) & (full_df['实发功率'] <= 880.50)]
    zhuqi_pressure = filtered_df['主汽压力'].mean()
    tiaojieji_pressure = filtered_df['调节级压力'].mean()
    tiaojieji_temperature = 512
    gaopai_pressure = (filtered_df['高排压力左'].mean() +
                       filtered_df['高排压力右'].mean()) / 2
    gaopai_temperature = filtered_df['高排温度'].mean()

    print("满负荷工况下：")
    print(f"调节级压力：{tiaojieji_pressure:.4f}")
    print(f"高排压力：{gaopai_pressure:.4f}")
    # 满负荷工况下：
    # 调节级压力：19.0202
    # 高排压力：3.9584

    # GV1-4列字符串处理
    df['GV1'] = df['GV1'].str.split(';').str[2].astype(float)
    df['GV2'] = df['GV2'].str.split(';').str[2].astype(float)
    df['GV3'] = df['GV3'].str.split(';').str[2].astype(float)
    df['GV4'] = df['GV4'].str.split(';').str[2].astype(float)

    # 高排压力取左右的平均值
    df.iloc[:, 5] = df.iloc[:, 5:7].mean(axis=1)
    df = df.drop(df.columns[6], axis=1)

    # 计算实际流量（标幺值），通过汪军论文中提到的修正后的弗留格尔公式计算
    df['实际流量'] = np.sqrt(
        (df['调节级压力'] ** 2 - df['高压缸右排汽压力'] ** 2) /
        (tiaojieji_pressure ** 2 - gaopai_pressure ** 2)
    ) * np.sqrt(
        (tiaojieji_temperature + 273.15) /
        (df['调节级温度'] + 273.15)
    )

    # df['flow_bi'] = (df['调节级压力'] / 19) * (23.5 / df['主汽压力'])

    return df

class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self):
        self.steam_scaler = MinMaxScaler()  # 蒸汽参数归一化
        self.valve_scaler = MinMaxScaler()  # 阀门开度归一化
        self.flow_scaler = MinMaxScaler()   # 流量归一化
        
    def load_and_preprocess(self, file_path):
        """
        加载并预处理数据
        Args:
            file_path: 数据文件路径
        Returns:
            处理后的数据和归一化器
        """
        non_preprocess = True
        if non_preprocess:
            # 读取数据（这里需要根据实际数据格式调整）
            # 假设数据列名为：pressure, temperature, power, valve1, valve2, valve3, valve4, flow
            # data = pd.read_csv(file_path)
            data = pd.read_excel(file_path, sheet_name=None)['Sheet1'].iloc[:, [1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16]]
            data = SP_value_calculate(data)

            # 功率转换标幺值
            # data.iloc[:, 4] = data.iloc[:, 4] / 880



            # 加入满负荷工况
            # 主汽压力：23.5
            # 主汽温度：538.2
            # GV1-4：100
            # 实际流量：1.0
            # new_rows = pd.DataFrame(index=range(1000), columns=data.columns)
            # fill_values = {
            #     '主汽压力': 23.5,
            #     '主汽温度': 538.2,
            #     'GV1': 100,
            #     'GV2': 100,
            #     'GV3': 100,
            #     'GV4': 100,
            #     '实际流量':1.0
            # }
            # for col,val in fill_values.items():
            #     new_rows[col] = val
            # data = pd.concat([data, new_rows], ignore_index=True)
            data.to_excel('../../data/suizhong_1_nonexp_clean.xlsx', index=False)

        else:
            data = pd.read_excel('../../data/suizhong_1_nonexp_clean.xlsx', sheet_name=None)['Sheet1']

        MW_max = data.iloc[:, 4].max()
        MW_min = data.iloc[:, 4].min()

        # 提取特征
        steam_features = data[['主汽压力', '主汽温度']].values
        valve_openings = data[['GV1', 'GV2', 'GV3', 'GV4']].values
        flow_targets = data[['实际流量']].values
        
        # 数据归一化
        steam_normalized = self.steam_scaler.fit_transform(steam_features)
        valves_normalized = self.valve_scaler.fit_transform(valve_openings)
        flow_normalized = self.flow_scaler.fit_transform(flow_targets)
        
        return {
            'steam_features': steam_normalized,
            'valve_openings': valves_normalized,
            'flow_targets': flow_normalized
        }, MW_max, MW_min

    def create_single_valve_datasets(self, processed_data, sequence_length=60, test_size=0.2):
        """
        为每个阀门创建数据集
        Args:
            processed_data: 预处理后的数据
            sequence_length: 序列长度
            test_size: 测试集比例
        Returns:
            四个阀门的数据集字典
        """
        steam_features = processed_data['steam_features']
        valve_openings = processed_data['valve_openings']
        flow_targets = processed_data['flow_targets']

        valve_datasets = {}

        for valve_idx in range(4):
            print(f"创建GV{valve_idx+1}的数据集...")

            # 创建数据集
            dataset = SingleValveDataset(
                steam_features, valve_openings, flow_targets,
                valve_idx, sequence_length
            )

            # 划分训练集和测试集
            dataset_size = len(dataset)
            indices = list(range(dataset_size))
            split = int(np.floor(test_size * dataset_size))

            np.random.shuffle(indices)
            train_indices, test_indices = indices[split:], indices[:split]

            # 创建子集
            train_subset = torch.utils.data.Subset(dataset, train_indices)
            test_subset = torch.utils.data.Subset(dataset, test_indices)

            # 创建数据加载器
            # train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
            train_loader = DataLoader(
                train_subset,
                batch_size=config.DATA.BATCH_SIZE,
                shuffle=config.DATA.SHUFFLE
            )
            # test_loader = DataLoader(test_subset, batch_size=32, shuffle=False)
            test_loader = DataLoader(
                test_subset,
                batch_size=config.DATA.BATCH_SIZE,
                shuffle=config.DATA.SHUFFLE
            )

            valve_datasets[f'valve_{valve_idx+1}'] = {
                'train_loader': train_loader,
                'test_loader': test_loader
            }

        return valve_datasets

    def inverse_transform_flow(self, normalized_flow):
        """将归一化的流量值反归一化"""
        return self.flow_scaler.inverse_transform(normalized_flow)

# 测试代码
if __name__ == "__main__":
    print("数据预处理器 - 单个阀门建模")