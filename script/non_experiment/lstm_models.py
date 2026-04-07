import numpy as np
import torch
import torch.nn as nn
from config import config

class SingleValveLSTM(nn.Module):
    """单个阀门的LSTM模型 - 输入只有当前阀门开度"""
    
    def __init__(self, input_size=3, hidden_size=64, num_layers=2, output_size=1):
        """
        初始化单个阀门LSTM模型
        Args:
            input_size: 输入特征维度（蒸汽参数2个 + 当前阀门开度1个 = 3）
            hidden_size: LSTM隐藏层维度
            num_layers: LSTM层数
            output_size: 输出维度（流量预测值）
        """
        super(SingleValveLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM层
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=0.2)
        
        # 注意力机制（可选）
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, output_size)
        )
        
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入数据 [batch_size, sequence_length, input_size]
        Returns:
            预测的流量值 [batch_size, 1]
        """
        batch_size, seq_length, _ = x.size()
        
        # LSTM前向传播
        lstm_out, (hidden, cell) = self.lstm(x)  # lstm_out: [batch_size, seq_length, hidden_size]
        
        # 方法1：使用最后一个时间步
        last_output = lstm_out[:, -1, :]
        
        # 方法2：使用注意力机制（可选）
        # attention_weights = torch.softmax(self.attention(lstm_out).squeeze(-1), dim=1)
        # context_vector = torch.bmm(attention_weights.unsqueeze(1), lstm_out).squeeze(1)
        # last_output = context_vector
        
        # 全连接层
        output = self.fc(last_output)
        
        return output

class ValveFlowPredictor:
    """阀门流量预测器 - 管理四个阀门的LSTM模型"""
    
    def __init__(self, input_size=3, hidden_size=64, num_layers=2):
        """
        初始化四个阀门的LSTM模型
        """
        self.models = {}
        for i in range(4):
            self.models[f'valve_{i+1}'] = SingleValveLSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers
            )
    
    def get_model(self, valve_id):
        """获取指定阀门的模型"""
        return self.models[f'valve_{valve_id+1}']
    
    def predict_single_valve(self, valve_id, steam_params, valve_opening, sequence_length=60):
        """
        预测单个阀门的流量贡献
        Args:
            valve_id: 阀门编号 (0-3)
            steam_params: 蒸汽参数 [压力, 温度] (归一化值)
            valve_opening: 阀门开度 (归一化值)
            sequence_length: 序列长度
        Returns:
            预测的流量贡献
        """
        model = self.get_model(valve_id)
        model.eval()
        
        # 构建输入序列
        features = np.concatenate([steam_params, valve_opening])
        # 重复序列以满足LSTM输入要求
        sequence_features = np.tile(features, (sequence_length, 1))
        sequence_features = torch.FloatTensor(sequence_features).unsqueeze(0)
        
        with torch.no_grad():
            prediction = model(sequence_features.to('cuda'))
        
        return prediction.item()

def create_valve_predictor():
    return ValveFlowPredictor(input_size = config.MODEL.SINGLE_VALVE_MODEL["INPUT_SIZE"],
                              hidden_size = config.MODEL.SINGLE_VALVE_MODEL["HIDDEN_SIZE"],
                              num_layers = config.MODEL.SINGLE_VALVE_MODEL["NUM_LAYERS"])

if __name__ == "__main__":
    print("单个阀门LSTM模型测试")
    predictor = create_valve_predictor()
    print(f"总参数数量: {sum(sum(p.numel() for p in model.parameters()) for model in predictor.models.values())}")