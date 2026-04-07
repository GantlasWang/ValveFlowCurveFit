import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from config import config

class SingleValveTrainer:
    """单个阀门模型训练器"""
    
    def __init__(self, model, train_loader, test_loader, valve_id, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        初始化单个阀门训练器
        Args:
            model: 要训练的模型
            train_loader: 训练数据加载器
            test_loader: 测试数据加载器
            valve_id: 阀门编号 (0-3)
            device: 训练设备
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.valve_id = valve_id
        self.device = device
        
        # 损失函数和优化器
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.TRAINING.LEARNING_RATE,
            weight_decay=config.TRAINING.WEIGHT_DECAY
        )
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=5, factor=0.5, verbose=True
        )
        
        # 训练历史记录
        self.train_losses = []
        self.test_losses = []
        
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_features, batch_targets in tqdm(self.train_loader, desc=f"训练阀门 {self.valve_id+1}"):
            # 将batch_targets从128*1*1转为128*1
            batch_targets = batch_targets.squeeze(-1)

            # 移动到设备
            batch_features = batch_features.to(self.device)
            batch_targets = batch_targets.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(batch_features)
            loss = self.criterion(outputs, batch_targets)
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    def evaluate(self):
        """在测试集上评估模型"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_features, batch_targets in self.test_loader:
                batch_targets = batch_targets.squeeze(-1)

                batch_features = batch_features.to(self.device)
                batch_targets = batch_targets.to(self.device)
                
                outputs = self.model(batch_features)
                loss = self.criterion(outputs, batch_targets)
                total_loss += loss.item()
        
        return total_loss / len(self.test_loader)
    
    def train(self, num_epochs=100, save_dir='models'):
        """
        训练模型
        Args:
            num_epochs: 训练轮数
            save_dir: 模型保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        best_test_loss = float('inf')
        
        print(f"开始训练阀门 {self.valve_id+1} 的模型...")
        
        for epoch in range(num_epochs):
            # 训练一个epoch
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # 在测试集上评估
            test_loss = self.evaluate()
            self.test_losses.append(test_loss)
            
            # 学习率调整
            self.scheduler.step(test_loss)
            
            print(f'阀门 {self.valve_id+1} - Epoch [{epoch+1}/{num_epochs}], '
                  f'训练损失: {train_loss:.6f}, 测试损失: {test_loss:.6f}')
            
            # 保存最佳模型
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                model_path = os.path.join(save_dir, f'valve_{self.valve_id+1}_best.pth')
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_losses': self.train_losses,
                    'test_losses': self.test_losses,
                    'epoch': epoch,
                    'best_test_loss': best_test_loss
                }, model_path)
                
                print(f'阀门 {self.valve_id+1} 最佳模型已保存，测试损失: {test_loss:.6f}')
    
    def plot_training_history(self, save_path=None):
        """绘制训练历史"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='训练损失')
        plt.plot(self.test_losses, label='测试损失')
        plt.xlabel('Epoch')
        plt.ylabel('损失')
        plt.title(f'阀门 {self.valve_id+1} 训练历史')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

def train_all_valves(valve_predictor, valve_datasets, num_epochs=100, save_dir='models'):
    """训练所有阀门的模型"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainers = {}
    
    for valve_idx in range(4):
        model = valve_predictor.get_model(valve_idx)
        dataset_info = valve_datasets[f'valve_{valve_idx+1}']
        
        trainer = SingleValveTrainer(
            model=model,
            train_loader=dataset_info['train_loader'],
            test_loader=dataset_info['test_loader'],
            valve_id=valve_idx,
            device=device
        )


        # 新加的
        num_epochs = 20
        #


        trainer.train(num_epochs=num_epochs, save_dir=save_dir)
        trainers[f'valve_{valve_idx+1}'] = trainer
    
    return trainers

def load_trained_models(valve_predictor, model_dir='models', device='cuda' if torch.cuda.is_available() else 'cpu'):
    """加载所有已训练的模型"""
    for valve_idx in range(4):
        model_path = os.path.join(model_dir, f'valve_{valve_idx+1}_best.pth')
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            valve_predictor.get_model(valve_idx).load_state_dict(checkpoint['model_state_dict'])
            valve_predictor.get_model(valve_idx).to(device)
            valve_predictor.get_model(valve_idx).eval()
            print(f"阀门 {valve_idx+1} 模型加载成功")
        else:
            print(f"警告: 未找到阀门 {valve_idx+1} 的模型文件")

if __name__ == "__main__":
    print("单个阀门训练器测试")