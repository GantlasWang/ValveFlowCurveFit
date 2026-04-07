import os

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class Trainer:
    def __init__(self, model, data_processor, device):
        self.model = model
        self.data_processor = data_processor
        self.device = device
        self.model.to(self.device)

    def monotonicity_penalty(self, x):
        """单调性约束惩罚项"""
        x_sorted = torch.sort(x).values
        x_sorted.requires_grad_(True)

        y_pred = self.model(x_sorted.unsqueeze(1))

        # 计算梯度
        gradients = torch.autograd.grad(
            outputs=y_pred,
            inputs=x_sorted,
            grad_outputs=torch.ones_like(y_pred),
            create_graph=True,
            retain_graph=True
        )[0]

        # 惩罚负梯度
        negative_gradients = torch.relu(-gradients)

        # 增强惩罚：对前端的负梯度给予更高权重
        front_penalty_weight = torch.where(
            x_sorted < 0.5,  # 假设x已经标准化，前端对应较小的值
            2.0,  # 前端权重加倍
            1.0
        )
        weighted_negative_gradients = negative_gradients * front_penalty_weight

        return torch.mean(weighted_negative_gradients)

    def boundary_penalty(self, x, y_pred, x_original, y_original):
        """边界惩罚项 - 确保前端预测合理"""
        # 找到原始数据中的最小x值
        min_x_original = np.min(x_original)
        min_y_original = np.min(y_original)

        # 将标准化后的x转换回原始尺度
        x_original_scale = self.data_processor.x_scaler.inverse_transform(
            x.cpu().numpy().reshape(-1, 1)
        ).flatten()

        # 找到预测中接近最小x值的点
        front_mask = x_original_scale < min_x_original + 5  # 前端区域

        if np.sum(front_mask) == 0:
            return torch.tensor(0.0).to(self.device)

        # 获取前端预测值
        front_y_pred = y_pred[front_mask]

        # 将预测值转换回原始尺度
        front_y_original_scale = self.data_processor.y_scaler.inverse_transform(
            front_y_pred.detach().cpu().numpy().reshape(-1, 1)
        ).flatten()

        # 惩罚：前端预测值不应低于实际最小y值太多
        penalty = torch.relu(min_y_original - 5 - torch.from_numpy(front_y_original_scale).to(self.device))

        return torch.mean(penalty) if len(penalty) > 0 else torch.tensor(0.0).to(self.device)

    def train(self, x, y, epochs, lr):
        """训练模型"""
        x_tensor, y_tensor = self.data_processor.prepare_data(x, y)
        x_tensor = x_tensor.to(self.device)
        y_tensor = y_tensor.to(self.device)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=100, factor=0.5)

        # optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5)
        # # 使用StepLR调度器，每500个epoch将学习率减半
        # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

        self.model.train()

        os.makedirs('models', exist_ok=True)

        best_loss = float('inf')

        for epoch in range(epochs):
            optimizer.zero_grad()
            predictions = self.model(x_tensor.unsqueeze(1))
            loss = criterion(predictions.squeeze(), y_tensor)

            # 添加单调性约束损失
            monotonic_loss = self.monotonicity_penalty(x_tensor)
            boundary_loss = self.boundary_penalty(x_tensor, predictions.squeeze(), x, y)
            total_loss = loss + 0.1 * monotonic_loss + 0.05 * boundary_loss

            total_loss.backward()
            optimizer.step()
            scheduler.step(total_loss)

            print(f'Epoch {epoch}, Loss: {total_loss.item():.6f}')

            if total_loss <= best_loss:
                best_loss = total_loss
                # model_path = os.path.join('models', f'valves_best.pth')
                model_path = os.path.join('models', f'valves_best.pkl')
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': total_loss,
                    'epoch': epoch,
                    'best_loss': best_loss
                }, model_path)
                print(f'Model saved to {model_path}')