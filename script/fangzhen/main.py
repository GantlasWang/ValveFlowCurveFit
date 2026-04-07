import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.utils import shuffle

from script.fangzhen.dataLoader import data_load
from script.fangzhen.dataProcessing import data_process


def main():
    df = data_load('fangzhen.xlsx', 0)
    df = data_process(df, 'multi')
    df_original = df.copy()
    df = shuffle(df, random_state=42).reset_index(drop=True)
    df = df.drop(columns=['zonghe'])

    models = {}
    for valve_idx in range(3):
        models[f'valve_{valve_idx+1}'] = MLPRegressor(
            hidden_layer_sizes=(32, 64, 128, 64, 32),  # 两个隐藏层，分别100和50个神经元
            activation='relu',  # 激活函数
            solver='adam',  # 优化器
            alpha=0.001,  # L2正则化系数
            batch_size='auto',
            learning_rate='adaptive',
            max_iter=1000,
            random_state=42,
            verbose=False
        )
        X = df[['flow']].values
        y = df[f'GV{valve_idx+1}'].values

        # 这个方法不行 既然要获取GV从0到100全部的对应情况 那么就不能仅取一段 应该为每个GV加一列判断是否全开或全关的flag列 一并送入mlp中
        # 在dataProcessing里加flag列
        # if valve_idx == 0:
        #     X = df[df[f'GV{valve_idx+1}'] > 0.1][['flow']].values
        #     y = df[df[f'GV{valve_idx+1}'] > 0.1][f'GV{valve_idx+1}'].values
        # elif valve_idx == 1:
        #     X = df[(df[f'GV{valve_idx + 1}'] > 0.1) & (df[f'GV{valve_idx + 1}'] < 98)][['flow']].values
        #     y = df[(df[f'GV{valve_idx + 1}'] > 0.1) & (df[f'GV{valve_idx + 1}'] < 98)][f'GV{valve_idx + 1}'].values
        # else:
        #     X = df[df[f'GV{valve_idx + 1}'] < 98][['flow']].values
        #     y = df[df[f'GV{valve_idx + 1}'] < 98][f'GV{valve_idx + 1}'].values


        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        models[f'valve_{valve_idx+1}'].fit(X_train, y_train)

        y_train_pred = models[f'valve_{valve_idx+1}'].predict(X_train)
        y_test_pred = models[f'valve_{valve_idx+1}'].predict(X_test)
        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        print(f"训练集 MSE: {train_mse:.4f}, R²: {train_r2:.4f}")
        print(f"测试集 MSE: {test_mse:.4f}, R²: {test_r2:.4f}")

        plt.figure(figsize=(8, 5))
        # 按 flow 排序后绘制预测曲线
        df_plot = pd.DataFrame({'flow': X_test.flatten(), 'true': y_test, 'pred': y_test_pred})
        df_plot.sort_values('flow', inplace=True)

        plt.scatter(X_test, y_test, alpha=0.5, label='True', color='blue')
        plt.plot(df_plot['flow'], df_plot['pred'], 'r-', linewidth=2, label='MLP Prediction')
        plt.xlabel('flow')
        plt.ylabel(f'GV{valve_idx+1}')
        plt.title(f'MLP Regression: flow → {valve_idx+1}')
        plt.legend()
        plt.grid(True)
        plt.show()

        # 残差图
        plt.figure(figsize=(8, 4))
        residuals = y_test - y_test_pred
        plt.scatter(y_test_pred, residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel(f'Predicted {valve_idx+1}')
        plt.ylabel('Residuals')
        plt.title(f'Residual Plot - {valve_idx+1}')
        plt.grid(True)
        plt.show()


if __name__ == '__main__':
    main()

