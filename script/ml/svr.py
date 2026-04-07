import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt

import sys
import os

# 将项目根目录添加到sys.path
# 获取当前脚本的目录
current_dir = os.path.dirname(__file__)
# 获取项目根目录（假设项目根目录是当前目录的上一级）
project_root = os.path.dirname(os.path.dirname(current_dir))
# 将项目根目录添加到sys.path
sys.path.append(project_root)

# from ..experiment.dataProcessing import DataProcessor
from script.experiment.dataLoaderExp import data_load




# 生成或加载你的数据
# 如果你有自己的数据，可以这样加载：
# data = pd.read_csv('your_data.csv')
# X = data['input_column'].values.reshape(-1, 1)
# y = data['output_column'].values


data_original = data_load("benxi_1_exp.xls", 1)

X = data_original.iloc[:, 1].to_numpy()
y = data_original.iloc[:, 0].to_numpy()

# data_processor = DataProcessor()

# 2. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"训练集大小: {X_train.shape[0]}")
print(f"测试集大小: {X_test.shape[0]}")


# 3. 创建SVR模型并进行参数调优（可选）
def train_svr_model(X_train, y_train, optimize_params=True):
    """训练SVR模型"""

    if optimize_params:
        # 定义参数网格进行网格搜索
        param_grid = {
            'kernel': ['rbf', 'poly', 'linear'],
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.01, 0.1, 1],
            'epsilon': [0.01, 0.1, 0.5, 1]
        }

        # 创建SVR模型
        svr = SVR()

        # 网格搜索（如果数据量小，可以适当减少cv值）
        grid_search = GridSearchCV(
            svr,
            param_grid,
            cv=5,
            scoring='neg_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )

        print("正在进行参数调优...")
        grid_search.fit(X_train, y_train)

        print(f"最佳参数: {grid_search.best_params_}")
        print(f"最佳分数: {-grid_search.best_score_:.4f}")

        best_model = grid_search.best_estimator_

    else:
        # 使用默认参数或手动设置的参数
        # 对于指数数据，RBF核通常效果较好
        best_model = SVR(
            kernel='rbf',
            C=100,
            gamma='scale',
            epsilon=0.1
        )
        best_model.fit(X_train, y_train)

    return best_model


# 训练模型（根据数据量选择是否进行参数调优）
print("开始训练SVR模型...")
X_train = X_train.reshape(-1, 1)
X_test = X_test.reshape(-1, 1)
model = train_svr_model(X_train, y_train, optimize_params=False)


# 4. 模型评估
def evaluate_model(model, X_test, y_test):
    """评估模型性能"""
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n模型评估结果:")
    print(f"均方误差 (MSE): {mse:.4f}")
    print(f"均方根误差 (RMSE): {rmse:.4f}")
    print(f"决定系数 (R²): {r2:.4f}")

    return y_pred


y_pred = evaluate_model(model, X_test, y_test)


# 5. 可视化结果
def plot_results(X_train, y_train, X_test, y_test, y_pred, model):
    """绘制训练和预测结果"""

    # 创建排序后的X用于绘制平滑曲线
    X_plot = np.linspace(0, 100, 500).reshape(-1, 1)
    y_plot = model.predict(X_plot)

    plt.figure(figsize=(12, 6))

    # 绘制训练数据
    plt.subplot(1, 2, 1)
    plt.scatter(X_train, y_train, alpha=0.6, label='训练数据', s=20)
    plt.plot(X_plot, y_plot, 'r-', linewidth=2, label='SVR拟合曲线')
    plt.xlabel('输入值')
    plt.ylabel('输出值')
    plt.title('训练数据与SVR拟合结果')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 绘制测试数据预测结果
    plt.subplot(1, 2, 2)
    plt.scatter(X_test, y_test, alpha=0.6, label='真实值', s=30)
    plt.scatter(X_test, y_pred, alpha=0.6, label='预测值', s=30, marker='x')

    # 添加对角线（完美预测线）
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='完美预测')

    plt.xlabel('真实值')
    plt.ylabel('预测值')
    plt.title('测试集预测结果对比')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# 绘制结果
plot_results(X_train, y_train, X_test, y_test, y_pred, model)


# 6. 保存模型为pkl文件
def save_model(model, filename='svr_model.pkl'):
    """保存模型到pkl文件"""
    joblib.dump(model, filename)
    print(f"\n模型已保存为: {filename}")

    # 验证模型是否成功保存
    try:
        loaded_model = joblib.load(filename)
        print("模型加载验证成功!")
        return loaded_model
    except Exception as e:
        print(f"模型保存验证失败: {e}")
        return None


# 保存模型
save_model(model, 'svr_model.pkl')
from sklearn2pmml import sklearn2pmml
from sklearn2pmml.pipeline import PMMLPipeline

# 假设 svr_model 是你训练好的模型
pipeline = PMMLPipeline([("svr", model)])
# 导出为PMLL格式
sklearn2pmml(pipeline, "svr_model.pmml")


# 7. 预测新数据的函数
def predict_new_values(model, new_inputs):
    """使用训练好的模型预测新值"""
    # 确保输入是二维数组
    if isinstance(new_inputs, (int, float)):
        new_inputs = [[new_inputs]]
    elif isinstance(new_inputs, list):
        new_inputs = np.array(new_inputs).reshape(-1, 1)

    predictions = model.predict(new_inputs)

    # 创建结果DataFrame
    results = pd.DataFrame({
        '输入值': new_inputs.ravel(),
        '预测输出值': predictions
    })

    return results


# 示例：预测新值
print("\n示例预测:")
new_data = [10, 25, 50, 75, 90]
predictions = predict_new_values(model, new_data)
print(predictions)


# 8. 完整的模型使用类（可选）
class SVRFunctionFitter:
    """一个完整的SVR函数拟合器类"""

    def __init__(self, model_path=None):
        self.model = None
        self.is_trained = False

        if model_path:
            self.load_model(model_path)

    def train(self, X, y, **svr_params):
        """训练模型"""
        if 'kernel' not in svr_params:
            svr_params['kernel'] = 'rbf'

        self.model = SVR(**svr_params)
        self.model.fit(X, y)
        self.is_trained = True
        print("模型训练完成!")

    def predict(self, X):
        """进行预测"""
        if not self.is_trained:
            raise ValueError("模型未训练，请先训练或加载模型")

        X_array = np.array(X).reshape(-1, 1) if isinstance(X, (int, float, list)) else X
        return self.model.predict(X_array)

    def save(self, filepath):
        """保存模型"""
        if self.is_trained:
            joblib.dump(self.model, filepath)
            print(f"模型已保存到: {filepath}")
        else:
            print("没有训练好的模型可以保存")

    def load_model(self, filepath):
        """加载模型"""
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"模型已从 {filepath} 加载")


# 使用示例
if __name__ == "__main__":
    # 创建拟合器实例
    fitter = SVRFunctionFitter()

    # 训练模型
    fitter.train(X_train, y_train, C=100, gamma='scale', epsilon=0.1)

    # 进行预测
    sample_input = [[45], [60], [85]]
    predictions = fitter.predict(sample_input)
    print(f"\n预测结果: {predictions}")

    # 保存模型
    fitter.save('svr_function_fitter.pkl')

    # 重新加载模型
    new_fitter = SVRFunctionFitter('svr_function_fitter.pkl')
    print(f"重新加载后的预测: {new_fitter.predict([[30]])}")