import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import skfuzzy as fuzz
from skfuzzy import control as ctrl

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class WaterTank:
    """水箱系统模型"""

    def __init__(self, area=1.0, height=2.0, initial_level=0.5,
                 outflow_coeff=0.1, dt=0.1):
        """
        参数:
            area: 水箱底面积(m²)
            height: 水箱高度(m)
            initial_level: 初始液位(m)
            outflow_coeff: 出水系数
            dt: 时间步长(s)
        """
        self.area = area
        self.height = height
        self.level = initial_level
        self.outflow_coeff = outflow_coeff
        self.dt = dt
        self.max_inflow = 2.0  # 最大进水流量(m³/s)
        self.min_inflow = 0.0  # 最小进水流量

    def update(self, inflow):
        """更新水箱状态"""
        # 限制输入流量
        inflow = np.clip(inflow, self.min_inflow, self.max_inflow)

        # 计算出水流量 (假设与液位成正比)
        outflow = self.outflow_coeff * self.level

        # 计算液位变化
        dlevel = (inflow - outflow) / self.area

        # 更新液位
        self.level += dlevel * self.dt

        # 确保液位在合理范围内
        self.level = np.clip(self.level, 0, self.height)

        return self.level, outflow


class FuzzyPIDController:
    """模糊PID控制器"""

    def __init__(self, setpoint=1.0):
        # 设定值
        self.setpoint = setpoint

        # PID参数初始值
        self.Kp = 1.0
        self.Ki = 0.1
        self.Kd = 0.05

        # 模糊逻辑系统
        self.fuzzy_system = self._create_fuzzy_system()

        # 误差历史
        self.error_prev = 0
        self.error_integral = 0

        # 模糊控制输出
        self.delta_Kp = 0
        self.delta_Ki = 0
        self.delta_Kd = 0

        # 模糊控制参数范围
        self.Kp_range = [0.5, 2.0]
        self.Ki_range = [0.01, 0.2]
        self.Kd_range = [0.1, 0.2]

    def _create_fuzzy_system(self):
        """创建模糊逻辑系统"""
        # 定义输入变量：误差(e)和误差变化率(de)
        error = ctrl.Antecedent(np.arange(-1, 1.1, 0.1), 'error')
        error_change = ctrl.Antecedent(np.arange(-0.5, 0.51, 0.1), 'error_change')

        # 定义输出变量：PID参数调整量
        delta_Kp = ctrl.Consequent(np.arange(-0.5, 0.51, 0.1), 'delta_Kp')
        delta_Ki = ctrl.Consequent(np.arange(-0.1, 0.11, 0.02), 'delta_Ki')
        delta_Kd = ctrl.Consequent(np.arange(-0.05, 0.051, 0.01), 'delta_Kd')

        # 定义隶属度函数
        # 误差的模糊集
        error['NB'] = fuzz.trimf(error.universe, [-1, -1, -0.5])
        error['NS'] = fuzz.trimf(error.universe, [-0.7, -0.3, 0])
        error['ZO'] = fuzz.trimf(error.universe, [-0.2, 0, 0.2])
        error['PS'] = fuzz.trimf(error.universe, [0, 0.3, 0.7])
        error['PB'] = fuzz.trimf(error.universe, [0.5, 1, 1])

        # 误差变化率的模糊集
        error_change['NB'] = fuzz.trimf(error_change.universe, [-0.5, -0.5, -0.3])
        error_change['NS'] = fuzz.trimf(error_change.universe, [-0.4, -0.2, 0])
        error_change['ZO'] = fuzz.trimf(error_change.universe, [-0.1, 0, 0.1])
        error_change['PS'] = fuzz.trimf(error_change.universe, [0, 0.2, 0.4])
        error_change['PB'] = fuzz.trimf(error_change.universe, [0.3, 0.5, 0.5])

        # 输出变量的模糊集
        delta_Kp['NB'] = fuzz.trimf(delta_Kp.universe, [-0.5, -0.5, -0.3])
        delta_Kp['NS'] = fuzz.trimf(delta_Kp.universe, [-0.4, -0.2, 0])
        delta_Kp['ZO'] = fuzz.trimf(delta_Kp.universe, [-0.1, 0, 0.1])
        delta_Kp['PS'] = fuzz.trimf(delta_Kp.universe, [0, 0.2, 0.4])
        delta_Kp['PB'] = fuzz.trimf(delta_Kp.universe, [0.3, 0.5, 0.5])

        delta_Ki['NB'] = fuzz.trimf(delta_Ki.universe, [-0.1, -0.1, -0.05])
        delta_Ki['NS'] = fuzz.trimf(delta_Ki.universe, [-0.08, -0.04, 0])
        delta_Ki['ZO'] = fuzz.trimf(delta_Ki.universe, [-0.02, 0, 0.02])
        delta_Ki['PS'] = fuzz.trimf(delta_Ki.universe, [0, 0.04, 0.08])
        delta_Ki['PB'] = fuzz.trimf(delta_Ki.universe, [0.05, 0.1, 0.1])

        delta_Kd['NB'] = fuzz.trimf(delta_Kd.universe, [-0.05, -0.05, -0.025])
        delta_Kd['NS'] = fuzz.trimf(delta_Kd.universe, [-0.04, -0.02, 0])
        delta_Kd['ZO'] = fuzz.trimf(delta_Kd.universe, [-0.01, 0, 0.01])
        delta_Kd['PS'] = fuzz.trimf(delta_Kd.universe, [0, 0.02, 0.04])
        delta_Kd['PB'] = fuzz.trimf(delta_Kd.universe, [0.025, 0.05, 0.05])

        # 定义模糊规则
        rules = []

        # 规则1: 误差大且变化率大 -> 大幅增加Kp，减少Ki，增加Kd
        rules.append(ctrl.Rule(error['NB'] & error_change['NB'],
                               [delta_Kp['PB'], delta_Ki['NB'], delta_Kd['PB']]))
        rules.append(ctrl.Rule(error['PB'] & error_change['PB'],
                               [delta_Kp['PB'], delta_Ki['NB'], delta_Kd['PB']]))

        # 规则2: 误差中且变化率中 -> 适当调整
        rules.append(ctrl.Rule(error['NS'] & error_change['NS'],
                               [delta_Kp['PS'], delta_Ki['NS'], delta_Kd['PS']]))
        rules.append(ctrl.Rule(error['PS'] & error_change['PS'],
                               [delta_Kp['PS'], delta_Ki['NS'], delta_Kd['PS']]))

        # 规则3: 误差小且变化率小 -> 微调或保持
        rules.append(ctrl.Rule(error['ZO'] & error_change['ZO'],
                               [delta_Kp['ZO'], delta_Ki['ZO'], delta_Kd['ZO']]))

        # 规则4: 误差小但变化率大 -> 增加Kd
        rules.append(ctrl.Rule(error['ZO'] & error_change['PB'],
                               [delta_Kp['ZO'], delta_Ki['ZO'], delta_Kd['PB']]))
        rules.append(ctrl.Rule(error['ZO'] & error_change['NB'],
                               [delta_Kp['ZO'], delta_Ki['ZO'], delta_Kd['PB']]))

        # 规则5: 误差大但变化率小 -> 增加Kp
        rules.append(ctrl.Rule(error['PB'] & error_change['ZO'],
                               [delta_Kp['PB'], delta_Ki['NS'], delta_Kd['ZO']]))
        rules.append(ctrl.Rule(error['NB'] & error_change['ZO'],
                               [delta_Kp['PB'], delta_Ki['NS'], delta_Kd['ZO']]))

        # 创建控制系统
        fuzzy_ctrl = ctrl.ControlSystem(rules)
        fuzzy_sim = ctrl.ControlSystemSimulation(fuzzy_ctrl)

        return fuzzy_sim

    def update_fuzzy_parameters(self, error, error_change):
        """更新模糊PID参数"""
        # 设置输入值
        self.fuzzy_system.input['error'] = error
        self.fuzzy_system.input['error_change'] = error_change

        # 计算
        try:
            self.fuzzy_system.compute()

            # 获取输出
            self.delta_Kp = self.fuzzy_system.output['delta_Kp']
            self.delta_Ki = self.fuzzy_system.output['delta_Ki']
            self.delta_Kd = self.fuzzy_system.output['delta_Kd']

            # 更新PID参数
            self.Kp = np.clip(self.Kp + self.delta_Kp,
                              self.Kp_range[0], self.Kp_range[1])
            self.Ki = np.clip(self.Ki + self.delta_Ki,
                              self.Ki_range[0], self.Ki_range[1])
            self.Kd = np.clip(self.Kd + self.delta_Kd,
                              self.Kd_range[0], self.Kd_range[1])
        except:
            # 如果模糊推理失败，保持当前参数
            pass

    def compute(self, current_level, dt):
        """计算控制输出"""
        # 计算误差
        error = self.setpoint - current_level

        # 计算误差变化率
        error_derivative = (error - self.error_prev) / dt

        # 更新积分项
        self.error_integral += error * dt

        # 限制积分项防止积分饱和
        integral_limit = 2.0
        self.error_integral = np.clip(self.error_integral,
                                      -integral_limit, integral_limit)

        # 更新模糊PID参数
        self.update_fuzzy_parameters(error, error_derivative)

        # 计算PID输出
        output = (self.Kp * error +
                  self.Ki * self.error_integral +
                  self.Kd * error_derivative)

        # 保存当前误差
        self.error_prev = error

        return max(output, 0)  # 流量不能为负


class WaterTankSimulation:
    """水箱液位控制仿真"""

    def __init__(self, simulation_time=100, dt=0.1):
        self.simulation_time = simulation_time
        self.dt = dt
        self.steps = int(simulation_time / dt)

        # 创建水箱和控制器
        self.tank = WaterTank(area=1.0, height=2.0,
                              initial_level=0.5, dt=dt)
        self.controller = FuzzyPIDController(setpoint=1.0)

        # 存储数据
        self.time = np.arange(0, simulation_time, dt)
        self.levels = np.zeros(self.steps)
        self.setpoints = np.zeros(self.steps)
        self.inflows = np.zeros(self.steps)
        self.outflows = np.zeros(self.steps)
        self.errors = np.zeros(self.steps)
        self.Kp_values = np.zeros(self.steps)
        self.Ki_values = np.zeros(self.steps)
        self.Kd_values = np.zeros(self.steps)

    def run(self):
        """运行仿真"""
        for i in range(self.steps):
            # 在第50秒改变设定值
            if i * self.dt > 50:
                self.controller.setpoint = 1.5

            # 获取当前液位
            current_level = self.tank.level

            # 控制器计算
            inflow = self.controller.compute(current_level, self.dt)

            # 更新水箱
            level, outflow = self.tank.update(inflow)

            # 存储数据
            self.levels[i] = level
            self.setpoints[i] = self.controller.setpoint
            self.inflows[i] = inflow
            self.outflows[i] = outflow
            self.errors[i] = self.controller.setpoint - level
            self.Kp_values[i] = self.controller.Kp
            self.Ki_values[i] = self.controller.Ki
            self.Kd_values[i] = self.controller.Kd

    def plot_results(self):
        """绘制结果"""
        fig, axes = plt.subplots(4, 2, figsize=(15, 12))

        # 液位响应曲线
        ax = axes[0, 0]
        ax.plot(self.time, self.levels, 'b-', label='实际液位', linewidth=2)
        ax.plot(self.time, self.setpoints, 'r--', label='设定液位', linewidth=2)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('液位 (m)')
        ax.set_title('水箱液位控制响应')
        ax.legend()
        ax.grid(True)

        # 误差曲线
        ax = axes[0, 1]
        ax.plot(self.time, self.errors, 'g-', linewidth=2)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('误差 (m)')
        ax.set_title('控制误差')
        ax.grid(True)

        # 流量曲线
        ax = axes[1, 0]
        ax.plot(self.time, self.inflows, 'b-', label='进水流量', linewidth=2)
        ax.plot(self.time, self.outflows, 'r-', label='出水流量', linewidth=2)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('流量 (m³/s)')
        ax.set_title('进出水流量')
        ax.legend()
        ax.grid(True)

        # PID参数变化
        ax = axes[1, 1]
        ax.plot(self.time, self.Kp_values, 'b-', label='Kp', linewidth=2)
        ax.plot(self.time, self.Ki_values, 'r-', label='Ki', linewidth=2)
        ax.plot(self.time, self.Kd_values, 'g-', label='Kd', linewidth=2)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('参数值')
        ax.set_title('模糊PID参数自适应调整')
        ax.legend()
        ax.grid(True)

        # 相平面图
        ax = axes[2, 0]
        ax.plot(self.levels[:-1], np.diff(self.levels) / self.dt, 'b-', linewidth=1)
        ax.set_xlabel('液位 (m)')
        ax.set_ylabel('液位变化率 (m/s)')
        ax.set_title('相平面图')
        ax.grid(True)

        # 控制性能指标
        ax = axes[2, 1]
        mae = np.mean(np.abs(self.errors))
        rmse = np.sqrt(np.mean(self.errors ** 2))
        overshoot = max(0, (np.max(self.levels[:int(10 / self.dt)]) - self.setpoints[0]) / self.setpoints[0] * 100)

        metrics_text = f'MAE: {mae:.4f} m\nRMSE: {rmse:.4f} m\n超调量: {overshoot:.2f}%'
        ax.text(0.1, 0.5, metrics_text, fontsize=12,
                verticalalignment='center', transform=ax.transAxes)
        ax.axis('off')
        ax.set_title('控制性能指标')

        # 模糊规则可视化
        ax = axes[3, 0]
        self._plot_fuzzy_sets(ax)

        # 参数调整量
        ax = axes[3, 1]
        delta_Kp = np.diff(self.Kp_values) / self.dt
        ax.plot(self.time[:-1], delta_Kp, 'b-', linewidth=1)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('ΔKp/Δt')
        ax.set_title('Kp参数调整率')
        ax.grid(True)

        plt.tight_layout()
        plt.show()

    def _plot_fuzzy_sets(self, ax):
        """绘制模糊集合"""
        # 创建示例数据
        error_range = np.arange(-1, 1.1, 0.1)
        change_range = np.arange(-0.5, 0.51, 0.1)

        # 计算模糊推理曲面
        X, Y = np.meshgrid(error_range, change_range)
        Z = np.zeros_like(X)

        for i in range(len(error_range)):
            for j in range(len(change_range)):
                self.controller.fuzzy_system.input['error'] = X[j, i]
                self.controller.fuzzy_system.input['error_change'] = Y[j, i]
                try:
                    self.controller.fuzzy_system.compute()
                    Z[j, i] = self.controller.fuzzy_system.output['delta_Kp']
                except:
                    Z[j, i] = 0

        # 绘制3D曲面
        ax = plt.figure(figsize=(8, 6)).add_subplot(111, projection='3d')
        surf = ax.plot_surface(X, Y, Z, cmap=cm.coolwarm,
                               linewidth=0, antialiased=True)
        ax.set_xlabel('误差 (e)')
        ax.set_ylabel('误差变化率 (de)')
        ax.set_zlabel('ΔKp')
        ax.set_title('模糊推理曲面')
        plt.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

        # 调整视图角度
        ax.view_init(elev=30, azim=45)

    def print_summary(self):
        """打印仿真摘要"""
        print("=" * 50)
        print("模糊PID水箱液位控制仿真结果")
        print("=" * 50)
        print(f"仿真时间: {self.simulation_time} 秒")
        print(f"时间步长: {self.dt} 秒")
        print(f"最终液位: {self.levels[-1]:.4f} m")
        print(f"设定液位: {self.setpoints[-1]:.4f} m")
        print(f"稳态误差: {self.errors[-1]:.4f} m")
        print(f"最大超调量: {max(0, (np.max(self.levels) - self.setpoints[0]) / self.setpoints[0] * 100):.2f}%")
        print(f"最终PID参数: Kp={self.Kp_values[-1]:.3f}, "
              f"Ki={self.Ki_values[-1]:.3f}, Kd={self.Kd_values[-1]:.3f}")
        print("=" * 50)


def compare_controllers():
    """比较模糊PID和传统PID"""
    # 仿真参数
    simulation_time = 100
    dt = 0.1
    steps = int(simulation_time / dt)
    time = np.arange(0, simulation_time, dt)

    # 创建两个系统
    tank1 = WaterTank(area=1.0, height=2.0, initial_level=0.5, dt=dt)
    tank2 = WaterTank(area=1.0, height=2.0, initial_level=0.5, dt=dt)

    # 创建控制器
    fuzzy_pid = FuzzyPIDController(setpoint=1.0)

    # 传统PID控制器
    class ConventionalPID:
        def __init__(self, setpoint=1.0, Kp=1.0, Ki=0.1, Kd=0.05):
            self.setpoint = setpoint
            self.Kp = Kp
            self.Ki = Ki
            self.Kd = Kd
            self.error_prev = 0
            self.error_integral = 0

        def compute(self, current_level, dt):
            error = self.setpoint - current_level
            error_derivative = (error - self.error_prev) / dt
            self.error_integral += error * dt

            # 限制积分项
            integral_limit = 2.0
            self.error_integral = np.clip(self.error_integral,
                                          -integral_limit, integral_limit)

            output = (self.Kp * error +
                      self.Ki * self.error_integral +
                      self.Kd * error_derivative)

            self.error_prev = error
            return max(output, 0)

    conventional_pid = ConventionalPID(setpoint=1.0, Kp=1.0, Ki=0.1, Kd=0.05)

    # 存储数据
    levels_fuzzy = np.zeros(steps)
    levels_conventional = np.zeros(steps)

    # 运行仿真
    for i in range(steps):
        # 在第50秒改变设定值
        if i * dt > 50:
            fuzzy_pid.setpoint = 1.5
            conventional_pid.setpoint = 1.5

        # 模糊PID控制
        inflow_fuzzy = fuzzy_pid.compute(tank1.level, dt)
        levels_fuzzy[i], _ = tank1.update(inflow_fuzzy)

        # 传统PID控制
        inflow_conventional = conventional_pid.compute(tank2.level, dt)
        levels_conventional[i], _ = tank2.update(inflow_conventional)

    # 绘制比较结果
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    plt.plot(time, levels_fuzzy, 'b-', label='模糊PID', linewidth=2)
    plt.plot(time, levels_conventional, 'r--', label='传统PID', linewidth=2)
    plt.axhline(y=1.0, color='g', linestyle=':', label='初始设定值')
    plt.axhline(y=1.5, color='m', linestyle=':', label='新设定值')
    plt.axvline(x=50, color='k', linestyle='--', alpha=0.5)
    plt.xlabel('时间 (s)')
    plt.ylabel('液位 (m)')
    plt.title('模糊PID vs 传统PID 控制性能比较')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    error_fuzzy = np.where(time <= 50, 1.0, 1.5) - levels_fuzzy
    error_conventional = np.where(time <= 50, 1.0, 1.5) - levels_conventional
    plt.plot(time, np.abs(error_fuzzy), 'b-', label='模糊PID误差', linewidth=2)
    plt.plot(time, np.abs(error_conventional), 'r--', label='传统PID误差', linewidth=2)
    plt.xlabel('时间 (s)')
    plt.ylabel('绝对误差 (m)')
    plt.title('控制误差比较')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # 计算性能指标
    mae_fuzzy = np.mean(np.abs(error_fuzzy))
    mae_conventional = np.mean(np.abs(error_conventional))
    rmse_fuzzy = np.sqrt(np.mean(error_fuzzy ** 2))
    rmse_conventional = np.sqrt(np.mean(error_conventional ** 2))

    print("性能指标比较:")
    print(f"模糊PID - MAE: {mae_fuzzy:.4f} m, RMSE: {rmse_fuzzy:.4f} m")
    print(f"传统PID - MAE: {mae_conventional:.4f} m, RMSE: {rmse_conventional:.4f} m")
    print(f"性能提升: {(mae_conventional - mae_fuzzy) / mae_conventional * 100:.1f}%")


# 主程序
if __name__ == "__main__":
    print("开始模糊PID水箱液位控制仿真...")

    # 创建并运行仿真
    simulation = WaterTankSimulation(simulation_time=100, dt=0.1)
    simulation.run()

    # 显示结果
    simulation.print_summary()
    simulation.plot_results()

    # 比较不同控制器
    print("\n进行控制器性能比较...")
    compare_controllers()
