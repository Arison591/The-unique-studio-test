"""第二题 ODE 学习的数值计算脚本。"""  # 说明当前脚本解决的是 ODE 小问。

from __future__ import annotations  # 允许在类型标注中直接引用当前文件中的类名。

from dataclasses import dataclass  # 导入 dataclass 以便简洁定义数据结构。


@dataclass  # 使用 dataclass 自动生成初始化方法等样板代码。
class EulerStep:  # 保存每一步显式欧拉法计算结果的数据结构。
    """保存每一步显式欧拉迭代的关键信息。"""  # 简要说明数据类用途。

    step_index: int  # 当前是第几步迭代。
    t_value: float  # 当前时刻 t_n。
    y_value: float  # 当前数值解 y_n。
    rhs_value: float  # 当前右端函数值 f(t_n, y_n)。
    next_t_value: float  # 下一时刻 t_(n+1)。
    next_y_value: float  # 下一步数值解 y_(n+1)。


def ode_rhs(t_value: float, y_value: float) -> float:  # 计算题目给定 ODE 的右端函数值。
    """返回题目给定 ODE 的右端函数值。"""  # 简要说明函数作用。
    del t_value  # 本题右端函数与 t 无关，因此显式忽略该参数。
    return -2.0 * y_value + y_value ** 2 - 0.5  # 返回 f(y) = -2y + y^2 - 0.5。


def explicit_euler(  # 使用显式欧拉法推进若干步。
    initial_t: float,  # 初始时刻。
    initial_y: float,  # 初始值 y(initial_t)。
    step_size: float,  # 欧拉法使用的步长 h。
    num_steps: int,  # 需要推进的步数。
) -> list[EulerStep]:  # 返回每一步的详细记录。
    """执行显式欧拉法并返回每一步记录。"""  # 简要说明函数功能。
    current_t = initial_t  # 用 current_t 维护当前时刻。
    current_y = initial_y  # 用 current_y 维护当前数值解。
    steps: list[EulerStep] = []  # 初始化用于保存每一步结果的列表。

    for step_index in range(1, num_steps + 1):  # 从第 1 步开始循环到指定步数。
        rhs_value = ode_rhs(current_t, current_y)  # 计算当前点处的右端函数值。
        next_t = current_t + step_size  # 计算下一时刻。
        next_y = current_y + step_size * rhs_value  # 按显式欧拉公式计算下一步数值解。

        steps.append(  # 把这一步的详细结果保存到列表中。
            EulerStep(  # 构造一个 EulerStep 对象。
                step_index = step_index,  # 记录当前步编号。
                t_value = current_t,  # 记录当前时刻。
                y_value = current_y,  # 记录当前数值解。
                rhs_value = rhs_value,  # 记录当前右端函数值。
                next_t_value = next_t,  # 记录下一时刻。
                next_y_value = next_y,  # 记录下一步数值解。
            )  # 当前步骤对象构造结束。
        )  # 当前步骤加入列表结束。

        current_t = next_t  # 把当前时刻更新为下一时刻。
        current_y = next_y  # 把当前数值解更新为下一步结果。

    return steps  # 返回所有步骤记录。


def main() -> None:  # 主函数负责设置参数并打印结果。
    """打印显式欧拉法前三步。"""  # 简要说明主函数用途。
    initial_t = 0.0  # 设置初始时刻 t = 0。
    initial_y = 0.8  # 设置题目给定的初值 y(0) = 0.8。
    step_size = 0.5  # 设置题目给定的步长 h = 0.5。
    num_steps = 3  # 按题目要求只计算前三步。

    steps = explicit_euler(  # 调用显式欧拉法函数得到所有步骤结果。
        initial_t = initial_t,  # 传入初始时刻。
        initial_y = initial_y,  # 传入初始数值。
        step_size = step_size,  # 传入步长。
        num_steps = num_steps,  # 传入总步数。
    )  # 欧拉法计算结束。

    print("ODE: dy/dt = -2y + y^2 - 0.5")  # 输出题目中的微分方程。
    print(f"Initial condition: y({initial_t:.1f}) = {initial_y:.3f}")  # 输出初值条件。
    print(f"Explicit Euler step size: h = {step_size:.1f}")  # 输出显式欧拉法步长。
    print("-" * 72)  # 输出分隔线，提升可读性。

    for step in steps:  # 逐步打印每一步的详细计算信息。
        print(f"Step {step.step_index}:")  # 输出当前是第几步。
        print(f"  t_n     = {step.t_value:.3f}")  # 输出当前时刻。
        print(f"  y_n     = {step.y_value:.6f}")  # 输出当前数值解。
        print(f"  f(t_n, y_n) = {step.rhs_value:.6f}")  # 输出当前右端函数值。
        print(f"  t_(n+1) = {step.next_t_value:.3f}")  # 输出下一时刻。
        print(f"  y_(n+1) = {step.next_y_value:.6f}")  # 输出下一步数值解。
        print(f"  Rounded y_(n+1) = {step.next_y_value:.3f}")  # 输出保留三位小数后的结果。
        print("-" * 72)  # 输出分隔线分开各步信息。

    last_step = steps[-1]  # 取出最后一步，便于输出汇总信息。
    print("Summary:")  # 输出结果汇总标题。
    print(f"  y(0.5)  ~= {steps[0].next_y_value:.3f}")  # 输出第一步对应的 y(0.5)。
    print(f"  y(1.0)  ~= {steps[1].next_y_value:.3f}")  # 输出第二步对应的 y(1.0)。
    print(f"  y(1.5)  ~= {last_step.next_y_value:.3f}")  # 输出第三步对应的 y(1.5)。


if __name__ == "__main__":  # 只有直接运行当前脚本时才执行主流程。
    main()  # 调用主函数开始计算并打印结果。
