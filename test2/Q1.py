"""第二大题第一小问：卷积和池化。"""  # 说明当前脚本解决的题目。

from __future__ import annotations  # 允许在类型标注中直接使用当前文件里的类名。

import re  # 使用正则表达式从输入文本中提取所有整数。
import sys  # 从标准输入读取评测数据。


CONV_KERNEL = [  # 定义题目给出的 3 x 3 卷积核。
    [1, 0, 2],  # 卷积核第一行。
    [0, 1, 0],  # 卷积核第二行。
    [1, 0, 1],  # 卷积核第三行。
]  # 卷积核定义结束。
CONV_STRIDE = 2  # 定义卷积的步长为 2。
POOL_SIZE = 2  # 定义最大池化窗口大小为 2。
POOL_STRIDE = 2  # 定义最大池化的步长为 2。


def parse_input(raw_text: str) -> list[list[int]]:  # 解析输入文本并还原矩阵。
    """从输入文本中解析矩阵。"""  # 简要说明函数作用。
    numbers = [int(value) for value in re.findall(r"-?\d+", raw_text)]  # 提取输入中的全部整数。
    if len(numbers) < 2:  # 如果连矩阵尺寸都没有读到，就说明输入不合法。
        raise ValueError("Input must contain at least n and m.")  # 抛出异常提醒输入有问题。

    row_count, col_count = numbers[0], numbers[1]  # 读取矩阵的行数和列数。
    expected_count = row_count * col_count  # 计算后续应该读取多少个矩阵元素。
    matrix_values = numbers[2:]  # 去掉前两个尺寸数字，剩下的都是矩阵值。

    if len(matrix_values) != expected_count:  # 如果元素个数不匹配，就说明输入格式不正确。
        raise ValueError(  # 抛出带详细信息的异常。
            f"Expected {expected_count} matrix values, got {len(matrix_values)}."  # 给出期望值和实际值。
        )  # 异常信息定义结束。

    matrix: list[list[int]] = []  # 初始化最终的二维矩阵。
    for row_index in range(row_count):  # 按行切分一维数组中的矩阵元素。
        start = row_index * col_count  # 计算当前行在一维数组中的起始位置。
        end = start + col_count  # 计算当前行在一维数组中的结束位置。
        matrix.append(matrix_values[start:end])  # 取出这一行并加入矩阵。

    return matrix  # 返回解析完成的二维矩阵。


def convolve_2d(matrix: list[list[int]]) -> list[list[int]]:  # 对输入矩阵执行二维卷积。
    """对输入矩阵做二维卷积。"""  # 简要说明函数功能。
    row_count = len(matrix)  # 获取输入矩阵的行数。
    col_count = len(matrix[0])  # 获取输入矩阵的列数。
    kernel_size = len(CONV_KERNEL)  # 获取卷积核边长，这里等于 3。

    output_rows = (row_count - kernel_size) // CONV_STRIDE + 1  # 根据公式计算卷积输出行数。
    output_cols = (col_count - kernel_size) // CONV_STRIDE + 1  # 根据公式计算卷积输出列数。
    result: list[list[int]] = []  # 初始化卷积结果矩阵。

    for output_row in range(output_rows):  # 遍历卷积结果的每一行。
        row_values: list[int] = []  # 存放当前输出行的所有卷积值。
        start_row = output_row * CONV_STRIDE  # 计算当前卷积窗口左上角的行坐标。

        for output_col in range(output_cols):  # 遍历卷积结果的每一列。
            start_col = output_col * CONV_STRIDE  # 计算当前卷积窗口左上角的列坐标。
            conv_sum = 0  # 初始化当前卷积窗口的乘加结果。

            for kernel_row in range(kernel_size):  # 遍历卷积核的每一行。
                for kernel_col in range(kernel_size):  # 遍历卷积核的每一列。
                    conv_sum += (  # 把窗口元素与卷积核对应元素相乘后累加。
                        matrix[start_row + kernel_row][start_col + kernel_col]  # 读取输入矩阵中的窗口元素。
                        * CONV_KERNEL[kernel_row][kernel_col]  # 乘上卷积核对应位置的权重。
                    )  # 单次乘加结束。

            row_values.append(conv_sum)  # 把当前窗口的卷积结果加入输出行。

        result.append(row_values)  # 把当前输出行加入最终卷积矩阵。

    return result  # 返回卷积结果。


def max_pool_2d(matrix: list[list[int]]) -> list[list[int]]:  # 对卷积结果执行最大池化。
    """对卷积结果做最大池化。"""  # 简要说明函数功能。
    row_count = len(matrix)  # 获取卷积结果的行数。
    col_count = len(matrix[0])  # 获取卷积结果的列数。

    output_rows = (row_count - POOL_SIZE) // POOL_STRIDE + 1  # 根据公式计算池化输出行数。
    output_cols = (col_count - POOL_SIZE) // POOL_STRIDE + 1  # 根据公式计算池化输出列数。
    result: list[list[int]] = []  # 初始化池化结果矩阵。

    for output_row in range(output_rows):  # 遍历池化结果的每一行。
        row_values: list[int] = []  # 存放当前池化输出行。
        start_row = output_row * POOL_STRIDE  # 计算当前池化窗口左上角的行坐标。

        for output_col in range(output_cols):  # 遍历池化结果的每一列。
            start_col = output_col * POOL_STRIDE  # 计算当前池化窗口左上角的列坐标。
            current_max = max(  # 取当前 2 x 2 窗口里的最大值。
                matrix[start_row + pool_row][start_col + pool_col]  # 读取池化窗口中的一个元素。
                for pool_row in range(POOL_SIZE)  # 遍历池化窗口的行偏移。
                for pool_col in range(POOL_SIZE)  # 遍历池化窗口的列偏移。
            )  # 最大值计算结束。
            row_values.append(current_max)  # 把当前窗口的最大值加入输出行。

        result.append(row_values)  # 把当前池化输出行加入最终结果。

    return result  # 返回池化结果。


def format_matrix(matrix: list[list[int]]) -> str:  # 把矩阵格式化成题目示例中的输出样式。
    """按题面示例格式输出矩阵，不带逗号。"""  # 简要说明函数功能。
    if not matrix or not matrix[0]:  # 如果矩阵为空，就直接返回空矩阵字符串。
        return "[]"  # 返回空矩阵表示。

    if len(matrix) == 1:  # 如果矩阵只有一行，就按单行格式输出。
        return "[[" + " ".join(str(value) for value in matrix[0]) + "]]"  # 返回单行矩阵字符串。

    lines: list[str] = []  # 初始化多行矩阵的字符串列表。
    for row_index, row_values in enumerate(matrix):  # 遍历矩阵中的每一行。
        row_text = "[" + " ".join(str(value) for value in row_values) + "]"  # 把当前行拼成无逗号格式。
        if row_index == 0:  # 如果是第一行，需要在最前面补一个左方括号。
            lines.append("[" + row_text)  # 保存第一行文本。
        elif row_index == len(matrix) - 1:  # 如果是最后一行，需要在最后面补一个右方括号。
            lines.append(row_text + "]")  # 保存最后一行文本。
        else:  # 其余中间行直接按普通行处理。
            lines.append(row_text)  # 保存中间行文本。

    return "\n".join(lines)  # 使用换行符连接所有行并返回。


def main() -> None:  # 主函数负责串联整个输入输出流程。
    """读取输入、执行卷积和池化并输出结果。"""  # 简要说明主函数作用。
    raw_text = sys.stdin.read()  # 从标准输入中读取全部原始文本。
    matrix = parse_input(raw_text)  # 把原始文本解析成二维矩阵。

    conv_result = convolve_2d(matrix)  # 先执行卷积操作。
    pool_result = max_pool_2d(conv_result)  # 再对卷积结果执行最大池化。

    print(format_matrix(conv_result))  # 输出第一部分卷积结果。
    print()  # 按题面示例在两部分结果之间空一行。
    print(format_matrix(pool_result))  # 输出第二部分池化结果。


if __name__ == "__main__":  # 只有直接运行脚本时才执行主函数。
    main()  # 调用主函数开始处理输入并输出结果。
