# 第二小问提交材料

## 1. Hugging Face 个人主页链接

我的 Hugging Face 个人主页链接：

https://huggingface.co/iuzdse

个人主页截图如下：

![Hugging Face 个人主页截图](image.png)

## 2. 第二小问完整 Python 源代码

文件名：`Q2.py`

```python
"""
使用 Hugging Face datasets 下载 rotten_tomatoes 数据集，
并打印训练集前 2 条数据的文本内容和标签。
"""

from datasets import Dataset, DatasetDict, load_dataset


def print_first_two_samples(train_dataset: Dataset) -> None:
    """打印训练集前两条样本的文本与标签信息。"""
    label_names = train_dataset.features["label"].names

    # 依次读取前 2 条数据，并格式化输出文本和标签。
    for sample_index in range(2):
        sample_record = train_dataset[sample_index]
        sample_text = sample_record["text"]
        sample_label_id = sample_record["label"]
        sample_label_name = label_names[sample_label_id]

        print(f"Sample {sample_index + 1}:")
        print(f"Text: {sample_text}")
        print(f"Label ID: {sample_label_id}")
        print(f"Label Name: {sample_label_name}")
        print("-" * 80)


def main() -> None:
    """下载数据集并打印训练集前两条样本。"""
    # 下载经典轻量级情感分析数据集 rotten_tomatoes。
    dataset_dict: DatasetDict = load_dataset("rotten_tomatoes")
    train_dataset = dataset_dict["train"]

    print("Dataset loaded successfully.")
    print(f"Number of training samples: {len(train_dataset)}")
    print("=" * 80)

    print_first_two_samples(train_dataset)


if __name__ == "__main__":
    main()
```

## 3. 程序运行结果截图

程序成功运行后，在本地控制台打印出的前 2 条训练集数据截图如下：

![程序运行结果截图](run_output.png)
