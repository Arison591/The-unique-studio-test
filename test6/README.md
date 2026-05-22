# 第六题：LangChain + AutoGen + ChatGLM Demo

本目录实现了一个最小可运行的小 Demo：（在plan制定上面，我参考了GPT给我的建议，同时决定采用LLM辅助编码（doge））

1. 用 LangChain 的 `RecursiveCharacterTextSplitter` 切分本地知识文本。
2. 用 HuggingFace Embedding 模型和 FAISS 构建内存向量库。
3. 实现普通 Python 函数 `search_local_knowledge(query: str) -> str`，返回最相关的 Top-2 文本块。
4. 用 AutoGen 0.2 的 `AssistantAgent` 和 `UserProxyAgent` 进行工具注册。
5. 底层大模型预留为 ChatGLM 的 OpenAI 兼容接口。

## 文件说明

- `task6_agent_demo.py`：主脚本。
- `local_knowledge.txt`：虚构的内部知识文本，包含“星港脉冲窗”等专有词。
- `.env.example`：环境变量模板。
- `requirements.txt`：本题依赖。

## 安装依赖

```bash
pip install -r test6/requirements.txt
```

## 仅验证本地知识检索

在没有 ChatGLM API Key 的情况下，可以先验证检索链路：

```bash
python test6/task6_agent_demo.py --mode search-only --question "什么是星港脉冲窗？"

```

这个模式会：

- 读取 `local_knowledge.txt`
- 切分文本
- 建立 FAISS 向量库
- 调用 `search_local_knowledge`
- 打印 Top-2 检索结果

## 运行完整 Agent Demo

先准备环境变量：

```bash
cp test6/.env.example test6/.env
```



运行：

```bash
python test6/task6_agent_demo.py --mode agent --question "什么是星港脉冲窗？"

（离线模式的启动）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python test6/task6_agent_demo.py --mode agent --question "什么是星港脉冲窗？"

```

预期现象：

1. `AssistantAgent` 识别出“星港脉冲窗”是陌生内部术语。
2. 它调用 `search_local_knowledge`。
3. `UserProxyAgent` 真正执行该函数。
4. Agent 根据返回的背景知识给出正确解释。

## 控制台截图

![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)

## 运行中遇到的实际问题与处理

1. 当前 AutoGen 新版 API 与题目截图里的 `AssistantAgent / UserProxyAgent` 写法差异较大，所以这里固定使用 AutoGen 0.2 系列。
2. 当前环境里没有预置任何 `langchain`、`autogen`、`openai` 依赖，需要手动安装。
3. 由于第一次执行    python test6/task6_agent_demo.py --mode agent --question "什么是星港脉冲窗？"   这条的时候遇到了huggingface的网络问题并没有走通，所以启用了离线模式（借助codex把模型在服务器上缓存了）
