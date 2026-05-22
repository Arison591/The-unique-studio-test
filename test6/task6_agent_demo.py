"""第六题：LangChain + AutoGen + ChatGLM 本地知识检索 Demo。

功能说明：
1. 使用 LangChain Text Splitter 切分本地知识文本。
2. 使用 HuggingFace Embedding + FAISS 构建本地向量检索。
3. 暴露 search_local_knowledge(query: str) -> str 作为普通 Python 函数。
4. 使用 AutoGen 0.2 的 AssistantAgent / UserProxyAgent 注册该函数为工具。
5. 底层大模型走智谱 ChatGLM 的 OpenAI 兼容接口。

运行示例：
    python test6/task6_agent_demo.py --mode search-only --question "什么是星港脉冲窗？"
    python test6/task6_agent_demo.py --mode agent --question "什么是星港脉冲窗？"
"""

from __future__ import annotations  # 允许在类型注解里直接引用后面定义的类型名。

import argparse  # 导入命令行参数解析模块。
import os  # 导入操作系统环境变量模块。
import textwrap  # 导入多行字符串去缩进模块。
import warnings  # 导入警告处理模块。
from dataclasses import dataclass  # 导入 dataclass 装饰器。
from pathlib import Path  # 导入路径对象 Path。
from typing import TYPE_CHECKING, Annotated  # 导入类型检查标记和注解增强工具。

from dotenv import load_dotenv  # 导入 .env 文件加载函数。
from langchain_community.vectorstores import FAISS  # 导入 LangChain 社区版 FAISS 向量库。
from langchain_core.documents import Document  # 导入 LangChain 的文档对象类型。
from langchain_huggingface import HuggingFaceEmbeddings  # 导入 HuggingFace 向量模型封装类。
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 导入递归文本切分器。

if TYPE_CHECKING:  # 仅在类型检查阶段导入，运行时不会真正执行。
    from autogen import AssistantAgent, UserProxyAgent  # 只给类型提示使用的 AutoGen 类。


DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"  # 定义默认的智谱 OpenAI 兼容接口地址。
DEFAULT_CHAT_MODEL = "glm-4"  # 定义默认的 ChatGLM 模型名称。
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"  # 定义默认的中文嵌入模型名称。
DEFAULT_KNOWLEDGE_FILE = Path(__file__).with_name("local_knowledge.txt")  # 定义默认知识库文本路径。


@dataclass  # 使用 dataclass 简化运行时状态类的定义。
class SearchRuntime:  # 定义检索运行时状态类。
    """保存检索运行时状态。"""  # 说明这个类的用途。

    vector_store: FAISS  # 保存已经构建好的向量库对象。
    knowledge_path: Path  # 保存当前知识库文件路径。
    top_k: int  # 保存每次检索返回的文本块数量。


RUNTIME: SearchRuntime | None = None  # 定义全局运行时变量，初始时为空。


def parse_args() -> argparse.Namespace:  # 定义命令行参数解析函数。
    """解析命令行参数。"""  # 说明当前函数的作用。
    parser = argparse.ArgumentParser(description="Task 6 agent demo")  # 创建参数解析器对象。
    parser.add_argument(  # 添加运行模式参数。
        "--mode",  # 指定参数名为 --mode。
        choices=["search-only", "agent"],  # 限制模式只能是 search-only 或 agent。
        default="agent",  # 将默认运行模式设置为 agent。
        help="search-only 只验证本地知识检索；agent 会启动 AutoGen + ChatGLM 对话。",  # 写明参数帮助信息。
    )  # 结束 mode 参数定义。
    parser.add_argument(  # 添加提问内容参数。
        "--question",  # 指定参数名为 --question。
        default="什么是星港脉冲窗？",  # 给问题参数设置默认值。
        help="要向检索系统或 Agent 提的问题。",  # 写明问题参数的作用。
    )  # 结束 question 参数定义。
    parser.add_argument(  # 添加知识库路径参数。
        "--knowledge-path",  # 指定参数名为 --knowledge-path。
        default=str(DEFAULT_KNOWLEDGE_FILE),  # 默认使用当前目录里的 local_knowledge.txt。
        help="本地知识库文本文件路径。",  # 写明知识库路径参数用途。
    )  # 结束 knowledge-path 参数定义。
    parser.add_argument(  # 添加嵌入模型名称参数。
        "--embedding-model",  # 指定参数名为 --embedding-model。
        default=os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL),  # 优先读取环境变量，其次使用默认模型名。
        help="HuggingFace Embedding 模型名。",  # 写明嵌入模型参数用途。
    )  # 结束 embedding-model 参数定义。
    parser.add_argument(  # 添加嵌入运行设备参数。
        "--embedding-device",  # 指定参数名为 --embedding-device。
        default=os.getenv("EMBEDDING_DEVICE", "cpu"),  # 优先使用环境变量，否则默认 cpu。
        help="Embedding 运行设备，例如 cpu / cuda。",  # 写明设备参数用途。
    )  # 结束 embedding-device 参数定义。
    parser.add_argument(  # 添加聊天模型名称参数。
        "--chat-model",  # 指定参数名为 --chat-model。
        default=os.getenv("CHATGLM_MODEL", DEFAULT_CHAT_MODEL),  # 优先读取环境变量，否则使用默认聊天模型。
        help="ChatGLM 模型名，例如 glm-4 / glm-4-flash。",  # 写明聊天模型参数用途。
    )  # 结束 chat-model 参数定义。
    parser.add_argument(  # 添加接口地址参数。
        "--base-url",  # 指定参数名为 --base-url。
        default=os.getenv("CHATGLM_BASE_URL", DEFAULT_BASE_URL),  # 优先读取环境变量，否则使用默认 base_url。
        help="ChatGLM 的 OpenAI 兼容 base_url。",  # 写明 base_url 参数用途。
    )  # 结束 base-url 参数定义。
    parser.add_argument(  # 添加 Top-K 检索数量参数。
        "--top-k",  # 指定参数名为 --top-k。
        type=int,  # 将这个参数解析成整数。
        default=2,  # 默认返回两个最相关文本块。
        help="检索返回的文本块数量。",  # 写明 top-k 参数用途。
    )  # 结束 top-k 参数定义。
    return parser.parse_args()  # 返回解析完成后的命名空间对象。


def read_knowledge_file(knowledge_path: Path) -> str:  # 定义读取知识库文件的函数。
    """读取本地知识文本。"""  # 说明当前函数的作用。
    if not knowledge_path.exists():  # 如果给定路径不存在。
        raise FileNotFoundError(f"Knowledge file not found: {knowledge_path}")  # 抛出文件不存在异常。
    return knowledge_path.read_text(encoding="utf-8")  # 以 UTF-8 编码读取文件并返回文本内容。


def build_documents(knowledge_text: str, knowledge_path: Path) -> list[Document]:  # 定义文本切分函数。
    """将原始知识文本切成多个小块。"""  # 说明当前函数的作用。
    splitter = RecursiveCharacterTextSplitter(  # 创建递归字符切分器对象。
        chunk_size=180,  # 设置每个文本块的目标长度。
        chunk_overlap=40,  # 设置相邻文本块之间的重叠长度。
        separators=["\n\n", "\n", "。", "；", "，", " "],  # 设置切分时优先使用的分隔符顺序。
    )  # 结束切分器定义。
    documents = splitter.create_documents(  # 调用切分器创建文档列表。
        texts=[knowledge_text],  # 把原始知识文本放进待切分文本列表中。
        metadatas=[{"source": knowledge_path.name}],  # 为每个切分结果附上来源文件名元数据。
    )  # 结束文档创建。
    if not documents:  # 如果切分后文档列表为空。
        raise ValueError("Knowledge text was split into zero chunks.")  # 抛出异常提醒知识文本无有效内容。
    return documents  # 返回切分好的文档列表。


def build_vector_store(  # 定义构建向量库的函数。
    knowledge_path: Path,  # 传入知识库文件路径。
    embedding_model_name: str,  # 传入嵌入模型名称。
    embedding_device: str,  # 传入嵌入运行设备。
) -> FAISS:  # 声明该函数返回 FAISS 向量库对象。
    """使用 HuggingFace Embedding + FAISS 构建向量库。"""  # 说明当前函数的作用。
    knowledge_text = read_knowledge_file(knowledge_path)  # 先读取知识库文件内容。
    documents = build_documents(knowledge_text, knowledge_path)  # 再把原始文本切成多个文档块。

    embedding = HuggingFaceEmbeddings(  # 创建 HuggingFace 嵌入模型对象。
        model_name=embedding_model_name,  # 指定使用的嵌入模型名称。
        model_kwargs={"device": embedding_device},  # 指定模型运行设备。
        encode_kwargs={"normalize_embeddings": True},  # 指定向量编码时进行归一化。
    )  # 结束嵌入模型对象定义。
    return FAISS.from_documents(documents, embedding)  # 使用切分后的文档和嵌入模型创建 FAISS 向量库。


def configure_runtime(args: argparse.Namespace) -> None:  # 定义初始化运行时状态的函数。
    """初始化检索运行时。"""  # 说明当前函数的作用。
    global RUNTIME  # 声明这里要修改全局变量 RUNTIME。

    knowledge_path = Path(args.knowledge_path).resolve()  # 把知识库路径转成绝对路径。
    vector_store = build_vector_store(  # 调用向量库构建函数。
        knowledge_path=knowledge_path,  # 传入解析后的知识库路径。
        embedding_model_name=args.embedding_model,  # 传入命令行指定的嵌入模型名。
        embedding_device=args.embedding_device,  # 传入命令行指定的嵌入设备。
    )  # 结束向量库构建调用。
    RUNTIME = SearchRuntime(  # 创建新的运行时状态对象。
        vector_store=vector_store,  # 把向量库存入运行时状态。
        knowledge_path=knowledge_path,  # 把知识库路径存入运行时状态。
        top_k=args.top_k,  # 把 top-k 参数存入运行时状态。
    )  # 结束运行时状态对象创建。


def get_runtime() -> SearchRuntime:  # 定义获取当前运行时状态的函数。
    """读取当前检索运行时。"""  # 说明当前函数的作用。
    if RUNTIME is None:  # 如果当前还没有初始化运行时。
        raise RuntimeError("Search runtime is not configured yet.")  # 抛出异常提醒调用顺序不对。
    return RUNTIME  # 返回已经初始化好的运行时状态。


def search_local_knowledge(  # 定义本地知识库检索函数。
    query: Annotated[str, "需要查询的术语、缩写或业务问题"],  # 用 Annotated 标注查询参数含义。
) -> str:  # 声明该函数返回字符串结果。
    """检索本地知识库并返回最相关的 Top-2 文本块拼接结果。"""  # 说明当前函数的作用。
    runtime = get_runtime()  # 获取已经初始化好的运行时状态。
    docs = runtime.vector_store.similarity_search(query, k=runtime.top_k)  # 在向量库里检索最相关的文档块。

    print("\n[Tool] search_local_knowledge 被调用")  # 打印工具函数被调用的提示信息。
    print(f"[Tool] query = {query}")  # 打印本次检索的查询内容。

    if not docs:  # 如果没有检索到任何文档。
        print("[Tool] 未检索到相关文本。")  # 打印未检索到内容的提示。
        return "未检索到相关文本。"  # 返回默认提示字符串。

    merged_chunks: list[str] = []  # 初始化用于保存拼接结果的列表。
    for index, doc in enumerate(docs, start=1):  # 遍历检索到的文档并从 1 开始编号。
        clean_text = " ".join(doc.page_content.strip().split())  # 压缩空白字符以便打印更整洁的预览内容。
        print(f"[Tool] Top-{index}: {clean_text}")  # 打印当前命中的文本块内容。
        merged_chunks.append(f"[片段{index}] {doc.page_content.strip()}")  # 把当前文本块按统一格式加入结果列表。

    print()  # 额外打印一个空行，让控制台输出更清晰。
    return "\n\n".join(merged_chunks)  # 用两个换行把多个文本块拼接成最终返回字符串。


def build_llm_config(chat_model: str, base_url: str) -> dict:  # 定义构建大模型配置的函数。
    """构建 AutoGen 使用的 LLM 配置。"""  # 说明当前函数的作用。
    api_key = os.getenv("ZHIPUAI_API_KEY")  # 从环境变量中读取智谱 API Key。
    if not api_key:  # 如果没有读到 API Key。
        raise EnvironmentError(  # 抛出环境配置异常。
            "未检测到 ZHIPUAI_API_KEY。"  # 说明缺少哪一个环境变量。
            "如果你使用智谱 ChatGLM API，请先设置该环境变量；"  # 提示官方 API 的配置方式。
            "如果你有本地 OpenAI 兼容的 ChatGLM 服务，也可以给它填一个非空占位值。"  # 提示本地兼容服务的配置方式。
        )  # 结束异常对象创建。

    config_list = [  # 初始化 AutoGen 需要的配置列表。
        {  # 定义单个模型配置字典。
            "model": chat_model,  # 指定要调用的聊天模型名。
            "api_key": api_key,  # 指定本次调用使用的 API Key。
            "base_url": base_url,  # 指定 OpenAI 兼容接口地址。
            "price": [0, 0],  # 显式设置价格占位，避免 AutoGen 打印价格警告。
        }  # 结束单个模型配置字典。
    ]  # 结束配置列表定义。
    return {  # 返回完整的 llm_config 字典。
        "config_list": config_list,  # 把模型配置列表放入 llm_config。
        "temperature": 0,  # 把温度设置为 0 以减少随机性。
        "timeout": 120,  # 把接口超时时间设置为 120 秒。
    }  # 结束 llm_config 字典构建。


def build_agents(chat_model: str, base_url: str) -> tuple["AssistantAgent", "UserProxyAgent"]:  # 定义构建双 Agent 的函数。
    """构建 AutoGen 双角色，并注册本地检索工具。"""  # 说明当前函数的作用。
    from autogen import AssistantAgent, UserProxyAgent  # 在函数内部导入 AutoGen 类，减少无关场景的导入开销。

    llm_config = build_llm_config(chat_model=chat_model, base_url=base_url)  # 根据模型名和接口地址生成 llm_config。

    assistant = AssistantAgent(  # 创建负责思考和决策的 AssistantAgent。
        name="assistant",  # 指定助手角色名称。
        system_message=textwrap.dedent(  # 定义系统提示词并去掉多余缩进。
            "你是一个聪明、谨慎的 AI 助手。\n"  # 指定助手整体风格。
            "当用户提到你不确定的内部术语、专有名词、业务规则或缩写时，\n"  # 说明何时应该调用工具。
            "必须优先调用 search_local_knowledge 检索本地知识库，再根据检索结果回答。\n"  # 强制要求先检索再回答。
            "回答时不要编造知识库里没有的信息。\n"  # 要求回答内容必须基于检索结果。
            "给出最终回答后，请在末尾输出 TERMINATE。"  # 约定对话终止标记。
        ).strip(),  # 去掉系统提示词前后的空白字符。
        llm_config=llm_config,  # 把大模型配置传给助手角色。
    )  # 结束 AssistantAgent 创建。

    user_proxy = UserProxyAgent(  # 创建负责执行工具的 UserProxyAgent。
        name="user_proxy",  # 指定执行者角色名称。
        human_input_mode="NEVER",  # 设置为不需要人工输入。
        max_consecutive_auto_reply=6,  # 限制自动回复的最大轮数。
        code_execution_config=False,  # 关闭代码执行环境，只保留工具执行能力。
        is_termination_msg=lambda message: str(message.get("content", "")).strip().endswith(  # 定义终止条件判断函数。
            "TERMINATE"  # 约定当消息以 TERMINATE 结尾时终止。
        ),  # 结束终止条件定义。
    )  # 结束 UserProxyAgent 创建。

    assistant.register_for_llm(  # 把本地检索函数注册给 AssistantAgent 调用。
        name="search_local_knowledge",  # 指定工具在模型侧看到的函数名。
        description="检索本地知识库，返回最相关的两个文本片段。遇到内部术语或陌生业务概念时应优先调用。",  # 指定工具描述。
    )(search_local_knowledge)  # 把 search_local_knowledge 函数本体绑定进去。
    user_proxy.register_for_execution(name="search_local_knowledge")(search_local_knowledge)  # 把同一个函数注册为 UserProxyAgent 的实际执行函数。

    return assistant, user_proxy  # 返回构建好的两个 Agent 对象。


def run_search_only(question: str) -> None:  # 定义仅运行检索的函数。
    """只运行本地知识检索，便于在没有 API 的情况下验证。"""  # 说明当前函数的作用。
    runtime = get_runtime()  # 获取已经初始化好的运行时状态。
    print("=== Search Only Demo ===")  # 打印检索模式标题。
    print(f"Knowledge file: {runtime.knowledge_path}")  # 打印当前使用的知识库文件路径。
    print(f"Question: {question}")  # 打印当前问题内容。
    print("-" * 80)  # 打印分隔线。
    retrieved_context = search_local_knowledge(question)  # 调用检索函数获取相关背景知识。
    print("=== Retrieved Context ===")  # 打印检索结果标题。
    print(retrieved_context)  # 打印最终检索到的拼接文本。


def run_agent(question: str, chat_model: str, base_url: str) -> None:  # 定义运行完整 Agent Demo 的函数。
    """运行 AutoGen + ChatGLM Agent Demo。"""  # 说明当前函数的作用。
    assistant, user_proxy = build_agents(chat_model=chat_model, base_url=base_url)  # 先构建助手和执行者两个 Agent。

    print("=== Agent Demo Start ===")  # 打印 Agent Demo 启动标题。
    print(f"Chat model: {chat_model}")  # 打印当前使用的聊天模型名。
    print(f"Base URL: {base_url}")  # 打印当前使用的接口地址。
    print(f"Question: {question}")  # 打印用户问题。
    print("-" * 80)  # 打印分隔线。

    user_proxy.initiate_chat(  # 由 user_proxy 发起与 assistant 的对话。
        assistant,  # 指定对话目标是 assistant。
        message=question,  # 把用户问题作为第一条消息发送出去。
        clear_history=True,  # 在发起对话前清空历史记录。
        silent=False,  # 设置为非静默模式，让控制台输出完整过程。
        max_turns=8,  # 限制最大对话轮数，避免异常循环。
        summary_method="last_msg",  # 指定使用最后一条消息作为摘要结果。
    )  # 结束对话发起调用。


def main() -> None:  # 定义主函数作为程序入口。
    """程序入口。"""  # 说明当前函数的作用。
    load_dotenv(Path(__file__).with_name(".env"), override=False)  # 从当前目录的 .env 文件加载环境变量。
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # 关闭 tokenizers 并行提示，避免多余日志。
    warnings.filterwarnings(  # 配置第一类需要忽略的警告。
        "ignore",  # 指定对匹配到的警告直接忽略。
        message="Failed to load image Python extension.*",  # 指定要忽略的警告信息模式。
        category=UserWarning,  # 指定要忽略的警告类别。
    )  # 结束第一类警告过滤配置。
    warnings.filterwarnings(  # 配置第二类需要忽略的警告。
        "ignore",  # 指定对匹配到的警告直接忽略。
        message="flaml.automl is not available.*",  # 指定要忽略的 flaml 警告信息模式。
        category=UserWarning,  # 指定要忽略的警告类别。
    )  # 结束第二类警告过滤配置。

    args = parse_args()  # 解析命令行参数并保存到 args 中。

    if args.mode == "search-only":  # 如果当前运行模式是 search-only。
        configure_runtime(args)  # 先初始化检索运行时。
        run_search_only(question=args.question)  # 再执行仅检索模式。
        return  # 提前结束主函数，避免继续往下执行 agent 模式逻辑。

    try:  # 开始尝试执行完整 Agent 模式。
        build_llm_config(chat_model=args.chat_model, base_url=args.base_url)  # 先验证大模型配置是否可用。
        configure_runtime(args)  # 初始化检索运行时。
        run_agent(  # 执行完整 Agent Demo。
            question=args.question,  # 传入用户问题。
            chat_model=args.chat_model,  # 传入聊天模型名称。
            base_url=args.base_url,  # 传入接口地址。
        )  # 结束 run_agent 调用。
    except EnvironmentError as error:  # 捕获环境变量缺失等配置错误。
        print(f"[Config Error] {error}")  # 打印更友好的配置错误信息。
        raise SystemExit(1) from error  # 用退出码 1 结束程序。


if __name__ == "__main__":  # 如果当前文件是作为主程序直接运行。
    main()  # 调用主函数启动整个程序。
