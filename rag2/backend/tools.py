# 导入类型注解模块，Optional表示变量可以是指定类型或None
from typing import Optional
# 导入操作系统相关模块，用于读取环境变量
import os
# 导入requests库，用于发送HTTP请求（查天气）
import requests
# 导入dotenv库，用于加载.env文件中的环境变量
from dotenv import load_dotenv
try:
    # 尝试从langchain_core.tools导入tool装饰器（用于定义Agent工具）
    from langchain_core.tools import tool
except ImportError:
    # 导入失败时的降级处理（兼容不同版本）
    from langchain_core.tools import tool

# 加载.env文件中的环境变量（比如高德API密钥）
load_dotenv()

# 从环境变量读取高德天气API地址
AMAP_WEATHER_API = os.getenv("AMAP_WEATHER_API")
# 从环境变量读取高德API密钥
AMAP_API_KEY = os.getenv("AMAP_API_KEY")

# 全局变量：存储最近一次RAG（知识库检索）的上下文，初始为None
_LAST_RAG_CONTEXT = None
# 全局变量：统计本轮对话中知识库工具的调用次数，防止重复调用
_KNOWLEDGE_TOOL_CALLS_THIS_TURN = 0
# 全局变量：RAG步骤队列（用于流式返回检索过程），由Agent初始化
_RAG_STEP_QUEUE = None  # asyncio.Queue类型
# 全局变量：事件循环（用于跨线程调度RAG步骤）
_RAG_STEP_LOOP = None   # asyncio loop对象


def _set_last_rag_context(context: dict):
    """
    私有函数：设置最近一次RAG检索的上下文
    :param context: 字典类型，存储RAG检索的追踪信息
    """
    # 使用global声明修改全局变量
    global _LAST_RAG_CONTEXT
    _LAST_RAG_CONTEXT = context


def get_last_rag_context(clear: bool = True) -> Optional[dict]:
    """
    公共函数：获取最近一次RAG检索上下文，默认读取后清空（避免跨请求污染）
    :param clear: 是否清空上下文，默认True
    :return: RAG上下文字典（None表示无）
    """
    global _LAST_RAG_CONTEXT
    # 先把当前上下文赋值给临时变量
    context = _LAST_RAG_CONTEXT
    # 如果需要清空，就把全局变量置为None
    if clear:
        _LAST_RAG_CONTEXT = None
    # 返回上下文
    return context


def reset_tool_call_guards():
    """
    公共函数：每轮对话开始时重置工具调用计数（防止本轮重复调用知识库工具）
    """
    global _KNOWLEDGE_TOOL_CALLS_THIS_TURN
    # 重置为0
    _KNOWLEDGE_TOOL_CALLS_THIS_TURN = 0


def set_rag_step_queue(queue):
    """
    公共函数：设置RAG步骤队列，并捕获当前事件循环（用于跨线程推送检索步骤）
    :param queue: asyncio.Queue对象，用于存储RAG步骤
    """
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    # 赋值队列
    _RAG_STEP_QUEUE = queue
    if queue:
        # 如果队列不为空，导入asyncio模块
        import asyncio
        try:
            # 获取当前正在运行的事件循环（主线程）
            _RAG_STEP_LOOP = asyncio.get_running_loop()
        except RuntimeError:
            # 如果没有运行中的循环，获取默认循环
            _RAG_STEP_LOOP = asyncio.get_event_loop()
    else:
        # 队列为空时，循环也置为None
        _RAG_STEP_LOOP = None


def emit_rag_step(icon: str, label: str, detail: str = ""):
    """
    公共函数：向队列发送一个RAG检索步骤（支持跨线程安全调用）
    用于流式返回时，实时展示检索过程（比如“正在检索知识库”、“找到3条相关文档”）
    :param icon: 步骤图标标识（前端展示用）
    :param label: 步骤标题（比如“检索中”）
    :param detail: 步骤详情（比如“匹配关键词：Python”）
    """
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    # 只有队列和循环都存在时才发送
    if _RAG_STEP_QUEUE is not None and _RAG_STEP_LOOP is not None:
        # 构造步骤字典
        step = {"icon": icon, "label": label, "detail": detail}
        try:
            # 检查循环是否关闭
            if not _RAG_STEP_LOOP.is_closed():
                # 跨线程安全地把步骤放入队列（避免线程冲突）
                _RAG_STEP_LOOP.call_soon_threadsafe(_RAG_STEP_QUEUE.put_nowait, step)
        except Exception:
            # 捕获所有异常，避免工具调用失败导致整体崩溃
            pass


def get_current_weather(location: str, extensions: Optional[str] = "base") -> str:
    """
    公共函数：调用高德API获取天气信息（Agent的核心工具之一）
    :param location: 城市名称（比如“北京”）
    :param extensions: 查询类型：base=实时天气，all=天气预报
    :return: 格式化的天气信息字符串
    """
    # 校验参数：location不能为空
    if not location:
        return "location参数不能为空"
    # 校验参数：extensions只能是base或all
    if extensions not in ("base", "all"):
        return "extensions参数错误，请输入base或all"

    # 校验环境变量：API地址和密钥必须配置
    if not AMAP_WEATHER_API or not AMAP_API_KEY:
        return "天气服务未配置（缺少 AMAP_WEATHER_API 或 AMAP_API_KEY）"

    # 构造API请求参数
    params = {
        "key": AMAP_API_KEY,       # 高德API密钥
        "city": location,          # 要查询的城市
        "extensions": extensions,  # 查询类型
        "output": "json",          # 返回格式为JSON
    }

    try:
        # 发送GET请求，超时时间10秒
        resp = requests.get(AMAP_WEATHER_API, params=params, timeout=10)
        # 检查请求是否成功（状态码非200则抛出异常）
        resp.raise_for_status()
        # 解析JSON响应
        data = resp.json()
        # 检查API返回状态：status=1表示成功
        if data.get("status") != "1":
            return f"查询失败：{data.get('info', '未知错误')}"

        # 如果是实时天气（base）
        if extensions == "base":
            # 获取实时天气列表（lives）
            lives = data.get("lives", [])
            if not lives:
                return f"未查询到 {location} 的天气数据"
            # 取第一个实时天气对象
            w = lives[0]
            # 格式化返回字符串
            return (
                f"【{w.get('city', location)} 实时天气】\n"
                f"天气状况：{w.get('weather', '未知')}\n"
                f"温度：{w.get('temperature', '未知')}℃\n"
                f"湿度：{w.get('humidity', '未知')}%\n"
                f"风向：{w.get('winddirection', '未知')}\n"
                f"风力：{w.get('windpower', '未知')}级\n"
                f"更新时间：{w.get('reporttime', '未知')}"
            )

        # 如果是天气预报（all）
        forecasts = data.get("forecasts", [])
        if not forecasts:
            return f"未查询到 {location} 的天气预报数据"
        # 取第一个预报对象
        f0 = forecasts[0]
        # 构造返回内容列表
        out = [f"【{f0.get('city', location)} 天气预报】", f"更新时间：{f0.get('reporttime', '未知')}", ""]
        # 取今日预报（casts的第一个元素）
        today = (f0.get("casts") or [])[0] if f0.get("casts") else {}
        # 追加今日天气信息
        out += [
            "今日天气：",
            f"  白天：{today.get('dayweather','未知')}",
            f"  夜间：{today.get('nightweather','未知')}",
            f"  气温：{today.get('nighttemp','未知')}~{today.get('daytemp','未知')}℃",
        ]
        # 拼接成字符串返回
        return "\n".join(out)

    # 捕获请求超时异常
    except requests.exceptions.Timeout:
        return "错误：请求天气服务超时"
    # 捕获其他请求异常（比如网络错误、404）
    except requests.exceptions.RequestException as e:
        return f"错误：天气服务请求失败 - {e}"
    # 捕获其他所有异常（比如JSON解析失败）
    except Exception as e:
        return f"错误：解析天气数据失败 - {e}"


@tool("search_knowledge_base")  # 用langchain的tool装饰器标记为Agent工具，名称为search_knowledge_base
def search_knowledge_base(query: str) -> str:
    """
    Agent工具函数：使用混合检索（稠密+稀疏向量）在知识库中搜索信息
    :param query: 用户的查询关键词
    :return: 格式化的检索结果字符串
    """
    # 全局变量：统计本轮工具调用次数
    global _KNOWLEDGE_TOOL_CALLS_THIS_TURN
    # 限制：本轮最多调用1次知识库工具
    if _KNOWLEDGE_TOOL_CALLS_THIS_TURN >= 1:
        return (
            "TOOL_CALL_LIMIT_REACHED: search_knowledge_base has already been called once in this turn. "
            "Use the existing retrieval result and provide the final answer directly."
        )
    # 调用次数+1
    _KNOWLEDGE_TOOL_CALLS_THIS_TURN += 1

    # 导入RAG流水线函数（实际检索逻辑在rag_pipeline.py中）
    from rag_pipeline import run_rag_graph

    # 执行RAG检索，获取结果
    rag_result = run_rag_graph(query)

    # 解析检索结果：文档列表
    docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
    # 解析检索结果：追踪信息（用于调试/展示）
    rag_trace = rag_result.get("rag_trace", {}) if isinstance(rag_result, dict) else {}
    # 如果有追踪信息，保存到全局上下文
    if rag_trace:
        _set_last_rag_context({"rag_trace": rag_trace})

    # 如果没有找到相关文档
    if not docs:
        return "No relevant documents found in the knowledge base."

    # 格式化检索结果
    formatted = []
    for i, result in enumerate(docs, 1):  # 从1开始计数
        source = result.get("filename", "Unknown")  # 文档文件名
        page = result.get("page_number", "N/A")     # 文档页码
        text = result.get("text", "")               # 文档内容片段
        # 拼接单条结果
        formatted.append(f"[{i}] {source} (Page {page}):\n{text}")

    # 拼接所有结果并返回
    return "Retrieved Chunks:\n" + "\n\n---\n\n".join(formatted)