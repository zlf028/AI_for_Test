import os
import asyncio
from dotenv import load_dotenv
import cognee
import requests  # 用于调用DeepSeek API

# 加载自定义模型的API Key
load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_EMBEDDING_URL = "https://api.deepseek.com/v1/embeddings"

# 1. 定义DeepSeek嵌入函数（符合Cognee要求）
async def deepseek_embedding_function(texts: list[str]) -> list[list[float]]:
    """
    自定义嵌入函数：调用DeepSeek Embeddings API，返回文本向量
    :param texts: 需要向量化的文本列表
    :return: 每个文本对应的向量列表
    """
    try:
        headers = {
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "deepseek-embedding-v1",  # DeepSeek嵌入模型名称
            "input": texts
        }
        response = requests.post(DEEPSEEK_EMBEDDING_URL, headers=headers, json=data)
        response.raise_for_status()  # 抛出HTTP错误
        
        # 解析返回的向量
        embeddings = [item["embedding"] for item in response.json()["data"]]
        return embeddings
    except Exception as e:
        print(f"DeepSeek嵌入调用失败：{e}")
        raise

# 2. 初始化Cognee并配置自定义嵌入函数
async def init_cognee_with_deepseek():
    # 初始化Cognee
    await cognee.initialize(storage_directory="./cognee_test_cases")
    
    # 核心：替换默认的OpenAI嵌入函数为DeepSeek
    cognee.config.set_embedding_function(deepseek_embedding_function)
    print("Cognee初始化完成，已替换为DeepSeek Embeddings")

# 3. 后续的存储/检索逻辑和之前完全一致（无需修改）
TEST_CASES = [
    {
        "case_id": "TC001",
        "module": "用户模块",
        "function_point": "用户登录",
        "pre_condition": "用户已注册，系统正常运行",
        "steps": "1. 打开登录页；2. 输入正确账号密码；3. 点击登录按钮",
        "expected_result": "登录成功，跳转到首页",
        "priority": "高"
    }
]

async def store_test_cases():
    for case in TEST_CASES:
        case_text = f"""
        测试案例ID：{case['case_id']}
        所属模块：{case['module']}
        功能点：{case['function_point']}
        前置条件：{case['pre_condition']}
        测试步骤：{case['steps']}
        预期结果：{case['expected_result']}
        优先级：{case['priority']}
        """
        await cognee.add(case_text, identifier=f"test_case_{case['case_id']}")
    await cognee.cognify()
    print("测试案例存储完成")

async def retrieve_cases_by_function(function_query):
    print(f"\n=== 检索功能点：{function_query} ===")
    results = await cognee.retrieve(query=function_query, limit=5)
    if not results:
        print("未检索到相关测试案例")
        return
    for idx, result in enumerate(results, 1):
        print(f"\n【匹配到的测试案例 {idx}】")
        print(result["content"])

# 主函数
async def main():
    await init_cognee_with_deepseek()
    await store_test_cases()
    await retrieve_cases_by_function("用户登录功能需要哪些测试案例？")

if __name__ == "__main__":
    asyncio.run(main())