

### 一、 方法功能框架

`LocalLLMClient`类的方法可以划分为四大功能模块，共同构成一个完整的大模型调用工具链。

**1. 初始化与配置模块**

- **作用**： 负责客户端的启动、配置加载和内部资源准备。
    
- **核心方法**：
    
    - `__init__`: 构造函数，可接受自定义配置文件路径，未提供时自动定位同目录下的 `model_config.json`。这是实现“开箱即用”功能的关键。
        
    - `_load_config`: （私有）加载并解析JSON配置文件。
        
    - `_create_http_client`: （私有）创建符合特定网络规则的自定义HTTP客户端。
        
    - `_init_clients`: （私有）根据配置，为非重排序类模型预初始化`OpenAI`客户端并缓存。
        
    

**2. 核心模型调用模块**

- **作用**： 提供对不同功能模型（文本、多模态、嵌入、重排序）的直接调用接口。
    
- **核心方法**：
    
    - `chat_completion`: 调用**文本生成/对话模型**（如 `qwen3_instruct`）的核心方法。
        
    - `multimodal_analysis`: 调用**多模态模型**（`qwen3_vl`）分析图片，内部将图片编码后调用 `chat_completion`。
        
    - `get_embeddings`: 调用**嵌入模型**，将文本转换为向量。
        
    - `rerank`: 调用**重排序模型**，根据查询对文档进行相关性排序。
        
    - `call_model`: **通用调度方法**，根据传入的 `model_name`自动判断模型类型并路由到上述对应方法。这是最便捷的统一入口。
        
    

**3. 信息查询与工具模块**

- **作用**： 用于查询客户端状态、可用模型及功能，辅助用户进行选择。
    
- **核心方法**：
    
    - `list_models`: 列出所有已配置模型的摘要信息。
        
    - `get_model_info`: 获取指定单个模型的详细配置。
        
    - `_get_supported_tasks`: （私有）根据模型类型返回其预设支持的任务列表。
        
    

**4. 便捷入口**

- **作用**： 在模块级别提供一个全局可用的客户端实例，方便快速导入使用。
    
- **实现**：
    
    - `create_global_client()`: 一个创建 `LocalLLMClient`实例的辅助函数，包含错误处理。
        
    - `llm_client`: 全局变量，是 `create_global_client()`的调用结果，可直接导入。
        
    

---

### 二、 使用方法

#### 1. 快速开始（使用全局客户端）

这是最简单的方式，假设工具包已安装且 `model_config.json`在同级目录。

```
# 导入全局客户端实例
from local_llm_client import llm_client

if llm_client:  # 确保客户端初始化成功
    # 1. 文本对话
    response = llm_client.chat_completion(
        model_name="qwen3_instruct",  # 使用配置中的模型别名
        messages=[{"role": "user", "content": "请写一首关于春天的短诗"}],
        temperature=0.8
    )
    print(response.choices[0].message.content)

    # 2. 图片分析
    result = llm_client.multimodal_analysis(
        image_paths="path/to/your/image.jpg",
        prompt="请描述图片中的场景"
    )
    # 处理result...

    # 3. 通用调用（推荐）
    result = llm_client.call_model(
        model_name="qwen3_vl",  # 自动路由到 multimodal_analysis
        image_paths="path/to/image.jpg",
        prompt="这是什么？"
    )
```

#### 2. 自定义实例化

如果需要指定不同的配置文件路径，或进行更精细的控制。

```
from local_llm_client import LocalLLMClient

# 使用默认配置（同目录下的 model_config.json）
client = LocalLLMClient()

# 或，使用自定义路径的配置文件
client = LocalLLMClient(config_path="./my_config.json")

# 查询可用模型
all_models = client.list_models()
print(all_models)

# 获取嵌入向量
embeddings_result = client.get_embeddings(
    texts=["这是一个句子", "这是另一个句子"],
    model_name="bge_embedding"
)
print(embeddings_result['embeddings'][0][:5])  # 打印前5维

# 文档重排序
rerank_result = client.rerank(
    query="人工智能的发展",
    documents=["文档1的内容...", "文档2的内容...", "文档3的内容..."],
    model_name="bge_reranker",
    top_k=2
)
for res in rerank_result['results']:
    print(f"Rank {res['rank']}: Score {res['relevance_score']} - {res['document'][:50]}...")
```

---

### 三、 结构图

以下以纯文本形式描述 `LocalLLMClient`类的核心调用结构和数据流：

```
LocalLLMClient 类结构图
│
├── 【初始化与配置】
│   ├── __init__(config_path=None)
│   │   └── 触发 → _load_config() → 读取 model_config.json
│   │                       └── 触发 → _init_clients()
│   │                                   ├── 为每个TEXT/MULTIMODAL模型创建: OpenAI(http_client=_create_http_client())
│   │                                   └── 客户端存入: self.clients 缓存
│   └── _create_http_client() → 返回定制规则的 httpx.Client
│
├── 【核心调用流 (用户主要接口)】
│   ├── 统一入口: call_model(model_name, **kwargs)
│   │   ├── 调用 get_model_info(model_name) 获取类型
│   │   └── 根据 model_type 路由到下方专用方法
│   │
│   ├── 文本对话: chat_completion(model_name, messages, **kwargs)
│   │   ├── 从缓存 self.clients[model_name] 获取客户端
│   │   └── 调用 client.chat.completions.create(...)
│   │
│   ├── 多模态分析: multimodal_analysis(image_paths, prompt, **kwargs)
│   │   ├── 将图片编码为 base64 URL
│   │   └── 调用 chat_completion("qwen3_vl", ...)  # 复用文本接口
│   │
│   ├── 文本嵌入: get_embeddings(texts, model_name, **kwargs)
│   │   └── 创建临时客户端 → 调用 client.embeddings.create(...)
│   │
│   └── 重排序: rerank(query, documents, model_name, **kwargs)
│       └── 用 _create_http_client() 创建客户端 → 发送 POST 到 /rerank 端点
│
├── 【信息查询】
│   ├── list_models() → 返回 {模型名: 摘要信息}
│   └── get_model_info(model_name) → 返回模型详细配置
│
└── 【模块级便捷访问】
    ├── 函数: create_global_client() → 返回 LocalLLMClient() 实例或 None
    └── 变量: llm_client = create_global_client()  # 可直接导入的全局实例
```

**调用流程示例 (以 `call_model`为例)：**

```
用户调用 llm_client.call_model(model_name="qwen3_vl", image_paths="a.jpg", prompt="描述")
        ↓
call_model 通过 get_model_info 得知 model_type 为 "MULTIMODAL"
        ↓
自动路由到 multimodal_analysis(image_paths="a.jpg", prompt="描述")
        ↓
图片被编码为 base64，与 prompt 组合成 messages
        ↓
调用 chat_completion(model_name="qwen3_vl", messages=...)
        ↓
从缓存 self.clients["qwen3_vl"] 获取 OpenAI 客户端并发起请求
        ↓
将结果返回给用户
```

这个设计通过 `call_model`方法提供了一个**外观模式（Facade）**，隐藏了不同模型类型调用的复杂性，使得用户可以通过一个统一的接口访问所有功能，同时保留了直接调用专用方法的灵活性。