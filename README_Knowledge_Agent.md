# 智能知识库Agent系统

基于RAG（检索增强生成）与LangGraph Agent的智能问答系统。

## ✨ 功能特点

### 🧠 智能能力
- **知识检索** - 基于RAG的文档搜索和问答
- **SQL操作** - 数据库查询和管理
- **代码执行** - Python代码运行
- **数据分析** - 图表生成和数据处理
- **多轮对话** - 上下文记忆和推理

### 🔧 技术架构
```
用户问题 → LangGraph Agent → 工具选择 → RAG检索/SQL/Python等 → 智能回答
```

## 🚀 快速开始

### 1. 环境准备
```bash
# 安装依赖
pip install langchain langgraph faiss-cpu rank-bm25 dashscope-embeddings

# 设置环境变量
export DASHSCOPE_API_KEY="your_key"  # 用于向量化
export OPENAI_API_KEY="your_key"     # 用于LLM（可选）
```

### 2. 运行演示
```bash
python knowledge_agent_demo.py
```

### 3. 使用现有Agent
```python
from agent import LangGraph

# 创建Agent实例
agent = LangGraph()

# 询问知识库问题
response = agent.run("什么是机器学习？")
print(response)

# 询问数据库问题
response = agent.run("SQL查询语句有哪些？")
print(response)
```

## 📚 知识库管理

### 构建知识库
```python
from rag import RAG

# 从目录构建
rag = RAG(workdir='./knowledge_base')
rag.build('./docs')  # 扫描docs目录下的txt/md/json文件

# 从单个文件构建
rag.build('./my_document.txt')
```

### 支持的文档格式
- `.txt` - 纯文本文件
- `.md` - Markdown文档
- `.json` - JSON数据文件

## 🛠️ 集成说明

### Agent工具扩展
原有的agent.py增加了以下修改：

1. **导入RAG模块**：
```python
from rag import RAG, LLM
```

2. **初始化知识库**：
```python
rag_system = RAG(workdir='./knowledge_base')
if os.path.exists('./knowledge_base/chunks.pkl'):
    rag_system.load_index()
```

3. **新增RAG工具**：
```python
@tool
def rag_knowledge_search(query: str) -> str:
    \"\"\"搜索知识库并基于文档内容回答问题\"\"\"
    # RAG检索和回答逻辑
```

4. **工具列表更新**：
```python
tools=[..., rag_knowledge_search]
```

## 💡 使用场景

### 📖 知识问答
```
用户: "什么是深度学习？"
Agent: 调用rag_knowledge_search → 返回基于知识库的详细解答
```

### 🔄 混合任务
```
用户: "根据知识库中的Python特点，写一个hello world程序"
Agent: 
1. 调用rag_knowledge_search查询Python特点
2. 调用python_inter执行代码
3. 结合两者给出完整回答
```

### 📊 数据分析
```
用户: "根据数据库知识，设计一个用户表的SQL"
Agent: 调用rag_knowledge_search → 基于数据库知识生成SQL
```

## 🎯 优势特点

### 🧩 无缝集成
- **最小修改** - 仅新增RAG工具，不改变原有架构
- **工具协作** - RAG与SQL、Python等工具智能协同
- **统一接口** - 同一个Agent处理所有类型的问题

### ⚡ 智能路由
Agent自动判断使用哪个工具：
- 技术概念 → RAG知识检索
- 数据操作 → SQL工具
- 代码需求 → Python执行
- 混合任务 → 多工具组合

### 🔧 易于扩展
- 添加新知识：直接向docs目录添加文档，重新构建索引
- 增加工具：按照LangChain工具格式新增即可
- 自定义Agent：修改图结构适应特定需求

## 📁 文件结构

```
├── agent.py                 # 集成RAG的智能Agent
├── rag.py                   # RAG检索系统
├── knowledge_agent_demo.py  # 演示和测试脚本
├── docs/                    # 知识库文档目录
│   ├── ai_basics.txt
│   ├── python_guide.txt
│   └── database.txt
├── knowledge_base/          # RAG索引文件
│   ├── chunks.pkl
│   ├── faiss.index
│   └── backend.txt
└── Tools.py                 # 其他工具函数
```

## 🔍 技术细节

### RAG检索流程
1. **文档切分** - 按1200字符+150重叠切分
2. **向量化** - 使用DashScope embedding
3. **双重索引** - FAISS向量 + BM25关键词
4. **融合检索** - 语义相似度 + 精确匹配
5. **答案生成** - 基于检索内容的LLM生成

### Agent决策机制
```python
用户输入 → LLM判断 → 选择合适工具 → 执行 → 结果整合 → 回复用户
```

Agent会根据问题内容智能选择：
- 知识类问题 → rag_knowledge_search
- 数据库问题 → sql_inter  
- 编程问题 → python_inter
- 复杂任务 → 多工具组合

## 🎈 扩展建议

1. **知识库增强** - 添加更多专业文档
2. **工具丰富** - 集成更多专业工具
3. **界面优化** - 开发Web/GUI界面
4. **性能优化** - 缓存机制、并发处理
5. **安全加固** - 访问控制、内容过滤

---

**🎉 现在你拥有了一个集知识检索、代码执行、数据分析于一体的智能Agent系统！**