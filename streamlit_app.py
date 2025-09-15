import streamlit as st
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import json
from datetime import datetime
from typing import List, Dict, Any

# 导入系统模块
from new_agent import MultiHeadAgent, knowledge_agent_instance
from rag import RAG
from data_manager import DataManager

# 页面配置
st.set_page_config(
    page_title="智能数据分析与知识问答系统",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #1e3a8a, #3b82f6);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    .sidebar-info {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# 初始化session state
if 'agent' not in st.session_state:
    try:
        st.session_state.agent = MultiHeadAgent()
    except Exception as e:
        st.error(f"智能助手初始化失败: {str(e)}")
        st.session_state.agent = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'data_manager' not in st.session_state:
    st.session_state.data_manager = DataManager()
if 'show_add_docs' not in st.session_state:
    st.session_state.show_add_docs = False

def main():
    # 主标题
    st.markdown("""
    <div class="main-header">
        <h1>🤖 智能数据分析与知识问答系统</h1>
        <p>集成RAG知识检索、数据库操作、数据分析和可视化功能</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 侧边栏
    with st.sidebar:
        st.markdown("## 🛠️ 系统功能")
        
        # 系统状态信息
        with st.expander("📊 系统状态", expanded=True):
            st.info("💡 系统已就绪")
            
            # 数据集信息
            datasets = st.session_state.data_manager.list_data()
            if datasets:
                st.success(f"📈 已加载数据集: {len(datasets)}")
                for ds in datasets:
                    st.text(f"• {ds}")
            else:
                st.warning("📊 暂无数据集")
                
            # RAG状态
            if st.session_state.rag_system:
                st.success("🧠 知识库已加载")
            else:
                st.warning("🧠 知识库未加载")
        
        # 功能选择
        st.markdown("## 🎯 选择功能")
        if st.button("🔄 重置对话", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.agent.reset_conversation()
            st.rerun()
    
    # 主要功能区域
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["💬 智能对话", "🧠 知识管理", "🗄️ 数据库操作", "🔬 数据分析", "📊 数据可视化"])
    
    with tab1:
        chat_interface()
    
    with tab2:
        rag_interface()
    
    with tab3:
        database_interface()
    
    with tab4:
        data_analysis_interface()
        
    with tab5:
        visualization_interface()

def chat_interface():
    """聊天界面"""
    st.markdown("### 💬 与智能助手对话")
    st.markdown("支持数据查询、分析、可视化和知识问答")
    st.info("💡 **提示**: 可以直接输入文件路径来添加文档到知识库，例如: `C:\\path\\to\\document.txt`")
    
    # 显示聊天历史
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg['role'] == 'user':
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>👤 用户:</strong><br>
                    {msg['content']}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message assistant-message">
                    <strong>🤖 助手:</strong><br>
                    {msg['content']}
                </div>
                """, unsafe_allow_html=True)
    
    # 示例问题
    st.markdown("**💡 示例问题:**")
    example_questions = [
        "查询所有数据库",
        "分析用户行为数据", 
        "生成销售趋势图",
        "什么是机器学习?"
    ]
    
    col1, col2, col3, col4 = st.columns(4)
    selected_example = None
    
    with col1:
        if st.button(f"📝 {example_questions[0]}", key="example_0", use_container_width=True):
            selected_example = example_questions[0]
    with col2:
        if st.button(f"📝 {example_questions[1]}", key="example_1", use_container_width=True):
            selected_example = example_questions[1]
    with col3:
        if st.button(f"📝 {example_questions[2]}", key="example_2", use_container_width=True):
            selected_example = example_questions[2]
    with col4:
        if st.button(f"📝 {example_questions[3]}", key="example_3", use_container_width=True):
            selected_example = example_questions[3]

    # 用户输入区域
    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_area(
            "请输入您的问题:",
            value=selected_example if selected_example else "",
            placeholder="例如: 查询数据库中的用户信息、分析销售趋势、生成可视化图表、询问机器学习相关问题等...",
            height=100
        )
        
        submit = st.form_submit_button("🚀 发送", use_container_width=True)
    
    # 处理用户输入或示例问题点击
    process_input = None
    
    if submit and user_input.strip():
        process_input = user_input
    elif selected_example:
        process_input = selected_example
        
    if process_input:
        # 检查agent是否可用
        if not st.session_state.agent:
            st.error("❌ 智能助手未初始化，请检查配置")
            return
        
        # 检查是否为文件路径输入（匹配new_agent.py的逻辑）
        if os.path.isfile(process_input.strip().strip('"').strip("'")):
            # 直接处理文件添加
            with st.spinner('📄 正在添加文档到知识库...'):
                try:
                    result = st.session_state.agent.add_documents(process_input.strip().strip('"').strip("'"))
                    st.session_state.chat_history.append({
                        'role': 'user', 
                        'content': process_input,
                        'timestamp': datetime.now()
                    })
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': result,
                        'timestamp': datetime.now()
                    })
                except Exception as e:
                    st.error(f"❌ 添加文档失败: {str(e)}")
            st.rerun()
            return
            
        # 添加用户消息到历史
        st.session_state.chat_history.append({
            'role': 'user', 
            'content': process_input,
            'timestamp': datetime.now()
        })
        
        # 显示处理状态
        with st.spinner('🤔 正在思考...'):
            try:
                # 调用agent处理
                response = st.session_state.agent.run(process_input, stream=False)
                
                # 添加助手回复到历史
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': response,
                    'timestamp': datetime.now()
                })
                
            except Exception as e:
                st.error(f"❌ 处理请求时发生错误: {str(e)}")
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': f"抱歉，处理您的请求时遇到了问题: {str(e)}",
                    'timestamp': datetime.now()
                })
        
        st.rerun()

def rag_interface():
    """RAG知识管理界面"""
    st.markdown("### 🧠 知识库管理")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### 📚 构建知识库")
        
        # 文件上传方式
        upload_method = st.radio("选择知识源:", ["上传文件", "指定文件夹路径"])
        
        if upload_method == "上传文件":
            uploaded_files = st.file_uploader(
                "上传文档文件",
                type=['txt', 'md', 'json'],
                accept_multiple_files=True,
                help="支持 .txt, .md, .json 格式"
            )
            
            if uploaded_files:
                # 保存上传的文件
                temp_dir = "temp_uploads"
                os.makedirs(temp_dir, exist_ok=True)
                
                saved_files = []
                for file in uploaded_files:
                    file_path = os.path.join(temp_dir, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                    saved_files.append(file_path)
                
                st.success(f"✅ 已上传 {len(saved_files)} 个文件")
                doc_source = temp_dir
            else:
                doc_source = None
        else:
            doc_source = st.text_input(
                "文档文件夹路径:",
                placeholder="例如: ./documents",
                help="请输入包含文档的文件夹路径"
            )
        
        # 构建参数
        max_chars = st.slider("片段最大字符数", 200, 1000, 600)
        overlap = st.slider("片段重叠字符数", 50, 300, 150)
        
        if st.button("🔨 构建知识库", disabled=not doc_source):
            with st.spinner("正在构建知识库..."):
                try:
                    rag = RAG()
                    rag.build(doc_source, max_chars, overlap)
                    st.session_state.rag_system = rag
                    # 同时更新knowledge_agent_instance的rag
                    knowledge_agent_instance.rag = rag
                    st.success("✅ 知识库构建成功!")
                except Exception as e:
                    st.error(f"❌ 构建失败: {str(e)}")
        
        # 增量添加文档界面
        if hasattr(st.session_state, 'show_add_docs') and st.session_state.show_add_docs:
            st.markdown("---")
            st.markdown("#### ➕ 添加文档到现有知识库")
            
            # 添加文档的方式选择
            add_method = st.radio("选择添加方式:", ["上传文件", "指定文件夹路径"], key="add_method")
            
            add_source = None
            if add_method == "上传文件":
                add_files = st.file_uploader(
                    "选择要添加的文档",
                    type=['txt', 'md', 'json'],
                    accept_multiple_files=True,
                    key="add_files"
                )
                
                if add_files:
                    # 保存上传的文件
                    temp_add_dir = "temp_add_docs"
                    os.makedirs(temp_add_dir, exist_ok=True)
                    
                    for file in add_files:
                        file_path = os.path.join(temp_add_dir, file.name)
                        with open(file_path, "wb") as f:
                            f.write(file.getbuffer())
                    
                    add_source = temp_add_dir
                    st.success(f"✅ 已准备 {len(add_files)} 个文件")
            else:
                add_source = st.text_input(
                    "文档文件夹路径:",
                    placeholder="例如: ./new_documents",
                    key="add_path"
                )
            
            col_add_btn, col_cancel = st.columns(2)
            with col_add_btn:
                if st.button("📥 添加到知识库", disabled=not add_source):
                    with st.spinner("正在添加文档..."):
                        try:
                            result = st.session_state.rag_system.add_documents(add_source, max_chars, overlap)
                            st.success(f"✅ {result}")
                            st.session_state.show_add_docs = False
                            st.rerun()
                        except Exception as e:
                            st.error(f"❌ 添加失败: {str(e)}")
            
            with col_cancel:
                if st.button("❌ 取消"):
                    st.session_state.show_add_docs = False
                    st.rerun()
    
    with col2:
        st.markdown("#### 🔍 知识问答")
        
        if not st.session_state.rag_system:
            st.warning("⚠️ 请先构建或加载知识库")
            
            # 尝试加载现有知识库
            col_load, col_add = st.columns(2)
            with col_load:
                if st.button("📂 加载现有知识库"):
                    try:
                        rag = RAG()
                        rag.load_index()
                        st.session_state.rag_system = rag
                        # 同时更新knowledge_agent_instance的rag
                        knowledge_agent_instance.rag = rag
                        st.success("✅ 知识库加载成功!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ 加载失败: {str(e)}")
            
            with col_add:
                if st.button("➕ 向现有知识库添加文档"):
                    if st.session_state.rag_system:
                        st.session_state.show_add_docs = True
                        st.rerun()
                    else:
                        st.warning("请先加载或创建知识库")
        else:
            # 知识问答
            knowledge_query = st.text_area(
                "请输入问题:",
                placeholder="例如: 什么是深度学习？机器学习的应用领域有哪些？",
                height=100
            )
            
            if st.button("🔍 搜索知识库"):
                if knowledge_query.strip():
                    with st.spinner("正在搜索..."):
                        try:
                            # 使用KnowledgeAgent进行更智能的问答
                            # 确保knowledge_agent_instance使用当前的RAG系统
                            knowledge_agent_instance.rag = st.session_state.rag_system
                            
                            # 获取智能回答
                            answer = knowledge_agent_instance.query_knowledge(knowledge_query)
                            
                            st.markdown("#### 🤖 智能回答:")
                            st.markdown(answer)
                            
                            # 同时显示原始检索结果
                            with st.expander("🔍 查看原始检索结果"):
                                hits = st.session_state.rag_system.retrieve(knowledge_query)
                                if hits:
                                    for i, (chunk, score) in enumerate(hits[:3], 1):
                                        st.write(f"**结果 {i}** (相关度: {score:.3f})")
                                        st.write(f"**来源:** {chunk.meta.get('source', 'Unknown')}")
                                        st.write(f"**内容预览:** {chunk.text[:200]}...")
                                        st.markdown("---")
                                else:
                                    st.info("未找到相关内容")
                                    
                        except Exception as e:
                            st.error(f"搜索失败: {str(e)}")

def data_analysis_interface():
    """数据分析界面"""
    st.markdown("### 🔬 Python数据分析")
    
    # 检查是否有可用数据集
    datasets = st.session_state.data_manager.list_data()
    
    if not datasets:
        st.warning("⚠️ 暂无可用数据集，请先从数据库提取数据")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # 选择数据集
        selected_datasets = st.multiselect(
            "选择要分析的数据集:",
            datasets,
            help="可以选择多个数据集进行分析"
        )
        
        # 检查是否有选中的代码示例
        default_code = ""
        if 'analysis_example' in st.session_state:
            default_code = st.session_state.analysis_example
            del st.session_state.analysis_example  # 使用后清除
        
        # Python分析代码
        analysis_code = st.text_area(
            "Python分析代码:",
            value=default_code,
            placeholder="""# 示例代码：
# 数据集将自动加载为变量名
# 例如: dataset1, dataset2 等

# 基本统计分析
print(your_dataset.describe())

# 数据清洗
cleaned_data = your_dataset.dropna()

# 数据聚合
result = your_dataset.groupby('column').sum()
print(result)""",
            height=200
        )
    
    with col2:
        st.markdown("**📊 数据集信息:**")
        
        for ds_name in selected_datasets:
            df = st.session_state.data_manager.get_data(ds_name)
            if df is not None:
                with st.expander(f"📈 {ds_name}"):
                    st.write(f"形状: {df.shape}")
                    st.write(f"列名: {list(df.columns)}")
                    st.dataframe(df.head(3))
        
        st.markdown("**💡 分析示例:**")
        analysis_examples = [
            ("基本统计", "print(df.describe())\\nprint(df.info())"),
            ("数据清洗", "cleaned = df.dropna()\\nprint(f'清洗前: {len(df)}, 清洗后: {len(cleaned)}')"),
            ("分组统计", "grouped = df.groupby('category').agg({'value': ['mean', 'sum']})\\nprint(grouped)"),
            ("相关性分析", "correlation = df.corr()\\nprint(correlation)")
        ]
        
        for i, (name, code) in enumerate(analysis_examples):
            if st.button(f"📊 {name}", key=f"analysis_{i}"):
                st.session_state.analysis_example = code
    
    if st.button("🚀 执行分析"):
        if analysis_code.strip() and selected_datasets:
            with st.spinner("分析中..."):
                try:
                    from Tools import python_inter
                    result = python_inter(analysis_code, selected_datasets)
                    
                    st.markdown("#### 📋 分析结果:")
                    if result:
                        # 如果结果很长，使用可展开的框显示
                        if len(result) > 1000:
                            with st.expander("查看完整结果", expanded=True):
                                st.text(result)
                        else:
                            st.code(result, language="text")
                    else:
                        st.info("代码执行完成，无输出结果")
                        
                except Exception as e:
                    st.error(f"❌ 分析失败: {str(e)}")
        else:
            st.warning("请选择数据集并输入分析代码")

def database_interface():
    """数据库操作界面"""
    st.markdown("### 🗄️ 数据库操作")
    
    tab1, tab2, tab3 = st.tabs(["📊 数据查询", "📁 数据导入", "🔧 数据库管理"])
    
    with tab1:
        st.markdown("#### 📊 SQL查询")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            database_name = st.text_input("数据库名称 (可选):", placeholder="例如: mydb")
            
            # 检查是否有选中的示例
            default_sql = ""
            if 'sql_example' in st.session_state:
                default_sql = st.session_state.sql_example
                del st.session_state.sql_example  # 使用后清除
                
            sql_query = st.text_area(
                "SQL查询语句:",
                value=default_sql,
                placeholder="SELECT * FROM users LIMIT 10;",
                height=100
            )
            
            operation_type = st.selectbox(
                "操作类型:",
                ["read", "update", "delete"],
                help="read: 查询数据, update: 更新数据, delete: 删除数据"
            )
        
        with col2:
            st.markdown("**📝 SQL示例:**")
            sql_examples = [
                "SHOW DATABASES;",
                "SHOW TABLES;",
                "SELECT * FROM table_name LIMIT 5;",
                "SELECT COUNT(*) FROM table_name;"
            ]
            
            for i, example in enumerate(sql_examples):
                if st.button(f"📄 {example}", key=f"sql_{i}"):
                    st.session_state.sql_example = example
        
        if st.button("🚀 执行查询"):
            if sql_query.strip():
                with st.spinner("执行中..."):
                    try:
                        from Tools import sql_inter
                        result = sql_inter(sql_query, database_name or "", operation_type)
                        
                        if operation_type == "read":
                            # 尝试解析JSON结果并显示为表格
                            try:
                                data = json.loads(result)
                                if data:
                                    df = pd.DataFrame(data)
                                    st.dataframe(df, use_container_width=True)
                                else:
                                    st.info("查询结果为空")
                            except:
                                st.text(result)
                        else:
                            st.success(f"✅ 操作完成: {result}")
                            
                    except Exception as e:
                        st.error(f"❌ 执行失败: {str(e)}")
    
    with tab2:
        st.markdown("#### 📁 导入数据到数据库")
        
        uploaded_file = st.file_uploader(
            "选择数据文件",
            type=['csv', 'xlsx', 'xls'],
            help="支持CSV和Excel文件"
        )
        
        if uploaded_file:
            # 保存文件
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # 预览数据
            try:
                if temp_path.endswith('.csv'):
                    df = pd.read_csv(temp_path)
                else:
                    df = pd.read_excel(temp_path)
                
                st.markdown("##### 📋 数据预览:")
                st.dataframe(df.head(), use_container_width=True)
                st.info(f"数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")
                
                # 导入设置
                col1, col2 = st.columns([1, 1])
                with col1:
                    table_name = st.text_input("表名:", value=uploaded_file.name.split('.')[0])
                with col2:
                    target_db = st.text_input("目标数据库:", placeholder="留空使用默认")
                
                if st.button("📥 导入到数据库"):
                    with st.spinner("导入中..."):
                        try:
                            from Tools import create_tables
                            result = create_tables(temp_path, target_db or "", table_name)
                            st.success(f"✅ {result}")
                        except Exception as e:
                            st.error(f"❌ 导入失败: {str(e)}")
                        finally:
                            # 清理临时文件
                            if os.path.exists(temp_path):
                                os.remove(temp_path)
                                
            except Exception as e:
                st.error(f"文件读取错误: {str(e)}")
    
    with tab3:
        st.markdown("#### 🔧 数据提取与管理")
        
        st.markdown("##### 从数据库提取数据到内存")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            extract_db = st.text_input("源数据库:", placeholder="数据库名称")
            extract_query = st.text_area(
                "提取SQL:",
                placeholder="SELECT * FROM your_table",
                height=80
            )
            dataset_name = st.text_input("数据集名称:", placeholder="my_dataset")
        
        with col2:
            st.markdown("**当前数据集:**")
            datasets = st.session_state.data_manager.list_data()
            if datasets:
                for ds in datasets:
                    if st.button(f"🗑️ 删除 {ds}", key=f"del_{ds}"):
                        st.session_state.data_manager.clear_data(ds)
                        st.rerun()
            else:
                st.info("暂无数据集")
        
        if st.button("📤 提取数据"):
            if extract_query.strip() and dataset_name.strip():
                with st.spinner("提取中..."):
                    try:
                        from Tools import extract_data
                        result = extract_data(extract_query, dataset_name, extract_db or "")
                        st.success(f"✅ {result}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ 提取失败: {str(e)}")

def visualization_interface():
    """数据可视化界面"""
    st.markdown("### 📊 数据可视化")
    
    # 检查是否有可用数据集
    datasets = st.session_state.data_manager.list_data()
    
    if not datasets:
        st.warning("⚠️ 暂无可用数据集，请先从数据库提取数据或上传数据")
        return
    
    tab1, tab2 = st.tabs(["🎨 创建图表", "🖼️ 查看图表"])
    
    with tab1:
        st.markdown("#### 🎨 创建可视化图表")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # 选择数据集
            selected_datasets = st.multiselect(
                "选择数据集:",
                datasets,
                help="可以选择多个数据集"
            )
            
            # 检查是否有选中的绘图示例
            default_plot = ""
            if 'plot_example' in st.session_state:
                default_plot = st.session_state.plot_example
                del st.session_state.plot_example  # 使用后清除
            
            # 绘图代码
            plot_code = st.text_area(
                "Python绘图代码:",
                value=default_plot,
                placeholder="""# 示例代码：
# 数据集将自动加载为变量名
# 例如: dataset1, dataset2 等

plt.figure(figsize=(10, 6))
plt.plot(your_dataset['column_x'], your_dataset['column_y'])
plt.title('标题')
plt.xlabel('X轴标签')
plt.ylabel('Y轴标签')
plt.show()""",
                height=200
            )
            
            save_name = st.text_input("图片保存名称:", value="visualization")
        
        with col2:
            st.markdown("**📊 数据集信息:**")
            
            for ds_name in selected_datasets:
                df = st.session_state.data_manager.get_data(ds_name)
                if df is not None:
                    with st.expander(f"📈 {ds_name}"):
                        st.write(f"形状: {df.shape}")
                        st.write(f"列名: {list(df.columns)}")
                        st.dataframe(df.head(3))
            
            st.markdown("**💡 绘图示例:**")
            plot_examples = [
                ("折线图", "plt.plot(df['x'], df['y'])"),
                ("散点图", "plt.scatter(df['x'], df['y'])"),
                ("柱状图", "plt.bar(df['category'], df['value'])"),
                ("直方图", "plt.hist(df['column'], bins=20)")
            ]
            
            for i, (name, code) in enumerate(plot_examples):
                if st.button(f"📊 {name}", key=f"plot_{i}"):
                    st.session_state.plot_example = f"plt.figure(figsize=(10, 6))\n{code}\nplt.title('{name}')\nplt.show()"
        
        if st.button("🎨 生成图表"):
            if plot_code.strip() and selected_datasets:
                with st.spinner("生成中..."):
                    try:
                        from Tools import fig_inter
                        result = fig_inter(plot_code, selected_datasets, save_name)
                        st.success(f"✅ {result}")
                        
                        # 尝试显示生成的图片
                        img_path = os.path.join(os.getcwd(), 'outputs', 'figures', f'{save_name}.png')
                        if os.path.exists(img_path):
                            st.image(img_path, caption=f"生成的图表: {save_name}")
                            
                    except Exception as e:
                        st.error(f"❌ 生成失败: {str(e)}")
    
    with tab2:
        st.markdown("#### 🖼️ 已保存的图表")
        
        # 显示已保存的图片
        figures_dir = os.path.join(os.getcwd(), 'outputs', 'figures')
        
        if os.path.exists(figures_dir):
            image_files = [f for f in os.listdir(figures_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            if image_files:
                # 按修改时间排序
                image_files.sort(key=lambda x: os.path.getmtime(os.path.join(figures_dir, x)), reverse=True)
                
                cols = st.columns(2)
                for i, img_file in enumerate(image_files):
                    img_path = os.path.join(figures_dir, img_file)
                    
                    with cols[i % 2]:
                        try:
                            image = Image.open(img_path)
                            st.image(image, caption=img_file, use_column_width=True)
                            
                            # 图片信息和操作
                            mod_time = datetime.fromtimestamp(os.path.getmtime(img_path))
                            st.caption(f"创建时间: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
                            
                            if st.button(f"🗑️ 删除 {img_file}", key=f"del_img_{i}"):
                                os.remove(img_path)
                                st.success(f"已删除 {img_file}")
                                st.rerun()
                                
                        except Exception as e:
                            st.error(f"无法显示图片 {img_file}: {str(e)}")
            else:
                st.info("📸 暂无已保存的图表")
        else:
            st.info("📁 图表目录不存在")

if __name__ == "__main__":
    main()