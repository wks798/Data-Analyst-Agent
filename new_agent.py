import sys, os
import logging

from dotenv import load_dotenv
from typing_extensions import List, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from Tools import (sql_inter,
                   create_tables,
                   extract_data,
                   python_inter,
                   fig_inter
                   )
from rag import RAG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv(override=True)

model = init_chat_model(model='deepseek-reasoner', model_provider='deepseek')


class KnowledgeAgent:
    def __init__(self):
        self.rag = None

    def query_knowledge(self, query: str) -> str:
        """专门的知识查询功能"""

        try:
            if not self.rag:
                self.rag = RAG()
                self.rag.load_index()

            hits = self.rag.retrieve(query)

            if not hits:
                return "未找到相关资料，请检查知识库或尝试其他查询方式。"

            ctx_blocks = []
            for rank, (c, s) in enumerate(hits, 1):
                source = f'{c.meta.get("source", "")}'
                ctx_blocks.append(f"[{rank}] ({source}#{c.chunk_id})\n{c.text}")

            context = "\n\n".join(ctx_blocks)

            prompt = f"""你是一个严谨的助理。只根据提供的资料作答，必要时给出带编号的引用链接。
            下面是问题相关的资料片段，请综合回答。在句子的末尾以[编号]标注引用。
            若资料不足，请说明未知。

            资料：
            {context}

            问题：{query}

            请根据以上资料回答："""

            # 直接调用模型
            response = model.invoke(prompt)
            return response.content

        except Exception as e:
            logger.error(f"知识查询错误: {str(e)}")
            return f"知识库搜索失败：{str(e)}"

    def add_documents(self, paths):
        try:
            self.rag = RAG()
            self.rag.add_documents(paths)
            logger.info(f'成功添加文档到知识库：{paths}')
        except Exception as e:
            error = f'添加失败:{str(e)}'
            logger.error(error)
            return error


knowledge_agent_instance = KnowledgeAgent()

@tool
def query_knowledge_tool(query: str) -> str:
    """使用知识库查询相关信息"""
    return knowledge_agent_instance.query_knowledge(query)

rag_tools=[query_knowledge_tool]
rag_tool_node=ToolNode(rag_tools)

mysql_tools = [sql_inter, extract_data, create_tables, python_inter, fig_inter]
mysql_tool_node = ToolNode(mysql_tools)



class AgentState(TypedDict):
    messages: List[BaseMessage]
    current_state: str
    loop_count: int

def data_analysis_agent(state: AgentState):
    message = state['messages']
    model_with_tools = model.bind_tools(mysql_tools)
    response = model_with_tools.invoke(message)
    return {'messages': message + [response], 'current_state': 'use_tool','loop_count':state['loop_count']+1}



def knowledge_agent(state: AgentState):
    message = state['messages']
    model_with_rag = model.bind_tools(rag_tools)
    response = model_with_rag.invoke(message)
    return {'messages': [response], 'current_state': 'search_rag','loop_count':state['loop_count']+1}



def general_agent(state: AgentState):
    messages = state['messages']
    response = model.invoke(messages)
    return {'messages': messages + [response], 'current_state': 'direct','loop_count':state['loop_count']+1}


def tool_execute(state: AgentState):
    message = state['messages']
    tool_output = mysql_tool_node.invoke({'messages': message})
    return {
        'messages': message + tool_output['messages'],
        'current_state': 'use_tool',
        'loop_count':state['loop_count'] + 1
    }

def rag_execute(state: AgentState):
    message = state['messages']
    tool_output = rag_tool_node.invoke({'messages': message})
    return {
        'messages': message + tool_output['messages'],
        'current_state': 'rag_tool',
        'loop_count': state['loop_count'] + 1
    }

def router_agent(state: AgentState):
      """专门的路由节点，不产生回复，只做路由决策"""
      return {
          'messages': state['messages'],
          'current_state': 'routing',
          'loop_count': state['loop_count']
      }

def route_initial(state: AgentState) -> str:
    """初始路由决策"""
    last_message = state['messages'][-1]

    query = last_message.content.lower()
    knowledge_keywords = ["匹配知识库", "知识库", "rag系统", "文档", "资料"]
    data_keywords = ["数据", "分析", "查询", "sql", "图表", "可视化", "绘图"]

    if any(keyword in query for keyword in knowledge_keywords):
        return 'knowledge_agent'
    elif any(keyword in query for keyword in data_keywords):
        return 'data_analysis_agent'

    # 3. 默认通用对话
    return 'general_agent'

def should_use_mysql_tools(state: AgentState) -> str:
      """判断是否需要使用MySQL工具"""
      last_message = state['messages'][-1]
      if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
          return 'mysql_tool'
      return '__end__'

def should_use_rag_tools(state: AgentState) -> str:
      """判断是否需要使用RAG工具"""
      last_message = state['messages'][-1]
      count=state['loop_count']
      if count<=3:
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            return 'rag_tool'
        else:
            return '__end__'
      else:
        return '__end__'

def create_agent_graph():
    workflows = StateGraph(AgentState)

    # 添加三个Agent节点
    workflows.add_node('router', router_agent)
    workflows.add_node('data_analysis_agent', data_analysis_agent)
    workflows.add_node('knowledge_agent', knowledge_agent)
    workflows.add_node('general_agent', general_agent)
    workflows.add_node('mysql_tool', tool_execute)
    workflows.add_node('rag_tool', rag_execute)

    # 从START到路由
    workflows.add_edge(START, 'router')

    # 条件路由
    workflows.add_conditional_edges(
        'router',
        route_initial,
        {
            'knowledge_agent': 'knowledge_agent',
            'general_agent': 'general_agent',
            'data_analysis_agent': 'data_analysis_agent'
        }
    )

    workflows.add_edge('general_agent', END)

    # 工具执行后返回数据分析Agent
    workflows.add_conditional_edges(
        'data_analysis_agent',
        should_use_mysql_tools,
        {
            'mysql_tool': 'mysql_tool',
            '__end__': END
        }
    )
    workflows.add_edge('mysql_tool', 'data_analysis_agent')

    #工具执行后返回rag系统Agent
    workflows.add_conditional_edges(
        'knowledge_agent',
        should_use_rag_tools,
        {
            'rag_tool': 'rag_tool',
            '__end__': END
        }
    )
    workflows.add_edge('rag_tool', 'knowledge_agent')

    return workflows.compile()


class MultiHeadAgent:
    """
    多头Agent协作系统:
    - 数据分析Agent: 处理SQL查询、数据处理、代码执行、可视化
    - 知识查询Agent: 专门处理RAG知识库查询
    - 通用对话Agent: 处理一般性对话
    """

    def __init__(self):
        self.history = []
        self.graph = create_agent_graph()

    def run(self, user_input: str, stream: bool = False) -> str:
        self.history.append(HumanMessage(content=user_input))

        initial_state = {
            'messages': self.history.copy(),
            'current_state': '',
            'loop_count': 0
        }

        try:
            if stream:
                response_content = ""
                for chunk in self.graph.stream(initial_state):
                    if 'messages' in chunk:
                        for message in chunk['messages']:
                            if isinstance(message, AIMessage) and message.content:
                                response_content = message.content
                return response_content
            else:
                result = self.graph.invoke(initial_state)
                response_content = ""

                for message in reversed(result['messages']):
                    if isinstance(message, AIMessage) and message.content:
                        response_content = message.content
                        if message not in self.history:
                            self.history.append(message)
                        break

                return response_content

        except Exception as e:
            error_msg = str(e) if str(e) else f'{type(e).__name__}: 未知错误'
            error = f'请求发生错误：{error_msg}'
            logger.error(error)
            return error

    def add_documents(self, document_paths: str):
        """向知识库添加文档"""
        try:
            if isinstance(document_paths, str):
                if os.path.exists(document_paths):
                    result = knowledge_agent_instance.add_documents(document_paths)
                    success_msg = f"文档添加完成: {result}"
                    self.history.append(AIMessage(content=success_msg))
                    return success_msg
                else:
                    logger.warning(f"文件不存在: {document_paths}")
                    return f"文件不存在: {document_paths}"

        except Exception as e:
            error_msg = f"添加文档时发生错误: {str(e)}"
            logger.error(error_msg)
            return error_msg

    def reset_conversation(self):
        """重置历史对话"""
        self.history = []


def main():
    print('=== 多头Agent协作系统 启动 ===\n')
    print("输入 'quit' 或 'exit' 退出，输入 'reset' 重置对话\n")

    agent = MultiHeadAgent()

    while True:
        try:
            user_input = input('\n用户:').strip().strip('"').strip("'")
            if user_input.lower() in ['quit', 'exit']:
                print('对话结束')
                break
            elif user_input.lower() in ['reset', 'restart']:
                agent.reset_conversation()
                print('对话已重置')
                continue
            elif os.path.isfile(user_input):
                result = agent.add_documents(user_input)
                print(f'Agent: {result}')
                continue

            response = agent.run(user_input, stream=False)
            print(f'Agent: {response}')

        except Exception as e:
            error_msg = str(e) if str(e) else f'{type(e).__name__}: 未知错误'
            print(f'发生错误: {error_msg}')


if __name__ == '__main__':
    main()