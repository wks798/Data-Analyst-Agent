"""
实现Mysql的增删改查，实现数据分析，并具备绘制可视化的能力
包含RAG知识检索功能
"""

from langchain_core.tools import tool
from pydantic import BaseModel, Field
import matplotlib
import json,os,sys
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import pymysql
from io import StringIO
from dotenv import load_dotenv

load_dotenv(override=True)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_manager import DataManager
data_manager = DataManager()

params = {
    'host': os.getenv('MYSQL_HOST'),
    'user': os.getenv('MYSQL_USER'),
    'password': os.getenv('MYSQL_PASSWORD'),
    'port': int(os.getenv('MYSQL_PORT')),
    'charset': 'utf8mb4'
}

class SQLQuerySchema(BaseModel):
        query_sql:str=Field(description='用于执行Mysql的语句的字符串')
        database_name: str = Field(default="", description='指定要操作的数据库名称，如果为空则不指定数据库')
        step:str=Field(description='根据用户的需求,返回以下选项：'
                                          '- delete   :对数据库删除'
                                          '- update   :对数据库更改'
                                          '- read  ：对数据库查询'
                                          )


@tool(args_schema=SQLQuerySchema)
def sql_inter(query_sql:str,database_name:str,step:str):
    """
    本函数适用于对本地mysql数据库进行 '删改查' 的操作
    该函数是使用pymysql连接数据库
    :param query_sql:字符串形式的SQL查询语句，用于对数据库中的库和表进行查询，获得库和表中的信息
    :param database_name:指定要操作的数据库名称，如果为空则不指定数据库
    :param step : 根据用户的需求返回被执行的操作
    :return:query_sql在Mysql中运行结果
    """

    if database_name.strip():
        params['database'] = database_name

    conn = pymysql.connect(**params)

    try:
        with conn.cursor() as cursor:
            if step == 'read':
                cursor.execute(query_sql)
                result=cursor.fetchall()
                return json.dumps(result, ensure_ascii=False)
            elif step in ['delete', 'update']:
                try:
                    extract_rows = cursor.execute(query_sql)
                    conn.commit()
                    return json.dumps({'success': True, "fla": extract_rows, "message": "操作执行成功"},
                                      ensure_ascii=False)
                except Exception as e:
                    conn.rollback()
                    print(f'更改失败{str(e)}')

    except Exception as e:
        print(f'数据库连接失败{str(e)}')

    finally:
        if conn:
            conn.close()


class ExecuteSqlSchema(BaseModel):
    table_name: str = Field(description='要创建的表名')
    file_path: str = Field(description='是文件指定的读取路径')
    database_name: str = Field(default="", description='指定要操作的数据库名称，如果为空则不指定数据库')


@tool(args_schema=ExecuteSqlSchema)
def create_tables(file_path: str,database_name: str,table_name: str):
    """
    创建数据库表并从文件导入数据
    支持CSV和Excel文件，自动推断列类型
    """
    # 验证文件存在性和格式
    if not os.path.exists(file_path):
            return f"文件路径不存在: {file_path}"

    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
    except Exception as e:
        return f"读取文件失败: {str(e)}"

    try:
        if database_name.strip():
            params['database'] = database_name.strip()
        conn = pymysql.connect(**params)
        # 创建执行环境，包含必要的模块和变量
        columns_def = []
        for col in df.columns:
            # 推断列类型
            dtype = df[col].dtype
            if dtype == 'int64':
                sql_type = 'INT'
            elif dtype == 'float64':
                sql_type = 'FLOAT'
            elif dtype == 'bool':
                sql_type = 'BOOLEAN'
            elif dtype == 'datetime64[ns]':
                sql_type = 'DATETIME'
            else:
                max_len = df[col].astype(str).str.len().max()
                sql_type = f'VARCHAR({min(max(max_len * 2, 50), 255)})'
            columns_def.append(f"`{col}` {sql_type}")

        create_sql = f"CREATE TABLE IF NOT EXISTS `{table_name}` ({', '.join(columns_def)})"

        with conn.cursor() as cursor:
            # 创建表
            cursor.execute(create_sql)

            # 插入数据
            columns = ', '.join([f"`{col}`" for col in df.columns])
            placeholders = ', '.join(['%s'] * len(df.columns))
            insert_sql = f"INSERT INTO `{table_name}` ({columns}) VALUES ({placeholders})"

            # 准备数据
            data_to_insert = []
            for _, row in df.iterrows():
                row_data = [None if pd.isna(v) else v for v in row]
                data_to_insert.append(tuple(row_data))

            cursor.executemany(insert_sql, data_to_insert)
            conn.commit()

        return f"成功创建表 {table_name} 并插入 {len(df)} 条记录"

    except Exception as e:
        return f"操作失败: {str(e)}"
    finally:
        if conn:
            conn.close()


class ExtractDataSchema(BaseModel):
    query_sql: str = Field(description='SQL查询语句')
    dataset_name: str = Field(description='数据集的名称，用于后续引用')
    database_name: str = Field(default="", description='数据库名称')


@tool(args_schema=ExtractDataSchema)
def extract_data(query_sql: str, dataset_name: str, database_name: str) -> str:
    """
    从MySQL提取数据并保存到数据管理器中
    提取的数据可被python_inter和fig_inter函数使用
    """
    connection_params = params.copy()
    if database_name.strip():
        connection_params['database'] = database_name

    try:
        conn = pymysql.connect(**connection_params)
        df = pd.read_sql(query_sql, conn)

        # 存储到数据管理器
        data_manager.store_data(dataset_name, df)

        return f"成功提取数据到 '{dataset_name}'，共 {len(df)} 行，{len(df.columns)} 列。列名: {list(df.columns)}"

    except Exception as e:
        return f'数据提取失败: {str(e)}'
    finally:
        if conn:
            conn.close()


class PythonCodeSchema(BaseModel):
    py_code: str = Field(description='Python代码')
    dataset_names: list = Field(default=[], description='要使用的数据集名称列表')


@tool(args_schema=PythonCodeSchema)
def python_inter(py_code: str, dataset_names: list = []) -> str:
    """
    执行Python代码进行数据分析
    可以访问通过extract_data提取的数据集
    """
    # 准备执行环境
    exec_env = {
        'pd': pd,
        'np': __import__('numpy'),
        'data_manager': data_manager,
        '__builtins__': __builtins__
    }

    # 加载请求的数据集
    for name in dataset_names:
        df = data_manager.get_data(name)
        if df is not None:
            exec_env[name] = df
        else:
            return f"数据集 '{name}' 不存在。可用数据集: {data_manager.list_data()}"

    # 添加所有可用数据集的信息
    exec_env['available_datasets'] = data_manager.list_data()

    try:
        old_stdout = sys.stdout
        sys.stdout = StringIO()

        exec(py_code, exec_env)

        output = sys.stdout.getvalue()
        sys.stdout = old_stdout

        # 检查是否有新创建的DataFrame
        result_info = []
        for key, value in exec_env.items():
            if isinstance(value, pd.DataFrame) and key not in ['pd', 'np', 'data_manager',
                                                               '__builtins__'] + dataset_names:
                data_manager.store_data(key, value)
                result_info.append(f"新数据集 '{key}' 已保存 (形状: {value.shape})")

        result = output if output else "代码执行成功"
        if result_info:
            result += "\n" + "\n".join(result_info)

        return result

    except Exception as e:
        return f"代码执行错误: {str(e)}"


class FigCodeSchema(BaseModel):
    py_code: str = Field(description='绘图代码')
    dataset_names: list = Field(default=[], description='要使用的数据集名称列表')
    save_name: str = Field(default='figure', description='保存的图片名称')


@tool(args_schema=FigCodeSchema)
def fig_inter(py_code: str, dataset_names: list = [], save_name: str = 'figure') -> str:
    """
    执行Python绘图代码
    可以访问通过extract_data提取的数据集
    """
    # 设置绘图后端
    current_backend = plt.get_backend()
    matplotlib.use('Agg')

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 准备执行环境
    exec_env = {
        'plt': plt,
        'pd': pd,
        'sns': sns,
        'np': __import__('numpy'),
        'data_manager': data_manager,
        '__builtins__': __builtins__
    }

    # 加载请求的数据集
    for name in dataset_names:
        df = data_manager.get_data(name)
        if df is not None:
            exec_env[name] = df
        else:
            plt.close('all')
            matplotlib.use(current_backend)
            return f"数据集 '{name}' 不存在。可用数据集: {data_manager.list_data()}"

    # 设置保存路径
    base_dir = os.path.join(os.getcwd(), 'outputs', 'figures')
    os.makedirs(base_dir, exist_ok=True)

    try:
        # 执行绘图代码
        exec(py_code, exec_env)

        # 保存当前图形
        fig = plt.gcf()
        if fig and fig.get_axes():
            file_path = os.path.join(base_dir, f'{save_name}.png')
            fig.savefig(file_path, bbox_inches='tight', dpi=100)
            return f"图片已保存: {file_path}"
        else:
            return "未生成有效图形"

    except Exception as e:
        return f"绘图失败: {str(e)}"
    finally:
        plt.close('all')
        matplotlib.use(current_backend)






