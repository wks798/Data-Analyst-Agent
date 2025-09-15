from typing import Dict
import pandas as pd
class DataManager:
    """管理提取的数据，避免全局变量"""
    _instance = None
    _data_store: Dict[str, pd.DataFrame] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DataManager, cls).__new__(cls)
        return cls._instance

    def store_data(self, name: str, data: pd.DataFrame):
        """存储数据框"""
        self._data_store[name] = data

    def get_data(self, name: str) -> pd.DataFrame:
        """获取数据框"""
        return self._data_store.get(name)

    def list_data(self) -> list:
        """列出所有可用的数据集"""
        return list(self._data_store.keys())

    def clear_data(self, name: str = None):
        """清除指定或所有数据"""
        if name:
            self._data_store.pop(name, None)
        else:
            self._data_store.clear()




