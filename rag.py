import numpy as np

from PyPDF2 import PdfReader
import os, re, json, glob, pickle, jieba
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

import faiss
from rank_bm25 import BM25Okapi


from langchain_community.embeddings import DashScopeEmbeddings
from dotenv import load_dotenv



load_dotenv(override=True)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")

#判断是不是中文
def is_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text))

def tokenize(doc:str)->List[str]:
    #如果是中文，进行jieba分词，如果报错直接将正片以列表的形式返回
    #不是中文，则按照正则表达式返回
    if is_cjk(doc):
        try:
            return [w.strip() for  w in jieba.cut(doc) if w.strip()]
        except Exception :
            return list(doc)

    return re.findall(r'[A-Za-z0-9_]+',doc.lower())


def read_text_file(path:str):
    if not os.path.exists(path):
        print(f'文件{path}不存在')
        return ''
    all_text = ''
    try:
        if path.endswith(('.txt','.md')):
            with open(path,'r',encoding='utf-8') as f:
                all_text += f.read()
        elif path.endswith('.pdf'):
            pdf_reader = PdfReader(path)
            for page in pdf_reader.pages:
                all_text += page.extract_text()
    finally:
        return all_text

def split_text(text:str,max_chars:int=600,overlap:int =150)->List[str]:

    sentences = re.split(r"(?<=[。！？.!?])\s+|[\n\r]+",text)
    chunk,buf=[],''
    for s in sentences:
        if not s:
            continue
        if len(s)+len(buf)<max_chars:
            buf=(buf+" "+s).strip()
            continue
        else:
            if buf:
                chunk.append(buf)
                buf = ""
            while len(s)>max_chars:
                chunk.append(s[:max_chars])
                s=s[max_chars-overlap:]
                buf = s
    if buf:
        chunk.append(buf)

    return chunk

def normalize(mat:np.ndarray)->np.ndarray:
    n=np.linalg.norm(mat,axis=1,keepdims=True)
    n = np.where(n == 0, 1e-8, n)  # 避免除零错误
    return mat/n

class Embedding:
    def __init__(self,model_name:str='text-embedding-v3'):
        self.embedding_model = DashScopeEmbeddings(
            model=model_name,
            dashscope_api_key=os.environ['DASHSCOPE_API_KEY']
        )
        self.dim = None  # 动态获取维度

    def encode(self,text:List[str])->np.ndarray:
        vec=self.embedding_model.embed_documents(text)
        result = np.asarray(vec,dtype=np.float32)
        # 动态设置维度
        if self.dim is None and result.size > 0:
            self.dim = result.shape[1]
        return result

    def encode_single(self,text:str)->np.ndarray:
        vec=self.embedding_model.embed_query(text)
        return np.asarray(vec,dtype=np.float32)


class DenseIndex:
    def __init__(self,dim:int):
        self.dim = dim
        self.backend = None
        self.index = None

    def build(self,embeddings:np.ndarray):
        try:
            if embeddings is None or embeddings.size == 0:
                raise ValueError('failed to build index: empty embeddings')
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(embeddings.astype('float32'))

        except Exception as e:
            error_msg=f'failed to build index: {str(e)}'
            print(error_msg)
            raise Exception(error_msg)

    def search(self,query_vecs:np.ndarray,top_k:int)->Tuple[np.ndarray,np.ndarray]:
        try:
            if self.index is None:
                print('向量匹配失败: 索引未初始化')
                return np.array([[]]), np.array([[]])
            
            similarity,index = self.index.search(query_vecs.astype('float32'),top_k)
            return similarity,index
        except Exception as e:
            print(f'向量匹配失败{str(e)}')
            return np.array([[]]), np.array([[]])

class BM25Index:
    def __init__(self,docs:List[str]):
        self.docs = docs
        self.tokenized = [tokenize(d) for d in docs]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self,query:str,top_k:int)->Tuple[List[int],List[float]]:
        tokens=tokenize(query)
        scores=self.bm25.get_scores(tokens)
        idx=np.argsort(scores)[::-1][:top_k]

        return idx.tolist(),[float(scores[i]) for i in idx]


@dataclass
class DocChunk:
    doc_id: str
    chunk_id: int
    text: str
    meta:Dict[str,Any]


class RAG:
    def __init__(self,workdir:str='./workdir',embeddings_model:str='text-embedding-v3'):
        self.workdir=workdir
        os.makedirs(self.workdir,exist_ok=True)
        self.embedder=Embedding(model_name=embeddings_model)
        self.index=None
        self.bm25=None
        self.chunks:List[DocChunk]=[]

    def get_file_chunks(self, doc_source: str, max_chars: int, overlap: int):
        """获取文档文件路径列表"""
        chunks = []
        
        if os.path.isdir(doc_source):
            # 处理目录
            file_paths=sorted([p for p in glob.glob(os.path.join(doc_source, "**", "*"), recursive=True)
                          if os.path.isfile(p) and p.lower().endswith(('.txt', '.md', '.pdf'))])
        elif os.path.isfile(doc_source) and doc_source.lower().endswith(('.txt', '.md', '.pdf')):
            # 处理单个文件
            file_paths = [doc_source]
        else:
            print(f"错误：无效的文档源 '{doc_source}' - 必须是文件夹路径或支持的文件(.txt, .md, .pdf)")
            return chunks
            
        for p in file_paths:
            raw = read_text_file(p)
            if not raw or not raw.strip():
                print(f"跳过空文件：{p}")
                continue

            parts = split_text(raw, max_chars=max_chars, overlap=overlap)
            for i, ch in enumerate(parts):
                if ch.strip():
                    meta = {'source': os.path.abspath(p)}
                    chunks.append(DocChunk(doc_id=os.path.basename(p), chunk_id=i, text=ch, meta=meta))
        return chunks

    def build_indices(self, chunks: List[DocChunk]):
        """构建向量索引和BM25索引
        
        Args:
            chunks: 文档片段列表
        """
        if not chunks:
            raise Exception('文档片段列表为空')

        try:
            print(f"正在为 {len(chunks)} 个文档片段生成向量...")
            texts = [c.text for c in chunks]

            # 检查文本内容
            valid_texts = [t for t in texts if t and t.strip()]
            if not valid_texts:
                raise Exception("没有有效的文本内容")

            print(f"有效文本数量: {len(valid_texts)}")
            embeds = self.embedder.encode(valid_texts)

            if embeds is None:
                raise Exception("向量编码返回None")

            print(f"生成向量形状: {embeds.shape}")
            print(f"实际向量维度: {self.embedder.dim}")

            # 构建向量索引 - 使用实际维度
            self.index = DenseIndex(self.embedder.dim)
            self.index.build(embeds)

            # 构建BM25索引
            self.bm25 = BM25Index(valid_texts)

            print("索引构建完成")

        except Exception as e:
            error_msg = f"构建索引时出错: {type(e).__name__}: {str(e)}"
            print(error_msg)
            raise Exception(error_msg)

    def save_index(self):
        """保存索引到磁盘"""
        try:
            # 保存chunks
            with open(os.path.join(self.workdir, 'chunks.pkl'), 'wb') as f:
                pickle.dump(self.chunks, f)

            # 保存FAISS索引
            if self.index and self.index.index:
                faiss.write_index(self.index.index, os.path.join(self.workdir, 'faiss.index'))
                with open(os.path.join(self.workdir, 'backend.txt'), 'w') as f:
                    f.write('faiss')
        except Exception as e:
            print(f'保存索引失败：{str(e)}')

    def build(self, doc_source: str, max_chars: int, overlap: int):
        """构建RAG索引
        
        Args:
            doc_source: 文档目录路径或单个文件路径
            max_chars: 每个片段的最大字符数
            overlap: 片段之间的重叠字符数
        """
        try:
            all_chunks = self.get_file_chunks(doc_source, max_chars, overlap)
            if not all_chunks:
                return Exception("错误：没有有效的文档片段可以索引")

            self.chunks = all_chunks
            self.build_indices(all_chunks)
            self.save_index()

            return f'索引构建完成,共{len(self.chunks)}个文档片段'

        except Exception as e:
            error_msg = f"构建索引失败: {str(e)}"
            print(error_msg)
            raise Exception(error_msg)
    def add_documents(self, doc_source: str, max_chars: int=600 , overlap: int=150 ):
        """增量添加新文档到现有索引

        Args:
            doc_source: 文档目录路径或单个文件路径
            max_chars: 每个片段的最大字符数
            overlap: 片段之间的重叠字符数
        """
        try:
            if not self.chunks or not self.index:
                print("警告：当前无索引，将执行完整构建")
                result=self.build(doc_source, max_chars, overlap)
                return result

            # 处理新文档
            new_chunks = self.get_file_chunks(doc_source,max_chars, overlap)
            if not new_chunks:
                return f"没有找到有效的新文档片段"

            # 为新文档生成embeddings
            new_texts = [c.text for c in new_chunks]
            new_embeds = self.embedder.encode(new_texts)

            # 更新chunks列表
            self.chunks.extend(new_chunks)

            # 更新向量索引
            if self.index is None:
                raise Exception('向量索引未初始化')
            self.index.index.add(new_embeds.astype('float32'))

            # 重建BM25索引(因为BM25需要所有文档统计信息)
            all_texts = [c.text for c in self.chunks]
            self.bm25 = BM25Index(all_texts)

            # 保存更新后的索引
            self.save_index()

            return f"成功添加 {len(new_chunks)} 个文档片段，总计 {len(self.chunks)} 个片段"

        except Exception as e:
            error_msg = f"添加文档失败: {str(e)}"
            print(error_msg)
            return error_msg

    def load_index(self):
        with open(os.path.join(self.workdir,'chunks.pkl'),'rb') as f:
            self.chunks = pickle.load(f)
        backend=open(os.path.join(self.workdir,'backend.txt'),'r').read().strip()
        if backend == 'faiss':
            fa=faiss.read_index(os.path.join(self.workdir,'faiss.index'))
            self.index=DenseIndex(self.embedder.dim)
            self.index.backend='faiss'
            self.index.index=fa

        else:
            print('未找到词向量库')

        text=[c.text for c in self.chunks]
        self.bm25=BM25Index(text)


    def retrieve(self,query:str,top_k:int=8,fuse_alpha:float=0.6)->List[Tuple[DocChunk,float]]:
        if not self.chunks:
            print("错误：没有可搜索的文档片段")
            return []
        
        if not self.index or not self.bm25:
            print("错误：索引未初始化")
            return []
            
        qv=self.embedder.encode([query])
        D,I=self.index.search(qv,top_k=5)
        if D is None or I is None or len(D[0]) == 0 or len(I[0]) == 0:
            print("向量搜索返回空结果")
            return []
        dense_scores=D[0]
        dense_idx=I[0]

        bm_idx,bm_scores=self.bm25.search(query,top_k=5)

        def norm(x):
            x=np.asarray(x,dtype='float32')
            if x.size == 0:
                return x
            lo,hi=float(np.min(x)),float(np.max(x))

            if hi-lo<1e-9:
                return np.ones_like(x)
            return (x-lo)/(hi-lo + 1e-8)  # 避免除零错误

        dense_map={int(idx):float(s) for idx,s in zip(dense_idx,norm(dense_scores))}
        bm_map={int(idx):float(s) for idx ,s in zip(bm_idx,norm(bm_scores))}

        all_idx=set(list(dense_map.keys())+list(bm_map.keys()))
        fused=[]
        for idx in all_idx:
            s=fuse_alpha*dense_map.get(idx,0.0)+(1-fuse_alpha)*bm_map.get(idx,0.0)
            fused.append((idx,s))
        fused.sort(key=lambda x:x[1],reverse=True)
        fused=fused[:max(top_k,10)]
        
        return [(self.chunks[idx], score) for idx, score in fused]









