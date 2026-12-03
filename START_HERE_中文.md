# Acemap KG-RAG 核心代码导读

这个压缩包用于快速阅读和演示项目核心实现。已排除 API 缓存、临时输出、海报文件和无关材料；包内不包含 API Key。

## 建议阅读顺序

1. `src/rag_search.py`：完整入口，负责自然语言查询规划、图增强检索、DeepSeek 调用和引用审计。
2. `src/final_search.py`：KG-PPR 检索核心，包含多跳 Personalized PageRank、锚点支持、漂移过滤和重排序。
3. `src/build_large_kg.py`：从 Acemap 论文构建并清洗地学概念图谱。
4. `acemap_client.py`：Acemap API 请求、分页和本地缓存封装。
5. `evaluate_retrieval.py`：严格检索评估，包括 P@10、Recall@10、MAP、MRR、NDCG、Bootstrap 和标注一致性。
6. `evaluate_rag.py`：逐论断检查 RAG 忠实度、引用正确性、完整性和来源利用率。
7. `tests/test_final_pipeline.py`：核心算法和边界情况的单元测试。

## 文件结构

```text
项目根目录/
├── src/
│   ├── rag_search.py              # 自然语言问题到可信 RAG 回答
│   ├── final_search.py            # KG-PPR 图增强检索核心
│   ├── build_large_kg.py          # 大型地学知识图谱构建
├── acemap_client.py               # Acemap API 客户端和缓存
├── enhance_search.py              # 图谱加载、概念匹配等共享辅助函数
├── analyze_graph.py               # 图规模、连通分量和中心性分析
├── evaluate_retrieval.py          # 严格检索评估
├── evaluate_rag.py                # RAG 论断与引用评估
├── data/
│   ├── kg_geoscience_large.json   # 3,155 节点、26,607 边的可运行图谱
│   └── kg_geoscience_large_report.json
├── evaluation/
│   ├── ANNOTATION_GUIDE.md        # 0–3 相关性标注规则
│   ├── qrels_llm.json
│   └── qrels_llm.csv
├── tests/
│   └── test_final_pipeline.py
├── requirements.txt
└── environment.yml
```

## 三个最重要的入口

### 1. 只运行 KG-PPR 检索

```powershell
python src/final_search.py "earthquake" --kg data/kg_geoscience_large.json
```

这条命令不需要大模型 API Key。程序会：

1. 在知识图谱中定位查询概念；
2. 运行 Personalized PageRank；
3. 选择得到多个锚点支持的扩展概念；
4. 调用 Acemap 搜索原始词和扩展词；
5. 过滤语义漂移并重新排序结果。

### 2. 查看发送给 RAG 的检索证据

```powershell
python src/rag_search.py "What causes major earthquakes?" --retrieve-only --kg data/kg_geoscience_large.json
```

这条命令执行查询规划和 KG-PPR 检索，但不会调用 DeepSeek。

### 3. 生成带引用的 DeepSeek 回答

先在 PowerShell 当前会话中设置环境变量：

```powershell
$env:DEEPSEEK_API_KEY="your-key"
```

然后运行：

```powershell
python src/rag_search.py "What mechanisms may initiate plate tectonics?" --kg data/kg_geoscience_large.json
```

API Key 只从环境变量读取，不会写入代码、图谱或输出文件。

## 核心算法在哪里

### Personalized PageRank

在 `src/final_search.py` 的 `personalized_pagerank()` 中。算法从查询相关节点分配个性化初始概率，并沿加权概念边传播相关性。

### 多锚点支持

在 `src/final_search.py` 的 `anchor_support()` 中。候选概念需要获得多个查询锚点支持，以减少偶然关联。

### 查询规划

在 `src/rag_search.py` 的 `plan_query()` 中。它把完整自然语言问题映射到图谱中的核心概念，并提供确定性的关键词回退。

### 引用审计

在 `src/rag_search.py` 的 `audit_citations()` 中。它提取回答中的 `[1]`、`[2]` 等编号，并检查编号是否在检索来源范围内。

### 图谱清洗

在 `src/build_large_kg.py` 中，主要规则包括：

- 概念置信度至少为 0.15；
- 节点至少出现在两篇论文中；
- 边至少共现两次；
- NPMI 不小于 0；
- 每个节点最多保留 100 个邻居。

## 安装与测试

项目仅依赖 `requests`，不需要 GPU 或本地大模型：

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 数据与安全说明

- `data/kg_geoscience_large.json` 是已清洗的知识图谱，可直接用于检索。
- `evaluation/qrels_llm.*` 是检索相关性评估标签，属于两轮 DeepSeek 辅助标注，不是地学专家人工标注。
- 压缩包不包含 `cache/`，第一次查询未缓存词时需要访问 Acemap API。
- 压缩包不包含任何 API Key、Bearer Token 或本机环境变量值。
