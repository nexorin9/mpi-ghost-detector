# MPI幽灵患者检测器

> 使用模糊匹配算法对医院主索引（MPI）进行聚类去重，自动识别幽灵患者与重复ID问题

## 项目简介

**MPI幽灵患者检测器**是一款面向医院信息科和医保办的数据质量工具，通过LSH（局部敏感哈希）聚类算法与规则引擎的结合，自动识别医院主索引（MPI）中的：

- **幽灵合并**：同一患者被分配多个ID（数据割裂）
- **幽灵拆分**：多个患者使用同一ID（重复计费风险）
- **数据质量问题**：字段缺失、格式错误等

核心功能包括：MPI数据加载、特征工程与n-gram向量化、LSH局部敏感哈希聚类、硬规则过滤、合并/拆分建议生成、HTML报告导出。

## 核心特性

- **LSH聚类引擎**：使用MinHashLSH实现高效的相似记录聚类
- **多特征融合**：姓名拼音n-gram、性别、生日、地址、电话、身份证等特征
- **硬规则过滤**：性别冲突、生日矛盾、身份证校验、行政区划排除
- **置信度分级**：高置信自动建议、中置信人工复核、低置信排除
- **交互式CLI**：导入 → 检测 → 查看 → 确认 → 报告完整流程
- **HTML可视化报告**：直观展示幽灵患者分布与处理建议

## 技术栈

- **Python**：数据处理、LSH聚类、规则引擎、报告生成
- **TypeScript/Node.js**：CLI交互界面
- **Jinja2**：HTML报告模板
- **datasketch**：MinHash LSH实现

## 快速开始（5步上手）

### 第一步：安装依赖

```bash
# Python依赖
pip install -r requirements.txt

# TypeScript CLI依赖
cd cli && npm install && cd ..
```

### 第二步：导入MPI数据

```bash
cd cli && npm run cli -- import --file ../data/sample_mpi.csv
```

导入完成后，系统会显示**数据质量报告**，包括：
- 总记录数、有效/无效记录数
- 各字段完整率（姓名、性别、生日、地址、电话、身份证）
- 整体数据完整率评分

### 第三步：执行幽灵检测

```bash
cd cli && npm run cli -- detect --threshold 0.8
```

检测过程包括：
1. 加载数据 → 2. 提取特征 → 3. LSH聚类 → 4. 规则过滤 → 5. 生成建议

完成后显示**检测统计报告**：
- 总记录数、聚类数、非单例聚类数
- 候选相似对数
- 各置信度级别统计（高/中/低）

### 第四步：查看并确认处理建议

```bash
# 查看所有检测结果
npm run cli -- results

# 按类型过滤：合并建议 / 拆分建议 / 人工复核
npm run cli -- results --type merge
npm run cli -- results --type split
npm run cli -- results --type review

# 按最低置信度过滤
npm run cli -- results --type review --min-confidence 0.8

# 导出结果到CSV
npm run cli -- results --export ./detection_results.csv

# 预览合并/拆分操作（不实际修改）
npm run cli -- confirm --id P001,P061 --action merge --dry-run

# 执行合并操作
npm run cli -- confirm --id P001,P061 --action merge

# 执行拆分操作
npm run cli -- confirm --id P081,P001 --action split
```

### 第五步：生成HTML可视化报告

```bash
cd cli && npm run cli -- report --output ../outputs/ghost_report.html
```

报告包含：
- 数据概览与完整率统计
- 聚类规模分布直方图
- 幽灵患者详情清单
- 规则命中统计
- 预期处理效果

## CLI命令详解

### import - 导入MPI数据

将CSV、Excel或数据库中的MPI数据导入系统进行分析。

```bash
# 基本用法
npm run cli -- import --file <数据文件路径>

# 示例
npm run cli -- import --file ../data/sample_mpi.csv
npm run cli -- import --file ../data/mpi_2024.xlsx

# 支持的文件格式
#   - CSV文件 (.csv)
#   - Excel文件 (.xlsx, .xls)
#   - SQLite数据库 (.db, .sqlite)
```

**输出说明**：
- 导入进度显示
- 数据质量报告：总记录数、有效/无效记录数
- 各字段完整率：姓名、性别、生日、地址、电话、身份证
- 整体完整率评分

---

### detect - 执行幽灵检测

对已导入的MPI数据进行LSH聚类分析和规则过滤。

```bash
# 基本用法
npm run cli -- detect

# 指定LSH相似度阈值（0.5-1.0，默认0.75）
npm run cli -- detect --threshold 0.8

# 指定结果输出文件
npm run cli -- detect --output ../data/my_detection_results.json
```

**阈值选择建议**：
| 阈值 | 适用场景 | 特点 |
|------|----------|------|
| 0.5-0.6 | 数据质量较差 | 检出率高，可能有更多误报 |
| 0.7-0.8 | 一般场景（推荐） | 平衡检出率与精确度 |
| 0.85-0.95 | 数据质量较好 | 精确度高，可能漏检 |

**检测流程**：
1. 加载MPI数据
2. 提取姓名拼音n-gram特征
3. 执行MinHash LSH聚类
4. 应用硬规则过滤（性别冲突、生日矛盾等）
5. 生成分类建议（合并/拆分/人工复核）

---

### results - 查看检测结果

查看幽灵检测结果，支持按类型和置信度过滤。

```bash
# 基本用法：查看所有结果
npm run cli -- results

# 按类型过滤
npm run cli -- results --type merge      # 合并建议
npm run cli -- results --type split      # 拆分建议
npm run cli -- results --type review     # 需人工复核
npm run cli -- results --type excluded   # 已排除的记录对

# 按最低置信度过滤
npm run cli -- results --type review --min-confidence 0.8

# 导出为CSV文件（支持Excel中文显示）
npm run cli -- results --export ../outputs/results.csv
```

**结果字段说明**：
| 字段 | 说明 |
|------|------|
| ID1 / ID2 | 两条记录的ID |
| MinHash相似度 | 基于姓名n-gram的MinHash相似度 |
| 特征相似度 | 综合特征（姓名+生日+性别+地址+电话+身份证）相似度 |
| 最终相似度 | MinHash相似度×0.3 + 特征相似度×0.7 |
| 类型 | 建议类型（merge/split/review/excluded） |
| 置信度 | 综合置信度评分（0-1） |
| 命中规则 | 触发的硬规则（如有） |

**置信度分级**：
| 级别 | 阈值 | 建议操作 |
|------|------|----------|
| 高置信 | ≥0.95 | 自动建议合并/拆分 |
| 中置信 | 0.7-0.95 | 需要人工复核后确认 |
| 低置信 | <0.7 | 直接排除 |

---

### confirm - 确认合并/拆分操作

确认并执行合并或拆分操作，支持预览模式。

```bash
# 预览操作（不实际修改数据）
npm run cli -- confirm --id <ID1>,<ID2> --action <merge|split> --dry-run

# 执行操作
npm run cli -- confirm --id <ID1>,<ID2> --action <merge|split>

# 指定原始数据文件
npm run cli -- confirm --id P001,P061 --action merge --file ../data/sample_mpi.csv
```

**操作类型**：
| 操作 | 说明 | 适用场景 |
|------|------|----------|
| `merge` | 合并两个ID为同一患者 | 幽灵合并（同一患者多ID） |
| `split` | 将一个ID拆分为不同患者 | 幽灵拆分（多患者同ID） |

**示例**：
```bash
# 预览合并
npm run cli -- confirm --id P001,P061 --action merge --dry-run

# 执行合并
npm run cli -- confirm --id P001,P061 --action merge

# 执行拆分
npm run cli -- confirm --id P081,P001 --action split
```

**注意**：
- 合并/拆分操作会生成操作日志（`data/logs/operations_YYYY-MM-DD.json`）
- 建议在 `--dry-run` 模式下先确认操作效果
- 已执行的操作无法自动撤销，请谨慎操作

---

### report - 生成HTML可视化报告

生成包含统计图表和分析建议的HTML报告。

```bash
# 基本用法（使用默认输出路径）
npm run cli -- report

# 指定输出文件
npm run cli -- report --output ../outputs/my_report.html

# 生成后自动打开浏览器预览
npm run cli -- report --open
```

**报告内容**：
1. **数据概览**：总记录数、有效/无效记录数、整体完整率
2. **字段完整率**：各字段完整率进度条
3. **聚类分析**：聚类规模分布直方图
4. **幽灵记录清单**：可折叠的记录对详情
5. **规则命中统计**：各硬规则过滤数量
6. **预期效果**：执行建议后的预估改善情况

---

### export - 导出检测结果

将检测结果导出为Excel或CSV格式。

```bash
# 导出为Excel（多Sheet）
npm run cli -- export --results ../data/detection_results.json --output ../outputs/results.xlsx

# 导出为CSV
npm run cli -- export --results ../data/detection_results.json --output ../outputs/results.csv --format csv
```

**Excel导出结构**：
| Sheet名称 | 内容 |
|-----------|------|
| 合并建议 | 建议合并的记录对列表 |
| 拆分建议 | 建议拆分的记录对列表 |
| 人工复核 | 需要人工复核的记录对 |
| 统计摘要 | 检测统计汇总 |
| 规则统计 | 各规则命中情况 |

---

### backup - 备份MPI数据状态

将当前MPI数据状态备份为JSON文件。

```bash
# 基本用法
npm run cli -- backup --data ../data/sample_mpi.csv --output ../outputs/mpi_backup.json

# 包含检测结果
npm run cli -- backup --data ../data/sample_mpi.csv --results ../data/detection_results.json --output ../outputs/backup_with_results.json
```

## 配置说明

核心配置在 `src/config.py` 中，通过环境变量或代码修改进行定制。

### LSH聚类配置（LSHConfig）

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `NUM_PERMUTATIONS` | 128 | MinHash置换次数，越高越精确但越慢 |
| `MIN_HASH_THRESHOLD` | 0.7 | MinHash相似度阈值 |
| `LSH_THRESHOLD` | 0.75 | LSH索引阈值，低于此值不建立索引 |
| `BATCH_SIZE` | 10000 | 批次处理大小 |
| `NAME_NGRAM_SIZE` | 2 | 姓名n-gram长度 |
| `NAME_WEIGHT` | 0.4 | 姓名特征权重 |
| `BIRTHDAY_WEIGHT` | 0.25 | 生日特征权重 |
| `GENDER_WEIGHT` | 0.1 | 性别特征权重 |
| `ADDRESS_WEIGHT` | 0.15 | 地址特征权重 |
| `PHONE_WEIGHT` | 0.05 | 电话特征权重 |
| `ID_CARD_WEIGHT` | 0.05 | 身份证特征权重 |

### 硬规则配置（RulesConfig）

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `BIRTHDAY_MAX_DIFF_DAYS` | 365 | 生日矛盾阈值（天） |
| `PROVINCE_MUST_MATCH` | True | 是否启用省份必须匹配规则 |
| `GENDER_CONFLICT_ENABLED` | True | 是否启用性别冲突检测 |
| `ID_CARD_CHECK_ENABLED` | True | 是否启用身份证校验位验证 |
| `ID_CARD_FORMAT_ENABLED` | True | 是否启用身份证格式校验 |

### 置信度分级配置（ConfidenceConfig）

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `HIGH_CONFIDENCE_THRESHOLD` | 0.95 | 高置信度阈值（自动合并/拆分） |
| `MEDIUM_CONFIDENCE_THRESHOLD` | 0.7 | 中置信度阈值（需人工复核） |
| `LOW_CONFIDENCE_THRESHOLD` | 0.5 | 低置信度阈值（直接排除） |

### LLM辅助配置（LLMConfig）

配置API密钥可通过创建 `.env` 文件（参考 `.env.example`）：

```bash
# OpenAI配置
OPENAI_API_KEY=sk-your-api-key
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini

# 阿里云DashScope配置
DASHSCOPE_API_KEY=sk-your-api-key
DASHSCOPE_API_BASE=https://dashscope.aliyuncs.com/api/v1
DASHSCOPE_MODEL=qwen-plus
```

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `LLM_SIMILARITY_MIN` | 0.5 | 低于此值不调用LLM |
| `LLM_SIMILARITY_MAX` | 0.7 | 高于此值不需要LLM |

### 数据脱敏配置（DataConfig.MASKING_CONFIG）

| 字段 | 规则 | 示例 |
|------|------|------|
| 姓名 | 显示姓氏，隐藏名字最后一个字 | 张三 → 张* |
| 电话 | 显示最后4位 | 13800138000 → *******8000 |
| 身份证 | 显示前6后4 | 110105197505151234 → 110105********5234 |
| 地址 | 显示前6个字符 | 北京市朝阳区... → 北京市朝阳... |

## 架构设计

```
mpi-ghost-detector/
├── src/                    # Python核心模块
│   ├── loader.py          # 数据加载模块
│   ├── features.py        # 特征工程模块
│   ├── lsh_engine.py      # LSH聚类引擎
│   ├── rules.py           # 硬规则过滤
│   ├── resolver.py        # 合并/拆分建议生成
│   ├── reporter.py        # HTML报告生成
│   ├── llm_helper.py      # LLM辅助判断（可选）
│   ├── exporter.py        # 数据导出
│   ├── config.py          # 配置
│   └── utils.py           # 工具函数
├── cli/                    # TypeScript CLI
│   └── src/
│       └── index.ts       # CLI入口
├── templates/              # Jinja2模板
│   └── report.html
├── data/                   # 数据目录
│   └── sample_mpi.csv     # 示例数据
└── requirements.txt        # Python依赖
```

## 数据格式

导入的MPI数据需包含以下字段：

| 字段 | 说明 | 必填 |
|------|------|------|
| patient_id | 患者ID | 是 |
| name | 姓名 | 是 |
| gender | 性别（M/F） | 是 |
| birthday | 出生日期（YYYY-MM-DD） | 是 |
| id_card | 身份证号 | 否 |
| phone | 电话 | 否 |
| address | 地址 | 否 |

## 适用场景

- **医院信息科**：MPI数据质量治理、消除重复记录
- **医保办**：识别重复计费风险、核实患者身份
- **质控部门**：数据完整性检查、溯源分析
- **等级评审**：评审数据准备、自查整改

## 常见问题（FAQ）

### 数据处理相关

**Q: 导入数据量有限制吗？**
A: 当前版本推荐数据量在10万条以内。LSH聚类支持批次处理（默认每批10000条），如需处理更大数据量，可调整 `BATCH_SIZE` 配置。

**Q: 支持哪些数据源？**
A: 当前支持：
- CSV文件（.csv）
- Excel文件（.xlsx, .xls）
- SQLite数据库（.db, .sqlite）

如需支持其他数据源，可在 `src/loader.py` 中扩展 `MPILoader` 类。

**Q: 导入时显示"无效记录"是什么原因？**
A: 有效记录需满足：姓名、性别、生日三个必填字段完整。缺失任一字段的记录会被标记为无效，但不影响分析。

**Q: 如何处理字段名不标准的数据？**
A: 系统支持多别名映射。例如"姓名"字段可以是：姓名、name、patient_name、xm。详见 `DataConfig.FIELD_MAPPINGS`。

---

### 检测算法相关

**Q: LSH阈值如何选择？**
A: 阈值越低，检出率越高但误报越多；阈值越高，精确度越高但可能漏检。建议：
- 数据质量较差：0.5-0.6
- 一般场景：0.7-0.8（推荐）
- 数据质量较好：0.85-0.95

**Q: 什么是"幽灵合并"和"幽灵拆分"？**
A:
- **幽灵合并**：同一患者被分配了多个ID（如患者张三国2020年在A医院建档，2024年在B医院又建档），导致数据割裂
- **幽灵拆分**：多个患者使用同一ID（如工作人员录入错误，将不同患者的就诊记录关联到同一ID），导致重复计费风险

**Q: 硬规则是如何工作的？**
A: 硬规则是确定性的过滤器：
- 性别冲突：同一患者不可能同时是男又是女
- 生日矛盾：同一患者两条记录生日相差超过365天
- 省份冲突：身份证省份与地址省份不一致

**Q: MinHash相似度和特征相似度有什么区别？**
A:
- MinHash相似度：基于姓名拼音n-gram的Jaccard相似度，计算快速但精度较低
- 特征相似度：综合姓名、生日、性别、地址、电话、身份证的加权相似度
- 最终相似度 = MinHash相似度 × 0.3 + 特征相似度 × 0.7

---

### LLM辅助相关

**Q: LLM辅助判断如何使用？**
A:
1. 在项目根目录创建 `.env` 文件（参考 `.env.example`）
2. 配置 `OPENAI_API_KEY` 或 `DASHSCOPE_API_KEY`
3. LLM会在相似度处于0.5-0.7区间时自动调用

**Q: 没有API密钥还能使用吗？**
A: 可以。LLM是可选功能，没有API密钥时系统会跳过LLM辅助判断，仅依赖规则和相似度进行判断。

---

### 操作相关

**Q: 合并/拆分操作可以撤销吗？**
A: 当前版本不支持自动撤销。操作日志会保存到 `data/logs/operations_YYYY-MM-DD.json`，可手动恢复。建议先使用 `--dry-run` 预览。

**Q: HTML报告如何分享给其他人？**
A: HTML报告是独立文件，不依赖外部服务。可以直接发送文件或部署到内网服务器。

**Q: 导出Excel时中文字符显示乱码怎么办？**
A: 系统已使用UTF-8-BOM编码确保Excel正确显示中文。如仍有问题，可使用WPS打开或手动设置编码。

---

### 技术相关

**Q: 为什么使用TypeScript+Python混合架构？**
A: Python适合数据处理和机器学习（pandas、datasketch），TypeScript/Node.js适合构建交互式CLI界面。两者结合兼顾开发效率和运行性能。

**Q: 如何调试检测过程？**
A:
1. 使用 `--verbose` 参数查看详细日志
2. 查看 `data/detection_results.json` 了解完整检测结果
3. 查看 `data/logs/` 目录下的操作日志

**Q: 如何自定义新的硬规则？**
A: 在 `src/rules.py` 中添加新的规则类，继承 `Rule` 基类并实现 `apply()` 方法。然后在 `RuleChain` 中注册新规则。

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
