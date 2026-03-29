# MPI Ghost Patient Detector

> Uses fuzzy matching algorithms to cluster and deduplicate the Hospital Master Patient Index (MPI), automatically identifying ghost patients and duplicate ID issues

## Project Overview

**MPI Ghost Patient Detector** is a data quality tool for hospital IT departments and medical insurance offices. By combining LSH (Locality-Sensitive Hashing) clustering algorithms with a rule engine, it automatically identifies the following issues in the Hospital Master Patient Index (MPI):

- **Ghost Merge**: One patient assigned multiple IDs (data fragmentation)
- **Ghost Split**: Multiple patients using the same ID (duplicate billing risk)
- **Data Quality Issues**: Missing fields, format errors, etc.

Core features include: MPI data loading, feature engineering with n-gram vectorization, LSH locality-sensitive hashing clustering, hard rule filtering, merge/split suggestion generation, and HTML report export.

## Core Features

- **LSH Clustering Engine**: Efficient similar record clustering using MinHashLSH
- **Multi-Feature Fusion**: Pinyin n-gram of name, gender, birthday, address, phone, ID card and other features
- **Hard Rule Filtering**: Gender conflicts, birthday contradictions, ID card checksum validation, administrative region exclusion
- **Confidence Level Classification**: High confidence auto-suggestions, medium confidence manual review, low confidence exclusion
- **Interactive CLI**: Complete workflow from Import → Detect → View → Confirm → Report
- **HTML Visual Report**: Intuitive display of ghost patient distribution and handling suggestions

## Tech Stack

- **Python**: Data processing, LSH clustering, rule engine, report generation
- **TypeScript/Node.js**: CLI interactive interface
- **Jinja2**: HTML report templates
- **datasketch**: MinHash LSH implementation

## Quick Start (5 Steps)

### Step 1: Install Dependencies

```bash
# Python dependencies
pip install -r requirements.txt

# TypeScript CLI dependencies
cd cli && npm install && cd ..
```

### Step 2: Import MPI Data

```bash
cd cli && npm run cli -- import --file ../data/sample_mpi.csv
```

After import, the system will display a **data quality report** including:
- Total records, valid/invalid record counts
- Field completeness rates (name, gender, birthday, address, phone, ID card)
- Overall data completeness score

### Step 3: Execute Ghost Detection

```bash
cd cli && npm run cli -- detect --threshold 0.8
```

The detection process includes:
1. Load data → 2. Extract features → 3. LSH clustering → 4. Rule filtering → 5. Generate suggestions

After completion, the **detection statistics report** is displayed:
- Total records, number of clusters, non-singleton cluster count
- Candidate similar pairs
- Statistics by confidence level (high/medium/low)

### Step 4: View and Confirm Handling Suggestions

```bash
# View all detection results
npm run cli -- results

# Filter by type: merge suggestions / split suggestions / manual review
npm run cli -- results --type merge
npm run cli -- results --type split
npm run cli -- results --type review

# Filter by minimum confidence
npm run cli -- results --type review --min-confidence 0.8

# Export results to CSV
npm run cli -- results --export ./detection_results.csv

# Preview merge/split operations (without actual modification)
npm run cli -- confirm --id P001,P061 --action merge --dry-run

# Execute merge operation
npm run cli -- confirm --id P001,P061 --action merge

# Execute split operation
npm run cli -- confirm --id P081,P001 --action split
```

### Step 5: Generate HTML Visual Report

```bash
cd cli && npm run cli -- report --output ../outputs/ghost_report.html
```

The report includes:
- Data overview and completeness statistics
- Cluster size distribution histogram
- Ghost patient detail list
- Rule hit statistics
- Expected processing effects

## CLI Command Reference

### import - Import MPI Data

Import MPI data from CSV, Excel, or database into the system for analysis.

```bash
# Basic usage
npm run cli -- import --file <data file path>

# Examples
npm run cli -- import --file ../data/sample_mpi.csv
npm run cli -- import --file ../data/mpi_2024.xlsx

# Supported file formats
#   - CSV files (.csv)
#   - Excel files (.xlsx, .xls)
#   - SQLite database (.db, .sqlite)
```

**Output Description**:
- Import progress display
- Data quality report: total records, valid/invalid record counts
- Field completeness rates: name, gender, birthday, address, phone, ID card
- Overall completeness score

---

### detect - Execute Ghost Detection

Perform LSH clustering analysis and rule filtering on imported MPI data.

```bash
# Basic usage
npm run cli -- detect

# Specify LSH similarity threshold (0.5-1.0, default 0.75)
npm run cli -- detect --threshold 0.8

# Specify results output file
npm run cli -- detect --output ../data/my_detection_results.json
```

**Threshold Selection Guide**:
| Threshold | Use Case | Characteristics |
|-----------|----------|------------------|
| 0.5-0.6 | Poor data quality | High detection rate, may have more false positives |
| 0.7-0.8 | General scenarios (recommended) | Balanced detection rate and precision |
| 0.85-0.95 | Good data quality | High precision, may miss some cases |

**Detection Process**:
1. Load MPI data
2. Extract name pinyin n-gram features
3. Execute MinHash LSH clustering
4. Apply hard rule filtering (gender conflicts, birthday contradictions, etc.)
5. Generate classification suggestions (merge/split/manual review)

---

### results - View Detection Results

View ghost detection results, supporting filtering by type and confidence.

```bash
# Basic usage: view all results
npm run cli -- results

# Filter by type
npm run cli -- results --type merge      # Merge suggestions
npm run cli -- results --type split      # Split suggestions
npm run cli -- results --type review     # Requires manual review
npm run cli -- results --type excluded   # Excluded record pairs

# Filter by minimum confidence
npm run cli -- results --type review --min-confidence 0.8

# Export as CSV file (supports Chinese display in Excel)
npm run cli -- results --export ../outputs/results.csv
```

**Result Field Description**:
| Field | Description |
|-------|-------------|
| ID1 / ID2 | IDs of the two records |
| MinHash Similarity | MinHash similarity based on name n-gram |
| Feature Similarity | Combined feature (name+birthday+gender+address+phone+ID card) similarity |
| Final Similarity | MinHash similarity × 0.3 + Feature similarity × 0.7 |
| Type | Suggestion type (merge/split/review/excluded) |
| Confidence | Combined confidence score (0-1) |
| Rules Hit | Triggered hard rules (if any) |

**Confidence Level Classification**:
| Level | Threshold | Suggested Action |
|-------|-----------|-----------------|
| High Confidence | ≥0.95 | Auto-suggested merge/split |
| Medium Confidence | 0.7-0.95 | Requires manual review and confirmation |
| Low Confidence | <0.7 | Directly excluded |

---

### confirm - Confirm Merge/Split Operations

Confirm and execute merge or split operations, supporting preview mode.

```bash
# Preview operation (without actual data modification)
npm run cli -- confirm --id <ID1>,<ID2> --action <merge|split> --dry-run

# Execute operation
npm run cli -- confirm --id <ID1>,<ID2> --action <merge|split>

# Specify original data file
npm run cli -- confirm --id P001,P061 --action merge --file ../data/sample_mpi.csv
```

**Operation Types**:
| Operation | Description | Applicable Scenario |
|-----------|-------------|---------------------|
| `merge` | Merge two IDs into one patient | Ghost merge (one patient with multiple IDs) |
| `split` | Split one ID into different patients | Ghost split (multiple patients with same ID) |

**Examples**:
```bash
# Preview merge
npm run cli -- confirm --id P001,P061 --action merge --dry-run

# Execute merge
npm run cli -- confirm --id P001,P061 --action merge

# Execute split
npm run cli -- confirm --id P081,P001 --action split
```

**Note**:
- Merge/split operations generate operation logs (`data/logs/operations_YYYY-MM-DD.json`)
- It is recommended to first confirm the operation effect in `--dry-run` mode
- Executed operations cannot be automatically undone; please operate with caution

---

### report - Generate HTML Visual Report

Generate HTML report with statistical charts and analysis suggestions.

```bash
# Basic usage (using default output path)
npm run cli -- report

# Specify output file
npm run cli -- report --output ../outputs/my_report.html

# Generate and automatically open browser preview
npm run cli -- report --open
```

**Report Contents**:
1. **Data Overview**: Total records, valid/invalid records, overall completeness
2. **Field Completeness**: Progress bars for each field's completeness rate
3. **Cluster Analysis**: Cluster size distribution histogram
4. **Ghost Record List**: Collapsible record pair details
5. **Rule Hit Statistics**: Count of each hard rule filter
6. **Expected Effects**: Estimated improvement after executing suggestions

---

### export - Export Detection Results

Export detection results in Excel or CSV format.

```bash
# Export as Excel (multiple sheets)
npm run cli -- export --results ../data/detection_results.json --output ../outputs/results.xlsx

# Export as CSV
npm run cli -- export --results ../data/detection_results.json --output ../outputs/results.csv --format csv
```

**Excel Export Structure**:
| Sheet Name | Contents |
|------------|----------|
| Merge Suggestions | List of record pairs suggested for merging |
| Split Suggestions | List of record pairs suggested for splitting |
| Manual Review | Record pairs requiring manual review |
| Statistics Summary | Detection statistics summary |
| Rule Statistics | Rule hit statistics |

---

### backup - Backup MPI Data State

Backup current MPI data state as a JSON file.

```bash
# Basic usage
npm run cli -- backup --data ../data/sample_mpi.csv --output ../outputs/mpi_backup.json

# Include detection results
npm run cli -- backup --data ../data/sample_mpi.csv --results ../data/detection_results.json --output ../outputs/backup_with_results.json
```

## Configuration

Core configuration is in `src/config.py`, customizable via environment variables or code modification.

### LSH Clustering Configuration (LSHConfig)

| Config Item | Default Value | Description |
|-------------|---------------|-------------|
| `NUM_PERMUTATIONS` | 128 | MinHash permutation count; higher is more accurate but slower |
| `MIN_HASH_THRESHOLD` | 0.7 | MinHash similarity threshold |
| `LSH_THRESHOLD` | 0.75 | LSH index threshold; below this value no index is built |
| `BATCH_SIZE` | 10000 | Batch processing size |
| `NAME_NGRAM_SIZE` | 2 | Name n-gram length |
| `NAME_WEIGHT` | 0.4 | Name feature weight |
| `BIRTHDAY_WEIGHT` | 0.25 | Birthday feature weight |
| `GENDER_WEIGHT` | 0.1 | Gender feature weight |
| `ADDRESS_WEIGHT` | 0.15 | Address feature weight |
| `PHONE_WEIGHT` | 0.05 | Phone feature weight |
| `ID_CARD_WEIGHT` | 0.05 | ID card feature weight |

### Hard Rule Configuration (RulesConfig)

| Config Item | Default Value | Description |
|-------------|---------------|-------------|
| `BIRTHDAY_MAX_DIFF_DAYS` | 365 | Birthday contradiction threshold (days) |
| `PROVINCE_MUST_MATCH` | True | Whether province must match rule is enabled |
| `GENDER_CONFLICT_ENABLED` | True | Whether gender conflict detection is enabled |
| `ID_CARD_CHECK_ENABLED` | True | Whether ID card checksum validation is enabled |
| `ID_CARD_FORMAT_ENABLED` | True | Whether ID card format validation is enabled |

### Confidence Level Configuration (ConfidenceConfig)

| Config Item | Default Value | Description |
|-------------|---------------|-------------|
| `HIGH_CONFIDENCE_THRESHOLD` | 0.95 | High confidence threshold (auto merge/split) |
| `MEDIUM_CONFIDENCE_THRESHOLD` | 0.7 | Medium confidence threshold (requires manual review) |
| `LOW_CONFIDENCE_THRESHOLD` | 0.5 | Low confidence threshold (directly excluded) |

### LLM Assistance Configuration (LLMConfig)

API keys can be configured by creating a `.env` file (see `.env.example`):

```bash
# OpenAI Configuration
OPENAI_API_KEY=sk-your-api-key
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini

# Alibaba Cloud DashScope Configuration
DASHSCOPE_API_KEY=sk-your-api-key
DASHSCOPE_API_BASE=https://dashscope.aliyuncs.com/api/v1
DASHSCOPE_MODEL=qwen-plus
```

| Config Item | Default Value | Description |
|-------------|---------------|-------------|
| `LLM_SIMILARITY_MIN` | 0.5 | Below this value LLM is not called |
| `LLM_SIMILARITY_MAX` | 0.7 | Above this value LLM is not needed |

### Data Masking Configuration (DataConfig.MASKING_CONFIG)

| Field | Rule | Example |
|-------|------|---------|
| Name | Show surname, hide last character of given name | 张三 → 张* |
| Phone | Show last 4 digits | 13800138000 → *******8000 |
| ID Card | Show first 6 and last 4 | 110105197505151234 → 110105********5234 |
| Address | Show first 6 characters | 北京市朝阳区... → 北京市朝阳... |

## Architecture Design

```
mpi-ghost-detector/
├── src/                    # Python core modules
│   ├── loader.py          # Data loading module
│   ├── features.py        # Feature engineering module
│   ├── lsh_engine.py      # LSH clustering engine
│   ├── rules.py           # Hard rule filtering
│   ├── resolver.py        # Merge/split suggestion generation
│   ├── reporter.py        # HTML report generation
│   ├── llm_helper.py      # LLM assisted judgment (optional)
│   ├── exporter.py        # Data export
│   ├── config.py          # Configuration
│   └── utils.py           # Utility functions
├── cli/                    # TypeScript CLI
│   └── src/
│       └── index.ts       # CLI entry point
├── templates/              # Jinja2 templates
│   └── report.html
├── data/                   # Data directory
│   └── sample_mpi.csv     # Sample data
└── requirements.txt        # Python dependencies
```

## Data Format

Imported MPI data must contain the following fields:

| Field | Description | Required |
|-------|-------------|----------|
| patient_id | Patient ID | Yes |
| name | Name | Yes |
| gender | Gender (M/F) | Yes |
| birthday | Birth date (YYYY-MM-DD) | Yes |
| id_card | ID card number | No |
| phone | Phone | No |
| address | Address | No |

## Applicable Scenarios

- **Hospital IT Department**: MPI data quality governance, duplicate record elimination
- **Medical Insurance Office**: Identify duplicate billing risks, verify patient identity
- **Quality Control Department**: Data completeness check, traceability analysis
- **Hospital Accreditation**: Accreditation data preparation, self-inspection and rectification

## FAQ

### Data Processing Related

**Q: Is there a limit on imported data volume?**
A: The current version recommends data volume within 100,000 records. LSH clustering supports batch processing (10,000 records per batch by default). For larger data volumes, adjust the `BATCH_SIZE` configuration.

**Q: What data sources are supported?**
A: Currently supported:
- CSV files (.csv)
- Excel files (.xlsx, .xls)
- SQLite database (.db, .sqlite)

To support other data sources, extend the `MPILoader` class in `src/loader.py`.

**Q: What causes "invalid records" to appear during import?**
A: Valid records require all three mandatory fields: name, gender, and birthday. Records missing any of these fields are marked as invalid but do not affect the analysis.

**Q: How to handle data with non-standard field names?**
A: The system supports multi-alias mapping. For example, the "name" field can be: 姓名, name, patient_name, xm. See `DataConfig.FIELD_MAPPINGS` for details.

---

### Detection Algorithm Related

**Q: How to choose the LSH threshold?**
A: Lower threshold means higher detection rate but more false positives; higher threshold means higher precision but may miss some cases. Recommended:
- Poor data quality: 0.5-0.6
- General scenarios: 0.7-0.8 (recommended)
- Good data quality: 0.85-0.95

**Q: What are "ghost merge" and "ghost split"?**
A:
- **Ghost Merge**: One patient assigned multiple IDs (e.g., patient Zhang San registered at Hospital A in 2020 and registered again at Hospital B in 2024), causing data fragmentation
- **Ghost Split**: Multiple patients using the same ID (e.g., due to staff input error, different patients' medical records are associated with the same ID), causing duplicate billing risk

**Q: How do hard rules work?**
A: Hard rules are deterministic filters:
- Gender conflict: One patient cannot be both male and female
- Birthday contradiction: Two records of the same patient with birthdays differing by more than 365 days
- Province conflict: ID card province does not match address province

**Q: What is the difference between MinHash similarity and feature similarity?**
A:
- MinHash similarity: Jaccard similarity based on name pinyin n-gram; fast calculation but lower precision
- Feature similarity: Weighted similarity combining name, birthday, gender, address, phone, and ID card
- Final similarity = MinHash similarity × 0.3 + Feature similarity × 0.7

---

### LLM Assistance Related

**Q: How to use LLM-assisted judgment?**
A:
1. Create a `.env` file in the project root (see `.env.example`)
2. Configure `OPENAI_API_KEY` or `DASHSCOPE_API_KEY`
3. LLM is automatically called when similarity is in the 0.5-0.7 range

**Q: Can I still use it without an API key?**
A: Yes. LLM is an optional feature; without an API key, the system will skip LLM-assisted judgment and rely only on rules and similarity for judgment.

---

### Operations Related

**Q: Can merge/split operations be undone?**
A: The current version does not support automatic undo. Operation logs are saved to `data/logs/operations_YYYY-MM-DD.json` and can be manually recovered. It is recommended to first use `--dry-run` for preview.

**Q: How to share HTML reports with others?**
A: HTML reports are standalone files and do not depend on external services. They can be sent directly or deployed to an internal server.

**Q: What to do if Chinese characters are garbled when exporting Excel?**
A: The system uses UTF-8-BOM encoding to ensure correct Chinese display in Excel. If problems persist, open with WPS or manually set the encoding.

---

### Technical Related

**Q: Why use TypeScript+Python hybrid architecture?**
A: Python is suitable for data processing and machine learning (pandas, datasketch), while TypeScript/Node.js is suitable for building interactive CLI interfaces. The combination balances development efficiency and runtime performance.

**Q: How to debug the detection process?**
A:
1. Use `--verbose` parameter to view detailed logs
2. Check `data/detection_results.json` for complete detection results
3. Check operation logs in the `data/logs/` directory

**Q: How to customize a new hard rule?**
A: Add a new rule class in `src/rules.py`, inherit from the `Rule` base class and implement the `apply()` method. Then register the new rule in `RuleChain`.

## License

MIT License

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
