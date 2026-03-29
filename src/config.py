"""
MPI幽灵患者检测器 - 配置文件
包含LSH阈值、相似度权重、规则参数等配置
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# ==================== LSH 配置 ====================
class LSHConfig:
    """LSH局部敏感哈希配置"""
    # MinHash参数
    NUM_PERMUTATIONS = 128  # MinHash置换次数
    MIN_HASH_THRESHOLD = 0.7  # MinHash相似度阈值

    # LSH索引阈值（低于此值不建立索引）
    LSH_THRESHOLD = 0.75

    # 批次处理大小
    BATCH_SIZE = 10000

    # 姓名n-gram长度
    NAME_NGRAM_SIZE = 2

    # 联合索引特征权重
    NAME_WEIGHT = 0.4
    BIRTHDAY_WEIGHT = 0.25
    GENDER_WEIGHT = 0.1
    ADDRESS_WEIGHT = 0.15
    PHONE_WEIGHT = 0.05
    ID_CARD_WEIGHT = 0.05


# ==================== 硬规则配置 ====================
class RulesConfig:
    """硬规则过滤配置"""

    # 生日矛盾：同一患者两条记录生日相差超过此天数则排除
    BIRTHDAY_MAX_DIFF_DAYS = 365

    # 行政区划：不同省级行政区划直接排除
    PROVINCE_MUST_MATCH = True

    # 性别冲突检测
    GENDER_CONFLICT_ENABLED = True

    # 身份证校验位验证
    ID_CARD_CHECK_ENABLED = True

    # 身份证格式校验
    ID_CARD_FORMAT_ENABLED = True


# ==================== 置信度分级配置 ====================
class ConfidenceConfig:
    """置信度分级配置"""

    # 高置信度：自动建议合并
    HIGH_CONFIDENCE_THRESHOLD = 0.95

    # 中置信度：需要人工复核
    MEDIUM_CONFIDENCE_THRESHOLD = 0.7

    # 低置信度：直接排除
    LOW_CONFIDENCE_THRESHOLD = 0.5


# ==================== 数据质量配置 ====================
class DataConfig:
    """数据质量配置"""

    # 支持的文件格式
    SUPPORTED_FORMATS = ["csv", "xlsx", "xls", "db", "sqlite"]

    # 必填字段
    REQUIRED_FIELDS = ["姓名", "性别", "生日"]

    # 可选字段
    OPTIONAL_FIELDS = ["地址", "电话", "身份证", "患者ID", "就诊卡号"]

    # 字段名映射（支持多种命名）
    FIELD_MAPPINGS = {
        "姓名": ["姓名", "name", "patient_name", "xm"],
        "性别": ["性别", "gender", "sex", "xb"],
        "生日": ["生日", "birthday", "birth_date", "csrq"],
        "地址": ["地址", "address", "dz"],
        "电话": ["电话", "phone", "tel", "mobile", "dh"],
        "身份证": ["身份证", "id_card", "id_number", "sfz"],
        "患者ID": ["患者ID", "patient_id", "mpi_id", "hzzid"],
        "就诊卡号": ["就诊卡号", "card_no", "jzkh"],
    }

    # 数据脱敏配置
    MASKING_CONFIG = {
        "姓名": {"type": "name", "show_last": 1},  # 显示姓氏，隐藏名字最后一个字
        "电话": {"type": "phone", "show_last": 4},  # 显示最后4位
        "身份证": {"type": "id_card", "show_first": 6, "show_last": 4},  # 显示前6后4
        "地址": {"type": "address", "show_prefix": 6},  # 显示前6个字符
    }


# ==================== 报告配置 ====================
class ReportConfig:
    """报告生成配置"""

    # HTML报告模板目录
    TEMPLATE_DIR = PROJECT_ROOT / "templates"

    # 报告输出目录
    OUTPUT_DIR = PROJECT_ROOT / "output"

    # 是否自动打开浏览器
    AUTO_OPEN_BROWSER = True


# ==================== LLM配置 ====================
class LLMConfig:
    """LLM辅助判断配置（可选功能）"""

    # 支持的LLM提供商
    SUPPORTED_PROVIDERS = ["openai", "dashscope"]

    # 默认提供商
    DEFAULT_PROVIDER = "dashscope"

    # API Key配置
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

    # API Endpoint
    OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    DASHSCOPE_API_BASE = os.getenv("DASHSCOPE_API_BASE", "https://dashscope.aliyuncs.com/api/v1")

    # 模型配置
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    DASHSCOPE_MODEL = os.getenv("DASHSCOPE_MODEL", "qwen-plus")

    # LLM调用时的相似度区间
    LLM_ENABLED = True
    LLM_SIMILARITY_MIN = 0.5  # 低于此值不调用LLM
    LLM_SIMILARITY_MAX = 0.7  # 高于此值不需要LLM


# ==================== 数据库配置 ====================
class DBConfig:
    """数据库配置"""

    # 默认SQLite数据库路径
    DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "mpi.db"

    # 连接池大小
    POOL_SIZE = 5

    # 超时时间（秒）
    TIMEOUT = 30


# ==================== 日志配置 ====================
class LogConfig:
    """日志配置"""

    # 日志目录
    LOG_DIR = PROJECT_ROOT / "logs"

    # 日志级别
    LEVEL = os.getenv("LOG_LEVEL", "INFO")

    # 日志格式
    FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # 最大日志文件大小（MB）
    MAX_FILE_SIZE = 10

    # 保留日志文件数
    BACKUP_COUNT = 5


# ==================== CLI配置 ====================
class CLIConfig:
    """CLI配置"""

    # 是否显示进度条
    SHOW_PROGRESS = True

    # 是否彩色输出
    COLOR_OUTPUT = True

    # 表格样式
    TABLE_STYLE = "rounded"

    # 默认输出格式
    DEFAULT_OUTPUT_FORMAT = "table"


# 统一配置字典
CONFIG = {
    "lsh": LSHConfig,
    "rules": RulesConfig,
    "confidence": ConfidenceConfig,
    "data": DataConfig,
    "report": ReportConfig,
    "llm": LLMConfig,
    "db": DBConfig,
    "log": LogConfig,
    "cli": CLIConfig,
}


def get_config(category: str):
    """获取指定类别的配置"""
    if category not in CONFIG:
        raise ValueError(f"Unknown config category: {category}")
    return CONFIG[category]


def update_config(category: str, **kwargs):
    """更新指定类别的配置"""
    config_class = CONFIG.get(category)
    if config_class is None:
        raise ValueError(f"Unknown config category: {category}")
    for key, value in kwargs.items():
        if hasattr(config_class, key):
            setattr(config_class, key, value)
