"""
MPI幽灵患者检测器 - 通用工具函数
"""
import re
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from datetime import datetime, timedelta
import unicodedata

# ==================== 字符串处理工具 ====================

def normalize_chinese(text: str) -> str:
    """规范化中文字符：全角转半角、大写转小写、去除控制字符"""
    if not isinstance(text, str):
        return ""
    # 全角转半角
    result = []
    for char in text:
        inside_range = 0xFF01 <= ord(char) <= 0xFF5E
        if inside_range:
            result.append(chr(ord(char) - 0xFEE0))
        elif unicodedata.category(char) != "Cc":
            result.append(char)
    text = "".join(result)
    # 大写转小写
    text = text.lower()
    # 去除空格和特殊字符
    text = re.sub(r'[\s\.\-_\/\\]', '', text)
    return text


def mask_text(text: str, mask_type: str = "name", **kwargs) -> str:
    """对敏感文本进行脱敏处理

    Args:
        text: 原始文本
        mask_type: 脱敏类型 (name/phone/id_card/address)
        **kwargs: 额外参数
            - show_last: 显示末尾字符数
            - show_first: 显示开头字符数
            - show_prefix: 显示前缀长度
    """
    if not text or not isinstance(text, str):
        return ""

    text = str(text).strip()

    if mask_type == "name":
        show_last = kwargs.get("show_last", 1)
        if len(text) <= 1:
            return text + "*"
        return text[0] + "*" * (len(text) - show_last)

    elif mask_type == "phone":
        show_last = kwargs.get("show_last", 4)
        if len(text) <= show_last:
            return "*" * len(text)
        return "*" * (len(text) - show_last) + text[-show_last:]

    elif mask_type == "id_card":
        show_first = kwargs.get("show_first", 6)
        show_last = kwargs.get("show_last", 4)
        total_show = show_first + show_last
        if len(text) <= total_show:
            return text
        return text[:show_first] + "*" * (len(text) - total_show) + text[-show_last:]

    elif mask_type == "address":
        show_prefix = kwargs.get("show_prefix", 6)
        if len(text) <= show_prefix:
            return text
        return text[:show_prefix] + "..." + "*" * min(8, len(text) - show_prefix)

    else:
        return "*" * min(len(text), 8)


def extract_chinese_chars(text: str) -> str:
    """提取中文字符"""
    return re.sub(r'[^\u4e00-\u9fff]', '', text)


def pinyin_initial(text: str) -> str:
    """提取汉字拼音首字母

    注意：此函数需要 pypinyin 库支持
    """
    try:
        from pypinyin import lazy_pinyin
        return "".join(lazy_pinyin(text)).upper()
    except ImportError:
        # 如果没有 pypinyin，返回空字符串
        return ""


def generate_ngrams(text: str, n: int = 2) -> List[str]:
    """生成n-gram字符组合"""
    if not text or len(text) < n:
        return [text] if text else []
    return [text[i:i+n] for i in range(len(text) - n + 1)]


# ==================== 日期时间工具 ====================

def parse_date(date_str: Union[str, datetime]) -> Optional[datetime]:
    """解析日期字符串为datetime对象"""
    if isinstance(date_str, datetime):
        return date_str

    if not date_str:
        return None

    # 处理pandas/numeric读取的浮点数（如19750515.0）
    if isinstance(date_str, float):
        if date_str == int(date_str):
            date_str = int(date_str)

    # 常见日期格式
    formats = [
        "%Y%m%d",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%Y年%m月%d日",
    ]

    date_str = str(date_str).strip()

    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue

    return None


def date_to_ymd(date: Optional[datetime]) -> str:
    """将datetime转换为YYYYMMDD格式字符串"""
    if date is None:
        return ""
    return date.strftime("%Y%m%d")


def calculate_age(birthday: Union[str, datetime], reference_date: Optional[datetime] = None) -> Optional[int]:
    """计算年龄"""
    birth_date = parse_date(birthday) if isinstance(birthday, str) else birthday
    if birth_date is None:
        return None

    if reference_date is None:
        reference_date = datetime.now()

    age = reference_date.year - birth_date.year
    if (reference_date.month, reference_date.day) < (birth_date.month, birth_date.day):
        age -= 1
    return age


def date_diff_days(date1: Union[str, datetime], date2: Union[str, datetime]) -> Optional[int]:
    """计算两个日期之间的天数差"""
    d1 = parse_date(date1) if isinstance(date1, str) else date1
    d2 = parse_date(date2) if isinstance(date2, str) else date2

    if d1 is None or d2 is None:
        return None

    return abs((d1 - d2).days)


# ==================== 身份证工具 ====================

def validate_id_card(id_card: str) -> Tuple[bool, str]:
    """验证身份证号码格式和校验位

    Returns:
        (is_valid, message)
    """
    if not id_card or not isinstance(id_card, str):
        return False, "身份证号为空"

    id_card = id_card.strip().upper()

    # 长度检查
    if len(id_card) not in (15, 18):
        return False, f"身份证号长度错误: {len(id_card)}"

    # 15位身份证：只验证格式
    if len(id_card) == 15:
        if not re.match(r'^\d{15}$', id_card):
            return False, "15位身份证号格式错误"
        return True, "valid"

    # 18位身份证：验证校验位
    if not re.match(r'^\d{17}[\dXx]$', id_card):
        return False, "18位身份证号格式错误"

    # 校验位验证
    weight_factors = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check_codes = '10X98765432'

    total = sum(int(id_card[i]) * weight_factors[i] for i in range(17))
    expected_check = check_codes[total % 11]

    if id_card[-1] != expected_check:
        return False, f"身份证校验位错误: 期望{expected_check}, 实际{id_card[-1]}"

    return True, "valid"


def extract_id_card_info(id_card: str) -> Dict[str, Any]:
    """从身份证号提取基本信息

    Returns:
        包含 birthday, gender, age 等信息的字典
    """
    if not id_card or len(id_card) not in (15, 18):
        return {}

    is_valid, _ = validate_id_card(id_card)

    if len(id_card) == 18:
        birth_str = id_card[6:14]
        gender_code = int(id_card[16])
    else:  # 15位
        birth_str = "19" + id_card[6:12]
        gender_code = int(id_card[-1])

    birthday = parse_date(birth_str)
    gender = "男" if gender_code % 2 == 1 else "女"
    age = calculate_age(birthday) if birthday else None

    return {
        "birthday": birthday,
        "birthday_str": birth_str,
        "gender": gender,
        "age": age,
        "is_valid": is_valid,
    }


def get_province_from_id_card(id_card: str) -> str:
    """从身份证号获取省份信息"""
    if not id_card or len(id_card) < 6:
        return ""

    province_codes = {
        "11": "北京市", "12": "天津市", "13": "河北省", "14": "山西省",
        "15": "内蒙古", "21": "辽宁省", "22": "吉林省", "23": "黑龙江省",
        "31": "上海市", "32": "江苏省", "33": "浙江省", "34": "安徽省",
        "35": "福建省", "36": "江西省", "37": "山东省", "41": "河南省",
        "42": "湖北省", "43": "湖南省", "44": "广东省", "45": "广西",
        "46": "海南省", "50": "重庆市", "51": "四川省", "52": "贵州省",
        "53": "云南省", "54": "西藏", "61": "陕西省", "62": "甘肃省",
        "63": "青海省", "64": "宁夏", "65": "新疆", "71": "台湾",
        "81": "香港", "82": "澳门",
    }

    return province_codes.get(id_card[:2], "")


# ==================== 地址工具 ====================

def extract_address_level(address: str) -> Dict[str, str]:
    """提取地址的行政区划级别

    返回包含省、市、区/县、街道/乡镇等信息的字典
    """
    if not address:
        return {}

    patterns = [
        r'([^省]+省)?([^市]+市)?([^区]+区)?([^县]+县)?(.+)?',
    ]

    result = {}
    address = address.strip()

    # 简单实现：按关键词分割
    for sep in ['省', '市', '区', '县', '街道', '镇', '乡']:
        if sep in address:
            parts = address.split(sep)
            if sep == '省':
                result['province'] = parts[0] + sep if len(parts) > 0 else ""
                result['city'] = parts[1] + '市' if len(parts) > 1 else ""
            elif sep == '市':
                if 'province' not in result:
                    result['city'] = parts[0] + sep
            elif sep == '区':
                result['district'] = parts[0] + sep if len(parts) > 0 else ""
            elif sep == '县':
                result['county'] = parts[0] + sep if len(parts) > 0 else ""

    result['full'] = address
    return result


# ==================== 文件工具 ====================

def ensure_dir(path: Union[str, Path]) -> Path:
    """确保目录存在，不存在则创建"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_hash(file_path: Union[str, Path], algorithm: str = "md5") -> str:
    """计算文件哈希值"""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    hash_func = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hash_func.update(chunk)
    return hash_func.hexdigest()


def get_project_path(*relative_parts) -> Path:
    """获取项目相对路径"""
    return PROJECT_ROOT.joinpath(*relative_parts)


# ==================== 日志工具 ====================

def setup_logger(name: str, level: str = "INFO", log_file: Optional[Path] = None) -> logging.Logger:
    """设置日志记录器"""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # 避免重复添加handler
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件handler
    if log_file:
        ensure_dir(log_file.parent)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ==================== 数据处理工具 ====================

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """安全除法，避免除零错误"""
    if denominator == 0:
        return default
    return numerator / denominator


def calculate_completeness(row: Dict[str, Any], fields: List[str]) -> float:
    """计算数据完整率"""
    if not fields:
        return 0.0

    filled = sum(1 for f in fields if row.get(f) and str(row.get(f)).strip())
    return safe_divide(filled, len(fields))


def batch_iterator(items: List[Any], batch_size: int) -> List[List[Any]]:
    """将列表分批迭代"""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


# ==================== CLI显示工具 ====================

def format_table(headers: List[str], rows: List[List[Any]], max_col_width: int = 20) -> str:
    """格式化表格为字符串"""
    if not rows:
        return ""

    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = min(max(col_widths[i], len(str(cell))), max_col_width)

    # 表头
    header_line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    separator = "-+-".join("-" * w for w in col_widths)

    # 数据行
    data_lines = []
    for row in rows:
        line = " | ".join(str(cell)[:col_widths[i]].ljust(col_widths[i])
                         for i, cell in enumerate(row))
        data_lines.append(line)

    return "\n".join([header_line, separator] + data_lines)


def format_progress_bar(current: int, total: int, width: int = 50) -> str:
    """格式化进度条"""
    if total == 0:
        percent = 100
    else:
        percent = int(100 * current / total)

    filled = int(width * current / total) if total > 0 else width
    bar = "=" * filled + "-" * (width - filled)
    return f"[{bar}] {percent}% ({current}/{total})"


# 导出 PROJECT_ROOT
from pathlib import Path as _Path
PROJECT_ROOT = _Path(__file__).parent.parent
