"""
MPI幽灵患者检测器 - 特征工程模块
将MPI记录转换为可用于LSH聚类的特征向量
支持：姓名拼音n-gram、性别编码、生日标准化、地址分词、字符串相似度
"""
import re
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime

from .config import LSHConfig, RulesConfig
from .utils import (
    normalize_chinese, parse_date, generate_ngrams,
    extract_address_level, validate_id_card, get_province_from_id_card,
    date_diff_days, setup_logger
)

logger = setup_logger(__name__, level="INFO")


# ==================== 姓氏拼音首字母映射表 ====================

# 常见汉字姓氏拼音首字母映射（覆盖常见姓氏）
SURNAME_INITIALS = {
    # A
    '阿': 'A', '啊': 'A', '埃': 'A',
    # B
    '巴': 'B', '白': 'B', '柏': 'B', '班': 'B', '包': 'B', '保': 'B', '鲍': 'B',
    '贝': 'B', '毕': 'B', '卞': 'B', '边': 'B', '伯': 'B', '百里': 'BL',
    # C
    '蔡': 'C', '曹': 'C', '岑': 'C', '柴': 'C', '常': 'C', '车': 'C', '陈': 'C',
    '成': 'C', '程': 'C', '池': 'C', '褚': 'C', '崔': 'C', '仇': 'C', '从': 'C',
    '丛': 'C', '楚': 'C',
    # D
    '戴': 'D', '党': 'D', '邓': 'D', '狄': 'D', '丁': 'D', '董': 'D', '段': 'D',
    '杜': 'D', '端': 'D', '段': 'D',
    # E
    '峨': 'E',
    # F
    '范': 'F', '方': 'F', '房': 'F', '费': 'F', '封': 'F', '冯': 'F', '凤': 'F',
    '傅': 'F', '富': 'F',
    # G
    '干': 'G', '甘': 'G', '高': 'G', '葛': 'G', '耿': 'G', '弓': 'G', '龚': 'G',
    '古': 'G', '谷': 'G', '顾': 'G', '关': 'G', '管': 'G', '官': 'G', '郭': 'G',
    '国': 'G',
    # H
    '韩': 'H', '郝': 'H', '杭': 'H', '何': 'H', '合': 'H', '贺': 'H', '衡': 'H',
    '洪': 'H', '侯': 'H', '胡': 'H', '虎': 'H', '花': 'H', '华': 'H', '黄': 'H',
    '惠': 'H',
    # J
    '姬': 'J', '稽': 'J', '吉': 'J', '纪': 'J', '季': 'J', '贾': 'J', '蒋': 'J',
    '焦': 'J', '金': 'J', '锦': 'J', '晋': 'J', '荆': 'J', '景': 'J', '靖': 'J',
    '鞠': 'J',
    # K
    '康': 'K', '柯': 'K', '孔': 'K', '寇': 'K',
    # L
    '赖': 'L', '蓝': 'L', '郎': 'L', '雷': 'L', '冷': 'L', '黎': 'L', '李': 'L',
    '连': 'L', '廉': 'L', '梁': 'L', '廖': 'L', '林': 'L', '临': 'L', '蔺': 'L',
    '刘': 'L', '柳': 'L', '龙': 'L', '楼': 'L', '卢': 'L', '陆': 'L', '路': 'L',
    '吕': 'L', '罗': 'L', '洛': 'L',
    # M
    '麻': 'M', '马': 'M', '麦': 'M', '满': 'M', '毛': 'M', '梅': 'M', '蒙': 'M',
    '孟': 'M', '米': 'M', '莫': 'M', '牟': 'M',
    # N
    '娜': 'N', '倪': 'N', '聂': 'N', '宁': 'N', '牛': 'N', '农': 'N',
    # O
    '欧': 'O', '欧阳': 'OY',
    # P
    '潘': 'P', '庞': 'P', '裴': 'P', '彭': 'P', '皮': 'P', '平': 'P', '蒲': 'P',
    # Q
    '戚': 'Q', '齐': 'Q', '祁': 'Q', '钱': 'Q', '强': 'Q', '乔': 'Q', '秦': 'Q',
    '丘': 'Q', '邱': 'Q', '求': 'Q', '仇': 'Q', '曲': 'Q', '屈': 'Q', '瞿': 'Q',
    # R
    '饶': 'R', '任': 'R', '日': 'R', '荣': 'R', '阮': 'R', '瑞': 'R',
    # S
    '撒': 'S', '赛': 'S', '桑': 'S', '僧': 'S', '沙': 'S', '山': 'S', '单': 'S',
    '上官': 'SG', '尚': 'S', '邵': 'S', '佘': 'S', '申': 'S', '沈': 'S', '盛': 'S',
    '师': 'S', '施': 'S', '石': 'S', '时': 'S', '史': 'S', '帅': 'S', '司马': 'SM',
    '司徒': 'ST', '宋': 'S', '苏': 'S', '隋': 'S', '孙': 'S', '索': 'S',
    # T
    '邰': 'T', '邰': 'T', '谭': 'T', '汤': 'T', '唐': 'T', '陶': 'T', '滕': 'T',
    '田': 'T', '童': 'T', '涂': 'T', '庹': 'T',
    # W
    '万': 'W', '王': 'W', '危': 'W', '韦': 'W', '卫': 'W', '魏': 'W', '温': 'W',
    '文': 'W', '闻': 'W', '翁': 'W', '我': 'W', '沃': 'W',
    # X
    '西': 'X', '奚': 'X', '习': 'X', '夏': 'X', '冼': 'X', '向': 'X', '项': 'X',
    '萧': 'X', '解': 'X', '谢': 'X', '辛': 'X', '熊': 'X', '徐': 'X', '许': 'X',
    '薛': 'X', '荀': 'X',
    # Y
    '燕': 'Y', '严': 'Y', '阎': 'Y', '颜': 'Y', '晏': 'Y', '杨': 'Y', '姚': 'Y',
    '叶': 'Y', '伊': 'Y', '易': 'Y', '殷': 'Y', '阴': 'Y', '尹': 'Y', '应': 'Y',
    '雍': 'Y', '尤': 'Y', '游': 'Y', '俞': 'Y', '虞': 'Y', '于': 'Y', '余': 'Y',
    '俞': 'Y', '袁': 'Y', '岳': 'Y', '云': 'Y',
    # Z
    '臧': 'Z', '曾': 'Z', '查': 'Z', '翟': 'Z', '湛': 'Z', '张': 'Z', '章': 'Z',
    '赵': 'Z', '郑': 'Z', '钟': 'Z', '周': 'Z', '朱': 'Z', '祝': 'Z', '庄': 'Z',
    '卓': 'Z', '宗': 'Z', '邹': 'Z', '左': 'Z', '作': 'Z',
}


# ==================== 数据类定义 ====================

@dataclass
class NameFeatures:
    """姓名特征"""
    original_name: str = ""           # 原始姓名
    normalized_name: str = ""         # 规范化姓名
    pinyin: str = ""                   # 全拼
    pinyin_initial: str = ""          # 首字母
    ngrams: List[str] = field(default_factory=list)  # n-gram列表
    ngram_hash: int = 0               # n-gram集合哈希（用于快速比较）
    is_valid: bool = True             # 是否有效


@dataclass
class AddressFeatures:
    """地址特征"""
    original_address: str = ""        # 原始地址
    normalized_address: str = ""      # 规范化地址
    province: str = ""                # 省份
    city: str = ""                    # 城市
    district: str = ""                # 区县
    province_code: str = ""           # 省份代码
    keywords: List[str] = field(default_factory=list)  # 地址关键词
    is_valid: bool = True


@dataclass
class MPIFeatures:
    """MPI记录特征向量"""
    patient_id: str = ""              # 患者ID

    # 姓名特征
    name_features: NameFeatures = field(default_factory=NameFeatures)

    # 性别特征（二值：1=男，0=女）
    gender: int = -1                  # -1表示未知

    # 生日特征
    birthday: str = ""                # YYYYMMDD格式
    birthday_year: int = 0            # 年份
    birthday_month: int = 0           # 月份
    birthday_day: int = 0             # 日期
    age: int = 0                      # 年龄

    # 地址特征
    address_features: AddressFeatures = field(default_factory=AddressFeatures)

    # 电话特征
    phone_normalized: str = ""        # 规范化电话
    phone_last4: str = ""             # 电话后4位

    # 身份证特征
    id_card_normalized: str = ""      # 规范化身份证
    id_card_province: str = ""        # 身份证省份
    id_card_valid: bool = True        # 身份证是否有效

    # 组合特征
    combined_key: str = ""            # 联合索引键（姓名+生日+性别）
    feature_hash: int = 0             # 特征哈希

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "patient_id": self.patient_id,
            "name_original": self.name_features.original_name,
            "name_pinyin": self.name_features.pinyin,
            "name_pinyin_initial": self.name_features.pinyin_initial,
            "name_ngrams": self.name_features.ngrams,
            "gender": self.gender,
            "birthday": self.birthday,
            "birthday_year": self.birthday_year,
            "birthday_month": self.birthday_month,
            "birthday_day": self.birthday_day,
            "age": self.age,
            "address_province": self.address_features.province,
            "address_city": self.address_features.city,
            "address_district": self.address_features.district,
            "phone_normalized": self.phone_normalized,
            "phone_last4": self.phone_last4,
            "id_card_province": self.id_card_province,
            "id_card_valid": self.id_card_valid,
            "combined_key": self.combined_key,
        }


# ==================== 姓名特征工程 ====================

def chinese_to_pinyin(name: str) -> Tuple[str, str]:
    """将中文姓名转换为拼音（带声调）和首字母

    Args:
        name: 中文姓名

    Returns:
        (全拼拼音, 首字母) 元组
    """
    if not name:
        return "", ""

    try:
        from pypinyin import pinyin, lazy_pinyin
        # lazy_pinyin 返回不带声调的拼音列表
        pinyin_list = lazy_pinyin(name)
        full_pinyin = "".join(pinyin_list)

        # 获取首字母
        initial_list = [p[0].upper() if p else "" for p in pinyin_list]
        initials = "".join(initial_list)

        return full_pinyin, initials
    except ImportError:
        logger.warning("pypinyin库未安装，姓名拼音功能不可用")
        return "", ""
    except Exception as e:
        logger.warning(f"拼音转换失败: {e}")
        return "", ""


def extract_surname_initial(name: str) -> str:
    """提取姓氏首字母

    Args:
        name: 中文姓名

    Returns:
        姓氏首字母（如'张'->'Z'，'欧阳'->'OY'）
    """
    if not name:
        return ""

    name = name.strip()

    # 处理复姓
    for compound_surname in ['欧阳', '司马', '上官', '诸葛', '司徒', '百里', '端木', '公孙', '轩辕']:
        if name.startswith(compound_surname):
            return SURNAME_INITIALS.get(compound_surname, compound_surname[0])

    # 单姓
    first_char = name[0] if name else ""
    return SURNAME_INITIALS.get(first_char, first_char)


def build_name_ngrams(pinyin: str, n: int = 2) -> List[str]:
    """构建拼音n-gram列表

    Args:
        pinyin: 拼音字符串
        n: n-gram长度

    Returns:
        n-gram列表
    """
    if not pinyin or len(pinyin) < n:
        return [pinyin] if pinyin else []
    return [pinyin[i:i+n] for i in range(len(pinyin) - n + 1)]


def compute_name_features(name: str) -> NameFeatures:
    """计算姓名特征

    Args:
        name: 原始姓名

    Returns:
        NameFeatures对象
    """
    if not name:
        return NameFeatures(is_valid=False)

    # 规范化
    normalized = normalize_chinese(name)

    # 提取姓氏首字母
    surname_initial = extract_surname_initial(name)

    # 转换为拼音
    full_pinyin, initials = chinese_to_pinyin(name)

    # 构建n-gram（使用配置的n-gram大小）
    ngram_size = 2  # 默认使用2-gram
    ngrams = build_name_ngrams(full_pinyin, ngram_size)

    # 计算n-gram集合的哈希值
    ngram_set = frozenset(ngrams)
    ngram_hash = hash(ngram_set)

    return NameFeatures(
        original_name=name,
        normalized_name=normalized,
        pinyin=full_pinyin,
        pinyin_initial=initials,
        ngrams=ngrams,
        ngram_hash=ngram_hash,
        is_valid=bool(full_pinyin),
    )


# ==================== 生日特征工程 ====================

def standardize_birthday(birthday_input: Union[str, datetime]) -> Tuple[str, int, int, int, int]:
    """标准化生日为YYYYMMDD格式并提取年月日

    Args:
        birthday_input: 生日输入（字符串或datetime对象）

    Returns:
        (YYYYMMDD字符串, 年, 月, 日, 年龄) 元组
    """
    if not birthday_input:
        return "", 0, 0, 0, 0

    # 解析日期
    if isinstance(birthday_input, datetime):
        parsed_date = birthday_input
    else:
        parsed_date = parse_date(birthday_input)

    if not parsed_date:
        return "", 0, 0, 0, 0

    # 格式化
    ymd_str = parsed_date.strftime("%Y%m%d")
    year = parsed_date.year
    month = parsed_date.month
    day = parsed_date.day

    # 计算年龄
    age = 0
    try:
        from .utils import calculate_age
        age = calculate_age(parsed_date) or 0
    except Exception:
        pass

    return ymd_str, year, month, day, age


# ==================== 地址特征工程 ====================

def standardize_address(address: str) -> AddressFeatures:
    """标准化地址并提取行政区划信息

    Args:
        address: 原始地址

    Returns:
        AddressFeatures对象
    """
    if not address:
        return AddressFeatures(is_valid=False)

    # 规范化
    normalized = normalize_chinese(address)

    # 提取行政区划
    levels = extract_address_level(address)

    province = levels.get("province", "")
    city = levels.get("city", "")
    district = levels.get("district", "")

    # 提取省份代码
    province_code = ""
    if province:
        # 提取省份代码（取行政区划代码前两位）
        province_codes = {
            "北京市": "11", "天津市": "12", "河北省": "13", "山西省": "14",
            "内蒙古": "15", "辽宁省": "21", "吉林省": "22", "黑龙江省": "23",
            "上海市": "31", "江苏省": "32", "浙江省": "33", "安徽省": "34",
            "福建省": "35", "江西省": "36", "山东省": "37", "河南省": "41",
            "湖北省": "42", "湖南省": "43", "广东省": "44", "广西": "45",
            "海南省": "46", "重庆市": "50", "四川省": "51", "贵州省": "52",
            "云南省": "53", "西藏": "54", "陕西省": "61", "甘肃省": "62",
            "青海省": "63", "宁夏": "64", "新疆": "65", "台湾省": "71",
        }
        for prov, code in province_codes.items():
            if province.startswith(prov) or prov.startswith(province):
                province_code = code
                break

    # 提取地址关键词（去除行政区划后的地址部分）
    keywords = []
    remaining = address
    for sep in ['省', '市', '区', '县']:
        if sep in remaining:
            parts = remaining.split(sep)
            if len(parts) > 1:
                remaining = parts[1]
    if remaining:
        # 分词（简单按字符分割）
        keywords = [remaining[i:i+2] for i in range(0, min(len(remaining), 10), 2)]

    return AddressFeatures(
        original_address=address,
        normalized_address=normalized,
        province=province,
        city=city,
        district=district,
        province_code=province_code,
        keywords=keywords,
        is_valid=bool(province or city),
    )


# ==================== 电话特征工程 ====================

def standardize_phone(phone: str) -> Tuple[str, str]:
    """标准化电话号码

    Args:
        phone: 原始电话号码

    Returns:
        (规范化电话, 后4位) 元组
    """
    if not phone:
        return "", ""

    # 去除所有非数字字符
    normalized = re.sub(r'\D', '', str(phone))

    # 取后4位
    last4 = normalized[-4:] if len(normalized) >= 4 else normalized

    return normalized, last4


# ==================== 身份证特征工程 ====================

def standardize_id_card(id_card: str) -> Tuple[str, str, bool]:
    """标准化身份证

    Args:
        id_card: 原始身份证号

    Returns:
        (规范化身份证, 省份, 是否有效) 元组
    """
    if not id_card:
        return "", "", False

    # 去除空格
    normalized = id_card.strip().upper()

    # 提取省份
    province = get_province_from_id_card(normalized)

    # 验证有效性
    is_valid, _ = validate_id_card(normalized)

    return normalized, province, is_valid


# ==================== 性别编码 ====================

def encode_gender(gender: str) -> int:
    """编码性别为二值

    Args:
        gender: 性别字符串

    Returns:
        1=男, 0=女, -1=未知
    """
    if not gender:
        return -1

    gender = str(gender).strip()
    if gender in ('男', 'M', 'male', 'MALE', '1'):
        return 1
    elif gender in ('女', 'F', 'female', 'FEMALE', '0'):
        return 0
    return -1


# ==================== 字符串相似度计算 ====================

def jaro_winkler_similarity(s1: str, s2: str) -> float:
    """计算Jaro-Winkler相似度

    Args:
        s1: 字符串1
        s2: 字符串2

    Returns:
        相似度分数 [0, 1]
    """
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0

    try:
        import jellyfish
        return jellyfish.jaro_winkler_similarity(s1, s2)
    except ImportError:
        # 如果没有jellyfish，使用简化实现
        return _simple_jaro_similarity(s1, s2)


def levenshtein_distance(s1: str, s2: str) -> int:
    """计算Levenshtein编辑距离

    Args:
        s1: 字符串1
        s2: 字符串2

    Returns:
        编辑距离
    """
    if not s1:
        return len(s2) if s2 else 0
    if not s2:
        return len(s1)

    try:
        import jellyfish
        return jellyfish.levenshtein_distance(s1, s2)
    except ImportError:
        try:
            import Levenshtein
            return Levenshtein.distance(s1, s2)
        except ImportError:
            return _simple_levenshtein(s1, s2)


def normalized_levenshtein_similarity(s1: str, s2: str) -> float:
    """计算归一化Levenshtein相似度

    Args:
        s1: 字符串1
        s2: 字符串2

    Returns:
        相似度分数 [0, 1]
    """
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0

    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0

    distance = levenshtein_distance(s1, s2)
    return 1.0 - (distance / max_len)


def _simple_jaro_similarity(s1: str, s2: str) -> float:
    """简化版Jaro相似度算法（备用）"""
    if s1 == s2:
        return 1.0

    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0

    match_distance = max(len1, len2) // 2 - 1
    if match_distance < 0:
        match_distance = 0

    s1_matches = [False] * len1
    s2_matches = [False] * len2

    matches = 0
    transpositions = 0

    for i in range(len1):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len2)

        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break

    if matches == 0:
        return 0.0

    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1

    jaro = (matches / len1 + matches / len2 +
            (matches - transpositions / 2) / matches) / 3
    return jaro


def _simple_levenshtein(s1: str, s2: str) -> int:
    """简化版Levenshtein距离算法（备用）"""
    if len(s1) < len(s2):
        return _simple_levenshtein(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


# ==================== 组合特征构建 ====================

def build_combined_key(
    name_features: NameFeatures,
    birthday: str,
    gender: int
) -> str:
    """构建联合索引键

    Args:
        name_features: 姓名特征
        birthday: 生日（YYYYMMDD格式）
        gender: 性别编码

    Returns:
        联合索引键
    """
    parts = [
        name_features.pinyin_initial if name_features.pinyin_initial else "X",
        birthday[:4] if birthday else "0000",  # 年份
        str(gender) if gender >= 0 else "X",
    ]
    return "|".join(parts)


def compute_feature_hash(features: MPIFeatures) -> int:
    """计算特征哈希值（用于快速去重）"""
    hash_parts = [
        features.name_features.pinyin,
        features.birthday,
        str(features.gender),
        features.address_features.province_code,
    ]
    return hash("|".join(hash_parts))


# ==================== 主特征提取函数 ====================

def extract_features(record: Any) -> MPIFeatures:
    """从MPI记录提取完整特征向量

    Args:
        record: MPIRecord对象

    Returns:
        MPIFeatures对象
    """
    # 姓名特征
    name_features = compute_name_features(record.name)

    # 性别编码
    gender = encode_gender(record.gender)

    # 生日特征
    birthday, year, month, day, age = standardize_birthday(
        record.birthday_raw if hasattr(record, 'birthday_raw') else record.birthday
    )

    # 地址特征
    address_features = standardize_address(record.address)

    # 电话特征
    phone_normalized, phone_last4 = standardize_phone(record.phone)

    # 身份证特征
    id_card_normalized, id_card_province, id_card_valid = standardize_id_card(record.id_card)

    # 组合索引键
    combined_key = build_combined_key(name_features, birthday, gender)

    # 特征哈希
    features = MPIFeatures(
        patient_id=record.patient_id,
        name_features=name_features,
        gender=gender,
        birthday=birthday,
        birthday_year=year,
        birthday_month=month,
        birthday_day=day,
        age=age,
        address_features=address_features,
        phone_normalized=phone_normalized,
        phone_last4=phone_last4,
        id_card_normalized=id_card_normalized,
        id_card_province=id_card_province,
        id_card_valid=id_card_valid,
        combined_key=combined_key,
    )
    features.feature_hash = compute_feature_hash(features)

    return features


def batch_extract_features(records: List[Any]) -> List[MPIFeatures]:
    """批量提取特征

    Args:
        records: MPIRecord列表

    Returns:
        MPIFeatures列表
    """
    return [extract_features(r) for r in records]


# ==================== 特征相似度计算 ====================

def compute_name_similarity(f1: NameFeatures, f2: NameFeatures) -> float:
    """计算两个姓名特征的相似度

    Args:
        f1: 姓名特征1
        f2: 姓名特征2

    Returns:
        相似度分数 [0, 1]
    """
    if not f1.is_valid or not f2.is_valid:
        return 0.0

    # 比较首字母
    if f1.pinyin_initial != f2.pinyin_initial:
        # 不同姓氏，直接返回0
        return 0.0

    # 比较全拼
    if f1.pinyin and f2.pinyin:
        pinyin_sim = jaro_winkler_similarity(f1.pinyin, f2.pinyin)
    else:
        pinyin_sim = 0.0

    # 比较n-gram集合的交集
    if f1.ngrams and f2.ngrams:
        set1 = frozenset(f1.ngrams)
        set2 = frozenset(f2.ngrams)
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        ngram_sim = intersection / union if union > 0 else 0.0
    else:
        ngram_sim = 0.0

    # 综合相似度（首字母相同情况下，全拼权重0.7，n-gram权重0.3）
    return 0.7 * pinyin_sim + 0.3 * ngram_sim


def compute_similarity(f1: MPIFeatures, f2: MPIFeatures) -> float:
    """计算两条MPI记录的相似度

    Args:
        f1: 特征向量1
        f2: 特征向量2

    Returns:
        综合相似度分数 [0, 1]
    """
    # 使用配置中的权重
    name_weight = 0.4
    birthday_weight = 0.25
    gender_weight = 0.1
    address_weight = 0.15
    phone_weight = 0.05
    id_card_weight = 0.05

    # 姓名相似度
    name_sim = compute_name_similarity(f1.name_features, f2.name_features)

    # 生日相似度（年份精确匹配，月日允许误差）
    birthday_sim = 0.0
    if f1.birthday and f2.birthday:
        if f1.birthday[:4] == f2.birthday[:4]:  # 同年
            if f1.birthday == f2.birthday:
                birthday_sim = 1.0
            else:
                # 月份和日期的相似度
                m1, d1 = int(f1.birthday[4:6]), int(f1.birthday[6:8])
                m2, d2 = int(f2.birthday[4:6]), int(f2.birthday[6:8])
                month_diff = abs(m1 - m2) / 12.0
                day_diff = abs(d1 - d2) / 31.0
                birthday_sim = 1.0 - (month_diff + day_diff) / 2
                birthday_sim = max(0.0, birthday_sim)
        # 不同年：得分0

    # 性别相似度
    if f1.gender >= 0 and f2.gender >= 0:
        gender_sim = 1.0 if f1.gender == f2.gender else 0.0
    else:
        gender_sim = 0.5  # 未知性别给中等分数

    # 地址相似度（省份代码比较，fallback到城市比较）
    address_sim = 0.0
    pc1, pc2 = f1.address_features.province_code, f2.address_features.province_code
    pv1, pv2 = f1.address_features.province, f2.address_features.province
    ct1, ct2 = f1.address_features.city, f2.address_features.city
    if pc1 and pc2:  # 省份代码都非空
        if pc1 == pc2:
            address_sim = 1.0
    elif pv1 and pv2:  # 省份都非空
        if pv1 == pv2:
            address_sim = 1.0
    elif ct1 and ct2:  # 城市都非空（直辖市等特殊处理）
        if ct1 == ct2:
            address_sim = 0.8  # 城市相同但省份未识别，给0.8

    # 电话相似度
    phone_sim = 0.0
    if f1.phone_normalized and f2.phone_normalized:
        if f1.phone_normalized == f2.phone_normalized:
            phone_sim = 1.0
        elif f1.phone_last4 and f2.phone_last4:
            if f1.phone_last4 == f2.phone_last4:
                phone_sim = 0.8  # 后4位相同

    # 身份证相似度
    id_card_sim = 0.0
    if f1.id_card_normalized and f2.id_card_normalized:
        if f1.id_card_normalized == f2.id_card_normalized:
            id_card_sim = 1.0
        elif f1.id_card_province and f2.id_card_province:
            if f1.id_card_province == f2.id_card_province:
                id_card_sim = 0.5  # 同省份

    # 加权综合
    total_sim = (
        name_weight * name_sim +
        birthday_weight * birthday_sim +
        gender_weight * gender_sim +
        address_weight * address_sim +
        phone_weight * phone_sim +
        id_card_weight * id_card_sim
    )

    return total_sim
