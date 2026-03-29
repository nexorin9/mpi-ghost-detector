"""
MPI幽灵患者检测器 - 数据加载模块
支持CSV/Excel/数据库加载、字段映射、数据脱敏、数据质量报告
"""
import sqlite3
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
from dataclasses import dataclass, field

from .config import DataConfig, DBConfig, LogConfig
from .utils import mask_text, parse_date, calculate_completeness, setup_logger, ensure_dir

logger = setup_logger(__name__, level=LogConfig.LEVEL)


# ==================== 数据类定义 ====================

@dataclass
class MPIRecord:
    """MPI记录数据类"""
    # 原始字段
    raw_data: Dict[str, Any]

    # 标准字段（统一命名）
    patient_id: str = ""           # 患者ID
    name: str = ""                # 姓名
    gender: str = ""              # 性别
    birthday: str = ""            # 生日 (YYYYMMDD)
    birthday_raw: Any = None      # 生日原始值
    address: str = ""             # 地址
    phone: str = ""               # 电话
    id_card: str = ""             # 身份证
    card_no: str = ""             # 就诊卡号

    # 附加字段（用于去重分析）
    province: str = ""            # 省份（从身份证提取）
    age: Optional[int] = None     # 年龄

    # 元数据
    is_valid: bool = True         # 数据是否有效
    missing_fields: List[str] = field(default_factory=list)  # 缺失字段
    quality_score: float = 1.0   # 质量分数

    @classmethod
    def from_dict(cls, data: Dict[str, Any], field_mapping: Dict[str, List[str]]) -> "MPIRecord":
        """从字典创建MPI记录"""
        # 字段映射
        mapped = cls._map_fields(data, field_mapping)

        # 提取身份证省份
        province = ""
        if mapped.get("身份证"):
            from .utils import get_province_from_id_card
            province = get_province_from_id_card(mapped["身份证"])

        # 解析生日
        birthday_raw = mapped.get("生日")
        birthday_parsed = parse_date(birthday_raw)
        birthday_str = ""
        if birthday_parsed:
            birthday_str = birthday_parsed.strftime("%Y%m%d")

        # 计算年龄
        age = None
        if birthday_parsed:
            from .utils import calculate_age
            age = calculate_age(birthday_parsed)

        # 检测缺失字段
        missing = []
        if not mapped.get("姓名"):
            missing.append("姓名")
        if not mapped.get("性别"):
            missing.append("性别")
        if not mapped.get("生日"):
            missing.append("生日")

        # 计算质量分数
        total_fields = 8  # 总字段数
        filled_fields = total_fields - len(missing)
        quality_score = filled_fields / total_fields

        return cls(
            raw_data=data,
            patient_id=mapped.get("患者ID", ""),
            name=mapped.get("姓名", ""),
            gender=mapped.get("性别", ""),
            birthday_raw=birthday_raw,
            birthday=birthday_str,
            address=mapped.get("地址", ""),
            phone=mapped.get("电话", ""),
            id_card=mapped.get("身份证", ""),
            card_no=mapped.get("就诊卡号", ""),
            province=province,
            age=age,
            missing_fields=missing,
            quality_score=quality_score,
            is_valid=len(missing) < 3,  # 缺失3个以上字段视为无效
        )

    @staticmethod
    def _map_fields(data: Dict[str, Any], field_mapping: Dict[str, List[str]]) -> Dict[str, str]:
        """将原始数据的字段名映射到标准字段名"""
        result = {}
        data_lower = {k.lower(): v for k, v in data.items()}

        for standard_name, aliases in field_mapping.items():
            for alias in aliases:
                if alias.lower() in data_lower:
                    result[standard_name] = data_lower[alias.lower()]
                    break
        return result


@dataclass
class DataQualityReport:
    """数据质量报告"""
    total_records: int = 0
    valid_records: int = 0
    invalid_records: int = 0
    field_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    completeness_by_field: Dict[str, float] = field(default_factory=dict)
    overall_completeness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "total_records": self.total_records,
            "valid_records": self.valid_records,
            "invalid_records": self.invalid_records,
            "field_stats": self.field_stats,
            "completeness_by_field": self.completeness_by_field,
            "overall_completeness": self.overall_completeness,
        }


# ==================== 字段映射配置类 ====================

class FieldMapper:
    """字段映射器"""

    def __init__(self, custom_mapping: Optional[Dict[str, List[str]]] = None):
        """初始化字段映射器

        Args:
            custom_mapping: 自定义字段映射，会与默认映射合并
        """
        self.mappings = DataConfig.FIELD_MAPPINGS.copy()
        if custom_mapping:
            for key, value in custom_mapping.items():
                if key in self.mappings:
                    self.mappings[key].extend(value)
                else:
                    self.mappings[key] = value

    def map_field(self, raw_field_name: str) -> Optional[str]:
        """将原始字段名映射为标准字段名

        Args:
            raw_field_name: 原始字段名

        Returns:
            标准字段名，如果无法映射则返回None
        """
        if not raw_field_name:
            return None

        raw_lower = raw_field_name.lower().strip()
        for standard_name, aliases in self.mappings.items():
            if raw_lower in [a.lower() for a in aliases]:
                return standard_name
        return None

    def get_standard_fields(self) -> List[str]:
        """获取所有标准字段名"""
        return list(self.mappings.keys())

    def get_aliases(self, standard_name: str) -> List[str]:
        """获取某标准字段名的所有别名"""
        return self.mappings.get(standard_name, [])


# ==================== 数据加载器 ====================

class MPILoader:
    """MPI数据加载器"""

    def __init__(self, field_mapper: Optional[FieldMapper] = None):
        """初始化加载器

        Args:
            field_mapper: 字段映射器，默认为新创建的标准映射器
        """
        self.field_mapper = field_mapper or FieldMapper()
        self._records: List[MPIRecord] = []
        self._quality_report: Optional[DataQualityReport] = None

    @property
    def records(self) -> List[MPIRecord]:
        """获取加载的记录列表"""
        return self._records

    @property
    def quality_report(self) -> Optional[DataQualityReport]:
        """获取数据质量报告"""
        return self._quality_report

    def load_csv(self, file_path: Union[str, Path],
                  encoding: str = "utf-8-sig",
                  **kwargs) -> List[MPIRecord]:
        """从CSV文件加载数据

        Args:
            file_path: CSV文件路径
            encoding: 文件编码，默认utf-8-sig（支持带BOM的UTF-8）
            **kwargs: 传递给pandas.read_csv的额外参数

        Returns:
            MPI记录列表
        """
        path = Path(file_path)
        logger.info(f"开始加载CSV文件: {path}")

        try:
            df = pd.read_csv(path, encoding=encoding, **kwargs)
            self._records = self._process_dataframe(df)
            self._quality_report = self._generate_quality_report(df)
            logger.info(f"成功加载 {len(self._records)} 条记录")
            return self._records
        except Exception as e:
            logger.error(f"加载CSV文件失败: {e}")
            raise

    def load_excel(self, file_path: Union[str, Path],
                    sheet_name: Union[str, int] = 0,
                    **kwargs) -> List[MPIRecord]:
        """从Excel文件加载数据

        Args:
            file_path: Excel文件路径
            sheet_name: 工作表名称或索引，默认第一个
            **kwargs: 传递给pandas.read_excel的额外参数

        Returns:
            MPI记录列表
        """
        path = Path(file_path)
        logger.info(f"开始加载Excel文件: {path}, 工作表: {sheet_name}")

        try:
            df = pd.read_excel(path, sheet_name=sheet_name, **kwargs)
            self._records = self._process_dataframe(df)
            self._quality_report = self._generate_quality_report(df)
            logger.info(f"成功加载 {len(self._records)} 条记录")
            return self._records
        except Exception as e:
            logger.error(f"加载Excel文件失败: {e}")
            raise

    def load_sqlite(self, db_path: Union[str, Path],
                    table_name: str,
                    where_clause: Optional[str] = None,
                    **kwargs) -> List[MPIRecord]:
        """从SQLite数据库加载数据

        Args:
            db_path: 数据库文件路径
            table_name: 表名
            where_clause: WHERE条件子句
            **kwargs: 额外参数

        Returns:
            MPI记录列表
        """
        path = Path(db_path)
        logger.info(f"开始从SQLite加载数据: {path}, 表: {table_name}")

        try:
            conn = sqlite3.connect(path)
            query = f"SELECT * FROM {table_name}"
            if where_clause:
                query += f" WHERE {where_clause}"

            df = pd.read_sql_query(query, conn, **kwargs)
            conn.close()

            self._records = self._process_dataframe(df)
            self._quality_report = self._generate_quality_report(df)
            logger.info(f"成功加载 {len(self._records)} 条记录")
            return self._records
        except Exception as e:
            logger.error(f"从SQLite加载数据失败: {e}")
            raise

    def load_dataframe(self, df: pd.DataFrame) -> List[MPIRecord]:
        """从Pandas DataFrame加载数据

        Args:
            df: Pandas DataFrame

        Returns:
            MPI记录列表
        """
        logger.info(f"开始处理DataFrame, 共 {len(df)} 行")
        self._records = self._process_dataframe(df)
        self._quality_report = self._generate_quality_report(df)
        logger.info(f"成功处理 {len(self._records)} 条记录")
        return self._records

    def _process_dataframe(self, df: pd.DataFrame) -> List[MPIRecord]:
        """处理DataFrame，转换为MPI记录列表

        Args:
            df: 原始DataFrame

        Returns:
            MPI记录列表
        """
        records = []
        for idx, row in df.iterrows():
            try:
                # 转换为字典
                row_dict = row.to_dict()
                # 过滤空值
                row_dict = {k: v for k, v in row_dict.items()
                           if pd.notna(v) and str(v).strip()}

                # 创建MPI记录
                record = MPIRecord.from_dict(row_dict, self.field_mapper.mappings)
                records.append(record)
            except Exception as e:
                logger.warning(f"处理第 {idx} 行数据时出错: {e}")
                continue

        return records

    def _generate_quality_report(self, df: pd.DataFrame) -> DataQualityReport:
        """生成数据质量报告

        Args:
            df: 原始DataFrame

        Returns:
            数据质量报告
        """
        total = len(df)
        if total == 0:
            return DataQualityReport()

        # 统计各字段
        field_stats = {}
        completeness = {}

        standard_fields = self.field_mapper.get_standard_fields()

        for std_field in standard_fields:
            aliases = self.field_mapper.get_aliases(std_field)
            # 查找实际存在的列
            actual_col = None
            for col in df.columns:
                if col.lower().strip() in [a.lower() for a in aliases]:
                    actual_col = col
                    break

            if actual_col:
                non_null = df[actual_col].notna().sum()
                null = df[actual_col].isna().sum()
                non_empty = df[actual_col].apply(
                    lambda x: pd.notna(x) and str(x).strip() != ""
                ).sum()

                field_stats[std_field] = {
                    "column_name": actual_col,
                    "non_null_count": int(non_null),
                    "null_count": int(null),
                    "non_empty_count": int(non_empty),
                    "completeness": float(non_empty / total),
                }
                completeness[std_field] = float(non_empty / total)
            else:
                field_stats[std_field] = {
                    "column_name": None,
                    "non_null_count": 0,
                    "null_count": total,
                    "non_empty_count": 0,
                    "completeness": 0.0,
                }
                completeness[std_field] = 0.0

        # 计算整体完整率
        overall = sum(completeness.values()) / len(completeness) if completeness else 0.0

        # 统计有效/无效记录
        valid_count = sum(1 for r in self._records if r.is_valid)

        return DataQualityReport(
            total_records=total,
            valid_records=valid_count,
            invalid_records=total - valid_count,
            field_stats=field_stats,
            completeness_by_field=completeness,
            overall_completeness=overall,
        )


# ==================== 数据脱敏处理 ====================

class DataMasker:
    """数据脱敏处理器"""

    def __init__(self, masking_config: Optional[Dict[str, Dict[str, Any]]] = None):
        """初始化脱敏处理器

        Args:
            masking_config: 脱敏配置，默认使用DataConfig中的配置
        """
        self.config = masking_config or DataConfig.MASKING_CONFIG

    def mask_record(self, record: MPIRecord) -> Dict[str, Any]:
        """对MPI记录进行脱敏处理

        Args:
            record: MPI记录

        Returns:
            脱敏后的数据字典
        """
        return {
            "患者ID": record.patient_id,
            "姓名": self.mask_name(record.name),
            "性别": record.gender,
            "生日": record.birthday,
            "地址": self.mask_address(record.address),
            "电话": self.mask_phone(record.phone),
            "身份证": self.mask_id_card(record.id_card),
            "就诊卡号": record.card_no,
        }

    def mask_name(self, name: str) -> str:
        """脱敏姓名"""
        if not name:
            return ""
        name_config = self.config.get("姓名", {})
        return mask_text(name, "name", **name_config)

    def mask_phone(self, phone: str) -> str:
        """脱敏电话"""
        if not phone:
            return ""
        phone_config = self.config.get("电话", {})
        return mask_text(str(phone), "phone", **phone_config)

    def mask_id_card(self, id_card: str) -> str:
        """脱敏身份证"""
        if not id_card:
            return ""
        id_card_config = self.config.get("身份证", {})
        return mask_text(str(id_card), "id_card", **id_card_config)

    def mask_address(self, address: str) -> str:
        """脱敏地址"""
        if not address:
            return ""
        address_config = self.config.get("地址", {})
        return mask_text(str(address), "address", **address_config)


# ==================== 便捷函数 ====================

def load_mpi_data(file_path: Union[str, Path],
                   file_type: Optional[str] = None,
                   **kwargs) -> Tuple[List[MPIRecord], DataQualityReport]:
    """便捷函数：加载MPI数据

    Args:
        file_path: 文件路径
        file_type: 文件类型，可选csv/xlsx/xls/db/sqlite，默认自动推断
        **kwargs: 传递给加载器的额外参数

    Returns:
        (记录列表, 数据质量报告) 元组
    """
    loader = MPILoader()

    path = Path(file_path)
    if file_type:
        ext = file_type.lower()
    else:
        ext = path.suffix.lower().lstrip(".")

    if ext in ("csv",):
        loader.load_csv(path, **kwargs)
    elif ext in ("xlsx", "xls"):
        loader.load_excel(path, **kwargs)
    elif ext in ("db", "sqlite"):
        table_name = kwargs.pop("table_name", "mpi")
        loader.load_sqlite(path, table_name, **kwargs)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

    return loader.records, loader.quality_report


def mask_mpi_record(record: MPIRecord) -> Dict[str, Any]:
    """便捷函数：脱敏单条MPI记录"""
    masker = DataMasker()
    return masker.mask_record(record)


def generate_quality_report(records: List[MPIRecord]) -> DataQualityReport:
    """便捷函数：从记录列表生成质量报告

    Args:
        records: MPI记录列表

    Returns:
        数据质量报告
    """
    report = DataQualityReport()
    report.total_records = len(records)
    report.valid_records = sum(1 for r in records if r.is_valid)
    report.invalid_records = report.total_records - report.valid_records

    # 统计各字段
    fields = ["姓名", "性别", "生日", "地址", "电话", "身份证", "患者ID", "就诊卡号"]
    for field in fields:
        non_empty = sum(1 for r in records if getattr(r, _field_to_attr(field)) and
                       str(getattr(r, _field_to_attr(field))).strip())
        completeness = non_empty / report.total_records if report.total_records > 0 else 0
        report.completeness_by_field[field] = completeness
        report.field_stats[field] = {
            "non_empty_count": non_empty,
            "completeness": completeness,
        }

    report.overall_completeness = sum(report.completeness_by_field.values()) / len(fields)

    return report


def _field_to_attr(field: str) -> str:
    """将字段名转换为属性名"""
    mapping = {
        "姓名": "name",
        "性别": "gender",
        "生日": "birthday",
        "地址": "address",
        "电话": "phone",
        "身份证": "id_card",
        "患者ID": "patient_id",
        "就诊卡号": "card_no",
    }
    return mapping.get(field, field)