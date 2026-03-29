"""
MPI幽灵患者检测器 - 硬规则过滤模块
用于过滤LSH聚类产生的候选对，排除不可能是同一患者的记录对

硬规则是确定性的过滤器，基于明确的业务逻辑：
- 性别冲突：同一患者两条记录性别不一致 → 一定不是同一人
- 生日矛盾：同一患者两条记录生日相差超过1年 → 一定不是同一人
- 身份证校验：身份证格式/校验位错误 → 该字段不参与比对
- 行政区划冲突：地址省份与身份证省份不一致 → 需要人工核实

注意：硬规则不依赖相似度阈值，而是基于业务逻辑的确定性判断
"""
import logging
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum

from .config import RulesConfig, LogConfig
from .utils import (
    parse_date, date_diff_days, validate_id_card,
    get_province_from_id_card, extract_address_level,
    setup_logger
)
from .features import encode_gender

logger = setup_logger(__name__, level=LogConfig.LEVEL)


# ==================== 规则命中结果枚举 ====================

class RuleType(Enum):
    """规则类型枚举"""
    GENDER_CONFLICT = "gender_conflict"           # 性别冲突
    BIRTHDAY_CONFLICT = "birthday_conflict"       # 生日矛盾
    ID_CARD_INVALID = "id_card_invalid"           # 身份证无效
    ID_CARD_CONFLICT = "id_card_conflict"        # 身份证冲突
    PROVINCE_MISMATCH = "province_mismatch"       # 省份不匹配


class RuleAction(Enum):
    """规则动作枚举"""
    EXCLUDE = "exclude"           # 排除（不是同一患者）
    FLAG = "flag"                 # 标记（需要人工核实）
    PASS = "pass"                 # 通过


# ==================== 数据类定义 ====================

@dataclass
class RuleResult:
    """规则命中结果"""
    rule_type: RuleType                    # 规则类型
    rule_name: str                         # 规则名称
    action: RuleAction                     # 动作
    message: str                           # 说明信息
    details: Dict[str, Any] = field(default_factory=dict)  # 详细信息

    def is_excluded(self) -> bool:
        """是否应该排除该记录对"""
        return self.action == RuleAction.EXCLUDE

    def is_flagged(self) -> bool:
        """是否需要标记人工核实"""
        return self.action == RuleAction.FLAG

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "rule_type": self.rule_type.value,
            "rule_name": self.rule_name,
            "action": self.action.value,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class RuleHitReport:
    """规则命中统计报告"""
    total_pairs_checked: int = 0           # 检查的记录对总数
    excluded_by_gender: int = 0            # 性别冲突排除数
    excluded_by_birthday: int = 0          # 生日矛盾排除数
    excluded_by_id_card: int = 0           # 身份证无效排除数
    flagged_by_id_card: int = 0            # 身份证冲突标记数
    flagged_by_province: int = 0           # 省份不匹配标记数
    passed_pairs: int = 0                 # 通过的记录对数

    def add_result(self, result: RuleResult):
        """添加规则结果"""
        self.total_pairs_checked += 1
        if result.rule_type == RuleType.GENDER_CONFLICT:
            self.excluded_by_gender += 1
        elif result.rule_type == RuleType.BIRTHDAY_CONFLICT:
            self.excluded_by_birthday += 1
        elif result.rule_type == RuleType.ID_CARD_INVALID:
            self.excluded_by_id_card += 1
        elif result.rule_type == RuleType.ID_CARD_CONFLICT:
            self.flagged_by_id_card += 1
        elif result.rule_type == RuleType.PROVINCE_MISMATCH:
            self.flagged_by_province += 1

        if result.action == RuleAction.PASS:
            self.passed_pairs += 1

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "total_pairs_checked": self.total_pairs_checked,
            "excluded_by_gender": self.excluded_by_gender,
            "excluded_by_birthday": self.excluded_by_birthday,
            "excluded_by_id_card": self.excluded_by_id_card,
            "flagged_by_id_card": self.flagged_by_id_card,
            "flagged_by_province": self.flagged_by_province,
            "passed_pairs": self.passed_pairs,
            "exclusion_rate": f"{self.excluded_by_gender + self.excluded_by_birthday + self.excluded_by_id_card} / {self.total_pairs_checked}" if self.total_pairs_checked > 0 else "0/0",
            "flag_rate": f"{self.flagged_by_id_card + self.flagged_by_province} / {self.total_pairs_checked}" if self.total_pairs_checked > 0 else "0/0",
        }


# ==================== 硬规则实现 ====================

class GenderConflictRule:
    """性别冲突规则

    业务逻辑：同一患者不可能同时是男性和女性
    如果两条记录性别冲突，则一定不是同一患者
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and RulesConfig.GENDER_CONFLICT_ENABLED
        self.rule_name = "性别冲突规则"

    def check(self, record1: Any, record2: Any) -> Optional[RuleResult]:
        """检查性别冲突

        Args:
            record1: 记录1（MPIRecord对象或包含gender属性的字典）
            record2: 记录2

        Returns:
            RuleResult如果冲突，否则None
        """
        if not self.enabled:
            return None

        # 获取性别（支持字段名不统一的情况）
        gender1 = self._get_gender(record1)
        gender2 = self._get_gender(record2)

        # 任一性别未知则无法判断
        if gender1 < 0 or gender2 < 0:
            return None

        # 性别冲突
        if gender1 != gender2:
            gender1_str = "男" if gender1 == 1 else "女"
            gender2_str = "男" if gender2 == 1 else "女"
            return RuleResult(
                rule_type=RuleType.GENDER_CONFLICT,
                rule_name=self.rule_name,
                action=RuleAction.EXCLUDE,
                message=f"性别冲突：记录1为{gender1_str}，记录2为{gender2_str}，不可能是同一患者",
                details={
                    "record1_gender": gender1_str,
                    "record2_gender": gender2_str,
                }
            )

        return None

    def _get_gender(self, record: Any) -> int:
        """获取记录性别编码"""
        if hasattr(record, 'gender'):
            return encode_gender(record.gender)
        elif isinstance(record, dict):
            return encode_gender(record.get('gender', ''))
        return -1


class BirthdayConflictRule:
    """生日矛盾规则

    业务逻辑：同一患者在不同时间点的生日记录应该一致
    如果两条记录生日相差超过配置天数（默认365天），则可能不是同一患者
    注意：考虑闰年、生日修改（如2/29出生者可能在非闰年记录为2/28）
    """

    def __init__(self, max_diff_days: int = None, enabled: bool = True):
        self.enabled = enabled
        self.max_diff_days = max_diff_days or RulesConfig.BIRTHDAY_MAX_DIFF_DAYS
        self.rule_name = "生日矛盾规则"

    def check(self, record1: Any, record2: Any) -> Optional[RuleResult]:
        """检查生日矛盾

        Args:
            record1: 记录1
            record2: 记录2

        Returns:
            RuleResult如果矛盾，否则None
        """
        if not self.enabled:
            return None

        # 获取生日
        birthday1 = self._get_birthday(record1)
        birthday2 = self._get_birthday(record2)

        # 任一生日为空则无法判断
        if not birthday1 or not birthday2:
            return None

        # 计算天数差
        diff_days = date_diff_days(birthday1, birthday2)

        # 无法计算天数差（日期解析失败）
        if diff_days is None:
            return None

        # 超过阈值，排除
        if diff_days > self.max_diff_days:
            # 估算年份差
            years_diff = diff_days / 365.0
            return RuleResult(
                rule_type=RuleType.BIRTHDAY_CONFLICT,
                rule_name=self.rule_name,
                action=RuleAction.EXCLUDE,
                message=f"生日矛盾：两条记录生日相差{diff_days}天（约{years_diff:.1f}年），超过{self.max_diff_days}天阈值",
                details={
                    "birthday1": birthday1,
                    "birthday2": birthday2,
                    "diff_days": diff_days,
                    "max_allowed_days": self.max_diff_days,
                }
            )

        return None

    def _get_birthday(self, record: Any) -> str:
        """获取记录生日（YYYYMMDD格式）"""
        if hasattr(record, 'birthday'):
            # 如果是YYYYMMDD格式字符串
            birthday = record.birthday
            if birthday and len(str(birthday)) == 8:
                return str(birthday)
            # 如果是datetime对象
            if hasattr(record, 'birthday_raw') and record.birthday_raw:
                parsed = parse_date(record.birthday_raw)
                if parsed:
                    return parsed.strftime("%Y%m%d")
        elif isinstance(record, dict):
            birthday = record.get('birthday', '')
            if birthday and len(str(birthday)) == 8:
                return str(birthday)
        return ""


class IDCardValidationRule:
    """身份证校验规则

    业务逻辑：
    - 身份证格式必须正确（15位或18位，校验位验证）
    - 如果身份证无效，该字段不参与比对
    - 如果两条记录的身份证相同但姓名不同，标记为需要人工核实（可能存在冒用）
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and RulesConfig.ID_CARD_CHECK_ENABLED
        self.rule_name = "身份证校验规则"

    def check(self, record1: Any, record2: Any) -> Optional[RuleResult]:
        """检查身份证有效性

        Args:
            record1: 记录1
            record2: 记录2

        Returns:
            RuleResult如果有无效身份证（排除），如果有冲突（标记），否则None
        """
        if not self.enabled:
            return None

        id_card1 = self._get_id_card(record1)
        id_card2 = self._get_id_card(record2)

        # 两条记录都没有身份证，无法判断
        if not id_card1 and not id_card2:
            return None

        # 检查每条记录的身份证有效性
        invalid1, _ = self._validate_id_card(id_card1)
        invalid2, _ = self._validate_id_card(id_card2)

        # 如果两条记录的身份证相同（即使是无效的），不排除（相同身份证是强信号）
        if id_card1 and id_card2 and id_card1 == id_card2:
            # 检查姓名是否相同来判断是否可能存在冒用
            name1 = self._get_name(record1)
            name2 = self._get_name(record2)
            if name1 and name2 and name1 != name2:
                # 同一身份证号但姓名不同，可能是冒用，标记人工核实
                return RuleResult(
                    rule_type=RuleType.ID_CARD_CONFLICT,
                    rule_name=self.rule_name,
                    action=RuleAction.FLAG,
                    message=f"身份证冲突：相同证件号但姓名不同（{name1} vs {name2}），可能存在冒用情况",
                    details={
                        "id_card": self._mask_id_card(id_card1),
                        "name1": name1,
                        "name2": name2,
                    }
                )
            # 姓名也相同，不排除（可能是同一人，只是身份证校验位未更新）
            return None

        # 如果任一身份证无效（格式错误或校验位错误），排除
        if invalid1 or invalid2:
            msg_parts = []
            if invalid1:
                msg_parts.append(f"记录1身份证无效")
            if invalid2:
                msg_parts.append(f"记录2身份证无效")
            return RuleResult(
                rule_type=RuleType.ID_CARD_INVALID,
                rule_name=self.rule_name,
                action=RuleAction.EXCLUDE,
                message="，".join(msg_parts),
                details={
                    "record1_id_card": self._mask_id_card(id_card1),
                    "record2_id_card": self._mask_id_card(id_card2),
                    "record1_invalid": invalid1,
                    "record2_invalid": invalid2,
                }
            )

        return None

    def _get_id_card(self, record: Any) -> str:
        """获取身份证号"""
        if hasattr(record, 'id_card'):
            return str(record.id_card).strip().upper()
        elif isinstance(record, dict):
            return str(record.get('id_card', '')).strip().upper()
        return ""

    def _get_name(self, record: Any) -> str:
        """获取姓名"""
        if hasattr(record, 'name'):
            return record.name
        elif isinstance(record, dict):
            return record.get('name', '')
        return ""

    def _validate_id_card(self, id_card: str) -> Tuple[bool, str]:
        """验证身份证，返回(是否无效, 错误信息)"""
        if not id_card:
            return False, ""  # 空身份证不视为无效
        is_valid, msg = validate_id_card(id_card)
        return not is_valid, msg  # invert: validate returns (is_valid, ...), but we need (is_invalid, ...)

    def _mask_id_card(self, id_card: str) -> str:
        """脱敏身份证号"""
        if not id_card or len(id_card) < 8:
            return id_card
        return id_card[:6] + "****" + id_card[-4:]


class ProvinceMismatchRule:
    """行政区划冲突规则

    业务逻辑：
    - 患者的常住地址省份应该与身份证省份一致（考虑迁移情况，给予一定容错）
    - 如果地址省份与身份证省份明确不同，标记为需要人工核实
    - 不同省级行政区划下的患者（根据地址判断）基本不可能是同一人
    """

    # 直辖市列表（身份证省份与地址省份名称不同但实际是同一地区）
    DIRECT_CITIES = {"北京市", "天津市", "上海市", "重庆市"}

    def __init__(self, strict: bool = None, enabled: bool = True):
        self.enabled = enabled
        # strict=True时不同省份直接排除，strict=False时标记人工核实
        self.strict = strict if strict is not None else False
        self.rule_name = "行政区划冲突规则"

    def check(self, record1: Any, record2: Any) -> Optional[RuleResult]:
        """检查省份冲突

        Args:
            record1: 记录1
            record2: 记录2

        Returns:
            RuleResult如果有省份冲突，否则None
        """
        if not self.enabled:
            return None

        # 获取身份证省份
        id_card1 = self._get_id_card(record1)
        id_card2 = self._get_id_card(record2)

        province1_id = get_province_from_id_card(id_card1) if id_card1 else ""
        province2_id = get_province_from_id_card(id_card2) if id_card2 else ""

        # 获取地址省份
        province1_addr = self._get_province_from_address(record1)
        province2_addr = self._get_province_from_address(record2)

        # 如果能提取到地址省份，检查内部一致性
        if province1_addr and not self._provinces_match(province1_id, province1_addr):
            # 地址省份与身份证省份不匹配
            action = RuleAction.EXCLUDE if self.strict else RuleAction.FLAG
            return RuleResult(
                rule_type=RuleType.PROVINCE_MISMATCH,
                rule_name=self.rule_name,
                action=action,
                message=f"记录1省份冲突：身份证省份为{province1_id}，地址省份为{province1_addr}",
                details={
                    "record1_id_province": province1_id,
                    "record1_address_province": province1_addr,
                }
            )

        if province2_addr and not self._provinces_match(province2_id, province2_addr):
            action = RuleAction.EXCLUDE if self.strict else RuleAction.FLAG
            return RuleResult(
                rule_type=RuleType.PROVINCE_MISMATCH,
                rule_name=self.rule_name,
                action=action,
                message=f"记录2省份冲突：身份证省份为{province2_id}，地址省份为{province2_addr}",
                details={
                    "record2_id_province": province2_id,
                    "record2_address_province": province2_addr,
                }
            )

        # 检查两条记录之间的省份一致性
        # 如果两条记录都有身份证省份且不同，基本可以排除同一人
        if province1_id and province2_id and province1_id != province2_id:
            # 即使地址提取不完整，也能通过身份证省份差异判断
            # 但需要排除直辖市特殊情况的误判
            if not self._maybe_same_province(province1_id, province2_id):
                return RuleResult(
                    rule_type=RuleType.PROVINCE_MISMATCH,
                    rule_name=self.rule_name,
                    action=RuleAction.EXCLUDE,
                    message=f"省份冲突：记录1身份证省份{province1_id}，记录2身份证省份{province2_id}，不同省级行政区划基本不可能是同一人",
                    details={
                        "record1_province": province1_id,
                        "record2_province": province2_id,
                    }
                )

        return None

    def _maybe_same_province(self, p1: str, p2: str) -> bool:
        """判断两个省份名称是否可能是同一省份（考虑提取不准确的情况）"""
        if not p1 or not p2:
            return True  # 缺少信息，无法判断

        # 清理比较
        p1_clean = p1.replace("省", "").replace("市", "").replace("自治区", "")
        p2_clean = p2.replace("省", "").replace("市", "").replace("自治区", "")

        # 完全相同
        if p1_clean == p2_clean:
            return True

        # 相邻省份误判的情况（简化处理）
        # 例如：北京市 vs 河北省（不太可能混淆）

        return False

    def _provinces_match(self, province_id: str, province_addr: str) -> bool:
        """判断身份证省份与地址省份是否匹配"""
        if not province_id or not province_addr:
            return True  # 缺少任一信息则无法判断

        # 完全相同
        if province_id == province_addr:
            return True

        # 直辖市特殊处理：北京市/北京
        if province_id in self.DIRECT_CITIES:
            # 去掉"市"后缀后比较
            addr_without_city = province_addr.replace("市", "").replace("省", "")
            if province_id.replace("市", "") == addr_without_city:
                return True

        # 广西壮族自治区 -> 广西
        province_id_clean = province_id.replace("壮族自治区", "").replace("回族自治区", "").replace("自治区", "")
        province_addr_clean = province_addr.replace("市", "").replace("省", "")

        if province_id_clean in province_addr_clean or province_addr_clean in province_id_clean:
            return True

        return False

    def _get_id_card(self, record: Any) -> str:
        """获取身份证号"""
        if hasattr(record, 'id_card'):
            return str(record.id_card).strip().upper()
        elif isinstance(record, dict):
            return str(record.get('id_card', '')).strip().upper()
        return ""

    def _get_province_from_address(self, record: Any) -> str:
        """从地址提取省份"""
        address = ""
        if hasattr(record, 'address'):
            address = record.address
        elif isinstance(record, dict):
            address = record.get('address', '')

        if not address:
            return ""

        # 使用extract_address_level提取省份
        levels = extract_address_level(address)
        return levels.get('province', '')


# ==================== 规则链式执行器 ====================

class RuleChain:
    """规则链式执行器

    负责按顺序执行所有硬规则，并生成统计报告
    """

    def __init__(self):
        self.rules: List[Tuple[Callable, str]] = []
        self.report = RuleHitReport()
        self._build_default_chain()

    def _build_default_chain(self):
        """构建默认规则链"""
        # 按判断确定性排序：先排除明确的，再标记需要核实的
        self.add_rule(GenderConflictRule(), "性别冲突规则")
        self.add_rule(BirthdayConflictRule(), "生日矛盾规则")
        self.add_rule(IDCardValidationRule(), "身份证校验规则")
        self.add_rule(ProvinceMismatchRule(), "行政区划冲突规则")

    def add_rule(self, rule: Any, rule_name: str = ""):
        """添加规则到链中

        Args:
            rule: 规则对象（需实现check方法）
            rule_name: 规则名称
        """
        if not rule_name:
            rule_name = getattr(rule, 'rule_name', rule.__class__.__name__)
        self.rules.append((rule, rule_name))

    def check_pair(self, record1: Any, record2: Any) -> List[RuleResult]:
        """检查记录对

        Args:
            record1: 记录1
            record2: 记录2

        Returns:
            RuleResult列表，如果所有规则都通过则返回空列表
        """
        results = []

        for rule, rule_name in self.rules:
            try:
                result = rule.check(record1, record2)
                if result:
                    results.append(result)
                    self.report.add_result(result)

                    # 如果是EXCLUDE动作，直接返回（不需要继续检查其他规则）
                    if result.is_excluded():
                        return results
            except Exception as e:
                logger.warning(f"规则{rule_name}执行出错: {e}")

        if not results:
            self.report.passed_pairs += 1

        return results

    def check_pairs(self, pairs: List[Tuple[Any, Any]]) -> Dict[str, List[Dict]]:
        """批量检查记录对

        Args:
            pairs: [(记录1, 记录2), ...] 列表

        Returns:
            {
                "excluded": [排除的记录对详情],
                "flagged": [标记的记录对详情],
                "passed": [通过的记录对索引],
            }
        """
        excluded = []
        flagged = []
        passed_indices = []

        for idx, (r1, r2) in enumerate(pairs):
            results = self.check_pair(r1, r2)

            if not results:
                passed_indices.append(idx)
            else:
                has_exclusion = any(r.is_excluded() for r in results)
                has_flag = any(r.is_flagged() for r in results)

                pair_info = {
                    "pair_index": idx,
                    "record1_id": self._get_record_id(r1),
                    "record2_id": self._get_record_id(r2),
                    "results": [r.to_dict() for r in results],
                }

                if has_exclusion:
                    excluded.append(pair_info)
                if has_flag:
                    flagged.append(pair_info)

        return {
            "excluded": excluded,
            "flagged": flagged,
            "passed": passed_indices,
        }

    def get_report(self) -> RuleHitReport:
        """获取规则命中统计报告"""
        return self.report

    def reset_report(self):
        """重置报告"""
        self.report = RuleHitReport()

    def _get_record_id(self, record: Any) -> str:
        """获取记录ID"""
        if hasattr(record, 'patient_id'):
            return record.patient_id
        elif isinstance(record, dict):
            return record.get('patient_id', record.get('id', ''))
        return ""


# ==================== 便捷函数 ====================

def check_gender_conflict(record1: Any, record2: Any) -> Optional[RuleResult]:
    """便捷函数：检查性别冲突"""
    rule = GenderConflictRule()
    return rule.check(record1, record2)


def check_birthday_conflict(record1: Any, record2: Any) -> Optional[RuleResult]:
    """便捷函数：检查生日矛盾"""
    rule = BirthdayConflictRule()
    return rule.check(record1, record2)


def check_id_card_validation(record1: Any, record2: Any) -> Optional[RuleResult]:
    """便捷函数：检查身份证有效性"""
    rule = IDCardValidationRule()
    return rule.check(record1, record2)


def check_province_mismatch(record1: Any, record2: Any) -> Optional[RuleResult]:
    """便捷函数：检查省份冲突"""
    rule = ProvinceMismatchRule()
    return rule.check(record1, record2)


def run_rule_chain(record1: Any, record2: Any) -> Tuple[List[RuleResult], RuleHitReport]:
    """便捷函数：运行完整规则链

    Args:
        record1: 记录1
        record2: 记录2

    Returns:
        (规则结果列表, 统计报告) 元组
    """
    chain = RuleChain()
    results = chain.check_pair(record1, record2)
    return results, chain.get_report()


def filter_pairs_by_rules(pairs: List[Tuple[Any, Any]]) -> Tuple[List, List, List]:
    """便捷函数：批量过滤记录对

    Args:
        pairs: [(记录1, 记录2), ...] 列表

    Returns:
        (排除的记录对, 标记的记录对, 通过的记录对) 元组
    """
    chain = RuleChain()
    filtered = chain.check_pairs(pairs)

    # 转换为原始格式
    excluded = []
    for item in filtered["excluded"]:
        idx = item["pair_index"]
        excluded.append(pairs[idx])

    flagged = []
    for item in filtered["flagged"]:
        idx = item["pair_index"]
        flagged.append(pairs[idx])

    passed = [pairs[idx] for idx in filtered["passed"]]

    return excluded, flagged, passed