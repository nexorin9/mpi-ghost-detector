"""
MPI幽灵患者检测器 - 合并/拆分建议生成器
基于相似度得分和硬规则过滤结果，生成分类建议（合并/拆分/人工复核）

置信度分级：
- 高置信度（>0.95）：自动建议合并
- 中置信度（0.7-0.95）：需要人工复核
- 低置信度（<0.7）：直接排除

建议类型：
- MERGE：建议合并（同一患者被分配多个ID）
- SPLIT：建议拆分（多个患者使用同一ID）
- REVIEW：需要人工复核
- EXCLUDED：已排除（不相似）
"""
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import json

from .config import ConfidenceConfig, LogConfig
from .features import MPIFeatures, compute_similarity, extract_features
from .lsh_engine import CandidatePair, ClusterResult
from .rules import RuleResult, RuleAction, RuleChain, filter_pairs_by_rules
from .utils import setup_logger

logger = setup_logger(__name__, level=LogConfig.LEVEL)


# ==================== 建议类型枚举 ====================

class SuggestionType(Enum):
    """建议类型枚举"""
    MERGE = "merge"           # 建议合并（同一患者多ID）
    SPLIT = "split"           # 建议拆分（多患者同ID）
    REVIEW = "review"          # 需要人工复核
    EXCLUDED = "excluded"     # 已排除（不相似）


# ==================== 数据类定义 ====================

@dataclass
class ResolutionSuggestion:
    """合并/拆分建议"""
    # 记录对信息
    record_id_1: str = ""           # 记录1 ID
    record_id_2: str = ""           # 记录2 ID

    # 相似度信息
    minhash_similarity: float = 0.0  # MinHash相似度
    feature_similarity: float = 0.0    # 特征相似度
    final_similarity: float = 0.0     # 最终相似度（综合）

    # 建议信息
    suggestion_type: SuggestionType = SuggestionType.EXCLUDED  # 建议类型
    confidence: float = 0.0          # 置信度
    reason: str = ""                 # 建议理由

    # 规则命中信息
    rule_hits: List[Dict[str, Any]] = field(default_factory=list)  # 命中的规则
    is_excluded_by_rules: bool = False  # 是否被硬规则排除

    # 关联信息
    cluster_id: str = ""             # 所属聚类ID

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "record_id_1": self.record_id_1,
            "record_id_2": self.record_id_2,
            "minhash_similarity": round(self.minhash_similarity, 4),
            "feature_similarity": round(self.feature_similarity, 4),
            "final_similarity": round(self.final_similarity, 4),
            "suggestion_type": self.suggestion_type.value,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "rule_hits": self.rule_hits,
            "is_excluded_by_rules": self.is_excluded_by_rules,
            "cluster_id": self.cluster_id,
        }


@dataclass
class ResolutionReport:
    """解析结果报告"""
    total_pairs: int = 0                    # 总候选对数
    merge_suggestions: int = 0              # 合并建议数
    split_suggestions: int = 0              # 拆分建议数
    review_suggestions: int = 0             # 人工复核建议数
    excluded_count: int = 0                # 排除数
    high_confidence_merges: int = 0         # 高置信合并数
    avg_similarity: float = 0.0            # 平均相似度

    # 规则统计
    excluded_by_rules: int = 0              # 被硬规则排除数
    gender_conflict_exclusions: int = 0      # 性别冲突排除数
    birthday_conflict_exclusions: int = 0    # 生日矛盾排除数
    province_mismatch_exclusions: int = 0    # 省份冲突排除数

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "total_pairs": self.total_pairs,
            "merge_suggestions": self.merge_suggestions,
            "split_suggestions": self.split_suggestions,
            "review_suggestions": self.review_suggestions,
            "excluded_count": self.excluded_count,
            "high_confidence_merges": self.high_confidence_merges,
            "avg_similarity": round(self.avg_similarity, 4),
            "excluded_by_rules": self.excluded_by_rules,
            "gender_conflict_exclusions": self.gender_conflict_exclusions,
            "birthday_conflict_exclusions": self.birthday_conflict_exclusions,
            "province_mismatch_exclusions": self.province_mismatch_exclusions,
        }


# ==================== 核心解析器类 ====================

class ResolutionEngine:
    """合并/拆分建议生成引擎"""

    def __init__(
        self,
        high_threshold: float = None,
        medium_threshold: float = None,
        low_threshold: float = None,
    ):
        """初始化解析引擎

        Args:
            high_threshold: 高置信度阈值，默认0.95
            medium_threshold: 中置信度阈值，默认0.7
            low_threshold: 低置信度阈值，默认0.5
        """
        self.high_threshold = high_threshold or ConfidenceConfig.HIGH_CONFIDENCE_THRESHOLD
        self.medium_threshold = medium_threshold or ConfidenceConfig.MEDIUM_CONFIDENCE_THRESHOLD
        self.low_threshold = low_threshold or ConfidenceConfig.LOW_CONFIDENCE_THRESHOLD

        # 存储记录和特征
        self._records: Dict[str, Any] = {}
        self._features: Dict[str, MPIFeatures] = {}

        # 规则链
        self._rule_chain = RuleChain()

        # 结果存储
        self._suggestions: List[ResolutionSuggestion] = []
        self._report: Optional[ResolutionReport] = None

        logger.info(f"ResolutionEngine初始化: 高置信={self.high_threshold}, "
                   f"中置信={self.medium_threshold}, 低置信={self.low_threshold}")

    def load_records(self, records: List[Any]) -> None:
        """加载MPI记录

        Args:
            records: MPI记录列表（MPIRecord对象）
        """
        self._records = {}
        self._features = {}

        for record in records:
            record_id = record.patient_id
            self._records[record_id] = record

            # 提取特征
            try:
                features = extract_features(record)
                self._features[record_id] = features
            except Exception as e:
                logger.warning(f"提取特征失败 {record_id}: {e}")

        logger.info(f"加载了 {len(self._records)} 条记录")

    def process_candidate_pairs(
        self,
        candidate_pairs: List[CandidatePair],
        cluster_id: str = "",
    ) -> List[ResolutionSuggestion]:
        """处理候选相似对，生成建议

        Args:
            candidate_pairs: 候选相似对列表
            cluster_id: 所属聚类ID（可选）

        Returns:
            建议列表
        """
        suggestions = []

        for pair in candidate_pairs:
            suggestion = self._process_pair(pair, cluster_id)
            if suggestion:
                suggestions.append(suggestion)

        self._suggestions = suggestions
        return suggestions

    def _process_pair(
        self,
        pair: CandidatePair,
        cluster_id: str,
    ) -> Optional[ResolutionSuggestion]:
        """处理单个候选对

        Args:
            pair: 候选相似对
            cluster_id: 聚类ID

        Returns:
            建议对象
        """
        record_id_1 = pair.record_id_1
        record_id_2 = pair.record_id_2

        # 获取记录和特征
        record1 = self._records.get(record_id_1)
        record2 = self._records.get(record_id_2)

        if not record1 or not record2:
            logger.warning(f"记录不存在: {record_id_1} or {record_id_2}")
            return None

        features1 = self._features.get(record_id_1)
        features2 = self._features.get(record_id_2)

        if not features1 or not features2:
            logger.warning(f"特征不存在: {record_id_1} or {record_id_2}")
            return None

        # 计算特征相似度
        feature_sim = compute_similarity(features1, features2)

        # 综合相似度（MinHash * 0.3 + 特征 * 0.7）
        final_sim = 0.3 * pair.minhash_similarity + 0.7 * feature_sim

        # 检查硬规则
        rule_results = self._rule_chain.check_pair(record1, record2)
        is_excluded, rule_hits = self._analyze_rule_results(rule_results)

        # 创建建议对象
        suggestion = ResolutionSuggestion(
            record_id_1=record_id_1,
            record_id_2=record_id_2,
            minhash_similarity=pair.minhash_similarity,
            feature_similarity=feature_sim,
            final_similarity=final_sim,
            rule_hits=rule_hits,
            is_excluded_by_rules=is_excluded,
            cluster_id=cluster_id or pair.combined_key,
        )

        # 根据相似度和规则确定建议类型
        if is_excluded:
            suggestion.suggestion_type = SuggestionType.EXCLUDED
            suggestion.confidence = 1.0
            suggestion.reason = self._get_exclusion_reason(rule_hits)
        else:
            suggestion = self._determine_suggestion_type(suggestion, final_sim)

        return suggestion

    def _analyze_rule_results(
        self,
        rule_results: List[RuleResult],
    ) -> Tuple[bool, List[Dict[str, Any]]]:
        """分析规则命中结果

        Args:
            rule_results: 规则结果列表

        Returns:
            (是否排除, 规则命中详情列表) 元组
        """
        is_excluded = False
        rule_hits = []

        for result in rule_results:
            rule_hit = result.to_dict()
            rule_hits.append(rule_hit)

            if result.action == RuleAction.EXCLUDE:
                is_excluded = True

        return is_excluded, rule_hits

    def _get_exclusion_reason(self, rule_hits: List[Dict[str, Any]]) -> str:
        """获取排除理由"""
        if not rule_hits:
            return "不相似"

        reasons = []
        for hit in rule_hits:
            if hit.get("action") == "exclude":
                reasons.append(hit.get("message", ""))

        return "; ".join(reasons) if reasons else "不满足相似条件"

    def _determine_suggestion_type(
        self,
        suggestion: ResolutionSuggestion,
        similarity: float,
    ) -> ResolutionSuggestion:
        """根据相似度确定建议类型

        Args:
            suggestion: 建议对象
            similarity: 相似度分数

        Returns:
            更新后的建议对象
        """
        suggestion.confidence = similarity

        if similarity >= self.high_threshold:
            # 高置信：自动建议合并
            suggestion.suggestion_type = SuggestionType.MERGE
            suggestion.reason = f"高置信度相似（{similarity:.2%}），自动建议合并"
        elif similarity >= self.medium_threshold:
            # 中置信：需要人工复核
            suggestion.suggestion_type = SuggestionType.REVIEW
            suggestion.reason = f"中置信度相似（{similarity:.2%}），建议人工复核"
        else:
            # 低置信：排除
            suggestion.suggestion_type = SuggestionType.EXCLUDED
            suggestion.reason = f"低相似度（{similarity:.2%}），不建议关联"

        return suggestion

    def generate_report(self) -> ResolutionReport:
        """生成解析结果报告

        Returns:
            解析结果报告
        """
        report = ResolutionReport()

        if not self._suggestions:
            return report

        report.total_pairs = len(self._suggestions)

        # 统计各类型建议
        merge_count = 0
        split_count = 0
        review_count = 0
        excluded_count = 0
        high_conf_merge = 0

        similarity_sum = 0.0
        excluded_by_rules = 0
        gender_exclusions = 0
        birthday_exclusions = 0
        province_exclusions = 0

        for s in self._suggestions:
            similarity_sum += s.final_similarity

            if s.suggestion_type == SuggestionType.MERGE:
                merge_count += 1
                if s.confidence >= self.high_threshold:
                    high_conf_merge += 1
            elif s.suggestion_type == SuggestionType.SPLIT:
                split_count += 1
            elif s.suggestion_type == SuggestionType.REVIEW:
                review_count += 1
            else:
                excluded_count += 1

            if s.is_excluded_by_rules:
                excluded_by_rules += 1

            for hit in s.rule_hits:
                rule_type = hit.get("rule_type", "")
                action = hit.get("action", "")
                if action == "exclude":
                    if rule_type == "gender_conflict":
                        gender_exclusions += 1
                    elif rule_type == "birthday_conflict":
                        birthday_exclusions += 1
                    elif rule_type == "province_mismatch":
                        province_exclusions += 1

        report.merge_suggestions = merge_count
        report.split_suggestions = split_count
        report.review_suggestions = review_count
        report.excluded_count = excluded_count
        report.high_confidence_merges = high_conf_merge
        report.avg_similarity = similarity_sum / len(self._suggestions) if self._suggestions else 0.0
        report.excluded_by_rules = excluded_by_rules
        report.gender_conflict_exclusions = gender_exclusions
        report.birthday_conflict_exclusions = birthday_exclusions
        report.province_mismatch_exclusions = province_exclusions

        self._report = report
        return report

    def get_suggestions(
        self,
        suggestion_type: Optional[SuggestionType] = None,
        min_confidence: Optional[float] = None,
    ) -> List[ResolutionSuggestion]:
        """获取建议列表（可过滤）

        Args:
            suggestion_type: 按类型过滤
            min_confidence: 最低置信度过滤

        Returns:
            过滤后的建议列表
        """
        results = self._suggestions

        if suggestion_type:
            results = [s for s in results if s.suggestion_type == suggestion_type]

        if min_confidence is not None:
            results = [s for s in results if s.confidence >= min_confidence]

        return results

    def get_merge_suggestions(self) -> List[ResolutionSuggestion]:
        """获取合并建议列表"""
        return self.get_suggestions(SuggestionType.MERGE)

    def get_review_suggestions(self) -> List[ResolutionSuggestion]:
        """获取人工复核建议列表"""
        return self.get_suggestions(SuggestionType.REVIEW)

    def get_clusters_with_suggestions(
        self,
        clusters: List[ClusterResult],
    ) -> Dict[str, Dict[str, Any]]:
        """按聚类组织建议

        Args:
            clusters: 聚类结果列表

        Returns:
            {cluster_id: {"cluster": ..., "suggestions": [...], "records": [...]}} 字典
        """
        # 构建记录到聚类的映射
        record_to_cluster: Dict[str, str] = {}
        for cluster in clusters:
            for rid in cluster.record_ids:
                record_to_cluster[rid] = cluster.cluster_id

        # 按聚类组织建议
        cluster_suggestions: Dict[str, Dict[str, Any]] = {}

        for suggestion in self._suggestions:
            cluster_id = suggestion.cluster_id
            if not cluster_id:
                # 尝试通过记录ID查找聚类
                cluster_id = record_to_cluster.get(suggestion.record_id_1, "unknown")

            if cluster_id not in cluster_suggestions:
                cluster_suggestions[cluster_id] = {
                    "cluster": None,
                    "suggestions": [],
                    "records": [],
                }

            cluster_suggestions[cluster_id]["suggestions"].append(suggestion)

        # 填充聚类信息
        cluster_map = {c.cluster_id: c for c in clusters}
        for cluster_id, data in cluster_suggestions.items():
            if cluster_id in cluster_map:
                data["cluster"] = cluster_map[cluster_id]
                data["records"] = cluster_map[cluster_id].record_ids

        return cluster_suggestions

    def save_suggestions(self, output_path: Union[str, Path]) -> None:
        """保存建议到文件

        Args:
            output_path: 输出文件路径
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "suggestions": [s.to_dict() for s in self._suggestions],
            "report": self._report.to_dict() if self._report else None,
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"建议已保存到: {output_path}")

    def load_suggestions(self, input_path: Union[str, Path]) -> None:
        """从文件加载建议

        Args:
            input_path: 输入文件路径
        """
        input_path = Path(input_path)

        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self._suggestions = []
        for s_data in data.get("suggestions", []):
            s_data_copy = s_data.copy()
            s_type = s_data_copy.pop("suggestion_type")
            s_data_copy["suggestion_type"] = SuggestionType(s_type)
            self._suggestions.append(ResolutionSuggestion(**s_data_copy))

        if data.get("report"):
            self._report = ResolutionReport(**data["report"])

        logger.info(f"从 {input_path} 加载了 {len(self._suggestions)} 条建议")


# ==================== 便捷函数 ====================

def compute_pair_similarity(
    record1: Any,
    record2: Any,
    features1: Optional[MPIFeatures] = None,
    features2: Optional[MPIFeatures] = None,
) -> Tuple[float, float]:
    """计算两条记录的相似度

    Args:
        record1: 记录1
        record2: 记录2
        features1: 记录1的特征（可选）
        features2: 记录2的特征（可选）

    Returns:
        (特征相似度, 最终相似度) 元组
    """
    if features1 is None:
        features1 = extract_features(record1)
    if features2 is None:
        features2 = extract_features(record2)

    feature_sim = compute_similarity(features1, features2)
    return feature_sim, feature_sim


def resolve_candidate_pairs(
    records: List[Any],
    candidate_pairs: List[CandidatePair],
    clusters: Optional[List[ClusterResult]] = None,
) -> Tuple[List[ResolutionSuggestion], ResolutionReport]:
    """对候选相似对进行解析的便捷函数

    Args:
        records: MPI记录列表
        candidate_pairs: 候选相似对列表
        clusters: 聚类结果列表（可选）

    Returns:
        (建议列表, 解析报告) 元组
    """
    engine = ResolutionEngine()
    engine.load_records(records)

    # 获取聚类ID映射
    cluster_id_map = {}
    if clusters:
        for cluster in clusters:
            for rid in cluster.record_ids:
                cluster_id_map[rid] = cluster.cluster_id

    # 处理每对记录
    suggestions = []
    for pair in candidate_pairs:
        cluster_id = cluster_id_map.get(pair.record_id_1, "")
        suggestion = engine._process_pair(pair, cluster_id)
        if suggestion:
            suggestions.append(suggestion)

    engine._suggestions = suggestions
    report = engine.generate_report()

    return suggestions, report


def filter_by_confidence(
    suggestions: List[ResolutionSuggestion],
    min_confidence: float,
    suggestion_type: Optional[SuggestionType] = None,
) -> List[ResolutionSuggestion]:
    """按置信度过滤建议

    Args:
        suggestions: 建议列表
        min_confidence: 最低置信度
        suggestion_type: 按类型过滤（可选）

    Returns:
        过滤后的建议列表
    """
    results = [s for s in suggestions if s.confidence >= min_confidence]

    if suggestion_type:
        results = [s for s in results if s.suggestion_type == suggestion_type]

    return results


def export_suggestions_to_csv(
    suggestions: List[ResolutionSuggestion],
    output_path: Union[str, Path],
) -> None:
    """导出建议到CSV文件

    Args:
        suggestions: 建议列表
        output_path: 输出文件路径
    """
    import csv

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)

        # 写入表头
        writer.writerow([
            "记录1ID", "记录2ID", "MinHash相似度", "特征相似度", "最终相似度",
            "建议类型", "置信度", "理由", "被规则排除", "聚类ID",
        ])

        # 写入数据
        for s in suggestions:
            writer.writerow([
                s.record_id_1,
                s.record_id_2,
                f"{s.minhash_similarity:.4f}",
                f"{s.feature_similarity:.4f}",
                f"{s.final_similarity:.4f}",
                s.suggestion_type.value,
                f"{s.confidence:.4f}",
                s.reason,
                "是" if s.is_excluded_by_rules else "否",
                s.cluster_id,
            ])

    logger.info(f"建议已导出到: {output_path}")