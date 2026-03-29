"""
MPI幽灵患者检测器 - HTML报告生成器
使用Jinja2模板引擎生成可视化的检测报告
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import ReportConfig, LogConfig
from .loader import DataQualityReport, MPIRecord
from .lsh_engine import ClusteringReport, ClusterResult
from .resolver import ResolutionReport, ResolutionSuggestion
from .utils import setup_logger

logger = setup_logger(__name__, level=LogConfig.LEVEL)


class HTMLReporter:
    """HTML报告生成器"""

    def __init__(self, template_path: Optional[Union[str, Path]] = None):
        """初始化报告生成器

        Args:
            template_path: 模板文件路径，默认使用templates/report.html
        """
        if template_path:
            template_dir = Path(template_path).parent
            template_file = Path(template_path).name
        else:
            template_dir = ReportConfig.TEMPLATE_DIR
            template_file = "report.html"

        self.env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            autoescape=select_autoescape(['html', 'xml']),
        )
        self.template = self.env.get_template(template_file)
        logger.info(f"报告生成器初始化完成，模板: {template_dir}/{template_file}")

    def generate_report(
        self,
        data_overview: Dict[str, Any],
        cluster_report: ClusteringReport,
        clusters: List[ClusterResult],
        suggestion_report: ResolutionReport,
        suggestions: List[ResolutionSuggestion],
        output_path: Union[str, Path],
        data_source: str = "未知",
    ) -> None:
        """生成完整的HTML报告

        Args:
            data_overview: 数据概览信息（含DataQualityReport数据）
            cluster_report: 聚类统计报告
            clusters: 聚类结果列表
            suggestion_report: 建议统计报告
            suggestions: 建议列表
            output_path: 输出文件路径
            data_source: 数据来源描述
        """
        logger.info("开始生成HTML报告...")

        # 准备报告数据
        report_data = self._prepare_report_data(
            data_overview,
            cluster_report,
            clusters,
            suggestion_report,
            suggestions,
            data_source,
        )

        # 渲染模板
        html_content = self.template.render(**report_data)

        # 保存文件
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        logger.info(f"HTML报告已生成: {output_path}")

    def _prepare_report_data(
        self,
        data_overview: Dict[str, Any],
        cluster_report: ClusteringReport,
        clusters: List[ClusterResult],
        suggestion_report: ResolutionReport,
        suggestions: List[ResolutionSuggestion],
        data_source: str,
    ) -> Dict[str, Any]:
        """准备报告渲染所需的数据

        Args:
            data_overview: 数据概览
            cluster_report: 聚类报告
            clusters: 聚类列表
            suggestion_report: 建议报告
            suggestions: 建议列表
            data_source: 数据来源

        Returns:
            渲染数据字典
        """
        # 数据概览统计
        stats = {
            "total_records": data_overview.get("total_records", 0),
            "valid_records": data_overview.get("valid_records", 0),
            "invalid_records": data_overview.get("invalid_records", 0),
            "overall_completeness": round(
                data_overview.get("overall_completeness", 0) * 100, 1
            ),
        }

        # 字段完整率
        field_completeness = data_overview.get("completeness_by_field", {})

        # 聚类统计
        cluster_stats = {
            "total_clusters": cluster_report.total_clusters,
            "singleton_clusters": cluster_report.singleton_clusters,
            "non_singleton_clusters": cluster_report.non_singleton_clusters,
            "max_cluster_size": cluster_report.max_cluster_size,
            "avg_cluster_size": round(cluster_report.avg_cluster_size, 2),
            "candidate_pairs_count": cluster_report.candidate_pairs_count,
        }

        # 聚类规模分布（用于直方图）
        cluster_size_distribution = self._calculate_cluster_size_distribution(clusters)

        # 建议统计
        suggestion_stats = {
            "merge_count": suggestion_report.merge_suggestions,
            "split_count": suggestion_report.split_suggestions,
            "review_count": suggestion_report.review_suggestions,
            "excluded_count": suggestion_report.excluded_count,
        }

        high_confidence_merges = suggestion_report.high_confidence_merges

        # 建议详情（转换为字典）
        suggestion_list = [s.to_dict() for s in suggestions[:100]]  # 限制最多100条

        # 规则命中统计
        rule_stats = self._prepare_rule_stats(suggestion_report)

        # 预期效果
        expected_effect = self._calculate_expected_effect(
            suggestion_report, cluster_report
        )

        return {
            "report_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data_source": data_source,
            "stats": stats,
            "field_completeness": field_completeness,
            "cluster_stats": cluster_stats,
            "cluster_size_distribution": cluster_size_distribution,
            "suggestion_stats": suggestion_stats,
            "high_confidence_merges": high_confidence_merges,
            "suggestions": suggestion_list,
            "rule_stats": rule_stats,
            "expected_effect": expected_effect,
        }

    def _calculate_cluster_size_distribution(
        self, clusters: List[ClusterResult]
    ) -> List[int]:
        """计算聚类规模分布（用于直方图）

        Args:
            clusters: 聚类列表

        Returns:
            各规模的聚类数量列表 [size_1, size_2, ..., size_10+]
        """
        # 统计各规模的聚类数量
        size_counts: Dict[int, int] = {}
        for cluster in clusters:
            size = cluster.size
            if size in size_counts:
                size_counts[size] += 1
            else:
                size_counts[size] = 1

        # 转换为列表（1-9条为单个槽，10+条为一个槽）
        distribution = []
        for size in range(1, 11):
            if size < 10:
                distribution.append(size_counts.get(size, 0))
            else:
                # 10+条的都计入最后一个槽
                count_10_plus = sum(v for k, v in size_counts.items() if k >= 10)
                distribution.append(count_10_plus)

        return distribution

    def _prepare_rule_stats(
        self, suggestion_report: ResolutionReport
    ) -> List[Dict[str, Any]]:
        """准备规则命中统计数据

        Args:
            suggestion_report: 建议报告

        Returns:
            规则统计列表
        """
        stats = []

        if suggestion_report.gender_conflict_exclusions > 0:
            stats.append({
                "rule_type": "性别冲突",
                "count": suggestion_report.gender_conflict_exclusions,
            })

        if suggestion_report.birthday_conflict_exclusions > 0:
            stats.append({
                "rule_type": "生日矛盾",
                "count": suggestion_report.birthday_conflict_exclusions,
            })

        if suggestion_report.province_mismatch_exclusions > 0:
            stats.append({
                "rule_type": "省份不匹配",
                "count": suggestion_report.province_mismatch_exclusions,
            })

        if suggestion_report.excluded_by_rules > 0:
            stats.append({
                "rule_type": "其他硬规则排除",
                "count": suggestion_report.excluded_by_rules,
            })

        return stats

    def _calculate_expected_effect(
        self,
        suggestion_report: ResolutionReport,
        cluster_report: ClusteringReport,
    ) -> Dict[str, Any]:
        """计算执行建议后的预期效果

        Args:
            suggestion_report: 建议报告
            cluster_report: 聚类报告

        Returns:
            预期效果字典
        """
        # 估计合并/拆分数量
        duplicate_ids = suggestion_report.merge_suggestions
        split_ids = suggestion_report.split_suggestions

        # 数据完整率提升估计（基于排除的错误匹配）
        data_integrity = min(
            round(
                (suggestion_report.excluded_by_rules / max(suggestion_report.total_pairs, 1))
                * 100,
                1
            ),
            100,
        )

        return {
            "duplicate_ids": duplicate_ids,
            "split_ids": split_ids,
            "data_integrity": data_integrity,
        }


class ReportData:
    """报告数据容器，用于传递和存储报告所需数据"""

    def __init__(self):
        self.data_overview: Optional[Dict[str, Any]] = None
        self.cluster_report: Optional[ClusteringReport] = None
        self.clusters: List[ClusterResult] = []
        self.suggestion_report: Optional[ResolutionReport] = None
        self.suggestions: List[ResolutionSuggestion] = []
        self.data_source: str = "未知"

    def set_data_overview(
        self,
        total_records: int,
        valid_records: int,
        invalid_records: int,
        completeness_by_field: Dict[str, float],
    ) -> None:
        """设置数据概览"""
        self.data_overview = {
            "total_records": total_records,
            "valid_records": valid_records,
            "invalid_records": invalid_records,
            "completeness_by_field": completeness_by_field,
            "overall_completeness": (
                sum(completeness_by_field.values()) / len(completeness_by_field)
                if completeness_by_field
                else 0
            ),
        }

    def set_from_quality_report(self, quality_report: DataQualityReport) -> None:
        """从DataQualityReport设置数据概览"""
        self.data_overview = quality_report.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "data_overview": self.data_overview,
            "cluster_report": self.cluster_report.to_dict() if self.cluster_report else None,
            "clusters": [c.to_dict() for c in self.clusters],
            "suggestion_report": (
                self.suggestion_report.to_dict() if self.suggestion_report else None
            ),
            "suggestions": [s.to_dict() for s in self.suggestions],
            "data_source": self.data_source,
        }


# ==================== 便捷函数 ====================


def generate_html_report(
    output_path: Union[str, Path],
    data_overview: Dict[str, Any],
    cluster_report: ClusteringReport,
    clusters: List[ClusterResult],
    suggestion_report: ResolutionReport,
    suggestions: List[ResolutionSuggestion],
    data_source: str = "未知",
    template_path: Optional[Union[str, Path]] = None,
) -> None:
    """生成HTML报告的便捷函数

    Args:
        output_path: 输出文件路径
        data_overview: 数据概览字典
        cluster_report: 聚类报告
        clusters: 聚类列表
        suggestion_report: 建议报告
        suggestions: 建议列表
        data_source: 数据来源
        template_path: 模板路径（可选）
    """
    reporter = HTMLReporter(template_path)
    reporter.generate_report(
        data_overview=data_overview,
        cluster_report=cluster_report,
        clusters=clusters,
        suggestion_report=suggestion_report,
        suggestions=suggestions,
        output_path=output_path,
        data_source=data_source,
    )


def save_report_json(
    output_path: Union[str, Path],
    data_overview: Dict[str, Any],
    cluster_report: ClusteringReport,
    clusters: List[ClusterResult],
    suggestion_report: ResolutionReport,
    suggestions: List[ResolutionSuggestion],
    data_source: str = "未知",
) -> None:
    """保存报告数据为JSON格式（供CLI使用）

    Args:
        output_path: 输出文件路径
        data_overview: 数据概览
        cluster_report: 聚类报告
        clusters: 聚类列表
        suggestion_report: 建议报告
        suggestions: 建议列表
        data_source: 数据来源
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "report_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_source": data_source,
        "data_overview": data_overview,
        "cluster_report": cluster_report.to_dict(),
        "clusters": [c.to_dict() for c in clusters],
        "suggestion_report": suggestion_report.to_dict(),
        "suggestions": [s.to_dict() for s in suggestions],
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"报告数据已保存到: {output_path}")