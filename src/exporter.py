"""
MPI幽灵患者检测器 - 数据导出与备份模块
支持Excel多Sheet导出、修改日志导出、MPI状态JSON备份
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .config import LogConfig
from .loader import MPIRecord
from .resolver import ResolutionSuggestion, SuggestionType
from .utils import setup_logger

logger = setup_logger(__name__, level=LogConfig.LEVEL)


# ==================== Excel导出器 ====================

class ExcelExporter:
    """Excel导出器 - 支持多Sheet导出"""

    def __init__(self, output_path: Union[str, Path]):
        """初始化Excel导出器

        Args:
            output_path: 输出Excel文件路径
        """
        self.output_path = Path(output_path)
        self._suggestions: List[ResolutionSuggestion] = []
        self._report: Optional[Dict[str, Any]] = None
        self._records: List[MPIRecord] = []

    def load_results(
        self,
        suggestions: List[ResolutionSuggestion],
        report: Optional[Dict[str, Any]] = None,
    ) -> None:
        """加载检测结果

        Args:
            suggestions: 建议列表
            report: 解析报告（可选）
        """
        self._suggestions = suggestions
        self._report = report

    def load_records(self, records: List[MPIRecord]) -> None:
        """加载MPI记录

        Args:
            records: MPI记录列表
        """
        self._records = records

    def export(self) -> Dict[str, Any]:
        """执行导出

        Returns:
            导出结果字典
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # 创建Excel写入器
        with pd.ExcelWriter(self.output_path, engine='openpyxl') as writer:
            # Sheet 1: 合并建议
            merge_df = self._create_merge_sheet()
            if not merge_df.empty:
                merge_df.to_excel(writer, sheet_name='合并建议', index=False)

            # Sheet 2: 拆分建议
            split_df = self._create_split_sheet()
            if not split_df.empty:
                split_df.to_excel(writer, sheet_name='拆分建议', index=False)

            # Sheet 3: 人工复核
            review_df = self._create_review_sheet()
            if not review_df.empty:
                review_df.to_excel(writer, sheet_name='人工复核', index=False)

            # Sheet 4: 统计摘要
            summary_df = self._create_summary_sheet()
            summary_df.to_excel(writer, sheet_name='统计摘要', index=False)

            # Sheet 5: 规则命中统计
            rule_stats_df = self._create_rule_stats_sheet()
            if not rule_stats_df.empty:
                rule_stats_df.to_excel(writer, sheet_name='规则统计', index=False)

        logger.info(f"Excel导出成功: {self.output_path}")
        return {
            "success": True,
            "output_path": str(self.output_path),
            "sheets": ["合并建议", "拆分建议", "人工复核", "统计摘要", "规则统计"],
            "record_counts": {
                "merge": len(merge_df) if not merge_df.empty else 0,
                "split": len(split_df) if not split_df.empty else 0,
                "review": len(review_df) if not review_df.empty else 0,
            }
        }

    def _create_merge_sheet(self) -> pd.DataFrame:
        """创建合并建议Sheet"""
        merge_suggestions = [
            s for s in self._suggestions
            if s.suggestion_type == SuggestionType.MERGE
        ]

        if not merge_suggestions:
            return pd.DataFrame()

        data = []
        for s in merge_suggestions:
            data.append({
                "记录1ID": s.record_id_1,
                "记录2ID": s.record_id_2,
                "MinHash相似度": round(s.minhash_similarity, 4),
                "特征相似度": round(s.feature_similarity, 4),
                "最终相似度": round(s.final_similarity, 4),
                "置信度": round(s.confidence, 4),
                "理由": s.reason,
                "聚类ID": s.cluster_id,
            })

        return pd.DataFrame(data)

    def _create_split_sheet(self) -> pd.DataFrame:
        """创建拆分建议Sheet"""
        split_suggestions = [
            s for s in self._suggestions
            if s.suggestion_type == SuggestionType.SPLIT
        ]

        if not split_suggestions:
            return pd.DataFrame()

        data = []
        for s in split_suggestions:
            data.append({
                "记录1ID": s.record_id_1,
                "记录2ID": s.record_id_2,
                "MinHash相似度": round(s.minhash_similarity, 4),
                "特征相似度": round(s.feature_similarity, 4),
                "最终相似度": round(s.final_similarity, 4),
                "置信度": round(s.confidence, 4),
                "理由": s.reason,
                "聚类ID": s.cluster_id,
            })

        return pd.DataFrame(data)

    def _create_review_sheet(self) -> pd.DataFrame:
        """创建人工复核Sheet"""
        review_suggestions = [
            s for s in self._suggestions
            if s.suggestion_type == SuggestionType.REVIEW
        ]

        if not review_suggestions:
            return pd.DataFrame()

        data = []
        for s in review_suggestions:
            # 获取规则命中的简要描述
            rule_names = "; ".join([
                h.get("rule_name", "")
                for h in s.rule_hits
                if h.get("rule_name")
            ]) if s.rule_hits else "-"

            data.append({
                "记录1ID": s.record_id_1,
                "记录2ID": s.record_id_2,
                "MinHash相似度": round(s.minhash_similarity, 4),
                "特征相似度": round(s.feature_similarity, 4),
                "最终相似度": round(s.final_similarity, 4),
                "置信度": round(s.confidence, 4),
                "理由": s.reason,
                "命中规则": rule_names,
                "聚类ID": s.cluster_id,
            })

        return pd.DataFrame(data)

    def _create_summary_sheet(self) -> pd.DataFrame:
        """创建统计摘要Sheet"""
        if self._report:
            report_data = self._report
        else:
            # 从suggestions计算统计
            total = len(self._suggestions)
            merge_count = sum(1 for s in self._suggestions if s.suggestion_type == SuggestionType.MERGE)
            split_count = sum(1 for s in self._suggestions if s.suggestion_type == SuggestionType.SPLIT)
            review_count = sum(1 for s in self._suggestions if s.suggestion_type == SuggestionType.REVIEW)
            excluded_count = sum(1 for s in self._suggestions if s.suggestion_type == SuggestionType.EXCLUDED)

            avg_sim = sum(s.final_similarity for s in self._suggestions) / total if total > 0 else 0

            report_data = {
                "total_pairs": total,
                "merge_suggestions": merge_count,
                "split_suggestions": split_count,
                "review_suggestions": review_count,
                "excluded_count": excluded_count,
                "avg_similarity": avg_sim,
            }

        data = [
            {"指标": "总候选对数", "数值": report_data.get("total_pairs", 0)},
            {"指标": "合并建议数", "数值": report_data.get("merge_suggestions", 0)},
            {"指标": "拆分建议数", "数值": report_data.get("split_suggestions", 0)},
            {"指标": "人工复核数", "数值": report_data.get("review_suggestions", 0)},
            {"指标": "排除数", "数值": report_data.get("excluded_count", 0)},
            {"指标": "高置信合并数", "数值": report_data.get("high_confidence_merges", 0)},
            {"指标": "平均相似度", "数值": round(report_data.get("avg_similarity", 0), 4)},
            {"指标": "被规则排除数", "数值": report_data.get("excluded_by_rules", 0)},
            {"指标": "性别冲突排除", "数值": report_data.get("gender_conflict_exclusions", 0)},
            {"指标": "生日矛盾排除", "数值": report_data.get("birthday_conflict_exclusions", 0)},
            {"指标": "省份冲突排除", "数值": report_data.get("province_mismatch_exclusions", 0)},
        ]

        return pd.DataFrame(data)

    def _create_rule_stats_sheet(self) -> pd.DataFrame:
        """创建规则命中统计Sheet"""
        rule_stats: Dict[str, int] = {}

        for s in self._suggestions:
            for hit in s.rule_hits:
                rule_name = hit.get("rule_name", hit.get("rule_type", "unknown"))
                action = hit.get("action", "")
                if rule_name and action == "exclude":
                    rule_stats[rule_name] = rule_stats.get(rule_name, 0) + 1

        if not rule_stats:
            return pd.DataFrame()

        data = [
            {"规则名称": name, "排除数量": count}
            for name, count in sorted(rule_stats.items(), key=lambda x: x[1], reverse=True)
        ]

        return pd.DataFrame(data)


# ==================== 日志导出器 ====================

class LogExporter:
    """修改日志导出器"""

    def __init__(self, output_path: Union[str, Path]):
        """初始化日志导出器

        Args:
            output_path: 输出日志文件路径
        """
        self.output_path = Path(output_path)
        self._log_entries: List[Dict[str, Any]] = []

    def add_entry(
        self,
        action: str,
        record_id_1: str,
        record_id_2: str,
        result: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """添加日志条目

        Args:
            action: 操作类型（merge/split）
            record_id_1: 记录1ID
            record_id_2: 记录2ID
            result: 操作结果
            details: 详细信息
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "record_id_1": record_id_1,
            "record_id_2": record_id_2,
            "result": result,
            "details": details or {},
        }
        self._log_entries.append(entry)

    def export(self) -> Dict[str, Any]:
        """导出日志到文件

        Returns:
            导出结果
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # 追加写入模式
        mode = 'a' if self.output_path.exists() else 'w'

        with open(self.output_path, mode, encoding='utf-8') as f:
            for entry in self._log_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

        logger.info(f"日志导出成功: {self.output_path}")
        return {
            "success": True,
            "output_path": str(self.output_path),
            "entries_count": len(self._log_entries),
        }

    def load_from_file(self, file_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """从文件加载日志条目

        Args:
            file_path: 日志文件路径

        Returns:
            日志条目列表
        """
        path = Path(file_path)
        if not path.exists():
            return []

        entries = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        return entries


# ==================== JSON备份器 ====================

class JSONBackup:
    """MPI状态JSON备份器"""

    def __init__(self, output_path: Union[str, Path]):
        """初始化备份器

        Args:
            output_path: 输出JSON文件路径
        """
        self.output_path = Path(output_path)
        self._records: List[Dict[str, Any]] = []
        self._suggestions: List[Dict[str, Any]] = []
        self._metadata: Dict[str, Any] = {}

    def load_records(self, records: List[MPIRecord]) -> None:
        """加载MPI记录

        Args:
            records: MPI记录列表
        """
        self._records = [
            {
                "patient_id": r.patient_id,
                "name": r.name,
                "gender": r.gender,
                "birthday": r.birthday,
                "address": r.address,
                "phone": r.phone,
                "id_card": r.id_card,
                "card_no": r.card_no,
                "province": r.province,
                "age": r.age,
                "is_valid": r.is_valid,
                "quality_score": r.quality_score,
            }
            for r in records
        ]

    def load_suggestions(self, suggestions: List[ResolutionSuggestion]) -> None:
        """加载建议列表

        Args:
            suggestions: 建议列表
        """
        self._suggestions = [s.to_dict() for s in suggestions]

    def set_metadata(self, metadata: Dict[str, Any]) -> None:
        """设置元数据

        Args:
            metadata: 元数据字典
        """
        self._metadata = metadata

    def export(self) -> Dict[str, Any]:
        """执行备份

        Returns:
            备份结果
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        backup_data = {
            "version": "1.0",
            "export_timestamp": datetime.now().isoformat(),
            "metadata": self._metadata,
            "records_count": len(self._records),
            "suggestions_count": len(self._suggestions),
            "records": self._records,
            "suggestions": self._suggestions,
        }

        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(backup_data, f, ensure_ascii=False, indent=2)

        logger.info(f"JSON备份成功: {self.output_path}")
        return {
            "success": True,
            "output_path": str(self.output_path),
            "records_count": len(self._records),
            "suggestions_count": len(self._suggestions),
        }

    @staticmethod
    def load(file_path: Union[str, Path]) -> Dict[str, Any]:
        """从文件加载备份数据

        Args:
            file_path: 备份文件路径

        Returns:
            备份数据字典
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"备份文件不存在: {file_path}")

        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)


# ==================== 便捷函数 ====================

def export_results_to_excel(
    suggestions: List[ResolutionSuggestion],
    output_path: Union[str, Path],
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """便捷函数：导出结果到Excel

    Args:
        suggestions: 建议列表
        output_path: 输出文件路径
        report: 解析报告（可选）

    Returns:
        导出结果
    """
    exporter = ExcelExporter(output_path)
    exporter.load_results(suggestions, report)
    return exporter.export()


def export_results_to_csv(
    suggestions: List[ResolutionSuggestion],
    output_path: Union[str, Path],
) -> Dict[str, Any]:
    """便捷函数：导出结果到CSV

    Args:
        suggestions: 建议列表
        output_path: 输出文件路径

    Returns:
        导出结果
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = []
    for s in suggestions:
        data.append({
            "记录1ID": s.record_id_1,
            "记录2ID": s.record_id_2,
            "MinHash相似度": round(s.minhash_similarity, 4),
            "特征相似度": round(s.feature_similarity, 4),
            "最终相似度": round(s.final_similarity, 4),
            "类型": s.suggestion_type.value,
            "置信度": round(s.confidence, 4),
            "理由": s.reason,
            "被规则排除": "是" if s.is_excluded_by_rules else "否",
            "聚类ID": s.cluster_id,
        })

    df = pd.DataFrame(data)
    df.to_csv(path, index=False, encoding='utf-8-sig')

    logger.info(f"CSV导出成功: {path}")
    return {
        "success": True,
        "output_path": str(path),
        "records_count": len(data),
    }


def backup_mpi_state(
    records: List[MPIRecord],
    output_path: Union[str, Path],
    suggestions: Optional[List[ResolutionSuggestion]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """便捷函数：备份MPI状态到JSON

    Args:
        records: MPI记录列表
        output_path: 输出文件路径
        suggestions: 建议列表（可选）
        metadata: 元数据（可选）

    Returns:
        备份结果
    """
    backup = JSONBackup(output_path)
    backup.load_records(records)
    if suggestions:
        backup.load_suggestions(suggestions)
    if metadata:
        backup.set_metadata(metadata)
    return backup.export()


def record_operation_log(
    log_file: Union[str, Path],
    action: str,
    record_id_1: str,
    record_id_2: str,
    result: str,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """便捷函数：记录操作日志

    Args:
        log_file: 日志文件路径
        action: 操作类型
        record_id_1: 记录1ID
        record_id_2: 记录2ID
        result: 操作结果
        details: 详细信息

    Returns:
        记录结果
    """
    exporter = LogExporter(log_file)
    exporter.add_entry(action, record_id_1, record_id_2, result, details)
    return exporter.export()


# ==================== CLI入口函数 ====================

def cli_export(args: List[str]) -> Dict[str, Any]:
    """CLI导出命令入口

    Args:
        args: 命令行参数列表

    Returns:
        执行结果
    """
    import argparse

    parser = argparse.ArgumentParser(description='MPI检测结果导出工具')
    parser.add_argument('-r', '--results', required=True, help='检测结果JSON文件路径')
    parser.add_argument('-o', '--output', required=True, help='输出文件路径')
    parser.add_argument('-f', '--format', choices=['excel', 'csv'], default='excel',
                        help='导出格式（excel或csv）')

    parsed_args = parser.parse_args(args)

    # 加载检测结果
    results_path = Path(parsed_args.results)
    if not results_path.exists():
        return {"success": False, "error": f"结果文件不存在: {results_path}"}

    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)

    suggestions_data = results.get('suggestions', [])
    report = results.get('report', {})

    # 转换建议数据为对象
    suggestions = []
    for s_data in suggestions_data:
        s_data_copy = s_data.copy()
        s_type = s_data_copy.pop("suggestion_type")
        s_data_copy["suggestion_type"] = SuggestionType(s_type)
        suggestions.append(ResolutionSuggestion(**s_data_copy))

    # 执行导出
    output_path = Path(parsed_args.output)

    if parsed_args.format == 'excel':
        return export_results_to_excel(suggestions, output_path, report)
    else:
        return export_results_to_csv(suggestions, output_path)


def cli_backup(args: List[str]) -> Dict[str, Any]:
    """CLI备份命令入口

    Args:
        args: 命令行参数列表

    Returns:
        执行结果
    """
    import argparse

    parser = argparse.ArgumentParser(description='MPI数据备份工具')
    parser.add_argument('-d', '--data', required=True, help='MPI数据文件路径（CSV/Excel）')
    parser.add_argument('-o', '--output', required=True, help='备份JSON文件路径')
    parser.add_argument('-r', '--results', help='检测结果JSON文件路径（可选）')

    parsed_args = parser.parse_args(args)

    # 加载MPI数据
    from .loader import load_mpi_data

    try:
        records, _ = load_mpi_data(parsed_args.data)
    except Exception as e:
        return {"success": False, "error": f"加载数据失败: {str(e)}"}

    # 加载检测结果（如果有）
    suggestions = None
    metadata = {"source_data": str(parsed_args.data)}

    if parsed_args.results:
        results_path = Path(parsed_args.results)
        if results_path.exists():
            with open(results_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
            suggestions_data = results.get('suggestions', [])
            suggestions = []
            for s_data in suggestions_data:
                s_data_copy = s_data.copy()
                s_type = s_data_copy.pop("suggestion_type")
                s_data_copy["suggestion_type"] = SuggestionType(s_type)
                suggestions.append(ResolutionSuggestion(**s_data_copy))
            metadata["source_results"] = str(parsed_args.results)

    # 执行备份
    return backup_mpi_state(records, parsed_args.output, suggestions, metadata)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python -m src.exporter export|backup [选项]")
        sys.exit(1)

    command = sys.argv[1]
    args = sys.argv[2:]

    if command == "export":
        result = cli_export(args)
    elif command == "backup":
        result = cli_backup(args)
    else:
        result = {"success": False, "error": f"未知命令: {command}"}

    print(json.dumps(result, ensure_ascii=False, indent=2))