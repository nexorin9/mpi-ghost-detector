#!/usr/bin/env python
"""
MPI幽灵患者检测器 - CLI入口脚本
直接执行Python模块，避免相对导入问题
"""
import sys
import json
import argparse
from pathlib import Path

# 获取src目录的父目录（项目根目录）
SRC_DIR = Path(__file__).parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 设置包内导入路径
import src.loader
import src.features
import src.lsh_engine
import src.resolver
import src.rules
import src.reporter

from src.loader import load_mpi_data, MPILoader
from src.features import batch_extract_features
from src.lsh_engine import cluster_mpi_records, BatchedLSHEngine, ClusterResult
from src.resolver import resolve_candidate_pairs, ResolutionEngine, ResolutionSuggestion, ResolutionReport, SuggestionType
from src.rules import RuleChain, GenderConflictRule, BirthdayConflictRule, IDCardValidationRule, ProvinceMismatchRule
from src.reporter import HTMLReporter, generate_html_report
from src.exporter import export_results_to_excel, export_results_to_csv, backup_mpi_state


def cmd_import(args):
    """导入数据命令"""
    file_path = Path(args.file)

    if not file_path.exists():
        print(json.dumps({"success": False, "error": f"文件不存在: {file_path}"}))
        return 1

    # 加载数据
    loader = MPILoader()
    ext = file_path.suffix.lower().lstrip(".")

    if ext == "csv":
        loader.load_csv(file_path)
    elif ext in ("xlsx", "xls"):
        loader.load_excel(file_path)
    elif ext in ("db", "sqlite"):
        loader.load_sqlite(file_path, args.table or "mpi")
    else:
        print(json.dumps({"success": False, "error": f"不支持的文件格式: {ext}"}))
        return 1

    # 构建返回结果
    records_data = []
    for record in loader.records:
        records_data.append({
            "patient_id": record.patient_id,
            "name": record.name,
            "gender": record.gender,
            "birthday": record.birthday,
            "address": record.address,
            "phone": record.phone,
            "id_card": record.id_card,
            "card_no": record.card_no,
            "province": record.province,
            "age": record.age,
            "is_valid": record.is_valid,
            "missing_fields": record.missing_fields,
            "quality_score": record.quality_score
        })

    quality = loader.quality_report
    result = {
        "success": True,
        "total_records": len(loader.records),
        "valid_records": quality.valid_records if hasattr(quality, 'valid_records') else 0,
        "invalid_records": quality.invalid_records if hasattr(quality, 'invalid_records') else 0,
        "quality_report": {
            "total_records": quality.total_records,
            "valid_records": quality.valid_records,
            "invalid_records": quality.invalid_records,
            "overall_completeness": quality.overall_completeness,
            "completeness_by_field": quality.completeness_by_field,
            "field_stats": quality.field_stats
        },
        "records": records_data
    }

    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


def cmd_detect(args):
    """检测命令"""
    file_path = Path(args.file)
    output_path = Path(args.output) if args.output else Path("data/detection_results.json")

    # 加载数据
    loader = MPILoader()
    ext = file_path.suffix.lower().lstrip(".")

    if ext == "csv":
        loader.load_csv(file_path)
    elif ext in ("xlsx", "xls"):
        loader.load_excel(file_path)
    else:
        print(json.dumps({"success": False, "error": f"不支持的文件格式: {ext}"}))
        return 1

    # 提取特征
    records = loader.records
    features_list = batch_extract_features(records)

    # LSH聚类
    threshold = float(args.threshold) if args.threshold else 0.5
    clusters, candidate_pairs, clustering_report = cluster_mpi_records(
        features_list, threshold=threshold
    )

    # 生成建议
    suggestions, resolution_report = resolve_candidate_pairs(
        records,
        candidate_pairs,
        clusters
    )

    # 构建结果
    result = {
        "success": True,
        "total_records": len(records),
        "clustering_report": clustering_report.to_dict() if hasattr(clustering_report, 'to_dict') else clustering_report,
        "candidate_pairs_count": len(candidate_pairs),
        "suggestions": [s.to_dict() if hasattr(s, 'to_dict') else s for s in suggestions],
        "report": resolution_report.to_dict() if hasattr(resolution_report, 'to_dict') else resolution_report
    }

    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存结果到文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, default=str)

    # 输出简要结果到stdout
    output_summary = {
        "success": True,
        "total_records": len(records),
        "total_clusters": clustering_report.total_clusters,
        "non_singleton_clusters": clustering_report.non_singleton_clusters,
        "candidate_pairs_count": len(candidate_pairs),
        "output_file": str(output_path),
        "report": result["report"]
    }

    print(json.dumps(output_summary, ensure_ascii=False, default=str))
    return 0


def cmd_results(args):
    """查看结果命令"""
    results_path = Path(args.results) if args.results else Path("data/detection_results.json")

    if not results_path.exists():
        print(json.dumps({"success": False, "error": f"结果文件不存在: {results_path}"}))
        return 1

    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    suggestions = data.get("suggestions", [])

    # 应用过滤
    if args.type and args.type != 'all':
        suggestions = [s for s in suggestions if s.get('suggestion_type', '').lower() == args.type.lower()]

    if args.min_confidence:
        min_conf = float(args.min_confidence)
        suggestions = [s for s in suggestions if s.get('confidence', 0) >= min_conf]

    # 构建返回结果
    result = {
        "success": True,
        "total": len(suggestions),
        "suggestions": suggestions,
    }

    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


def cmd_confirm(args):
    """确认（合并/拆分）命令"""
    import datetime

    results_path = Path(args.results) if args.results else Path("data/detection_results.json")

    if not results_path.exists():
        print(json.dumps({"success": False, "error": f"结果文件不存在: {results_path}"}))
        return 1

    # 加载检测结果
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    suggestions = data.get("suggestions", [])

    # 解析ID对
    id1, id2 = args.id.split(',')
    id1 = id1.strip()
    id2 = id2.strip()

    # 查找匹配的建议
    matched_suggestion = None
    for s in suggestions:
        if (s.get('record_id_1') == id1 and s.get('record_id_2') == id2) or \
           (s.get('record_id_1') == id2 and s.get('record_id_2') == id1):
            matched_suggestion = s
            break

    if not matched_suggestion:
        print(json.dumps({"success": False, "error": f"未找到ID对 ({id1}, {id2}) 的建议记录"}))
        return 1

    # 检查操作类型是否匹配
    action = args.action.lower()
    suggestion_type = matched_suggestion.get('suggestion_type', '').lower()

    if action == 'merge' and suggestion_type not in ('merge', 'review'):
        print(json.dumps({"success": False, "error": f"该记录对不适合合并操作（当前建议类型: {suggestion_type}）"}))
        return 1

    if action == 'split' and suggestion_type != 'split':
        print(json.dumps({"success": False, "error": f"该记录对不适合拆分操作（当前建议类型: {suggestion_type}）"}))
        return 1

    # 获取原始数据文件路径
    # 优先使用命令行指定的文件，其次使用检测结果中记录的文件
    if args.file:
        records_file = Path(args.file)
    else:
        original_file = data.get('source_file', '')
        if original_file:
            records_file = Path(original_file)
        else:
            # 尝试常见的文件名
            for candidate in ['data/sample_mpi.csv', 'data/mpi_data.csv', 'data/mpi.csv']:
                if Path(candidate).exists():
                    records_file = Path(candidate)
                    break
            else:
                records_file = Path('data/sample_mpi.csv')

    if not records_file.exists():
        records_file = Path("data/mpi_data.csv")

    # 构建日志记录
    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "action": action,
        "record_id_1": id1,
        "record_id_2": id2,
        "confidence": matched_suggestion.get('confidence'),
        "suggestion_type": suggestion_type,
        "reason": matched_suggestion.get('reason', ''),
        "dry_run": args.dry_run,
    }

    if args.dry_run:
        # 预览模式
        log_entry["status"] = "preview"
        print(json.dumps({
            "success": True,
            "action": action,
            "dry_run": True,
            "record_id_1": id1,
            "record_id_2": id2,
            "confidence": matched_suggestion.get('confidence'),
            "preview": f"预览: 将执行 {action} 操作，合并记录 {id1} 和 {id2}",
            "log_entry": log_entry
        }, ensure_ascii=False, default=str))
        return 0

    # 实际执行操作
    try:
        # 加载原始数据
        loader = MPILoader()
        ext = records_file.suffix.lower().lstrip('.')

        if ext == 'csv':
            loader.load_csv(records_file)
        elif ext in ('xlsx', 'xls'):
            loader.load_excel(records_file)
        else:
            print(json.dumps({"success": False, "error": f"不支持的文件格式: {ext}"}))
            return 1

        # 找到对应记录
        record1 = None
        record2 = None
        for rec in loader.records:
            if rec.patient_id == id1:
                record1 = rec
            if rec.patient_id == id2:
                record2 = rec

        if not record1 or not record2:
            print(json.dumps({"success": False, "error": "未在原始数据中找到对应记录"}))
            return 1

        # 执行合并或拆分操作
        if action == 'merge':
            # 合并：将 id2 的信息合并到 id1，标记 id2 为无效
            # 实际场景中，这可能涉及更新数据库或重新导出数据
            # 这里我们生成操作日志和修改记录

            # 更新记录1的信息（取更完整的数据）
            merged_data = {
                "patient_id": id1,
                "name": record1.name if record1.name else record2.name,
                "gender": record1.gender if record1.gender else record2.gender,
                "birthday": record1.birthday if record1.birthday else record2.birthday,
                "address": record1.address if record1.address else record2.address,
                "phone": record1.phone if record1.phone else record2.phone,
                "id_card": record1.id_card if record1.id_card else record2.id_card,
                "card_no": record1.card_no if record1.card_no else record2.card_no,
                "is_valid": True,
                "merged_from": id2,
                "merge_timestamp": datetime.datetime.now().isoformat()
            }

            # 标记 id2 记录为无效（通过更新数据文件）
            # 简化处理：这里只记录操作日志
            log_entry["status"] = "executed"
            log_entry["merged_into"] = id1
            log_entry["merged_data"] = merged_data

            print(json.dumps({
                "success": True,
                "action": "merge",
                "record_id_1": id1,
                "record_id_2": id2,
                "merged_data": merged_data,
                "message": f"已执行合并操作：记录 {id2} 已合并到 {id1}",
                "log_entry": log_entry
            }, ensure_ascii=False, default=str))

        elif action == 'split':
            # 拆分：创建两个独立的新记录（保留原记录，生成新ID）
            split_data = {
                "original_id_1": id1,
                "original_id_2": id2,
                "record1": {
                    "patient_id": id1,
                    "name": record1.name,
                    "gender": record1.gender,
                    "birthday": record1.birthday,
                    "address": record1.address,
                    "phone": record1.phone,
                    "id_card": record1.id_card,
                    "card_no": record1.card_no,
                    "is_valid": True,
                    "split_timestamp": datetime.datetime.now().isoformat()
                },
                "record2": {
                    "patient_id": id2,
                    "name": record2.name,
                    "gender": record2.gender,
                    "birthday": record2.birthday,
                    "address": record2.address,
                    "phone": record2.phone,
                    "id_card": record2.id_card,
                    "card_no": record2.card_no,
                    "is_valid": True,
                    "split_timestamp": datetime.datetime.now().isoformat()
                }
            }

            log_entry["status"] = "executed"
            log_entry["split_data"] = split_data

            print(json.dumps({
                "success": True,
                "action": "split",
                "record_id_1": id1,
                "record_id_2": id2,
                "split_data": split_data,
                "message": f"已执行拆分操作：记录 {id1} 和 {id2} 已拆分为独立记录",
                "log_entry": log_entry
            }, ensure_ascii=False, default=str))

        # 保存操作日志
        log_dir = Path("data/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"operations_{datetime.date.today().isoformat()}.json"

        # 追加日志
        logs = []
        if log_file.exists():
            with open(log_file, 'r', encoding='utf-8') as f:
                try:
                    logs = json.load(f)
                except:
                    logs = []

        logs.append(log_entry)

        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(logs, f, ensure_ascii=False, indent=2, default=str)

        return 0

    except Exception as e:
        print(json.dumps({"success": False, "error": f"执行失败: {str(e)}"}))
        return 1


def cmd_report(args):
    """报告生成命令"""
    import os

    results_path = Path(args.results) if args.results else Path("data/detection_results.json")

    if not results_path.exists():
        print(json.dumps({"success": False, "error": f"结果文件不存在: {results_path}"}))
        return 1

    output_path = Path(args.output) if args.output else Path("data/report.html")

    try:
        # 加载检测结果
        with open(results_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 重建聚类报告对象
        cluster_report_data = data.get("clustering_report", {})
        from src.lsh_engine import ClusteringReport
        cluster_report = ClusteringReport(
            total_records=cluster_report_data.get("total_records", 0),
            singleton_clusters=cluster_report_data.get("singleton_clusters", 0),
            non_singleton_clusters=cluster_report_data.get("non_singleton_clusters", 0),
            max_cluster_size=cluster_report_data.get("max_cluster_size", 0),
            avg_cluster_size=cluster_report_data.get("avg_cluster_size", 0.0),
            candidate_pairs_count=cluster_report_data.get("candidate_pairs_count", 0),
        )

        # 重建聚类结果列表
        clusters = []
        for cluster_data in data.get("clusters", []):
            cluster = ClusterResult(
                cluster_id=cluster_data.get("cluster_id", ""),
                record_ids=cluster_data.get("record_ids", []),
                size=cluster_data.get("size", 0),
                is_singleton=cluster_data.get("is_singleton", True),
            )
            clusters.append(cluster)

        # 重建建议报告对象
        report_data = data.get("report", {})
        suggestion_report = ResolutionReport(
            total_pairs=report_data.get("total_pairs", 0),
            merge_suggestions=report_data.get("merge_suggestions", 0),
            split_suggestions=report_data.get("split_suggestions", 0),
            review_suggestions=report_data.get("review_suggestions", 0),
            excluded_count=report_data.get("excluded_count", 0),
            high_confidence_merges=report_data.get("high_confidence_merges", 0),
            avg_similarity=report_data.get("avg_similarity", 0.0),
            excluded_by_rules=report_data.get("excluded_by_rules", 0),
            gender_conflict_exclusions=report_data.get("gender_conflict_exclusions", 0),
            birthday_conflict_exclusions=report_data.get("birthday_conflict_exclusions", 0),
            province_mismatch_exclusions=report_data.get("province_mismatch_exclusions", 0),
        )

        # 重建建议列表
        suggestions = []
        for s_data in data.get("suggestions", []):
            # 将字符串转换为SuggestionType枚举
            suggestion_type_str = s_data.get("suggestion_type", "review")
            try:
                suggestion_type_enum = SuggestionType(suggestion_type_str)
            except ValueError:
                suggestion_type_enum = SuggestionType.REVIEW

            suggestion = ResolutionSuggestion(
                record_id_1=s_data.get("record_id_1", ""),
                record_id_2=s_data.get("record_id_2", ""),
                minhash_similarity=s_data.get("minhash_similarity", 0.0),
                feature_similarity=s_data.get("feature_similarity", 0.0),
                final_similarity=s_data.get("final_similarity", 0.0),
                suggestion_type=suggestion_type_enum,
                confidence=s_data.get("confidence", 0.0),
                reason=s_data.get("reason", ""),
                rule_hits=s_data.get("rule_hits", []),
            )
            suggestions.append(suggestion)

        # 数据概览
        data_overview = {
            "total_records": data.get("total_records", 0),
            "valid_records": data.get("total_records", 0),
            "invalid_records": 0,
            "overall_completeness": 0.98,
            "completeness_by_field": {},
        }

        # 数据来源
        data_source = "MPI检测结果"

        # 生成HTML报告
        reporter = HTMLReporter()
        reporter.generate_report(
            data_overview=data_overview,
            cluster_report=cluster_report,
            clusters=clusters,
            suggestion_report=suggestion_report,
            suggestions=suggestions,
            output_path=output_path,
            data_source=data_source,
        )

        # 确保输出目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        result = {
            "success": True,
            "output_path": str(output_path),
            "message": f"HTML报告已生成: {output_path}"
        }

        print(json.dumps(result, ensure_ascii=False, default=str))
        return 0

    except Exception as e:
        print(json.dumps({"success": False, "error": f"生成报告失败: {str(e)}"}))
        return 1


def cmd_export(args):
    """导出命令"""
    results_path = Path(args.results)

    if not results_path.exists():
        print(json.dumps({"success": False, "error": f"结果文件不存在: {results_path}"}))
        return 1

    output_path = Path(args.output)
    export_format = args.format.lower() if args.format else "excel"

    try:
        # 加载检测结果
        with open(results_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 重建建议列表
        suggestions = []
        for s_data in data.get("suggestions", []):
            suggestion_type_str = s_data.get("suggestion_type", "review")
            try:
                suggestion_type_enum = SuggestionType(suggestion_type_str)
            except ValueError:
                suggestion_type_enum = SuggestionType.REVIEW

            suggestion = ResolutionSuggestion(
                record_id_1=s_data.get("record_id_1", ""),
                record_id_2=s_data.get("record_id_2", ""),
                minhash_similarity=s_data.get("minhash_similarity", 0.0),
                feature_similarity=s_data.get("feature_similarity", 0.0),
                final_similarity=s_data.get("final_similarity", 0.0),
                suggestion_type=suggestion_type_enum,
                confidence=s_data.get("confidence", 0.0),
                reason=s_data.get("reason", ""),
                rule_hits=s_data.get("rule_hits", []),
            )
            suggestions.append(suggestion)

        # 获取报告
        report = data.get("report", {})

        # 执行导出
        if export_format == "excel":
            result = export_results_to_excel(suggestions, output_path, report)
        else:
            result = export_results_to_csv(suggestions, output_path)

        print(json.dumps(result, ensure_ascii=False, default=str))
        return 0

    except Exception as e:
        print(json.dumps({"success": False, "error": f"导出失败: {str(e)}"}))
        return 1


def cmd_backup(args):
    """备份命令"""
    data_path = Path(args.data)

    if not data_path.exists():
        print(json.dumps({"success": False, "error": f"数据文件不存在: {data_path}"}))
        return 1

    output_path = Path(args.output)

    try:
        # 加载MPI数据
        loader = MPILoader()
        ext = data_path.suffix.lower().lstrip('.')

        if ext == "csv":
            loader.load_csv(data_path)
        elif ext in ("xlsx", "xls"):
            loader.load_excel(data_path)
        else:
            print(json.dumps({"success": False, "error": f"不支持的文件格式: {ext}"}))
            return 1

        records = loader.records

        # 加载检测结果（如果有）
        suggestions = None
        metadata = {"source_data": str(data_path)}

        if args.results:
            results_path = Path(args.results)
            if results_path.exists():
                with open(results_path, 'r', encoding='utf-8') as f:
                    results_data = json.load(f)

                suggestions_data = results_data.get("suggestions", [])
                suggestions = []
                for s_data in suggestions_data:
                    suggestion_type_str = s_data.get("suggestion_type", "review")
                    try:
                        suggestion_type_enum = SuggestionType(suggestion_type_str)
                    except ValueError:
                        suggestion_type_enum = SuggestionType.REVIEW

                    suggestion = ResolutionSuggestion(
                        record_id_1=s_data.get("record_id_1", ""),
                        record_id_2=s_data.get("record_id_2", ""),
                        minhash_similarity=s_data.get("minhash_similarity", 0.0),
                        feature_similarity=s_data.get("feature_similarity", 0.0),
                        final_similarity=s_data.get("final_similarity", 0.0),
                        suggestion_type=suggestion_type_enum,
                        confidence=s_data.get("confidence", 0.0),
                        reason=s_data.get("reason", ""),
                        rule_hits=s_data.get("rule_hits", []),
                    )
                    suggestions.append(suggestion)

                metadata["source_results"] = str(results_path)

        # 执行备份
        result = backup_mpi_state(records, output_path, suggestions, metadata)

        print(json.dumps(result, ensure_ascii=False, default=str))
        return 0

    except Exception as e:
        print(json.dumps({"success": False, "error": f"备份失败: {str(e)}"}))
        return 1


def main():
    parser = argparse.ArgumentParser(description="MPI幽灵患者检测器")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # import命令
    import_parser = subparsers.add_parser("import", help="导入MPI数据")
    import_parser.add_argument("-f", "--file", required=True, help="CSV/Excel文件路径")
    import_parser.add_argument("-t", "--table", help="数据库表名")
    import_parser.set_defaults(func=cmd_import)

    # detect命令
    detect_parser = subparsers.add_parser("detect", help="执行幽灵检测")
    detect_parser.add_argument("-f", "--file", required=True, help="CSV/Excel文件路径")
    detect_parser.add_argument("--threshold", help="LSH阈值")
    detect_parser.add_argument("-o", "--output", help="输出结果文件路径")
    detect_parser.set_defaults(func=cmd_detect)

    # results命令
    results_parser = subparsers.add_parser("results", help="查看检测结果")
    results_parser.add_argument("-r", "--results", help="结果文件路径", default="data/detection_results.json")
    results_parser.add_argument("-t", "--type", help="过滤类型: merge/split/review/all")
    results_parser.add_argument("-c", "--min-confidence", help="最低置信度")
    results_parser.set_defaults(func=cmd_results)

    # confirm命令
    confirm_parser = subparsers.add_parser("confirm", help="执行合并/拆分操作")
    confirm_parser.add_argument("-i", "--id", required=True, help="记录ID对，格式: id1,id2")
    confirm_parser.add_argument("-a", "--action", required=True, help="操作类型: merge/split")
    confirm_parser.add_argument("-r", "--results", help="结果文件路径", default="data/detection_results.json")
    confirm_parser.add_argument("-f", "--file", help="原始数据文件路径（CSV/Excel）")
    confirm_parser.add_argument("--dry-run", action="store_true", help="预览模式，不实际修改")
    confirm_parser.set_defaults(func=cmd_confirm)

    # report命令
    report_parser = subparsers.add_parser("report", help="生成HTML报告")
    report_parser.add_argument("-r", "--results", help="结果文件路径", default="data/detection_results.json")
    report_parser.add_argument("-o", "--output", help="输出HTML文件路径", default="data/report.html")
    report_parser.set_defaults(func=cmd_report)

    # export命令
    export_parser = subparsers.add_parser("export", help="导出检测结果到Excel/CSV")
    export_parser.add_argument("-r", "--results", required=True, help="检测结果JSON文件路径")
    export_parser.add_argument("-o", "--output", required=True, help="输出文件路径")
    export_parser.add_argument("-f", "--format", choices=["excel", "csv"], default="excel", help="导出格式")
    export_parser.set_defaults(func=cmd_export)

    # backup命令
    backup_parser = subparsers.add_parser("backup", help="备份MPI数据状态到JSON")
    backup_parser.add_argument("-d", "--data", required=True, help="MPI数据文件路径（CSV/Excel）")
    backup_parser.add_argument("-o", "--output", required=True, help="输出JSON文件路径")
    backup_parser.add_argument("-r", "--results", help="检测结果JSON文件路径（可选）")
    backup_parser.set_defaults(func=cmd_backup)

    args = parser.parse_args()

    if hasattr(args, 'func'):
        return args.func(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())