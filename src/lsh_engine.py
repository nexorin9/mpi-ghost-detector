"""
MPI幽灵患者检测器 - LSH聚类引擎
使用MinHash LSH对MPI记录进行聚类，找出潜在重复患者
"""
import logging
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from dataclasses import dataclass, field
from collections import defaultdict
from pathlib import Path

from datasketch import MinHash, MinHashLSH

from .config import LSHConfig, LogConfig
from .features import MPIFeatures, extract_features, batch_extract_features
from .utils import setup_logger

logger = setup_logger(__name__, level=LogConfig.LEVEL)


# ==================== 数据类定义 ====================

@dataclass
class ClusterResult:
    """聚类结果"""
    cluster_id: str = ""              # 聚类ID
    record_ids: List[str] = field(default_factory=list)  # 聚类中的记录ID列表
    size: int = 0                    # 聚类大小
    is_singleton: bool = True        # 是否为单例（孤立的记录）

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "record_ids": self.record_ids,
            "size": self.size,
            "is_singleton": self.is_singleton,
        }


@dataclass
class CandidatePair:
    """候选相似对"""
    record_id_1: str = ""           # 记录1 ID
    record_id_2: str = ""           # 记录2 ID
    minhash_similarity: float = 0.0  # MinHash相似度
    combined_key: str = ""          # 联合索引键

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id_1": self.record_id_1,
            "record_id_2": self.record_id_2,
            "minhash_similarity": self.minhash_similarity,
            "combined_key": self.combined_key,
        }


@dataclass
class ClusteringReport:
    """聚类统计报告"""
    total_records: int = 0
    total_clusters: int = 0
    singleton_clusters: int = 0     # 单例聚类数
    non_singleton_clusters: int = 0 # 非单例聚类数（潜在重复）
    max_cluster_size: int = 0       # 最大聚类大小
    candidate_pairs_count: int = 0  # 候选相似对数量
    avg_cluster_size: float = 0.0   # 平均聚类大小

    # 联合索引统计
    combined_key_stats: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_records": self.total_records,
            "total_clusters": self.total_clusters,
            "singleton_clusters": self.singleton_clusters,
            "non_singleton_clusters": self.non_singleton_clusters,
            "max_cluster_size": self.max_cluster_size,
            "candidate_pairs_count": self.candidate_pairs_count,
            "avg_cluster_size": self.avg_cluster_size,
            "combined_key_stats": self.combined_key_stats,
        }


# ==================== MinHash LSH 引擎 ====================

class MinHashLSHEngine:
    """MinHash LSH聚类引擎"""

    def __init__(
        self,
        num_permutations: int = LSHConfig.NUM_PERMUTATIONS,
        threshold: float = LSHConfig.MIN_HASH_THRESHOLD,
        batch_size: int = LSHConfig.BATCH_SIZE,
    ):
        """初始化LSH引擎

        Args:
            num_permutations: MinHash置换次数
            threshold: 相似度阈值
            batch_size: 批次处理大小
        """
        self.num_permutations = num_permutations
        self.threshold = threshold
        self.batch_size = batch_size

        # 初始化LSH索引
        # params=(b, r): b=band数, r=每band的行数, num_permutations=b*r
        # 对于threshold=0.5-0.8范围，使用b=32, r=4效果较好
        # 计算经验阈值：(1/b)^(1/r) ≈ (1/32)^(1/4) ≈ 0.56
        b = 32
        r = 4
        self.lsh = MinHashLSH(
            threshold=threshold,
            params=(b, r),
        )

        # 存储MinHash对象（用于后续相似度计算）
        self._minhashes: Dict[str, MinHash] = {}

        # 存储特征向量（用于联合索引）
        self._features: Dict[str, MPIFeatures] = {}

        # 存储记录ID到聚类ID的映射
        self._record_to_cluster: Dict[str, str] = {}

        # 聚类结果
        self._clusters: List[ClusterResult] = []

        # 候选相似对
        self._candidate_pairs: List[CandidatePair] = []

        logger.info(f"LSH引擎初始化完成: threshold={threshold}, num_permutations={num_permutations}")

    def _create_minhash(self, features: MPIFeatures) -> MinHash:
        """为MPI特征创建MinHash

        使用姓名的n-gram拼音创建MinHash

        Args:
            features: MPI特征向量

        Returns:
            MinHash对象
        """
        minhash = MinHash(num_perm=self.num_permutations)

        # 使用姓名n-gram填充MinHash
        for ngram in features.name_features.ngrams:
            minhash.update(ngram.encode('utf-8'))

        # 如果没有n-gram，使用规范化姓名
        if not features.name_features.ngrams:
            name = features.name_features.normalized_name
            if name:
                for char in name:
                    minhash.update(char.encode('utf-8'))

        return minhash

    def _generate_cluster_id(self, record_ids: List[str]) -> str:
        """生成分簇ID"""
        return f"CLUSTER_{'-'.join(sorted(record_ids)[:3])}"

    def index_features(self, features_list: List[MPIFeatures]) -> None:
        """将特征向量批量索引到LSH

        Args:
            features_list: MPI特征向量列表
        """
        logger.info(f"开始索引 {len(features_list)} 条记录...")

        for features in features_list:
            record_id = features.patient_id

            # 创建MinHash
            minhash = self._create_minhash(features)
            self._minhashes[record_id] = minhash
            self._features[record_id] = features

            # 添加到LSH索引
            self.lsh.insert(record_id, minhash)

        logger.info(f"索引完成: {len(self._minhashes)} 条记录")

    def query_similar(self, record_id: str, top_k: Optional[int] = None) -> List[Tuple[str, float]]:
        """查询与指定记录相似的记录

        Args:
            record_id: 记录ID
            top_k: 返回前k个最相似的结果，None表示全部

        Returns:
            [(相似记录ID, MinHash相似度), ...] 列表
        """
        if record_id not in self._minhashes:
            logger.warning(f"记录 {record_id} 不在索引中")
            return []

        # 获取相似记录
        similar_ids = self.lsh.query(self._minhashes[record_id])

        # 计算实际MinHash相似度
        results = []
        for other_id in similar_ids:
            if other_id != record_id:
                sim = self._minhashes[record_id].jaccard(self._minhashes[other_id])
                results.append((other_id, sim))

        # 按相似度降序排序
        results.sort(key=lambda x: x[1], reverse=True)

        if top_k is not None:
            results = results[:top_k]

        return results

    def find_candidate_pairs(self) -> List[CandidatePair]:
        """找出所有候选相似对

        Returns:
            候选相似对列表
        """
        logger.info("开始查找候选相似对...")

        candidate_pairs = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for record_id in self._minhashes:
            similar_records = self.query_similar(record_id)

            for other_id, similarity in similar_records:
                # 确保不重复（成对出现）
                pair = tuple(sorted([record_id, other_id]))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)

                    # 获取联合索引键
                    features1 = self._features[record_id]
                    features2 = self._features[other_id]
                    combined_key = f"{features1.combined_key}|{features2.combined_key}"

                    candidate_pairs.append(CandidatePair(
                        record_id_1=record_id,
                        record_id_2=other_id,
                        minhash_similarity=similarity,
                        combined_key=combined_key,
                    ))

        self._candidate_pairs = candidate_pairs
        logger.info(f"找到 {len(candidate_pairs)} 对候选相似记录")

        return candidate_pairs

    def build_clusters(self) -> List[ClusterResult]:
        """基于候选相似对构建聚类

        使用并查集思路：将相似的记录归入同一聚类

        Returns:
            聚类结果列表
        """
        logger.info("开始构建聚类...")

        # 初始化并查集
        parent: Dict[str, str] = {}
        rank: Dict[str, int] = {}

        def find(x: str) -> str:
            if x not in parent:
                parent[x] = x
                rank[x] = 0
            if parent[x] != x:
                parent[x] = find(parent[x])  # 路径压缩
            return parent[x]

        def union(x: str, y: str) -> None:
            px, py = find(x), find(y)
            if px == py:
                return
            # 按秩合并
            if rank[px] < rank[py]:
                px, py = py, px
            parent[py] = px
            if rank[px] == rank[py]:
                rank[px] += 1

        # 遍历所有候选相似对，合并聚类
        for pair in self._candidate_pairs:
            union(pair.record_id_1, pair.record_id_2)

        # 按根节点分组
        clusters_dict: Dict[str, List[str]] = defaultdict(list)
        for record_id in self._minhashes:
            root = find(record_id)
            clusters_dict[root].append(record_id)

        # 构建聚类结果
        self._clusters = []
        for root, record_ids in clusters_dict.items():
            cluster = ClusterResult(
                cluster_id=self._generate_cluster_id(record_ids),
                record_ids=record_ids,
                size=len(record_ids),
                is_singleton=(len(record_ids) == 1),
            )
            self._clusters.append(cluster)

            # 更新记录到聚类的映射
            for rid in record_ids:
                self._record_to_cluster[rid] = cluster.cluster_id

        # 按大小降序排序
        self._clusters.sort(key=lambda x: x.size, reverse=True)

        logger.info(f"构建完成: {len(self._clusters)} 个聚类，"
                   f"其中 {sum(1 for c in self._clusters if c.is_singleton)} 个单例聚类")

        return self._clusters

    def get_clusters(self) -> List[ClusterResult]:
        """获取聚类结果"""
        return self._clusters

    def get_candidate_pairs(self) -> List[CandidatePair]:
        """获取候选相似对"""
        return self._candidate_pairs

    def get_cluster_for_record(self, record_id: str) -> Optional[ClusterResult]:
        """获取记录所属的聚类

        Args:
            record_id: 记录ID

        Returns:
            聚类结果，如果不存在返回None
        """
        cluster_id = self._record_to_cluster.get(record_id)
        if cluster_id is None:
            return None

        for cluster in self._clusters:
            if cluster.cluster_id == cluster_id:
                return cluster
        return None

    def get_non_singleton_clusters(self) -> List[ClusterResult]:
        """获取所有非单例聚类（潜在重复患者）"""
        return [c for c in self._clusters if not c.is_singleton]

    def generate_report(self) -> ClusteringReport:
        """生成聚类统计报告

        Returns:
            聚类统计报告
        """
        report = ClusteringReport()

        report.total_records = len(self._minhashes)
        report.total_clusters = len(self._clusters)
        report.singleton_clusters = sum(1 for c in self._clusters if c.is_singleton)
        report.non_singleton_clusters = sum(1 for c in self._clusters if not c.is_singleton)
        report.max_cluster_size = max((c.size for c in self._clusters), default=0)
        report.candidate_pairs_count = len(self._candidate_pairs)

        # 平均聚类大小
        if report.total_clusters > 0:
            report.avg_cluster_size = report.total_records / report.total_clusters

        # 联合索引统计
        combined_key_counts: Dict[str, int] = defaultdict(int)
        for features in self._features.values():
            combined_key_counts[features.combined_key] += 1
        report.combined_key_stats = dict(combined_key_counts)

        return report

    def save_clusters(self, output_path: Union[str, Path]) -> None:
        """保存聚类结果到文件

        Args:
            output_path: 输出文件路径
        """
        import json

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "clusters": [c.to_dict() for c in self._clusters],
            "candidate_pairs": [p.to_dict() for p in self._candidate_pairs],
            "report": self.generate_report().to_dict(),
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"聚类结果已保存到: {output_path}")

    def load_clusters(self, input_path: Union[str, Path]) -> None:
        """从文件加载聚类结果

        Args:
            input_path: 输入文件路径
        """
        import json

        input_path = Path(input_path)

        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 恢复聚类结果
        self._clusters = []
        for c_data in data.get("clusters", []):
            self._clusters.append(ClusterResult(**c_data))

        # 恢复候选相似对
        self._candidate_pairs = []
        for p_data in data.get("candidate_pairs", []):
            self._candidate_pairs.append(CandidatePair(**p_data))

        # 恢复记录到聚类的映射
        self._record_to_cluster = {}
        for cluster in self._clusters:
            for rid in cluster.record_ids:
                self._record_to_cluster[rid] = cluster.cluster_id

        logger.info(f"聚类结果已从 {input_path} 加载")


# ==================== 便捷函数 ====================

def create_lsh_engine(
    num_permutations: int = LSHConfig.NUM_PERMUTATIONS,
    threshold: float = LSHConfig.MIN_HASH_THRESHOLD,
    batch_size: int = LSHConfig.BATCH_SIZE,
) -> MinHashLSHEngine:
    """创建LSH引擎的便捷函数"""
    return MinHashLSHEngine(
        num_permutations=num_permutations,
        threshold=threshold,
        batch_size=batch_size,
    )


def cluster_mpi_records(
    features_list: List[MPIFeatures],
    threshold: float = LSHConfig.MIN_HASH_THRESHOLD,
) -> Tuple[List[ClusterResult], List[CandidatePair], ClusteringReport]:
    """对MPI记录进行聚类的便捷函数

    Args:
        features_list: MPI特征向量列表
        threshold: 相似度阈值

    Returns:
        (聚类结果列表, 候选相似对列表, 聚类报告) 元组
    """
    engine = create_lsh_engine(threshold=threshold)

    # 索引特征
    engine.index_features(features_list)

    # 查找候选相似对
    engine.find_candidate_pairs()

    # 构建聚类
    engine.build_clusters()

    # 生成报告
    report = engine.generate_report()

    return engine.get_clusters(), engine.get_candidate_pairs(), report


# ==================== 批次处理支持 ====================

class BatchedLSHEngine:
    """支持批次处理的LSH引擎（用于大数据集）"""

    def __init__(
        self,
        num_permutations: int = LSHConfig.NUM_PERMUTATIONS,
        threshold: float = LSHConfig.MIN_HASH_THRESHOLD,
        batch_size: int = LSHConfig.BATCH_SIZE,
    ):
        """初始化批次LSH引擎

        Args:
            num_permutations: MinHash置换次数
            threshold: 相似度阈值
            batch_size: 批次处理大小
        """
        self.num_permutations = num_permutations
        self.threshold = threshold
        self.batch_size = batch_size

        # 存储所有引擎的候选对
        self._all_candidate_pairs: List[CandidatePair] = []

        # 存储所有特征
        self._all_features: Dict[str, MPIFeatures] = {}

        logger.info(f"批次LSH引擎初始化完成: batch_size={batch_size}")

    def process_batch(
        self,
        features_batch: List[MPIFeatures],
        batch_id: int = 0,
    ) -> List[CandidatePair]:
        """处理一批数据

        Args:
            features_batch: 特征向量批次
            batch_id: 批次ID（用于日志）

        Returns:
            该批次发现的候选相似对
        """
        logger.info(f"处理批次 {batch_id}, 包含 {len(features_batch)} 条记录")

        # 创建临时LSH引擎
        engine = MinHashLSHEngine(
            num_permutations=self.num_permutations,
            threshold=self.threshold,
        )

        # 索引当前批次
        engine.index_features(features_batch)

        # 存储特征
        for features in features_batch:
            self._all_features[features.patient_id] = features

        # 在当前批次内查找相似对
        batch_pairs = engine.find_candidate_pairs()

        # 与历史批次比较
        cross_batch_pairs = []
        if self._all_candidate_pairs:
            # 获取历史批次的所有记录ID
            historical_ids = set(self._all_features.keys()) - {
                f.patient_id for f in features_batch
            }

            # 查询历史批次中的相似记录
            for features in features_batch:
                record_id = features.patient_id
                minhash = engine._minhashes[record_id]

                for hist_id in historical_ids:
                    if hist_id in engine.lsh:
                        try:
                            sim = minhash.jaccard(engine._minhashes[hist_id])
                            if sim >= self.threshold:
                                pair = tuple(sorted([record_id, hist_id]))
                                cross_batch_pairs.append(CandidatePair(
                                    record_id_1=record_id,
                                    record_id_2=hist_id,
                                    minhash_similarity=sim,
                                    combined_key=f"{features.combined_key}|{self._all_features[hist_id].combined_key}",
                                ))
                        except KeyError:
                            continue

        # 合并候选对
        all_pairs = batch_pairs + cross_batch_pairs
        self._all_candidate_pairs.extend(all_pairs)

        logger.info(f"批次 {batch_id} 完成: 发现 {len(all_pairs)} 对候选相似记录")

        return all_pairs

    def build_final_clusters(self) -> List[ClusterResult]:
        """构建最终聚类（合并所有批次结果）"""
        logger.info("开始构建最终聚类...")

        # 创建最终引擎
        final_engine = MinHashLSHEngine(
            num_permutations=self.num_permutations,
            threshold=self.threshold,
        )

        # 索引所有特征
        final_engine.index_features(list(self._all_features.values()))

        # 设置候选对
        final_engine._candidate_pairs = self._all_candidate_pairs

        # 构建聚类
        return final_engine.build_clusters()

    def get_all_features(self) -> Dict[str, MPIFeatures]:
        """获取所有特征"""
        return self._all_features

    def get_all_candidate_pairs(self) -> List[CandidatePair]:
        """获取所有候选相似对"""
        return self._all_candidate_pairs


def batch_cluster_mpi_records(
    features_list: List[MPIFeatures],
    threshold: float = LSHConfig.MIN_HASH_THRESHOLD,
    batch_size: int = LSHConfig.BATCH_SIZE,
) -> Tuple[List[ClusterResult], List[CandidatePair], ClusteringReport]:
    """批次处理模式对MPI记录进行聚类

    适用于大数据集，避免内存溢出

    Args:
        features_list: MPI特征向量列表
        threshold: 相似度阈值
        batch_size: 批次大小

    Returns:
        (聚类结果列表, 候选相似对列表, 聚类报告) 元组
    """
    logger.info(f"开始批次聚类: 总记录数={len(features_list)}, 批次大小={batch_size}")

    batched_engine = BatchedLSHEngine(
        num_permutations=LSHConfig.NUM_PERMUTATIONS,
        threshold=threshold,
        batch_size=batch_size,
    )

    # 分批处理
    for i in range(0, len(features_list), batch_size):
        batch = features_list[i:i+batch_size]
        batched_engine.process_batch(batch, batch_id=i // batch_size)

    # 构建最终聚类
    clusters = batched_engine.build_final_clusters()

    # 生成报告
    final_engine = MinHashLSHEngine(threshold=threshold)
    final_engine._features = batched_engine.get_all_features()
    final_engine._candidate_pairs = batched_engine.get_all_candidate_pairs()
    final_engine._clusters = clusters
    report = final_engine.generate_report()

    logger.info(f"批次聚类完成: {len(clusters)} 个聚类, {len(batched_engine.get_all_candidate_pairs())} 对候选相似对")

    return clusters, batched_engine.get_all_candidate_pairs(), report