"""
MPI幽灵患者检测器 - LLM辅助判断模块
当记录相似度处于中间区间（0.5-0.7）且硬规则未排除时，调用LLM判断两条记录是否可能为同一患者

支持：OpenAI API / 阿里云 DashScope API
"""

import os
import json
import logging
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import time

from .config import LLMConfig, LogConfig
from .loader import DataMasker, MPIRecord
from .utils import setup_logger

logger = setup_logger(__name__, level=LogConfig.LEVEL)


# ==================== 常量定义 ====================

# LLM判断结果枚举
class LLMDecision(Enum):
    """LLM判断结果枚举"""
    SAME_PATIENT = "same_patient"      # 可能同一患者
    DIFFERENT_PATIENT = "different_patient"  # 可能不同患者
    UNCERTAIN = "uncertain"            # 无法确定
    ERROR = "error"                    # 调用出错


# ==================== 数据类定义 ====================

@dataclass
class LLMJudgment:
    """LLM判断结果"""
    # 输入信息
    record_id_1: str = ""
    record_id_2: str = ""
    masked_record_1: Dict[str, Any] = field(default_factory=dict)
    masked_record_2: Dict[str, Any] = field(default_factory=dict)

    # LLM返回结果
    decision: LLMDecision = LLMDecision.UNCERTAIN
    confidence: float = 0.0
    reasoning: str = ""
    raw_response: str = ""

    # 元数据
    provider: str = ""
    model: str = ""
    tokens_used: int = 0
    latency_ms: int = 0
    error_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "record_id_1": self.record_id_1,
            "record_id_2": self.record_id_2,
            "decision": self.decision.value,
            "confidence": round(self.confidence, 4),
            "reasoning": self.reasoning,
            "raw_response": self.raw_response,
            "provider": self.provider,
            "model": self.model,
            "tokens_used": self.tokens_used,
            "latency_ms": self.latency_ms,
            "error_message": self.error_message,
        }


# ==================== Prompt模板 ====================

LLM_PROMPT_TEMPLATE = """【角色】你是一位医院信息科的数据质控专家，擅长判断患者主索引（MPI）数据中两条记录是否可能指向同一患者。

【任务】请根据以下两条脱敏后的患者信息，判断它们是否可能为同一患者。

【判断标准】
- 姓名高度相似（拼音、字形）
- 生日相同或相近（考虑农历/公历偏差）
- 地址部分相同（省市区的行政区划）
- 电话号码有一定重合
- 身份证号有部分重合（如出生日期、地区码）
- 性别应一致

【注意事项】
- 这只是辅助判断，最终决定需要人工复核
- 当信息不足或矛盾时，应倾向于"无法确定"
- 考虑同音字、近似字、输入错误等常见数据问题

【记录1】
{record1_info}

【记录2】
{record2_info}

【相似度背景】
- MinHash相似度: {minhash_sim:.2%}
- 特征相似度: {feature_sim:.2%}
- 硬规则检测: 已排除明显冲突（如性别冲突）

请以JSON格式返回判断结果：
{{
    "decision": "same_patient" | "different_patient" | "uncertain",
    "confidence": 0.0-1.0,
    "reasoning": "判断理由（50字以内）"
}}

只返回JSON，不要有其他内容。"""


# ==================== LLM调用类 ====================

class LLMCaller:
    """LLM调用器基类"""

    def __init__(self, api_key: str, model: str, api_base: Optional[str] = None):
        self.api_key = api_key
        self.model = model
        self.api_base = api_base or ""

    def call(self, prompt: str) -> Tuple[str, int, int]:
        """调用LLM

        Returns:
            (response_text, tokens_used, latency_ms)
        """
        raise NotImplementedError


class OpenAICaller(LLMCaller):
    """OpenAI API调用器"""

    def __init__(self, api_key: str, model: str, api_base: Optional[str] = None):
        super().__init__(api_key, model, api_base)
        self.api_base = api_base or "https://api.openai.com/v1"

    def call(self, prompt: str) -> Tuple[str, int, int]:
        """调用OpenAI API"""
        try:
            import openai
        except ImportError:
            raise ImportError("请安装 openai 库: pip install openai")

        client = openai.OpenAI(api_key=self.api_key, base_url=self.api_base)

        start_time = time.time()

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一位专业的数据质控专家。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=500,
        )

        latency_ms = int((time.time() - start_time) * 1000)
        tokens_used = response.usage.total_tokens if response.usage else 0
        text = response.choices[0].message.content if response.choices else ""

        return text, tokens_used, latency_ms


class DashScopeCaller(LLMCaller):
    """阿里云 DashScope API调用器"""

    def __init__(self, api_key: str, model: str, api_base: Optional[str] = None):
        super().__init__(api_key, model, api_base)
        self.api_base = api_base or "https://dashscope.aliyuncs.com/api/v1"

    def call(self, prompt: str) -> Tuple[str, int, int]:
        """调用 DashScope API"""
        try:
            import dashscope
            from dashscope import Generation
        except ImportError:
            raise ImportError("请安装 dashscope 库: pip install dashscope")

        dashscope.api_key = self.api_key

        start_time = time.time()

        response = Generation.call(
            model=self.model,
            prompt=prompt,
            temperature=0.1,
            max_tokens=500,
        )

        latency_ms = int((time.time() - start_time) * 1000)

        if response.status_code != 200:
            raise Exception(f"DashScope API错误: {response.code} - {response.message}")

        text = response.output.text if response.output else ""
        # DashScope 不直接提供token使用量，按经验估算
        tokens_used = len(prompt) // 4 + len(text) // 4

        return text, tokens_used, latency_ms


# ==================== LLM辅助判断器 ====================

class LLMHelper:
    """LLM辅助判断器"""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache_dir: Optional[Path] = None,
    ):
        """初始化LLM辅助判断器

        Args:
            provider: LLM提供商，默认从配置读取
            api_key: API密钥，默认从环境变量读取
            model: 模型名称，默认从配置读取
            cache_dir: 缓存目录，默认使用 data/llm_cache/
        """
        # 确定提供商
        self.provider = provider or LLMConfig.DEFAULT_PROVIDER
        if self.provider not in LLMConfig.SUPPORTED_PROVIDERS:
            raise ValueError(f"不支持的LLM提供商: {self.provider}")

        # 获取API密钥
        if api_key:
            self.api_key = api_key
        elif self.provider == "openai":
            self.api_key = LLMConfig.OPENAI_API_KEY
        else:
            self.api_key = LLMConfig.DASHSCOPE_API_KEY

        if not self.api_key:
            logger.warning(f"LLM {self.provider} API密钥未配置，LLM辅助功能将不可用")

        # 获取模型
        if model:
            self.model = model
        elif self.provider == "openai":
            self.model = LLMConfig.OPENAI_MODEL
        else:
            self.model = LLMConfig.DASHSCOPE_MODEL

        # 获取API Base
        if self.provider == "openai":
            self.api_base = LLMConfig.OPENAI_API_BASE
        else:
            self.api_base = LLMConfig.DASHSCOPE_API_BASE

        # 缓存配置
        self.cache_dir = cache_dir or (Path(__file__).parent.parent / "data" / "llm_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 初始化LLM调用器
        self._caller: Optional[LLMCaller] = None
        self._init_caller()

        # 数据脱敏器
        self._masker = DataMasker()

        # 判断计数器
        self._judgment_count = 0
        self._error_count = 0

        logger.info(f"LLMHelper初始化完成: provider={self.provider}, model={self.model}")

    def _init_caller(self) -> None:
        """初始化LLM调用器"""
        if not self.api_key:
            self._caller = None
            return

        if self.provider == "openai":
            self._caller = OpenAICaller(self.api_key, self.model, self.api_base)
        elif self.provider == "dashscope":
            self._caller = DashScopeCaller(self.api_key, self.model, self.api_base)
        else:
            self._caller = None

    @property
    def is_available(self) -> bool:
        """检查LLM是否可用"""
        return self._caller is not None and bool(self.api_key)

    def _get_cache_key(
        self,
        record_id_1: str,
        record_id_2: str,
        minhash_sim: float,
        feature_sim: float,
    ) -> str:
        """生成缓存键"""
        key_data = f"{record_id_1}:{record_id_2}:{minhash_sim:.4f}:{feature_sim:.4f}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        """获取缓存文件路径"""
        return self.cache_dir / f"{cache_key}.json"

    def _load_from_cache(self, cache_key: str) -> Optional[LLMJudgment]:
        """从缓存加载判断结果"""
        cache_path = self._get_cache_path(cache_key)
        if not cache_path.exists():
            return None

        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            judgment = LLMJudgment(
                record_id_1=data.get("record_id_1", ""),
                record_id_2=data.get("record_id_2", ""),
                decision=LLMDecision(data.get("decision", "uncertain")),
                confidence=data.get("confidence", 0.0),
                reasoning=data.get("reasoning", ""),
                raw_response=data.get("raw_response", ""),
                provider=data.get("provider", ""),
                model=data.get("model", ""),
                tokens_used=data.get("tokens_used", 0),
                latency_ms=data.get("latency_ms", 0),
            )

            logger.debug(f"从缓存加载判断结果: {cache_key}")
            return judgment
        except Exception as e:
            logger.warning(f"读取缓存失败: {e}")
            return None

    def _save_to_cache(self, cache_key: str, judgment: LLMJudgment) -> None:
        """保存判断结果到缓存"""
        cache_path = self._get_cache_path(cache_key)
        try:
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(judgment.to_dict(), f, ensure_ascii=False, indent=2)
            logger.debug(f"判断结果已缓存: {cache_key}")
        except Exception as e:
            logger.warning(f"保存缓存失败: {e}")

    def _build_prompt(
        self,
        record1: Dict[str, Any],
        record2: Dict[str, Any],
        minhash_sim: float,
        feature_sim: float,
    ) -> str:
        """构建Prompt"""
        record1_info = self._format_record_info(record1)
        record2_info = self._format_record_info(record2)

        return LLM_PROMPT_TEMPLATE.format(
            record1_info=record1_info,
            record2_info=record2_info,
            minhash_sim=minhash_sim,
            feature_sim=feature_sim,
        )

    def _format_record_info(self, record: Dict[str, Any]) -> str:
        """格式化记录信息用于Prompt"""
        lines = []
        for key, value in record.items():
            if value:
                lines.append(f"  {key}: {value}")
        return "\n".join(lines) if lines else "  （信息缺失）"

    def _parse_response(self, response_text: str) -> Tuple[LLMDecision, float, str]:
        """解析LLM响应"""
        try:
            # 尝试提取JSON
            text = response_text.strip()

            # 处理可能的markdown代码块
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

            # 查找JSON对象
            start_idx = text.find("{")
            end_idx = text.rfind("}") + 1
            if start_idx >= 0 and end_idx > start_idx:
                json_str = text[start_idx:end_idx]
                data = json.loads(json_str)

                decision_str = data.get("decision", "uncertain")
                confidence = float(data.get("confidence", 0.5))
                reasoning = data.get("reasoning", "")

                if decision_str == "same_patient":
                    decision = LLMDecision.SAME_PATIENT
                elif decision_str == "different_patient":
                    decision = LLMDecision.DIFFERENT_PATIENT
                else:
                    decision = LLMDecision.UNCERTAIN

                return decision, confidence, reasoning
            else:
                raise ValueError("无法从响应中提取JSON")

        except Exception as e:
            logger.warning(f"解析LLM响应失败: {e}, 响应内容: {response_text[:200]}")
            return LLMDecision.ERROR, 0.0, f"解析失败: {str(e)}"

    def judge(
        self,
        record1: MPIRecord,
        record2: MPIRecord,
        minhash_sim: float,
        feature_sim: float,
        use_cache: bool = True,
    ) -> LLMJudgment:
        """判断两条记录是否可能为同一患者

        Args:
            record1: 记录1
            record2: 记录2
            minhash_sim: MinHash相似度
            feature_sim: 特征相似度
            use_cache: 是否使用缓存

        Returns:
            LLM判断结果
        """
        # 检查是否可用
        if not self.is_available:
            logger.warning("LLM不可用，返回无法确定结果")
            return LLMJudgment(
                record_id_1=record1.patient_id,
                record_id_2=record2.patient_id,
                decision=LLMDecision.UNCERTAIN,
                error_message="LLM API密钥未配置",
            )

        # 检查相似度区间
        if minhash_sim < LLMConfig.LLM_SIMILARITY_MIN and feature_sim < LLMConfig.LLM_SIMILARITY_MIN:
            logger.debug(f"相似度过低，跳过LLM判断: minhash={minhash_sim:.2%}, feature={feature_sim:.2%}")
            return LLMJudgment(
                record_id_1=record1.patient_id,
                record_id_2=record2.patient_id,
                decision=LLMDecision.DIFFERENT_PATIENT,
                confidence=0.0,
                reasoning="相似度过低",
            )

        # 生成缓存键
        cache_key = self._get_cache_key(record1.patient_id, record2.patient_id, minhash_sim, feature_sim)

        # 尝试从缓存加载
        if use_cache:
            cached = self._load_from_cache(cache_key)
            if cached:
                return cached

        # 脱敏记录
        masked_record_1 = self._masker.mask_record(record1)
        masked_record_2 = self._masker.mask_record(record2)

        # 构建Prompt
        prompt = self._build_prompt(masked_record_1, masked_record_2, minhash_sim, feature_sim)

        # 调用LLM
        judgment = LLMJudgment(
            record_id_1=record1.patient_id,
            record_id_2=record2.patient_id,
            masked_record_1=masked_record_1,
            masked_record_2=masked_record_2,
            provider=self.provider,
            model=self.model,
        )

        try:
            response_text, tokens_used, latency_ms = self._caller.call(prompt)

            judgment.raw_response = response_text
            judgment.tokens_used = tokens_used
            judgment.latency_ms = latency_ms

            # 解析响应
            decision, confidence, reasoning = self._parse_response(response_text)
            judgment.decision = decision
            judgment.confidence = confidence
            judgment.reasoning = reasoning

            self._judgment_count += 1
            logger.info(f"LLM判断完成: {record1.patient_id} vs {record2.patient_id} -> {decision.value} ({confidence:.2%})")

        except Exception as e:
            judgment.decision = LLMDecision.ERROR
            judgment.error_message = str(e)
            judgment.reasoning = f"LLM调用失败: {str(e)}"
            self._error_count += 1
            logger.error(f"LLM调用失败: {e}")

        # 保存到缓存
        if judgment.decision != LLMDecision.ERROR:
            self._save_to_cache(cache_key, judgment)

        return judgment

    def batch_judge(
        self,
        records: List[Tuple[MPIRecord, MPIRecord, float, float]],
        use_cache: bool = True,
        progress_callback=None,
    ) -> List[LLMJudgment]:
        """批量判断

        Args:
            records: [(记录1, 记录2, minhash_sim, feature_sim), ...]
            use_cache: 是否使用缓存
            progress_callback: 进度回调函数 callback(current, total)

        Returns:
            判断结果列表
        """
        results = []
        total = len(records)

        for i, (rec1, rec2, minhash_sim, feature_sim) in enumerate(records):
            result = self.judge(rec1, rec2, minhash_sim, feature_sim, use_cache)
            results.append(result)

            if progress_callback:
                progress_callback(i + 1, total)

        return results

    def get_stats(self) -> Dict[str, int]:
        """获取统计信息"""
        return {
            "total_judgments": self._judgment_count,
            "errors": self._error_count,
            "cache_size": len(list(self.cache_dir.glob("*.json"))) if self.cache_dir.exists() else 0,
        }

    def clear_cache(self) -> int:
        """清除缓存，返回清除的条目数"""
        if not self.cache_dir.exists():
            return 0

        count = 0
        for cache_file in self.cache_dir.glob("*.json"):
            try:
                cache_file.unlink()
                count += 1
            except Exception as e:
                logger.warning(f"删除缓存文件失败: {cache_file}, {e}")

        logger.info(f"已清除 {count} 条缓存")
        return count


# ==================== 便捷函数 ====================

def judge_pair(
    record1: MPIRecord,
    record2: MPIRecord,
    minhash_sim: float,
    feature_sim: float,
    provider: Optional[str] = None,
) -> LLMJudgment:
    """便捷函数：判断两条记录是否可能为同一患者"""
    helper = LLMHelper(provider=provider)
    return helper.judge(record1, record2, minhash_sim, feature_sim)


def batch_judge_pairs(
    records: List[Tuple[MPIRecord, MPIRecord, float, float]],
    provider: Optional[str] = None,
) -> List[LLMJudgment]:
    """便捷函数：批量判断记录对"""
    helper = LLMHelper(provider=provider)
    return helper.batch_judge(records)