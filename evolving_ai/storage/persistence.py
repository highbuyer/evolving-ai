"""持久化管理：保存/加载最优配置。"""
import json
import logging
from pathlib import Path
from typing import Any



logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(".codebuddy/evolving_ai_config.json")


class Persistence:
    """配置持久化管理。"""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH):
        """
        初始化持久化管理器。

        Args:
            config_path: 配置文件保存路径
        """
        self.config_path = Path(config_path)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)

    def save_best_variant(
        self,
        variant: str,
        eval_results: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        保存最优 variant 到配置文件。

        Args:
            variant: 最优 variant
            eval_results: 完整的评测结果（用于记录历史）
            metadata: 额外的元数据
        """
        config = {
            "best_variant": variant,
            "eval_results": eval_results,
            "timestamp": self._get_timestamp(),
            "metadata": metadata or {},
        }

        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        logger.info("已保存最优 variant: %s 到 %s", variant, self.config_path)

    def load_best_variant(self) -> str | None:
        """
        从配置文件加载最优 variant。

        Returns:
            最优 variant，若配置不存在则返回 None
        """
        if not self.config_path.exists():
            logger.info("配置文件不存在: %s", self.config_path)
            return None

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = json.load(f)

            variant_str = config.get("best_variant")
            if variant_str:
                variant = variant_str
                logger.info("加载最优 variant: %s", variant)
                return variant
        except Exception as e:
            logger.exception("加载配置文件失败: %s", e)

        return None

    def record_feedback(
        self,
        variant: str,
        score: float,
        intent: str = "general",
    ) -> None:
        """
        记录用户对某次回答的反馈分数。

        Args:
            variant: 本次使用的 variant
            score: 分数（1.0=好，0.0=差）
            intent: 本次问题的意图
        """
        feedback_path = self.config_path.parent / "feedback.json"
        try:
            if feedback_path.exists():
                with open(feedback_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {}

            key = variant
            if key not in data:
                data[key] = {"scores": [], "intents": []}
            data[key]["scores"].append(score)
            data[key]["intents"].append(intent)

            with open(feedback_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            logger.debug("反馈已记录: variant=%s score=%.1f intent=%s", key, score, intent)
        except Exception as e:
            logger.warning("记录反馈失败: %s", e)

    def load_feedback_scores(self) -> dict[str, float]:
        """
        加载各 variant 的平均反馈分数。

        Returns:
            {variant_value: avg_score} 字典，无数据时返回空 dict
        """
        feedback_path = self.config_path.parent / "feedback.json"
        if not feedback_path.exists():
            return {}
        try:
            with open(feedback_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                k: sum(v["scores"]) / len(v["scores"])
                for k, v in data.items()
                if v.get("scores")
            }
        except Exception as e:
            logger.warning("加载反馈数据失败: %s", e)
            return {}

    def generalize_and_save(self, question: str, wrong_answer: str, correct_answer: str, model: str = "qwen2.5:7b") -> str | None:
        """
        让 LLM 从错误中归纳规律，保存可泛化的知识条目。

        Args:
            question: 用户问题
            wrong_answer: 模型错误回答
            correct_answer: 用户提供的正确答案
            model: 用于归纳的 LLM 模型

        Returns:
            归纳出的规律描述，或 None（归纳失败时）
        """
        try:
            import ollama as _ollama
            messages = [
                {"role": "system", "content": "你是一个善于归纳总结的教师。请从具体的错误案例中提炼出可以泛化的规律，用一句话描述。"},
                {"role": "user", "content": (
                    f"问题：{question}\n"
                    f"错误回答：{wrong_answer}\n"
                    f"正确答案：{correct_answer}\n\n"
                    "请归纳：这类问题的解题规律是什么？用一句话描述，使其可以应用到类似的题目上。"
                )},
            ]
            resp = _ollama.chat(model=model, messages=messages)
            rule = resp.get("message", {}).get("content", "").strip()
            import re as _re
            rule = _re.sub(r"<think>.*?</think>", "", rule, flags=_re.DOTALL).strip()
            if rule:
                # 保存原始正确答案
                self.save_learned_fact(question, correct_answer)
                # 保存归纳出的规律（以「规律：」前缀标识）
                self.save_learned_fact(f"[规律]{question}", f"规律：{rule}\n参考答案：{correct_answer}")
                logger.info("归纳规律: %s", rule[:60])
                return rule
        except Exception as e:
            logger.warning("归纳规律失败: %s", e)
            # 失败时仍保存原始答案
            self.save_learned_fact(question, correct_answer)
        return None

    def save_learned_fact(self, question: str, answer: str) -> None:
        """
        保存用户纠错的知识条目。

        Args:
            question: 用户问题（作为匹配模式）
            answer: 正确答案
        """
        facts_path = self.config_path.parent / "learned_facts.json"
        try:
            if facts_path.exists():
                with open(facts_path, "r", encoding="utf-8") as f:
                    facts = json.load(f)
            else:
                facts = []
            facts.append({"question": question, "answer": answer, "timestamp": self._get_timestamp()})
            with open(facts_path, "w", encoding="utf-8") as f:
                json.dump(facts, f, ensure_ascii=False, indent=2)
            logger.info("已保存学习到的知识: %s", question[:30])
        except Exception as e:
            logger.warning("保存知识失败: %s", e)

    def load_learned_facts(self) -> list[dict]:
        """
        加载用户纠错的知识条目。

        Returns:
            [{"question": ..., "answer": ...}] 列表
        """
        facts_path = self.config_path.parent / "learned_facts.json"
        if not facts_path.exists():
            return []
        try:
            with open(facts_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("加载知识失败: %s", e)
            return []

    def _get_timestamp(self) -> str:
        """获取当前时间戳字符串。"""
        from datetime import datetime

        return datetime.now().isoformat()
