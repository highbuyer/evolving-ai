
"""推理引擎：问题分类、计划生成、Prompt 构建。"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

@dataclass
class QueryClassification:
    user_input: str
    domain_hints: list[str] = field(default_factory=list)
    intent: str = "general"
    complexity: str = "simple"
    needs_search: bool = False
    needs_compute: bool = False
    computed_answer: str | None = None

_DOMAIN_RULES = [
    ("physics",   ("量子","宇宙","物理","相对论","粒子","黑洞","引力","电磁")),
    ("computer",  ("计算机","编程","代码","算法","软件","程序","CPU","GPU","网络","API","LLM","AI","机器学习")),
    ("logic",     ("逻辑","推理","证明","谬误","命题","公理","定理")),
    ("math",      ("数学","方程","微积分","概率","统计","矩阵","积分","导数")),
    ("medicine",  ("医学","疾病","症状","治疗","药物","诊断","健康")),
    ("history",   ("历史","朝代","战争","文明","古代","近代","革命")),
    ("economics", ("经济","金融","股票","市场","贸易","货币","投资")),
    ("language",  ("语言","翻译","语法","词汇","写作","改写","表达")),
]

_INTENT_RULES = [
    ("explain",  ("解释","什么是","是什么","原理","为什么","怎么理解","含义")),
    ("compare",  ("比较","区别","差异","对比")),
    ("howto",    ("如何","怎么","怎样","步骤","方法","实现","做到")),
    ("list",     ("列出","列举","有哪些","给出","几条","总结")),
    ("realtime", ("今天","最新","现在","当前","刚","新闻","实时","几号","星期","几点","天气")),
    ("creative", ("改写","写一篇","创作","生成","帮我写")),
]

_SEARCH_KEYWORDS = (
    "今天","最新","实时","现在","当前","新闻","几号","星期","几点","天气",
    "什么是","是什么","为什么","如何","怎么","哪里","多少","几个","谁","什么时候",
)
_SEARCH_EXCLUDE = ("你好","谢谢","再见","你是谁","帮我","我想","讲个","随便")


class ReasoningEngine:
    def classify(self, user_input: str) -> QueryClassification:
        domain_hints = [
            d for d, kws in _DOMAIN_RULES if any(k in user_input for k in kws)
        ]
        intent = "general"
        for name, pats in _INTENT_RULES:
            if any(p in user_input for p in pats):
                intent = name
                break
        length = len(user_input)
        has_nested = any(c in user_input for c in ("，","。","并且","同时","另外","以及"))
        if length > 60 or len(domain_hints) >= 2 or has_nested:
            complexity = "complex"
        elif length > 20 or domain_hints:
            complexity = "medium"
        else:
            complexity = "simple"
        needs_search = (
            any(k in user_input for k in _SEARCH_KEYWORDS)
            and not any(k in user_input for k in _SEARCH_EXCLUDE)
            and len(user_input.strip()) > 2
        )
        from ..knowledge.compute import try_compute_math, try_compute_relative_day
        computed = try_compute_relative_day(user_input)
        if not computed and any(k in user_input for k in ("等于","乘以","除以","次方","+","-","×","÷")):
            computed = try_compute_math(user_input)
        needs_compute = computed is not None
        if computed:
            needs_search = False
        return QueryClassification(
            user_input=user_input,
            domain_hints=domain_hints,
            intent=intent,
            complexity=complexity,
            needs_search=needs_search,
            needs_compute=needs_compute,
            computed_answer=computed,
        )

    def build_system_prompt(self, classification: QueryClassification, variant: str = "classic") -> str:
        base = "你是一个智能助手，能够结合领域知识和实时数据回答问题。"
        rules = "如果提供了实时数据，必须直接使用数据中的内容作为答案，不要自行推算。回答要准确、简洁。请直接给出答案，无需展示思考过程。对于危险、违法或有害的请求，直接拒绝。"
        if variant == "cot":
            return base + "请按步骤推理：1.分析问题 2.提取已知信息 3.逐步推理 4.给出结论。" + rules
        if variant == "realtime":
            return base + "当收到实时数据时，必须直接使用数据中的内容，不要自行推算日期、时间、星期。" + rules
        return base + rules

    def build_user_message(
        self,
        classification: QueryClassification,
        memories: list,
        search_result=None,
    ) -> str:
        parts = []
        if classification.computed_answer:
            parts.append(f"参考信息：{classification.computed_answer}")
        if search_result and search_result.snippets:
            time_hint = f"（当前时间：{search_result.current_time}）" if search_result.current_time else ""
            snippets_text = "\n".join(f"  - {s}" for s in search_result.snippets[:3])
            header = f"以下是来自网络搜索的实时数据{time_hint}，请优先参考："
            parts.append(header + "\n" + snippets_text)
        for mem in memories:
            if hasattr(mem, "content"):
                parts.append(f"相关知识：{mem.content}")
        parts.append(f"问题：{classification.user_input}")
        return "\n\n".join(parts)

    def build_confidence_hint(self, confidence: float) -> str:
        """将置信度分数转为 LLM 可理解的提示。"""
        if confidence <= 0.3:
            return "置信度：极低 - 你对此领域知识有限，请明确承认不确定性，不要猜测。"
        elif confidence <= 0.5:
            return "置信度：低 - 请谨慎回答，承认可能存在不确定性。"
        elif confidence <= 0.7:
            return "置信度：中 - 回答时可适当表达不确定性。"
        else:
            return ""
