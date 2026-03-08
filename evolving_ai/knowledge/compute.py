"""确定性计算模块：数学和日期的纯函数计算。无副作用，无 IO。"""
import re as _re

# --- 数学计算 ---

_LOG_RE = _re.compile(r'log[2₂]\s*[\(（]\s*(\d+)\s*[\)）]')
_ARITH_SEQ_RE = _re.compile(r'首项.*?(\d+).*?公差.*?(\d+).*?第(\d+)项')
_MATH_EXPR_RE = _re.compile(r"(\d+(?:\.\d+)?)\s*([+\-×x\*÷/])\s*(\d+(?:\.\d+)?)")
_POWER_RE = _re.compile(r"(\d+(?:\.\d+)?)\s*(?:的)?(\d+)\s*次方")

MATH_KEYWORDS = (
    "等于", "乘以", "除以", "加上", "减去",
    "的积", "的商", "的和", "的差",
    "次方", "平方", "立方", "开方",
    "+", "-", "×", "÷",
    "等差数列", "首项", "公差", "log2", "log₂",
)
MATH_EXCLUDE_KEYWORDS = (
    "情况", "如何", "怎么", "为什么", "什么时候", "有没有", "能否",
)


def try_compute_math(user_input: str) -> str | None:
    """
    从输入中提取并计算数学表达式。
    支持：四则运算、次方、对数、等差数列。
    对「在什么情况下」等语义问题不触发。
    """
    if any(k in user_input for k in MATH_EXCLUDE_KEYWORDS):
        return None
    if not any(k in user_input for k in MATH_KEYWORDS):
        return None

    # 等差数列
    am = _ARITH_SEQ_RE.search(user_input)
    if am:
        try:
            a1, d, n = int(am.group(1)), int(am.group(2)), int(am.group(3))
            return str(a1 + (n - 1) * d)
        except Exception:
            pass

    # 对数
    lm = _LOG_RE.search(user_input)
    if lm:
        try:
            import math
            x = float(lm.group(1))
            result = math.log2(x)
            return str(int(result)) if result == int(result) else str(round(result, 4))
        except Exception:
            pass

    # 次方
    pm = _POWER_RE.search(user_input)
    if pm:
        try:
            result = float(pm.group(1)) ** float(pm.group(2))
            return str(int(result)) if result == int(result) else str(round(result, 6))
        except Exception:
            pass

    # 四则运算
    text = user_input.replace("×", "*").replace("x", "*").replace("÷", "/")
    text = text.replace("除以", "/").replace("乘以", "*")
    m = _MATH_EXPR_RE.search(text)
    if m:
        try:
            import operator as _op
            a, op, b = float(m.group(1)), m.group(2), float(m.group(3))
            op = op.replace("×", "*").replace("x", "*").replace("÷", "/")
            _ops = {"+": _op.add, "-": _op.sub, "*": _op.mul, "/": _op.truediv}
            if op not in _ops:
                return None
            result = _ops[op](a, b)
            return str(int(result)) if result == int(result) else str(round(result, 6))
        except Exception:
            pass

    return None


# --- 日期计算 ---

WEEKDAY_NAMES = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

DAY_OFFSETS: dict[str, int] = {
    "今天": 0, "明天": 1, "后天": 2, "大后天": 3,
    "昨天": -1, "前天": -2, "大前天": -3,
    "一天后": 1, "两天后": 2, "三天后": 3, "四天后": 4, "五天后": 5,
    "一天前": -1, "两天前": -2, "三天前": -3, "四天前": -4, "五天前": -5,
}

_DAY_WORDS_PAT = "|".join(sorted(DAY_OFFSETS.keys(), key=len, reverse=True))
_DAY_CHAIN_RE = _re.compile(
    f'((?:(?:{_DAY_WORDS_PAT})的)*(?:{_DAY_WORDS_PAT}))'
    r'是(星期[一二三四五六日]|周[一二三四五六日])'
    f'.*?((?:(?:{_DAY_WORDS_PAT})的)*(?:{_DAY_WORDS_PAT}))'
    r'是(星期几|周几)'
)


def _chain_to_offset(chain: str) -> int | None:
    """将链式相对日期（如'大前天的后天'）转为相对偏移。"""
    parts = [p.strip() for p in chain.split("的") if p.strip()]
    if not parts or parts[0] not in DAY_OFFSETS:
        return None
    offset = DAY_OFFSETS[parts[0]]
    for p in parts[1:]:
        if p not in DAY_OFFSETS:
            return None
        offset += DAY_OFFSETS[p]
    return offset


def try_compute_relative_day(user_input: str) -> str | None:
    """
    计算链式相对日期。
    例：「明天是星期三，后天是星期几？」→「后天是星期四。」
    """
    m = _DAY_CHAIN_RE.search(user_input)
    if not m:
        return None
    ref_chain, base_str, query_chain = m.group(1), m.group(2), m.group(3)
    base_idx = next(
        (i for i, name in enumerate(WEEKDAY_NAMES)
         if name in base_str or name.replace("星期", "周") in base_str),
        None,
    )
    if base_idx is None:
        return None
    ref_off = _chain_to_offset(ref_chain)
    qry_off = _chain_to_offset(query_chain)
    if ref_off is None or qry_off is None:
        return None
    result_idx = (base_idx + (qry_off - ref_off)) % 7
    return f"{query_chain}是{WEEKDAY_NAMES[result_idx]}。"
