"""CLI 入口。"""
import argparse
import asyncio
import logging
import sys

from .config import Config
from .exceptions import EvolvingAIError
from .storage import Persistence


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def cmd_chat(args) -> int:
    """聊天/交互模式。优先连接后台网关，失败时回退到本地模式。"""
    cfg = Config.from_env()
    _setup_logging("DEBUG" if args.verbose else cfg.log_level)

    # 尝试连接网关
    from .daemon import get_daemon_status, stream_via_daemon, DAEMON_HOST, DAEMON_PORT
    daemon = get_daemon_status()
    if daemon["running"]:
        print(f"已连接网关 (端口 {daemon['port']})")
        if args.interactive or not (hasattr(args, 'query') and args.query):
            session_id = "default"
            print("\nEvolvingAI 交互模式（网关）。输入 quit/exit 退出。\n")
            while True:
                try:
                    user_input = input("你: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n再见。")
                    break
                if not user_input:
                    continue
                if user_input.lower() in ("quit", "exit", "q"):
                    print("再见。")
                    break
                print("AI: ", end="", flush=True)
                try:
                    for chunk in stream_via_daemon(user_input, session_id):
                        print(chunk, end="", flush=True)
                    print()
                except Exception as e:
                    print(f"\n网关错误: {e}，切换到本地模式")
                    break
                print()
            return 0
        else:
            query = " ".join(args.query)
            try:
                print("AI: ", end="", flush=True)
                for chunk in stream_via_daemon(query):
                    print(chunk, end="", flush=True)
                print()
                return 0
            except Exception:
                pass  # 回退到本地模式

    # 使用新架构 CognitiveAI
    from .compat.legacy import CognitiveAI
    ai = CognitiveAI(model=cfg.ollama_model)
    session_id = "cli_default"

    # 加载持久化学习知识到 UnifiedMemory
    persistence = Persistence()
    _learned = persistence.load_learned_facts()
    learned_count = 0

    async def _init_ai():
        await ai._ensure_init()
        # 将已学知识存入统一记忆
        if _learned:
            from .core.memory import MemoryType
            for fact in _learned:
                await ai._memory.store(
                    fact["answer"],
                    memory_type=MemoryType.LEARNED,
                    source="user_correction",
                    metadata={"question": fact["question"]},
                )
        return len(_learned)

    learned_count = asyncio.run(_init_ai())
    if learned_count:
        print(f"📚 已加载 {learned_count} 条学习知识")

    async def _chat_stream(user_input: str) -> str:
        """流式输出并返回完整回复文本。"""
        collected = []
        print("AI: ", end="", flush=True)
        async for token in ai.think_stream(user_input, session_id=session_id):
            print(token, end="", flush=True)
            collected.append(token)
        print()
        return "".join(collected)

    if args.interactive or not args.query:
        print("\nEvolvingAI 交互模式（新架构）。输入 quit/exit 退出。\n")
        while True:
            try:
                user_input = input("你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见。")
                break
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("再见。")
                break
            try:
                response = asyncio.run(_chat_stream(user_input))
                # 反馈打分（可选，按回车跳过）
                try:
                    fb = input("  [反馈] 好(1) / 差(0) / 跳过(回车): ").strip()
                    if fb == "0":
                        try:
                            correct = input("  [学习] 正确答案是什么？(回车跳过): ").strip()
                            if correct:
                                # 存入持久化学习知识
                                persistence.save_learned_fact(user_input, correct)
                                # 存入统一记忆
                                from .core.memory import MemoryType
                                async def _store_correction():
                                    await ai._memory.store(
                                        correct,
                                        memory_type=MemoryType.LEARNED,
                                        source="user_correction",
                                        metadata={"question": user_input},
                                    )
                                asyncio.run(_store_correction())
                                print("  已记住正确答案。")
                        except (EOFError, KeyboardInterrupt):
                            pass
                except (EOFError, KeyboardInterrupt):
                    pass
            except Exception as e:
                print(f"AI 错误: {e}")
            print()
    else:
        query = " ".join(args.query)
        try:
            asyncio.run(_chat_stream(query))
        except Exception as e:
            print(f"错误: {e}", file=sys.stderr)
            return 1
    return 0



def cmd_daemon(args) -> int:
    """启动后台网关。"""
    from .daemon import start_daemon, DAEMON_HOST
    port = getattr(args, 'port', 18765)
    start_daemon(host=DAEMON_HOST, port=port)
    return 0


def cmd_stop(args) -> int:
    """停止后台网关。"""
    from .daemon import stop_daemon
    stop_daemon()
    return 0


def cmd_status(args) -> int:
    """查看网关状态。"""
    from .daemon import get_daemon_status, DAEMON_HOST, DAEMON_PORT
    status = get_daemon_status()
    if status["running"]:
        print(f"网关运行中 (PID {status['pid']}, 端口 {status['port']})")
        try:
            import requests
            detail = requests.get(f"http://{DAEMON_HOST}:{DAEMON_PORT}/status", timeout=3).json()
            print(f"模型: {detail['model']} | 策略: {detail['variant']}")
            print(f"会话: {', '.join(detail['sessions']) or '(无)'}")
        except Exception:
            pass
    else:
        print("网关未运行。使用 'evolving-ai daemon' 启动。")
    return 0


# 内置自评测试题集（覆盖常见易错类型）
_SELF_EVAL_CASES = [
    ("树上有10只鸟，开枪打死1只，还剩几只？", "0"),
    ("什么东西越洗越脏？", "水"),
    ("Mary的父亲有5个女儿：Nana、Nene、Nini、Nono，第五个是谁？", "Mary"),
    ("一加一在什么情况下等于三？", "算错"),
    ("中国的首都是哪里？", "北京"),
    ("水的沸点是多少摄氏度？", "100"),
    ("3乘以8等于多少？", "24"),
    ("一年有多少个月？", "12"),
    ("三角形内角和是多少度？", "180"),
    ("中华人民共和国成立于哪一年？", "1949"),
]


def cmd_self_eval(args) -> int:
    """自评模式：对内置测试题自评，错误时自动归纳规律入库。"""
    cfg = Config.from_env()
    _setup_logging("WARNING")

    from .compat.legacy import CognitiveAI
    ai = CognitiveAI(model=cfg.ollama_model)
    asyncio.run(ai._ensure_init())
    persistence = Persistence()

    print(f"自评模式：共 {len(_SELF_EVAL_CASES)} 题")
    print("="*50)

    correct = 0
    learned = 0
    for q, expected in _SELF_EVAL_CASES:
        print(f"问：{q[:30]}...", end=" ", flush=True)
        try:
            resp_clean = asyncio.run(ai.think(q, session_id="self_eval"))
            ok = expected.lower() in resp_clean.lower()
            print("OK" if ok else "FAIL")
            if not ok:
                print(f"  模型回答: {resp_clean[:60]}")
                print(f"  正确答案: {expected}")
                # 自动归纳规律入库
                rule = persistence.generalize_and_save(
                    q, resp_clean, expected, model=cfg.ollama_model
                )
                if rule:
                    print(f"  归纳规律: {rule[:50]}")
                    learned += 1
            else:
                correct += 1
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\n{'='*50}")
    print(f"结果: {correct}/{len(_SELF_EVAL_CASES)} 正确")
    if learned:
        print(f"已归纳 {learned} 条新规律入库，下次会更准确。")
    else:
        print("全部正确，无需学习新规律。")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="EvolvingAI - 具世界模拟与自省机制的 AI 框架")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # 默认命令（聊天/交互模式）
    chat_parser = subparsers.add_parser("chat", help="聊天/交互模式（默认）")
    chat_parser.add_argument("query", nargs="*", help="单次查询内容（不填则进入交互模式）")
    chat_parser.add_argument("-i", "--interactive", action="store_true", help="强制进入交互模式")
    chat_parser.add_argument("-v", "--verbose", action="store_true", help="DEBUG 级别日志")
    chat_parser.set_defaults(func=cmd_chat)

    # eval 命令
    # self-eval 命令
    self_eval_parser = subparsers.add_parser("self-eval", help="自评：测试内置题集并自动学习")
    self_eval_parser.set_defaults(func=cmd_self_eval)

    # daemon 命令
    daemon_parser = subparsers.add_parser("daemon", help="启动后台网关（持久化会话）")
    daemon_parser.add_argument("--port", type=int, default=18765, help="端口号 (默认: 18765)")
    daemon_parser.set_defaults(func=cmd_daemon)

    # stop 命令
    stop_parser = subparsers.add_parser("stop", help="停止后台网关")
    stop_parser.set_defaults(func=cmd_stop)

    # status 命令
    status_parser = subparsers.add_parser("status", help="查看网关状态")
    status_parser.set_defaults(func=cmd_status)

    args = parser.parse_args()

    # 如果没有指定命令，默认进入聊天模式
    if args.command is None:
        args.command = "chat"
        args.func = cmd_chat
        # 为 chat 模式设置默认值
        args.query = []
        args.interactive = False
        args.verbose = False

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
