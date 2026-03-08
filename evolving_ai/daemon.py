"""EvolvingAI 持久化会话网关（后台守护进程）。"""
import asyncio
import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DAEMON_HOST = "127.0.0.1"
DAEMON_PORT = 18765
DAEMON_PID_FILE = Path(".codebuddy/daemon.pid")
DAEMON_HISTORY_FILE = Path(".codebuddy/daemon_history.json")
MAX_SESSIONS = 10
MAX_HISTORY_PER_SESSION = 50


class SessionStore:
    """持久化会话存储。"""

    def __init__(self, path: Path = DAEMON_HISTORY_FILE):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, list[dict]] = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self._sessions, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("保存会话历史失败: %s", e)

    def get_history(self, session_id: str = "default") -> list[dict]:
        return self._sessions.get(session_id, [])

    def append(self, session_id: str, role: str, content: str) -> None:
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        self._sessions[session_id].append({"role": role, "content": content})
        # 截断过长历史
        if len(self._sessions[session_id]) > MAX_HISTORY_PER_SESSION * 2:
            self._sessions[session_id] = self._sessions[session_id][-MAX_HISTORY_PER_SESSION * 2:]
        self._save()

    def clear(self, session_id: str = "default") -> None:
        self._sessions[session_id] = []
        self._save()

    def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())


def start_daemon(host: str = DAEMON_HOST, port: int = DAEMON_PORT) -> None:
    """启动后台网关服务。"""
    try:
        from contextlib import asynccontextmanager
        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse
        import uvicorn
        from pydantic import BaseModel
    except ImportError:
        print("错误：请先安装 fastapi 和 uvicorn: pip install fastapi uvicorn")
        sys.exit(1)

    from .config import Config
    from .compat.legacy import CognitiveAI
    from .storage.persistence import Persistence
    from .core.memory import MemoryType

    cfg = Config.from_env()
    session_store = SessionStore()
    persistence = Persistence()
    ai = CognitiveAI(model=cfg.ollama_model)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 启动时初始化
        await ai._ensure_init()
        learned = persistence.load_learned_facts()
        for fact in learned:
            await ai._memory.store(
                fact["answer"],
                memory_type=MemoryType.LEARNED,
                source="user_correction",
                metadata={"question": fact["question"]},
            )
        if learned:
            print(f"已加载 {len(learned)} 条学习知识")
        yield
        # 关闭时清理（如有需要可在此添加）

    app = FastAPI(title="EvolvingAI Daemon", version="2.0", lifespan=lifespan)

    class ChatRequest(BaseModel):
        message: str
        session_id: str = "default"

    class ClearRequest(BaseModel):
        session_id: str = "default"

    @app.get("/status")
    def status():
        return {
            "status": "running",
            "model": cfg.ollama_model,
            "architecture": "cognitive_loop_v2",
            "sessions": session_store.list_sessions(),
        }

    @app.post("/chat")
    async def chat(req: ChatRequest):
        async def generate():
            import re as _re
            collected = []
            in_final = False
            buffer = ""
            history = session_store.get_history(req.session_id)
            async for token in ai.think_stream(
                req.message,
                session_id=req.session_id,
                history=list(history) if history else None,
            ):
                collected.append(token)
                buffer += token
                if not in_final:
                    m = _re.search(r"最终答案[：:]\s*", buffer)
                    if m:
                        in_final = True
                        after = buffer[m.end():]
                        if after:
                            yield after
                        buffer = ""
                else:
                    yield token
                    buffer = ""
            # 流结束：若没有最终答案标记，输出所有内容
            if not in_final and buffer:
                yield buffer

            full_response = "".join(collected)
            import re as _re2
            final_m = _re2.search(r"最终答案[：:]\s*(.+)", full_response, _re2.DOTALL)
            clean = final_m.group(1).strip() if final_m else full_response.strip()
            session_store.append(req.session_id, "user", req.message)
            session_store.append(req.session_id, "assistant", clean)

        return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")

    @app.get("/history/{session_id}")
    def get_history(session_id: str = "default"):
        return {"session_id": session_id, "history": session_store.get_history(session_id)}

    @app.post("/clear")
    def clear_history(req: ClearRequest):
        session_store.clear(req.session_id)
        return {"status": "cleared", "session_id": req.session_id}

    @app.get("/sessions")
    def list_sessions():
        return {"sessions": session_store.list_sessions()}

    # 保存 PID
    DAEMON_PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    DAEMON_PID_FILE.write_text(str(os.getpid()))

    def _cleanup(sig, frame):
        DAEMON_PID_FILE.unlink(missing_ok=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    print(f"EvolvingAI 网关启动 (v2): http://{host}:{port}")
    print(f"模型: {cfg.ollama_model} | 架构: CognitiveLoop")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def stop_daemon() -> None:
    """停止后台网关。"""
    if not DAEMON_PID_FILE.exists():
        print("网关未运行")
        return
    pid = int(DAEMON_PID_FILE.read_text().strip())
    try:
        import subprocess
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
        DAEMON_PID_FILE.unlink(missing_ok=True)
        print(f"已停止网关 (PID {pid})")
    except Exception as e:
        print(f"停止失败: {e}")
        DAEMON_PID_FILE.unlink(missing_ok=True)


def get_daemon_status() -> dict:
    """获取网关状态。"""
    if not DAEMON_PID_FILE.exists():
        return {"running": False}
    pid = int(DAEMON_PID_FILE.read_text().strip())
    try:
        import subprocess
        # Windows 兼容的进程检查
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True
        )
        if str(pid) in result.stdout:
            return {"running": True, "pid": pid, "port": DAEMON_PORT}
        else:
            DAEMON_PID_FILE.unlink(missing_ok=True)
            return {"running": False}
    except Exception:
        DAEMON_PID_FILE.unlink(missing_ok=True)
        return {"running": False}


def chat_via_daemon(message: str, session_id: str = "default") -> str:
    """通过网关发送消息，返回完整响应。"""
    import requests
    resp = requests.post(
        f"http://{DAEMON_HOST}:{DAEMON_PORT}/chat",
        json={"message": message, "session_id": session_id},
        stream=True,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.text


def stream_via_daemon(message: str, session_id: str = "default"):
    """通过网关流式获取响应。"""
    import requests
    with requests.post(
        f"http://{DAEMON_HOST}:{DAEMON_PORT}/chat",
        json={"message": message, "session_id": session_id},
        stream=True,
        timeout=120,
    ) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=None, decode_unicode=True):
            if chunk:
                yield chunk
