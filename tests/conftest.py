"""pytest 配置。"""
import pytest

from evolving_ai import CognitiveAI, Config


@pytest.fixture
def config():
    return Config(
        mcp_timeout_sec=1.0,
        mcp_max_retries=0,
        log_level="WARNING",
        ollama_model="test-model",
    )


@pytest.fixture
def cognitive_ai():
    """CognitiveAI 实例（不初始化，不连接 Ollama）。"""
    return CognitiveAI(model="test-model")
