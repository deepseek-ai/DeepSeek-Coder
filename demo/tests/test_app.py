"""Exercise the demo with real Gradio and a small, local model substitute."""
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio

    class InputIds:
        shape = (1, 3)

        def to(self, device):
            assert device == "cpu"
            return self

    tokenizer = Mock()
    tokenizer.eos_token_id = 1
    tokenizer.apply_chat_template.return_value = InputIds()
    model = Mock()
    model.device = "cpu"
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True), bfloat16="bf16"
    )
    transformers = types.SimpleNamespace(
        AutoModelForCausalLM=Mock(from_pretrained=Mock(return_value=model)),
        AutoTokenizer=Mock(from_pretrained=Mock(return_value=tokenizer)),
        TextIteratorStreamer=Mock(return_value=iter(["hello", " world"])),
    )
    spaces = types.SimpleNamespace(GPU=lambda f: f)
    for name, module in [("torch", torch), ("transformers", transformers), ("spaces", spaces)]:
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "app.py"
    spec = importlib.util.spec_from_file_location("demo_app", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, tokenizer, model, gradio


def test_chat_history_and_system_prompt(app):
    module, tokenizer, model, _ = app
    history = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "content": "Reply"},
    ]
    assert list(module.generate("Next", history, "Be concise")) == ["hello", "hello world"]
    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "system", "content": "Be concise"}, *history,
         {"role": "user", "content": "Next"}],
        return_tensors="pt", add_generation_prompt=True,
    )


def test_empty_history_and_gradio_config(app):
    module, tokenizer, model, gradio = app
    assert gradio.__version__ == "5.50.0"
    assert module.demo.get_config_file()["components"]
    assert list(module.generate("Hello", [], ""))[-1] == "hello world"
    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "Hello"}],
        return_tensors="pt", add_generation_prompt=True,
    )
