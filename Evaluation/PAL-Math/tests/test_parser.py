import importlib.util
from pathlib import Path


def _load_parser():
    path = Path(__file__).resolve().parents[1] / 'utils' / 'parser.py'
    spec = importlib.util.spec_from_file_location('pal_math_parser', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parser = _load_parser()


def test_strip_string_removes_quotes():
    assert parser.strip_string("'5'") == '5'
    assert parser.strip_string('"5"') == '5'
    assert parser.strip_string('5') == '5'


def test_extract_answer_removes_boxed_quotes():
    assert parser.extract_answer("The answer is $\\boxed{'5'}$") == '5'
    assert parser.extract_answer('The answer is $\\boxed{"5"}$') == '5'
