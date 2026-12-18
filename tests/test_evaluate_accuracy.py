import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace


def _load_evaluate():
    for mod_name in ["nltk", "nltk.corpus", "nltk.stem", "wandb", "sklearn", "sklearn.metrics"]:
        sys.modules.setdefault(mod_name, types.ModuleType(mod_name))
    sys.modules["nltk.corpus"].wordnet = SimpleNamespace()
    sys.modules["nltk.stem"].WordNetLemmatizer = object
    sys.modules["nltk.stem"].PorterStemmer = object
    # Simulate 1-ULP floating-point drift from sklearn accuracy_score
    sys.modules["sklearn.metrics"].accuracy_score = lambda preds, golds: (
        sum(p == g for p, g in zip(preds, golds)) / len(golds) + 1e-16 if golds else 0.0
    )
    sys.modules["sklearn.metrics"].precision_recall_fscore_support = lambda *a, **k: (1.0, 1.0, 1.0, None)

    path = Path(__file__).resolve().parents[1] / "evaluation" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("meditron_evaluate", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_accuracy_metric_tolerates_float_ulp_and_empty_data():
    mod = _load_evaluate()

    empty_res = mod.accuracy_metric([], shots=0, cot=False, answer_type="mcq")
    assert empty_res["total"] == 0
    assert empty_res["accuracy"] == 0.0

    mod.eval = lambda out, ans, **kw: (1 if out == ans else 0, out, ans)
    rows = [
        {"gold": "a", "output": "a"},
        {"gold": "b", "output": "b"},
        {"gold": "c", "output": "d"},
    ]
    res = mod.accuracy_metric(rows, shots=0, cot=False, answer_type="mcq")
    assert res["correct"] == 2
    assert res["total"] == 3
