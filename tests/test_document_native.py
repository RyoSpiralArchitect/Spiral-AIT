"""When the optional C++ student is installed, sessions must still own a private model."""
from copy import deepcopy
from importlib import import_module
from importlib.util import find_spec

import pytest

from scripts import demo_document_rules as demo

BACKENDS = [name for name in ("spiral_boundary_gpu", "spiral_boundary_cpp") if find_spec(name)]
if not BACKENDS:
    pytest.skip("Optional C++ boundary modules unavailable", allow_module_level=True)


@pytest.mark.parametrize("name", BACKENDS)
def test_native_session_copies_do_not_share_counts_or_settings(name):
    cpp = import_module(name)
    original = cpp.CppBoundaryStudent()
    links = {"student": original}
    original.attach_phase(links)
    original.attach_encoder(links)
    original.train(["Київ-Львів"], [["Київ", "-", "Львів"]],
                   {"compiled_smoothing": .2, "fallback_bias": .3})
    saved = original.export_state()
    clone = deepcopy(links)["student"]
    assert original is not clone and clone.export_state() == saved
    clone.train(["аб"], [["аб"]], {})
    assert original.export_state() == saved and clone.export_state() != saved
    original.configure({"compiled_smoothing": 7})
    assert clone.export_state()["smoothing"] == .2
    clone.load_state(saved)
    assert clone.export_state() == saved
    recovered = cpp.CppBoundaryStudent()
    recovered.load_state(saved)
    assert recovered.export_state() == saved
    assert recovered.boundary_probs("Харків-Львів") == clone.boundary_probs("Харків-Львів")
    with pytest.raises((TypeError, ValueError)):
        recovered.load_state({**saved, "smoothing": "bad"})
    assert recovered.export_state() == saved
    # Older state dictionaries had no fallback field.
    recovered.load_state({k: v for k, v in saved.items() if k != "fallback_bias"})
    assert recovered.decode("Київ-Львів") == clone.decode("Київ-Львів")


def test_contextual_session_keeps_python_ownership_with_native_installed():
    segmenter, evidence = demo.authored_model()
    handle = segmenter._model.student.compiled_backend
    assert isinstance(handle.impl, import_module(BACKENDS[0]).CppBoundaryStudent)
    snapshot = handle.impl.export_state()
    session = demo.DocumentCyrillicSession(segmenter, evidence, demo.DocumentRules({}))
    local = session.model.student.compiled_backend.impl
    assert local is not handle.impl and session.model.student._fitted_backend == "python"
    local.configure({"compiled_smoothing": 4.5})
    result = session.run(demo.StringTextSource(demo.PROBE))
    assert result["done"] and "".join(result["tokens"]) == demo.PROBE
    assert handle.impl.export_state() == snapshot
