"""The end-to-end self-test must pass (synthetic video, stub components)."""
from multicam.selftest import run_self_test


def test_self_test_passes():
    result = run_self_test(verbose=False)
    assert result["all_passed"], result["checks"]
    assert result["numbers"]["frames_processed"] > 0