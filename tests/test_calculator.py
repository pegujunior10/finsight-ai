import pytest

from finsight.tools.calculator import safe_eval


def test_arithmetic_and_commas():
    assert safe_eval("(25000 - 22000) / 22000 * 100") == pytest.approx(13.6363636)
    assert safe_eval("round(2 ** 10 / 3, 2)") == 341.33


@pytest.mark.parametrize("bad", ["__import__('os')", "open('x')", "a + 1", "9 ** 999999", "2,40,893 + 1", "1 +"])
def test_rejects_unsafe_input(bad):
    with pytest.raises(ValueError):
        safe_eval(bad)
