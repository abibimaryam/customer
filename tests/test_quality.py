from src.quality_gate import violations


def test_quality_gates():
    assert violations() == []
