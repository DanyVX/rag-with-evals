from bench.smoke import benchmark


def test_recorded_fixture_passes_cold_start() -> None:
    report = benchmark()
    assert report["chunks"] == 2
    assert report["questions"] == 3
    assert report["metrics"]["hit@1"]["mean"] == 1
    assert report["environment"]["hardware"]["ram_bytes"] > 0
    assert report["environment"]["libraries"]["numpy"]
