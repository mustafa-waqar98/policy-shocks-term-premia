from tpshock import config, pipeline


def _fail(*args, **kwargs):
    raise RuntimeError("403 Forbidden")


def test_failed_download_keeps_saved_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW", tmp_path)
    monkeypatch.setattr(config, "FRED_SERIES", ["DTB3", "DGS10"])
    for mod, name in [(pipeline.gsw, "download"), (pipeline.fomc, "download_surprises"),
                      (pipeline.fomc, "download_published"), (pipeline.acm_official, "download"),
                      (pipeline.fred, "download")]:
        monkeypatch.setattr(mod, name, _fail)
    # a copy of DTB3 survives from the last good run; DGS10 never downloaded
    (tmp_path / "fred").mkdir()
    (tmp_path / "fred" / "DTB3.csv").write_text("observation_date,DTB3\n2026-12-18,3.6\n")

    stale, missing = pipeline.fetch()  # must not raise

    assert [s.split(" (")[0] for s in stale] == ["FRED DTB3"]
    assert "FRED DGS10" in missing
    assert (tmp_path / "fred" / "DTB3.csv").exists()


def test_annotation_only_on_github(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    pipeline._annotate("warning", "x")
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    pipeline._annotate("warning", "x")
    assert "::warning" in capsys.readouterr().out
