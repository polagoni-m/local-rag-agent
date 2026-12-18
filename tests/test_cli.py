import csv

from ragagent.cli import main
from ragagent.config import REPO_ROOT, load_config
from ragagent.corpus import load_docs
from ragagent.tools import extract_distro_rows


def test_checksums_command(capsys):
    assert main(["checksums"]) == 0
    assert "qa_test.jsonl" in capsys.readouterr().out


def test_distro_csv_matches_snapshot():
    cfg = load_config()
    docs = {d.doc_id: d for d in load_docs(cfg.repo_path(cfg["corpus"]["snapshot"]))}
    rows = extract_distro_rows([s.text for s in docs["Releases"].sections])
    with open(REPO_ROOT / "data" / "ros2_distros.csv", encoding="utf-8") as fh:
        assert list(csv.DictReader(fh)) == rows
    assert {"Humble Hawksbill", "Jazzy Jalisco"} <= {r["distro"] for r in rows}


def test_config_overrides():
    cfg = load_config(overrides={"retrieval.top_k": 3, "new.key": 1})
    assert cfg["retrieval"]["top_k"] == 3 and cfg["new"]["key"] == 1
