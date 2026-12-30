"""Authenticate both local studies and freeze the protocol before calibration."""
import argparse
from pathlib import Path

from scripts.ffn_only.prepare import prepare, read, write
from src.contracts import file_sha256

INDEX = "ae620175684c32deb81962674aee98d2ec403d8b38303111f747e3d37d72c41b"
WIDTHS = (2560, 2816, 3072, 3328, 3584)
BUDGET = 24 * 3072
PARAMETERS = 714_644_288


def verify(old, prev, data, out):
    index = prev / "evidence.sha256"
    if file_sha256(index) != INDEX:
        raise ValueError("Unexpected uniform study archive")
    for row in index.read_text().splitlines():
        if file_sha256(prev / row[66:]) != row[:64]:
            raise ValueError(row[66:])
    prepare(old, data, out)
    manifest = read(out / "splits/manifest.json")
    cal = read(prev / "calibration.json")
    if (read(prev / "splits/manifest.json") != manifest
            or file_sha256(prev / "importance.pt") != manifest["importance_sha256"]
            or cal["importance_sha256"] != manifest["importance_sha256"]
            or cal["train_sha256"] != manifest["exp_d"]["sft_train.jsonl"]
            or cal["first_rows"] != 64 or cal["gold_tokens"] != 6397 or cal["max_score_error"] != 0):
        raise ValueError("Uniform study inputs or channel scores changed")
    write(out / "protocol.json", dict(uniform_evidence=INDEX, choices=WIDTHS, budget=BUDGET,
          parameters=PARAMETERS, split="sft_train", first=64, baseline_nll=cal["nll"],
          objective="sum of single-layer response-token NLL deltas, signed, rounded to 1e-12",
          tie_break="lexicographically smallest widths from layer 0; exclude uniform for B",
          importance_sha256=cal["importance_sha256"], manifest_sha256=file_sha256(out / "splits/manifest.json")))
    print("Both archives verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("old", "prev", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
