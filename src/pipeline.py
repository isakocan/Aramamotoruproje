"""LLM'siz uçtan uca çalıştırma (referans, test ve performans deneyleri için).

Örnek:
    python -m src.pipeline                      # config.yaml ile tam çalıştırma
    python -m src.pipeline --fraction 0.1       # verinin %10'u
    python -m src.pipeline --no-outliers        # outlier adımı kapalı
"""
from __future__ import annotations

import argparse
import json
import time

from .config import load_config
from .tools.evaluation import evaluate_models
from .tools.execution import run_algorithms
from .tools.features import extract_features
from .tools.filtering import filter_data
from .tools.outliers import apply_outlier_decision, detect_outliers
from .tools.transformation import transform_data
from .workspace import new_run_dir, write_json


def run_pipeline(cfg: dict, tag: str = "pipeline", remove_outliers: bool = True, verbose: bool = True) -> tuple[str, dict]:
    run_dir = str(new_run_dir(cfg, tag))
    timings = {}

    def step(name, fn, *a, **kw):
        t0 = time.perf_counter()
        out = fn(run_dir, cfg, *a, **kw)
        timings[name] = round(time.perf_counter() - t0, 2)
        if verbose:
            print(f"[{name}] {timings[name]}s  {json.dumps(out, ensure_ascii=False, default=str)[:300]}")
        return out

    step("transformation", transform_data)
    step("filtering", filter_data)
    step("feature_extraction", extract_features)
    if cfg["outliers"]["enabled"]:
        step("outlier_detection", detect_outliers)
        step("outlier_apply", apply_outlier_decision, remove=remove_outliers)
    else:
        step("outlier_apply", apply_outlier_decision, remove=False)
    step("algorithm_execution", run_algorithms)
    res = step("evaluation", evaluate_models)
    write_json(f"{run_dir}/pipeline_timings.json", timings)
    return run_dir, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--fraction", type=float, default=None)
    ap.add_argument("--no-outliers", action="store_true")
    ap.add_argument("--tag", default="pipeline")
    a = ap.parse_args()
    ov = {}
    if a.fraction is not None:
        ov["run"] = {"data_fraction": a.fraction}
    if a.no_outliers:
        ov["outliers"] = {"enabled": False}
    cfg = load_config(a.config, ov)
    run_dir, _ = run_pipeline(cfg, a.tag)
    print("run:", run_dir)


if __name__ == "__main__":
    main()
