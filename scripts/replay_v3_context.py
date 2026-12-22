"""Replay the E5/E6 baseline fold with the largest observed probability discrepancy."""
import argparse
import io
import os
from pathlib import Path

import numpy as np
import torch

from src.eval.campaign_tasks import BASES, cpt_checkpoint, load_design, policy, tasks
from src.eval.context_curve import fold_indices, score_cell
from src.eval.dataset_loader import load_processed_dataset
from src.utils.atomic import write_json
from src.utils.experiment import code_identity, file_digest
from src.utils.paths import (
    processed_dir,
    require_production_context,
    resolve_base_checkpoint,
    resolve_output_path,
)


def replay():
    require_production_context()
    dataset, fold = "0012.home_credit", 3
    design = load_design()
    data = load_processed_dataset("pd", dataset)
    task = next(t for t in tasks(design, kind="finetune")
                if (t["track"], t["model"], t["dataset_id"], t["fold"]) == ("pd", "v3", dataset, fold))
    paths = {"original": resolve_base_checkpoint(BASES["pd"]["v3"]), "cpt": cpt_checkpoint(task)}
    report = dict(code=code_identity(stage="eval"), job=os.environ["SLURM_JOB_ID"],
                  gpu=torch.cuda.get_device_name(), dataset=dataset, fold=fold,
                  data_sha256=file_digest(processed_dir("pd", f"{dataset}.sanitized.csv"), fresh=True),
                  checkpoints={k: file_digest(v, fresh=True) for k, v in paths.items()}, differences={})
    first = {}
    for kind, seed, starts in (("finetune", 17, ("original", "cpt")), ("context", 91, ("cpt", "original"))):
        torch.manual_seed(seed)
        rules = policy("v3", design, kind=kind)
        context, val, test = fold_indices(data.y, data.task_type, fold, rules)
        context = context[:rules["max_context_rows"]]
        if len(context) != 50_000 or rules["inference_views"]["tabpfn"] != 8:
            raise RuntimeError("The case no longer reproduces the original large-context setup")
        for start in starts:
            print(f"{kind}, {start}, context={len(context)}, test={len(test)}, validation={len(val)}", flush=True)
            _, packed = score_cell(data, context, val, test, paths[start], "tabpfn", rules)
            with np.load(io.BytesIO(packed)) as archive:
                arrays = dict(archive)
            if kind == "finetune":
                first[start] = arrays
                continue
            diffs = {}
            if set(first[start]) != set(arrays) or not {"prediction", "validation_prediction"} <= set(arrays):
                raise RuntimeError(f"{start}: missing or inconsistent replay arrays")
            for key, values in arrays.items():
                reference = first[start][key]
                if key in ("prediction", "validation_prediction"):
                    if reference.shape != values.shape or not values.size or reference.dtype != values.dtype:
                        raise RuntimeError(f"{start}: inconsistent {key} shape or dtype")
                    diffs[key] = float(np.max(np.abs(reference - values)))
                else:
                    np.testing.assert_array_equal(reference, values)
            report["differences"][start] = diffs
            print(start, diffs, flush=True)
    report.update(context_rows=len(context), validation_rows=len(val), test_rows=len(test),
                  tolerance=1e-6)
    report["passed"] = all(d <= report["tolerance"] for case in report["differences"].values()
                           for d in case.values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    receipt = resolve_output_path(args.receipt)
    if receipt.exists():
        raise FileExistsError(receipt)
    report = replay()
    write_json(receipt, report, exclusive=True)
    raise SystemExit(0 if report["passed"] else 1)
