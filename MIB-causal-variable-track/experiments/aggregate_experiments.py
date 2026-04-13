from pathlib import Path
import json
import os
import sys
import tempfile
from typing import Any

sys.path.append(str(Path(__file__).resolve().parent.parent / "CausalAbstraction"))

from causalab.causal.causal_utils import save_counterfactual_examples
from causalab.experiments.interchange_targets import build_residual_stream_targets
from causalab.experiments.jobs.DAS_grid import train_DAS


def _flatten_datasets(datasets_dict):
    examples = []
    for dataset in datasets_dict.values():
        examples.extend(list(dataset))
    return examples


def _convert_config(config: dict[str, Any] | None, target_variable: str) -> dict[str, Any]:
    config = dict(config or {})
    return {
        "intervention_type": "interchange",
        "train_batch_size": config.get("batch_size", 32),
        "evaluation_batch_size": config.get("evaluation_batch_size", 64),
        "training_epoch": config.get("training_epoch", 4),
        "init_lr": config.get("init_lr", 0.001),
        "DAS": {"n_features": config.get("n_features", 16)},
        "id": f"residual_stream_DAS_{target_variable}",
    }


def residual_stream_baselines(
    pipeline,
    task,
    token_positions,
    train_data,
    test_data,
    config,
    target_variables,
    checker,
    start,
    end,
    verbose,
    model_dir,
    results_dir,
    methods,
):
    """Minimal compatibility layer for the example notebook.

    Supports the DAS path used by `example_submission.ipynb`.
    """

    unsupported = [method for method in methods if method != "DAS"]
    if unsupported:
        raise NotImplementedError(
            f"Compatibility layer currently supports only methods=['DAS']; got {methods}"
        )

    train_examples = _flatten_datasets(train_data)
    test_examples = _flatten_datasets(test_data)

    if not train_examples:
        raise ValueError("train_data is empty after filtering")
    if not test_examples:
        raise ValueError("test_data is empty after filtering")

    layers = list(range(start, end))
    if not layers:
        raise ValueError(f"Invalid layer range start={start}, end={end}")

    results = {}
    base_output_dir = os.path.join(results_dir, os.path.basename(model_dir))
    os.makedirs(base_output_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mib_cf_") as tmpdir:
        train_path = os.path.join(tmpdir, "train.json")
        test_path = os.path.join(tmpdir, "test.json")
        save_counterfactual_examples(train_examples, train_path)
        save_counterfactual_examples(test_examples, test_path)

        for target_variable in target_variables:
            targets = build_residual_stream_targets(
                pipeline=pipeline,
                layers=layers,
                token_positions=token_positions,
                mode="one_target_per_unit",
                target_output=True,
            )
            output_dir = os.path.join(base_output_dir, f"DAS_{target_variable}")
            run_result = train_DAS(
                causal_model=task,
                interchange_targets=targets,
                train_dataset_path=train_path,
                test_dataset_path=test_path,
                pipeline=pipeline,
                target_variable_group=(target_variable,),
                output_dir=output_dir,
                metric=checker,
                config=_convert_config(config, target_variable),
                save_results=True,
                verbose=verbose,
            )
            results[target_variable] = run_result

    summary_path = os.path.join(base_output_dir, "compat_results_summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {
                var: {
                    "train_avg_score": result["metadata"]["train_avg_score"],
                    "test_avg_score": result["metadata"]["test_avg_score"],
                    "test_best_location": result["metadata"]["test_best_location"],
                    "output_dir": os.path.join(base_output_dir, f"DAS_{var}"),
                }
                for var, result in results.items()
            },
            f,
            indent=2,
        )

    return results
