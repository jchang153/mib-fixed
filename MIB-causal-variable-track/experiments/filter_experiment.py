from pathlib import Path
import sys
from typing import Callable, Any

from tqdm.auto import tqdm
from datasets import Dataset

sys.path.append(str(Path(__file__).resolve().parent.parent / "CausalAbstraction"))

from causalab.experiments.filter import filter_dataset
from tasks.hf_dataloader import CounterfactualDataset


class FilterExperiment:
    """Compatibility wrapper for the old MIB notebook API."""

    def __init__(self, pipeline, causal_model, checker: Callable[[Any, Any], bool]):
        self.pipeline = pipeline
        self.causal_model = causal_model
        self.checker = checker

    def filter(self, datasets, verbose: bool = False, batch_size: int = 32):
        filtered = {}
        iterator = datasets.items()
        if verbose:
            iterator = tqdm(iterator, total=len(datasets), desc="Filtering datasets")

        for name, dataset in iterator:
            examples = list(dataset)
            kept = filter_dataset(
                examples,
                pipeline=self.pipeline,
                causal_model=self.causal_model,
                metric=self.checker,
                batch_size=batch_size,
                validate_counterfactuals=False,
            )
            hf_dataset = Dataset.from_list(kept)
            filtered[name] = CounterfactualDataset(dataset=hf_dataset, id=dataset.id)

        return filtered
