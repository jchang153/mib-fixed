class PatchResidualStream:
    """Compatibility placeholder for the old notebook inference cell.

    Training/filtering in the notebook is supported via the local wrappers.
    The old post-hoc model loading path depends on the historical directory
    layout and experiment class structure, which are not preserved here.
    """

    def __init__(self, *args, **kwargs):
        self._message = (
            "PatchResidualStream compatibility is not implemented in the vendored "
            "local subset. The training/filtering notebook cells are supported; "
            "the optional saved-model inference cell needs a separate adapter."
        )

    def build_SAE_feature_intervention(self, *args, **kwargs):
        raise NotImplementedError(self._message)

    def load_featurizers(self, *args, **kwargs):
        raise NotImplementedError(self._message)

    def perform_interventions(self, *args, **kwargs):
        raise NotImplementedError(self._message)
