from . import modalities
from .daic_woz import DaicWozDataset, DaicWozEvaluationDataset
from .edaic_woz import EDaicWozDataset, EDaicWozEvaluationDataset
from .eatd_dataset import EATDDataset, EATDEvaluationDataset


class _UnavailableDataset:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("This dataset loader is not included in this project copy.")


DVlogDataset = _UnavailableDataset
DVlogEvaluationDataset = _UnavailableDataset
OriginalDVlogDataset = _UnavailableDataset
OriginalDVlogEvaluationDataset = _UnavailableDataset
OriginalDVlogNewSplitDataset = _UnavailableDataset
OriginalDVlogNewSplitEvaluationDataset = _UnavailableDataset
