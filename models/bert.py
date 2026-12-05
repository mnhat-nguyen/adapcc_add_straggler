import torch.nn as nn
from transformers import (
    BertForSequenceClassification,
    BertForQuestionAnswering,
    DistilBertForSequenceClassification,
)

_BERT_REGISTRY = {
    'bert-base-uncased':       (BertForSequenceClassification, 'bert-base-uncased'),
    'bert-large-uncased':      (BertForSequenceClassification, 'bert-large-uncased'),
    'distilbert-base-uncased': (DistilBertForSequenceClassification, 'distilbert-base-uncased'),
}

_DATASET_CLASSES = {
    'imdb': 2,
    'sst2': 2,
    'mnli': 3,
}

_QA_DATASETS = {'squad', 'squad_v2'}


class BertWrapper(nn.Module):
    """Classification wrapper — returns plain logits."""

    def __init__(self, model_name: str, num_classes: int) -> None:
        super().__init__()
        cls, hf_name = _BERT_REGISTRY[model_name]
        self.encoder = cls.from_pretrained(hf_name, num_labels=num_classes)

    def forward(self, x):
        x = dict(x)
        x.pop('labels', None)
        return self.encoder(**x).logits


class QABertWrapper(nn.Module):
    """QA wrapper — returns BertForQuestionAnswering output.

    If input dict contains start_positions / end_positions (training),
    output.loss is populated. During eval these keys are absent.
    """

    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.encoder = BertForQuestionAnswering.from_pretrained(model_name)

    def forward(self, x):
        x = dict(x)
        start_positions = x.pop('start_positions', None)
        end_positions   = x.pop('end_positions',   None)
        x.pop('offset_mapping', None)
        x.pop('gold_answers',   None)
        x.pop('context',        None)
        return self.encoder(
            **x,
            start_positions=start_positions,
            end_positions=end_positions,
        )


def get_bert_model(model_name: str, dataset: str):
    if model_name not in _BERT_REGISTRY:
        raise ValueError(
            f"Unknown BERT model '{model_name}'. "
            f"Choose from {list(_BERT_REGISTRY.keys())}"
        )
    if dataset in _QA_DATASETS:
        return QABertWrapper(model_name)
    return BertWrapper(model_name, _DATASET_CLASSES.get(dataset, 2))
