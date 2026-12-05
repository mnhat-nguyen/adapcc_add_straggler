try:
    from .resnet import get_model
except ImportError:
    get_model = None

from .bert import get_bert_model

__all__ = ['get_model', 'get_bert_model']

def list_models():
    return ['resnet18', 'resnet50', 'resnet101', 'resnet152',
            'bert-base-uncased', 'bert-large-uncased', 'distilbert-base-uncased']
