try:
    from .resnet import get_model as _get_resnet
except ImportError:
    _get_resnet = None

try:
    from .vit import get_vit_model, _VIT_REGISTRY
    _VIT_NAMES = set(_VIT_REGISTRY.keys())
except ImportError:
    get_vit_model = None
    _VIT_NAMES = set()

try:
    from .bert import get_bert_model
except ImportError:
    get_bert_model = None


def get_model(model_name: str, dataset: str):
    if model_name in _VIT_NAMES and get_vit_model is not None:
        return get_vit_model(model_name, dataset)
    if _get_resnet is not None:
        return _get_resnet(model_name, dataset)
    raise ImportError(f"Cannot load model '{model_name}' — torchvision not installed")


def list_models():
    return ['resnet18', 'resnet50', 'resnet101', 'resnet152',
            'vit_b_16', 'vit_b_32',
            'bert-base-uncased', 'bert-large-uncased']


__all__ = ['get_model', 'get_bert_model', 'list_models']
