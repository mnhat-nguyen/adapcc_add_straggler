import torch.nn as nn
import torchvision.models as tvm

_VIT_REGISTRY = {
    'vit_b_16': (tvm.vit_b_16, tvm.ViT_B_16_Weights.IMAGENET1K_V1),
    'vit_b_32': (tvm.vit_b_32, tvm.ViT_B_32_Weights.IMAGENET1K_V1),
}

_DATASET_CLASSES = {
    'tiny_imagenet': 200,
    'imagenet1k':    1000,
}


def get_vit_model(model_name: str, dataset: str):
    if model_name not in _VIT_REGISTRY:
        raise ValueError(f"Unknown ViT model '{model_name}'. Choose from {sorted(_VIT_REGISTRY)}")
    fn, weights = _VIT_REGISTRY[model_name]
    model = fn(weights=weights)
    num_classes = _DATASET_CLASSES.get(dataset, 1000)
    if num_classes != 1000:
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model
