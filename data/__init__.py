try:
    from .dataloader import get_dataloaders
except ImportError:
    get_dataloaders = None

from .text_dataloader import get_text_dataloaders
from .vit_dataloader  import get_vit_dataloaders

__all__ = ['get_dataloaders', 'get_text_dataloaders', 'get_vit_dataloaders']
