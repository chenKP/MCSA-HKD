"""Public identifier for MCSA-HKD; training implementation is not yet released."""

from ._base import BaseDistiller
from .registry import register_distiller


@register_distiller
class MCSA_HKD(BaseDistiller):
    """Multi-Level Class Structure Alignment for Heterogeneous Knowledge Distillation.

    This pre-acceptance release exposes the method name only. The complete
    implementation will be released after paper acceptance.
    """

    requires_feat = True

    def __init__(self, student, teacher, criterion, args, **kwargs):
        raise NotImplementedError(
            "MCSA-HKD training code will be released after paper acceptance. "
            "The released student checkpoints can be loaded directly with timm."
        )
