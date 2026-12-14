"""Compression policies. Importing this package registers all of them; ``make(name)`` builds one.

* ``ktv``: the method. ``attention_matching``: the main baseline. Both, and the ablations that share their pipeline,
  are configurations of ``KTVPipeline`` (``ktv.py``).
* ``h2o``, ``random_evict``, ``value_norm``, ``spatial_pool``, ``streammem``, ``kivi``: other baselines
  (``baselines.py``).

``LEGACY_NAMES`` maps the arm names used in the result files of the experiments (``results/``) to these names.
"""

from . import baselines, ktv  # noqa: F401  (registers the policies)
from .base import REGISTRY, Policy, StepContext, register
from .base import make as _make

LEGACY_NAMES = {
    "abl_no_keyfit": "ktv",
    "ktv_h2o_refit_fs": "attention_matching",
    "abl_neither": "ktv_no_refit",
    "ktv_equal_kme_fs_lsqm_multi_first_km3": "ktv_lsq",
    "abl_no_refit": "ktv_lsq_no_refit",
    "abl_quant_first": "ktv_lsq_quant_first",
    "abl_refit_first": "ktv_lsq_refit_first",
    "lsqf_gptqv": "ktv_lsq_gptq_values",
    "lsqf_anchor_oracle": "ktv_lsq_anchor_oracle",
    "attn_evict": "h2o",
    "van_evict": "value_norm",
    "streammem_style": "streammem",
    "kivi_only": "kivi",
}


def make(name: str, **options) -> Policy:
    """Build the policy registered as ``name`` (a legacy arm name from ``results/`` also works)."""
    return _make(LEGACY_NAMES.get(name, name), **options)


__all__ = ["LEGACY_NAMES", "REGISTRY", "Policy", "StepContext", "make", "register"]
