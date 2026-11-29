"""EPI-250K / EPI-300K frozen EEG encoders (Swiss Epilepsy Center)."""
from .model import EPIEncoder, REGIONS
from .preprocessing import filter_resample, to_regions, electrode_coords, windows, load_raw, region_groups

MODELS = {"epi-250k": "SwissEpilepsyCenter/EPI-250K", "epi-300k": "SwissEpilepsyCenter/EPI-300K"}


def load_model(name="epi-300k", device=None, revision=None):
    """Load a released model by short name, Hugging Face repo id, or local folder (model.safetensors + config.json)."""
    import os
    if os.path.isdir(name):
        return EPIEncoder.from_files(os.path.join(name, "model.safetensors"), os.path.join(name, "config.json"), device)
    from huggingface_hub import hf_hub_download
    repo = MODELS.get(name.lower(), name)
    w = hf_hub_download(repo, "model.safetensors", revision=revision)
    c = hf_hub_download(repo, "config.json", revision=revision)
    return EPIEncoder.from_files(w, c, device)


__all__ = ["EPIEncoder", "REGIONS", "load_model", "filter_resample", "to_regions", "electrode_coords", "windows", "load_raw", "region_groups"]
__version__ = "1.0.0"
