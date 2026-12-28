"""CapaSplat on MonoGS. The backbone calls build() once in the mapping process, then the hooks of MonoGSCapacity."""
from capasplat.monogs.adapter import MonoGSCapacity


def build(config, background, save_dir):
    from capasplat.config import CapaConfig
    return MonoGSCapacity(CapaConfig(**config["CapaSplat"]), config, background, save_dir)
