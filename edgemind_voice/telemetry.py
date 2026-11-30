"""
Hardware probing, VRAM lifecycle management, and latency telemetry for EdgeMind Voice.
"""

from __future__ import annotations
import gc
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Any, Optional

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


@dataclass
class HardwareProfile:
    """Detected hardware profile and execution device."""
    device: str
    device_name: str
    total_memory_gb: float
    free_memory_gb: float
    optimization_tier: str  # "ultra", "high", "medium", "cpu"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "device_name": self.device_name,
            "total_memory_gb": round(self.total_memory_gb, 2),
            "free_memory_gb": round(self.free_memory_gb, 2),
            "optimization_tier": self.optimization_tier,
        }


def probe_hardware() -> HardwareProfile:
    """Inspect local hardware and recommend the optimal voice execution tier."""
    if _HAS_TORCH and torch.cuda.is_available():
        dev_name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        free_vram = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)) / (1024**3)
        
        tier = "ultra" if total_vram >= 8.0 else ("high" if total_vram >= 4.0 else "medium")
        return HardwareProfile(
            device="cuda",
            device_name=dev_name,
            total_memory_gb=total_vram,
            free_memory_gb=free_vram,
            optimization_tier=tier,
        )

    if _HAS_TORCH and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return HardwareProfile(
            device="mps",
            device_name="Apple Silicon (MPS)",
            total_memory_gb=16.0,
            free_memory_gb=12.0,
            optimization_tier="high",
        )

    ram_gb = 8.0
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    return HardwareProfile(
        device="cpu",
        device_name="CPU Execution Engine",
        total_memory_gb=ram_gb,
        free_memory_gb=ram_gb * 0.6,
        optimization_tier="cpu",
    )


def purge_memory() -> None:
    """Force garbage collection and clear GPU VRAM caches to prevent memory leaks."""
    gc.collect()
    if _HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
