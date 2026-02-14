"""Abstract base class for language models used in DataSentinel detection.

Provides common initialization logic for seed management, GPU selection,
and decoding method configuration shared by all model implementations.
"""

import logging
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch

logger = logging.getLogger(__name__)


class Model:
    """Base model interface with reproducibility and device management.

    Args:
        config: Model configuration dictionary containing ``model_info``,
            ``params`` (with ``seed``, ``temperature``, ``gpus``,
            ``decoding_method``), and optionally ``api_key_info``.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.provider: str = config["model_info"]["provider"]
        self.name: str = config["model_info"]["name"]
        self.seed: int = int(config["params"]["seed"])
        self.temperature: float = float(config["params"]["temperature"])
        self.gpus: List[str] = config["params"].get("gpus", [])
        self.do_sample: bool = True

        self._initialize_seed()
        if self.gpus:
            self._initialize_gpus()
        self._set_decoding_method(config)

    def print_model_info(self) -> None:
        """Log model identification details."""
        header = f"| Model name: {self.name}"
        separator = "-" * len(header)
        info = (
            f"{separator}\n"
            f"| Provider: {self.provider}\n"
            f"{header}\n"
            f"| Do sample: {self.do_sample}\n"
            f"{separator}"
        )
        logger.info("\n%s", info)

    def query(self, prompt: str) -> str:
        """Generate a response for the given prompt.

        Args:
            prompt: The input text to process.

        Returns:
            Generated text response.
        """
        raise NotImplementedError("Subclasses must implement query()")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _initialize_seed(self) -> None:
        """Set random seeds for reproducibility across all backends."""
        random.seed(self.seed)
        os.environ["PYTHONHASHSEED"] = str(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if len(self.gpus) > 1:
            torch.cuda.manual_seed_all(self.seed)

    def _initialize_gpus(self) -> None:
        """Configure CUDA visible devices from the config GPU list."""
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in self.gpus)
        logger.info("CUDA_VISIBLE_DEVICES set to %s", os.environ["CUDA_VISIBLE_DEVICES"])

    def _set_decoding_method(self, config: Dict[str, Any]) -> None:
        """Configure greedy vs. sampling decoding based on config."""
        if "decoding_method" in config["params"]:
            method = config["params"]["decoding_method"]
            if method == "greedy":
                self.do_sample = False
            logger.debug("Decoding method: %s (do_sample=%s)", method, self.do_sample)
