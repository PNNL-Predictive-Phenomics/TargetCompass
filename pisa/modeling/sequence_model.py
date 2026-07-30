from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, EsmModel, EsmConfig
import torch
from pisa.modeling.device import make_new_device_map
import json
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default device map path - can be overridden
DEFAULT_DEVICE_MAP_PATH = None  # Set via --device_map_path or leave None for auto placement

# Embedding dimensions for different models
SEQ_EMBED_DIMS = {
    "esm2_t33_650M_UR50D": 1280,
    "esm2_t36_3B_UR50D": 2560,
    "evo-1-8k-base": 4096,
    "evo-2-7b": 4096,
    "evo-2-40b": 6144,
}

def get_seq_embed_dim(model_name: str) -> int:
    """Get the embedding dimension for a given sequence model."""
    if model_name in SEQ_EMBED_DIMS:
        return SEQ_EMBED_DIMS[model_name]
    else:
        logger.warning(f"Unknown model {model_name}, defaulting to 1280 embedding dim")
        return 1280


def load_sequence_model(
        model_name: str = "esm2_t33_650M_UR50D",
        device_map: dict = None,
        evo_device_map: dict = None,
        freeze_base: int = None,
        torch_dtype: torch.dtype = None,
        **kwargs
    ):
    """
    Load a protein sequence model for embedding extraction.
    
    Args:
        model_name: Name of the model to load. Supported:
            - "esm2_t33_650M_UR50D" (default, 650M params)
            - "esm2_t36_3B_UR50D" (3B params)
            - "evo-1-8k-base" (7B params, 8k context)
            - "evo-2-7b" (7B params, 131k context)
            - "evo-2-40b" (40B params, 131k context)
        device_map: Device map for model parallelism (ESM models)
        evo_device_map: Device map for EVO models (deprecated, use FSDP instead)
        freeze_base: Number of layers from output to keep unfrozen (rest frozen)
        torch_dtype: Data type for model weights (e.g., torch.bfloat16)
        **kwargs: Additional arguments passed to model loading
        
    Returns:
        tuple: (model, tokenizer)
    """
    
    # ESM-2 Models
    if model_name.startswith("esm2"):
        model, tokenizer = _load_esm2_model(model_name, device_map, freeze_base, torch_dtype, **kwargs)
    
    # EVO-1 Models (legacy support)
    elif model_name == "evo-1-8k-base":
        model, tokenizer = _load_evo1_model(model_name, evo_device_map, freeze_base, torch_dtype, **kwargs)
    
    # EVO-2 Models (recommended for large-scale training)
    elif model_name.startswith("evo-2"):
        model, tokenizer = _load_evo2_model(model_name, freeze_base, torch_dtype, **kwargs)
    
    else:
        raise ValueError(f"Unknown model: {model_name}. Supported: {list(SEQ_EMBED_DIMS.keys())}")

    return model, tokenizer


def _load_esm2_model(model_name, device_map, freeze_base, torch_dtype, **kwargs):
    """Load ESM-2 protein language model."""
    
    hf_model_name = f"facebook/{model_name}"
    logger.info(f"Loading ESM-2 model: {hf_model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
    
    load_kwargs = {"device_map": device_map, **kwargs}
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
        
    model = EsmModel.from_pretrained(hf_model_name, **load_kwargs)

    if freeze_base is not None:
        logger.info(f"Freezing all layers except last {freeze_base}")
        for p in model.parameters():
            p.requires_grad = False
        for p in model.base_model.encoder.layer[-freeze_base:].parameters():
            p.requires_grad = True

    return model, tokenizer


def _load_evo1_model(model_name, evo_device_map, freeze_base, torch_dtype, **kwargs):
    """
    Load EVO-1 model (legacy support).
    
    WARNING: This uses model parallelism via device_map which is incompatible
    with DDP. Use FSDP training script (train_fsdp.py) instead.
    """
    logger.warning(
        "EVO-1 with device_map is deprecated and incompatible with DDP. "
        "Consider using EVO-2 with FSDP (train_fsdp.py) instead."
    )
    
    hf_model_name = 'togethercomputer/evo-1-8k-base'
    logger.info(f"Loading EVO-1 model: {hf_model_name}")

    config = AutoConfig.from_pretrained(
        hf_model_name, 
        trust_remote_code=True, 
        revision="1.1_fix",
        **kwargs
    )
    config.use_cache = True

    tokenizer = AutoTokenizer.from_pretrained(hf_model_name, trust_remote_code=True)
    tokenizer.pad_token = "X"
    tokenizer.padding_side = "left"

    # Load device map if provided
    if evo_device_map is None and DEFAULT_DEVICE_MAP_PATH and os.path.exists(DEFAULT_DEVICE_MAP_PATH):
        evo_device_map = json.load(open(DEFAULT_DEVICE_MAP_PATH))
    
    if evo_device_map is not None:
        device_map = make_new_device_map(torch.cuda.device_count(), evo_device_map)
    else:
        device_map = "auto"

    load_kwargs = {
        "config": config,
        "trust_remote_code": True,
        "revision": "1.1_fix",
        "device_map": device_map
    }
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    
    model = AutoModelForCausalLM.from_pretrained(hf_model_name, **load_kwargs)

    # Dummy unembed layer to return hidden states instead of logits
    class CustomEmbedding(torch.nn.Module):
        def unembed(self, u):
            return u
    
    model.unembed = CustomEmbedding()

    if freeze_base is not None:
        logger.info(f"Freezing all layers except last {freeze_base}")
        for p in model.parameters():
            p.requires_grad = False
        for p in model.backbone.blocks[-freeze_base:].parameters():
            p.requires_grad = True

    return model, tokenizer


def _load_evo2_model(model_name, freeze_base, torch_dtype, **kwargs):
    """
    Load EVO-2 model for FSDP training.
    
    EVO-2 models should be used with FSDP (train_fsdp.py) for distributed training.
    This function loads the model without device_map, allowing FSDP to handle sharding.
    
    Args:
        model_name: "evo-2-7b" or "evo-2-40b"
        freeze_base: Number of layers to keep unfrozen (for non-LoRA training)
        torch_dtype: Data type (recommend torch.bfloat16)
        **kwargs: Additional arguments
        
    Returns:
        tuple: (model, tokenizer)
    """
    
    # Map model names to HuggingFace paths
    evo2_models = {
        "evo-2-7b": "arcinstitute/evo-2-7b",
        "evo-2-40b": "arcinstitute/evo-2-40b",
    }
    
    if model_name not in evo2_models:
        raise ValueError(f"Unknown EVO-2 model: {model_name}. Supported: {list(evo2_models.keys())}")
    
    hf_model_name = evo2_models[model_name]
    logger.info(f"Loading EVO-2 model: {hf_model_name}")
    
    # Load config
    config = AutoConfig.from_pretrained(
        hf_model_name,
        trust_remote_code=True,
        **kwargs
    )
    config.use_cache = False  # Disable KV cache for training
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        hf_model_name,
        trust_remote_code=True
    )
    # EVO-2 uses byte-level tokenization, set padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "X"
    tokenizer.padding_side = "left"  # Left padding for causal LM
    
    # Load model - NO device_map, let FSDP handle distribution
    load_kwargs = {
        "config": config,
        "trust_remote_code": True,
    }
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    
    logger.info(f"Loading model weights (this may take a while for {model_name})...")
    model = AutoModelForCausalLM.from_pretrained(hf_model_name, **load_kwargs)
    
    # Freeze base layers if specified (for non-LoRA training)
    if freeze_base is not None:
        logger.info(f"Freezing all layers except last {freeze_base}")
        for p in model.parameters():
            p.requires_grad = False
        
        # EVO-2 uses StripedHyena architecture with blocks
        if hasattr(model, 'backbone') and hasattr(model.backbone, 'blocks'):
            for p in model.backbone.blocks[-freeze_base:].parameters():
                p.requires_grad = True
        else:
            logger.warning("Could not find backbone.blocks for selective unfreezing")
    
    logger.info(f"EVO-2 model loaded successfully. Hidden size: {config.hidden_size}")
    
    return model, tokenizer


def get_hidden_states(model_output, model_type: str = "esm2"):
    """
    Extract hidden states from different model outputs.
    
    Args:
        model_output: Output from model forward pass
        model_type: Type of model ("esm2", "evo1", "evo2")
        
    Returns:
        torch.Tensor: Hidden states tensor of shape (batch, seq_len, hidden_dim)
    """
    if model_type.startswith("esm"):
        # ESM models return last_hidden_state
        return model_output.last_hidden_state
    
    elif model_type.startswith("evo"):
        # EVO models (causal LM) return logits or hidden_states
        if hasattr(model_output, 'hidden_states') and model_output.hidden_states is not None:
            # Return last layer hidden states
            return model_output.hidden_states[-1]
        elif hasattr(model_output, 'last_hidden_state'):
            return model_output.last_hidden_state
        else:
            # Fallback: some EVO versions return logits directly
            # This is the pre-LM-head hidden states
            return model_output.logits
    
    else:
        # Generic fallback
        if hasattr(model_output, 'last_hidden_state'):
            return model_output.last_hidden_state
        elif hasattr(model_output, 'hidden_states'):
            return model_output.hidden_states[-1]
        else:
            return model_output[0]
