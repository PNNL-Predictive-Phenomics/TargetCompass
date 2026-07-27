import torch
import torch.nn as nn

from .loss import focal_loss


class MLPClassificationHead(nn.Module):
    """
    Multi-layer perceptron classification head for binary interaction prediction.
    
    Architecture: shared_dim → shared_dim → shared_dim//2 → classification_dim
    With LayerNorm, ReLU, and Dropout between layers.
    
    Args:
        shared_dim: Input dimension (from cross-attention output)
        classification_dim: Output dimension (default: 2 for binary)
        dropout: Dropout rate between layers
    """
    def __init__(self, shared_dim=768, classification_dim=2, dropout=0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(shared_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, shared_dim // 2),
            nn.LayerNorm(shared_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim // 2, classification_dim),
        )

    def forward(self, x):
        return self.mlp(x)

def extract_sequence_hidden_states(model_output):
    """
    Extract hidden states from different sequence model outputs.
    
    Handles:
    - ESM-2: returns last_hidden_state
    - EVO-1/2: returns logits or hidden_states depending on config
    
    Args:
        model_output: Output from sequence model forward pass
        
    Returns:
        torch.Tensor: Hidden states of shape (batch, seq_len, hidden_dim)
    """
    # ESM-2 style output
    if hasattr(model_output, 'last_hidden_state'):
        return model_output.last_hidden_state
    
    # Dict-style output (some models return dicts)
    if isinstance(model_output, dict):
        if 'last_hidden_state' in model_output:
            return model_output['last_hidden_state']
        if 'hidden_states' in model_output and model_output['hidden_states'] is not None:
            return model_output['hidden_states'][-1]
        if 'logits' in model_output:
            return model_output['logits']
    
    # EVO models with hidden_states output
    if hasattr(model_output, 'hidden_states') and model_output.hidden_states is not None:
        # Return last layer hidden states
        return model_output.hidden_states[-1]
    
    # EVO models returning logits (pre-LM head hidden states)
    if hasattr(model_output, 'logits'):
        return model_output.logits
    
    # Tuple output fallback
    if isinstance(model_output, tuple):
        return model_output[0]
    
    raise ValueError(f"Cannot extract hidden states from model output of type {type(model_output)}")


class SeqSMILESWrapper(nn.Module):
    """
    A wrapper to hold two models, one ingesting smiles, the other sequences. 
    An embedding layer is added on top of each to project them into the same dimension.
    
    Supports:
    - ESM-2 (650M, 3B) for protein sequences
    - EVO-1/EVO-2 (7B, 40B) for protein sequences  
    - ChemBERTa for SMILES strings
    
    Args:
        smiles_model: ChemBERTa or similar model for SMILES
        sequence_model: ESM-2 or EVO model for protein sequences
        shared_dim: Dimension of shared embedding space (default: 768)
        smiles_emb_dim: Output dimension of SMILES model (default: 767 for ChemBERTa)
        sequence_emb_dim: Output dimension of sequence model (default: 1280 for ESM-2, 4096 for EVO-2)
        num_heads: Number of attention heads in cross-attention (default: 8)
        n_blocks: Number of transformer decoder blocks (default: 4)
        classification_dim: Number of output classes (default: 2 for binary)
        cast_seq_model: Whether to cast sequence embeddings to bfloat16
        dropout: Dropout rate (default: 0.2)
        combination_scheme: 'xattn' for cross-attention, 'naive' for simple averaging
    """
    def __init__(
        self, 
        smiles_model, 
        sequence_model, 
        shared_dim=768, 
        smiles_emb_dim=767, 
        sequence_emb_dim=1280, 
        num_heads=8, 
        n_blocks=4, 
        classification_dim=2, 
        cast_seq_model=None, 
        dropout=0.2, 
        combination_scheme='xattn',
        classification_head_type='linear'
    ):
        super().__init__()

        assert shared_dim % num_heads == 0, "shared_dim must be divisible by num_heads"
        assert combination_scheme in ['xattn', 'naive'], "combination_scheme must be either 'xattn' or 'naive'"
        assert classification_head_type in ['linear', 'mlp'], "classification_head_type must be either 'linear' or 'mlp'"

        self.smiles_model = smiles_model
        self.sequence_model = sequence_model
        
        # Store dimensions for reference
        self.smiles_emb_dim = smiles_emb_dim
        self.sequence_emb_dim = sequence_emb_dim
        self.shared_dim = shared_dim

        # Projection layers to shared dimension
        self.embed_smiles = nn.Linear(smiles_emb_dim, shared_dim)
        self.embed_sequence = nn.Linear(sequence_emb_dim, shared_dim)

        self.combination_scheme = combination_scheme

        if combination_scheme == 'xattn':
            dec_block = nn.TransformerDecoderLayer(
                d_model=shared_dim,
                nhead=num_heads,
                dim_feedforward=shared_dim * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True
            )

            self.mha_stack = nn.TransformerDecoder(
                decoder_layer=dec_block,
                num_layers=n_blocks,
            )

        if cast_seq_model:
            self.embed_sequence = self.embed_sequence.to(torch.bfloat16)

        # Classification head: either a single linear layer or a multi-layer MLP
        if classification_head_type == 'mlp':
            self.classification_head = MLPClassificationHead(
                shared_dim=shared_dim,
                classification_dim=classification_dim,
                dropout=dropout
            )
        else:
            self.classification_head = nn.Linear(shared_dim, classification_dim)

        self.loss_fn = focal_loss
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, smiles_inputs, sequence_inputs, output_hidden_states=False):
        """
        Forward pass combining drug and protein embeddings.
        
        Args:
            smiles_inputs: Tokenized SMILES inputs (input_ids, attention_mask)
            sequence_inputs: Tokenized protein sequence inputs (input_ids, attention_mask)
            output_hidden_states: Whether to request hidden states from EVO models
            
        Returns:
            dict with keys:
                - smiles_embed: SMILES embeddings after projection
                - sequence_embed: Sequence embeddings after projection
                - logits: Classification logits
                - smiles_output: Raw SMILES model output
                - sequence_output: Raw sequence model output
        """
        # Get SMILES embeddings
        out_smiles = self.smiles_model(**smiles_inputs)
        
        # Get sequence embeddings - handle EVO models that need output_hidden_states
        if output_hidden_states:
            out_sequence = self.sequence_model(**sequence_inputs, output_hidden_states=True)
        else:
            out_sequence = self.sequence_model(**sequence_inputs)
        
        # Extract hidden states from different model types
        smiles_hidden = out_smiles.logits  # ChemBERTa returns logits
        sequence_hidden = extract_sequence_hidden_states(out_sequence)

        if self.combination_scheme == 'xattn':
            smiles_embed = self.dropout(self.embed_smiles(smiles_hidden))  # B x L_chem x D
            sequence_embed = self.dropout(self.embed_sequence(sequence_hidden))  # B x L_seq x D   

            combined_embs = self.mha_stack(
                tgt=smiles_embed, 
                memory=sequence_embed, 
                tgt_key_padding_mask=smiles_inputs['attention_mask'].bool() == False,
                memory_key_padding_mask=sequence_inputs['attention_mask'].bool() == False
            )  # B x L_chem x D_shared

            # Get only the CLS token (first position)
            combined_embs = combined_embs[:, 0, :]  # B x D_shared
            
        elif self.combination_scheme == 'naive':
            smiles_embeds, seq_embeds = naive_combination(
                out_smiles, out_sequence, smiles_inputs, sequence_inputs
            )

            smiles_embed = self.dropout(self.embed_smiles(smiles_embeds))  # B x D_shared
            sequence_embed = self.dropout(self.embed_sequence(seq_embeds))  # B x D_shared

            combined_embs = (smiles_embed + sequence_embed) / 2  # B x D_shared

        logits = self.classification_head(combined_embs)

        return {
            "smiles_embed": smiles_embed,
            "sequence_embed": sequence_embed,
            "logits": logits,
            "smiles_output": out_smiles,
            "sequence_output": out_sequence
        }
    
    def loss(self, outputs, targets, **kwargs):
        loss = self.loss_fn(outputs['logits'], targets, **kwargs)
        return loss
    
def naive_combination(smiles_outputs, sequence_outputs, smiles_inputs, sequence_inputs):
    """
    A naive combination of the two outputs, just averaging them.
    """
    smiles_denom = smiles_inputs['attention_mask'].sum(axis=1)
    smiles_embeds = (smiles_outputs['logits'] * (smiles_inputs['attention_mask'] / smiles_denom.unsqueeze(-1)).unsqueeze(-1)).sum(axis=1)

    seq_denom = sequence_inputs['attention_mask'].sum(axis=1)
    seq_embeds = (sequence_outputs.get('logits') or sequence_outputs.get('last_hidden_state')) * (sequence_inputs['attention_mask'] / seq_denom.unsqueeze(-1)).unsqueeze(-1)
    seq_embeds = seq_embeds.sum(axis=1)

    return smiles_embeds, seq_embeds

class MultiCrossAttention(nn.Module):
    # N blocks of multi-head attention + feed-forward with layer norm skip connections on each.
    def __init__(
        self,
        embed_dim,
        k_dim,
        v_dim,
        num_heads,
        ff_dim,
        dropout = 0.2,
        n_blocks = 4
    ):
        super(MultiCrossAttention, self).__init__()
        self.embed_dim = embed_dim
        self.k_dim = k_dim
        self.v_dim = v_dim
        self.ff_dim = ff_dim
        self.dropout = dropout
        self.n_blocks = n_blocks

        self.mha_blocks = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, kdim=k_dim, vdim=v_dim)
            for _ in range(n_blocks)
        ])

        self.ff_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, ff_dim),
                nn.ReLU(),
                nn.Linear(ff_dim, embed_dim)
            )
            for _ in range(n_blocks)
        ])

        # layer norm
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, key_padding_mask=None):
        x = q
        for mha, ff in zip(self.mha_blocks, self.ff_blocks):
            attn_output, _ = mha(x, k, v, key_padding_mask=key_padding_mask)
            x = self.dropout(x)
            x = self.layer_norm(x + attn_output)

            ff_output = ff(x)
            x = self.dropout(x)
            x = self.layer_norm(x + ff_output)

        return x