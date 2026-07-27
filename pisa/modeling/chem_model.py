from transformers import AutoTokenizer, AutoModelForMaskedLM

def load_smiles_model(
        model_name: str = "seyonec/ChemBERTa-zinc-base-v1",
        freeze_base: int = None,
        **kwargs
    ):
    if model_name == "seyonec/ChemBERTa-zinc-base-v1":
        model = AutoModelForMaskedLM.from_pretrained(
            model_name, 
            is_decoder = True,
            **kwargs
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        if freeze_base is not None:
            for p in model.parameters():
                p.requires_grad = False

            for p in model.roberta.encoder.layer[-freeze_base:]:
                p.requires_grad = True

            for p in model.lm_head.parameters():
                p.requires_grad = True

    return model, tokenizer