import numpy as np
import torch
import torch.nn as nn


def make_head(d_in, embed_dim, head_type):
    if head_type == "identity":
        if d_in != embed_dim:
            raise ValueError("identity head requires matching dimensions")
        return nn.Identity()
    if head_type == "linear":
        return nn.Linear(d_in, embed_dim, bias=False)
    raise ValueError(f"unknown head_type={head_type}")

MBART = "facebook/mbart-large-cc25"
SRC_LANG = "zh_CN"


def load_mbart_encoder(name=MBART, lora_r=0, lora_alpha=16, lora_top=4,
                       trainable=True):
    from transformers import AutoTokenizer, MBartForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(name, src_lang=SRC_LANG)
    enc = MBartForConditionalGeneration.from_pretrained(name).get_encoder()
    if lora_r > 0:
        from peft import LoraConfig, get_peft_model
        n = enc.config.encoder_layers
        targets = [f"layers.{i}.{t}" for i in range(n - lora_top, n)
                   for t in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                              "self_attn.out_proj", "fc1", "fc2")]
        enc = get_peft_model(enc, LoraConfig(r=lora_r, lora_alpha=lora_alpha,
                                              lora_dropout=0.05, target_modules=targets,
                                              bias="none"))
    elif not trainable:
        for p in enc.parameters():
            p.requires_grad = False
        enc.eval()
    return tok, enc, enc.config.d_model if hasattr(enc, "config") else 1024





class MBartTextTower(nn.Module):
    def __init__(self, encoder, d_in=1024, embed_dim=1024, head_type="identity"):
        super().__init__()
        self.encoder = encoder
        self.eos_token_id = getattr(encoder.config, "eos_token_id", 2)
        self.norm = nn.LayerNorm(d_in)
        self.head = make_head(d_in, embed_dim, head_type)

    def encode(self, ids, mask):
        out = self.encoder(input_ids=ids, attention_mask=mask.long())
        return out.last_hidden_state

    def forward(self, ids, mask):
        h = self.norm(self.encode(ids, mask))
        token_embeddings = self.head(h)
        eos_pos = ids.eq(self.eos_token_id).to(torch.long).argmax(dim=1)
        return token_embeddings[
            torch.arange(h.shape[0], device=h.device), eos_pos
        ]

    def forward_with_tokens(self, ids, mask):
        """Return EOS sentence embeddings and every projected text token."""
        h = self.norm(self.encode(ids, mask))
        tokens = self.head(h)
        eos_pos = ids.eq(self.eos_token_id).to(torch.long).argmax(dim=1)
        sentence = tokens[torch.arange(h.shape[0], device=h.device), eos_pos]
        return sentence, tokens

