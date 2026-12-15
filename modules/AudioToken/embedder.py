import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from modules.FGA.atten import Atten

# Final
class Mlp(nn.Module): # MLP Section
    def __init__(self, in_features, out_features, hidden_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_features, out_features),
        )
    def forward(self, x):
        return self.net(x)

class ResBlock(nn.Module):
    def __init__(self, input_size=768*3, output_size=768*3, hidden_ratio=1):
        super(ResBlock, self).__init__()
        self.mlp = Mlp(in_features=input_size, out_features=output_size, hidden_features=input_size * hidden_ratio)
        if input_size != output_size:
            self.shortcut = nn.Linear(input_size, output_size)
        else:
            self.shortcut = None

    def forward(self, x):
        x_ori = self.shortcut(x) if self.shortcut else x
        x = self.mlp(x) + x_ori
        return x

def proj_on_I(A, I, eps=1e-6):
    """
    A, I : (..., d)  같은 shape
    return: (..., d)  A 를 I 에 투영한 벡터
    """
    dot   = (A * I).sum(dim=-1, keepdim=True)             # A·I
    denom = (I * I).sum(dim=-1, keepdim=True).clamp_min(eps)  # I·I (0 나눔 방지)
    return (dot / denom) * I

class FuseBlock(nn.Module):
    def __init__(self, input_size=768*3, dim=768, output_size=512):
        super(FuseBlock, self).__init__()
        # layers
        self.aud_pool = Atten(util_e=[input_size], pairwise_flag=False) # [B, 2304]
        self.img_pool = Atten(util_e=[dim], pairwise_flag=False) # [B, 768]
        self.aud_proj = ResBlock(input_size=input_size, output_size=dim)
        self.img_proj = ResBlock(input_size=dim, output_size=dim)
        
        self.cos_sim = nn.CosineSimilarity(dim=-1, eps=1e-6)

        self.embedder = ResBlock(input_size=dim, output_size=output_size)
        self.fga = Atten(util_e=[output_size], pairwise_flag=False)

        # init
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

    def forward(self, audio_embs, last_hidden_state): #[B, 485, 768] 
        """
        - audio_embs: [B, 496, 2304]
        - last_hidden_state: [B, 484, 768]
        """
        # token & simialrity
        aud_token = self.aud_proj(self.aud_pool([audio_embs])[0]) # [B, 768]
        img_token = self.img_proj(self.img_pool([last_hidden_state])[0]) # [B, 768]
        sim = self.cos_sim(F.normalize(aud_token, dim=-1), F.normalize(img_token, dim=-1)).unsqueeze(-1) # [B, 1]
        
        # FGAEmbedder
        a_rel = proj_on_I(aud_token, img_token)
        a_oth = aud_token - a_rel
        a_vec = (1+sim) * a_rel + (1-sim) * a_oth # [B, 768]

        output = self.embedder(a_vec) # [B, 512]
        return output, img_token, aud_token # [B, 512], [B, 768], [B, 768]
