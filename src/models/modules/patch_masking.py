import random

import torch
from torch import nn

from .basic_functions import multi_dim_repeat_interleave


class RandomPatchMaskMaker3D(nn.Module):
    def __init__(self, embed_dim: int, mask_prob: float=None, decoder_all_mask=False, mask_chain=(1, 1, 1)):
        super().__init__()
        self.mask_prob = mask_prob
        self.decoder_all_mask = decoder_all_mask
        
        self.L_mask_chain, self.H_mask_chain, self.W_mask_chain = mask_chain
        if self.L_mask_chain > 1 or self.H_mask_chain > 1 or self.W_mask_chain > 1:
            self.do_chain_mask = True
        else:
            self.do_chain_mask = False
        
        self.mask_token = nn.Parameter(torch.randn(1, embed_dim))
        
    @staticmethod
    def float_random_sampling(float_num):
        # Note: non-negative float number
        if float_num == 0:
            return 0
        else:
            return int(float_num) + (random.random() < (float_num % 1))
        
    @staticmethod
    def random_bool_vector(N, L, K, device):
        ## every sample of N, choose K indices from L as True, others as False
        bool_vectors = torch.zeros((N, L), dtype=torch.bool, device=device)
        indices = torch.multinomial(torch.ones(N, L, device=device), K, replacement=False)
        bool_vectors[torch.arange(N).unsqueeze(1), indices] = True
        return bool_vectors
    
    @classmethod
    def get_patch_mask(cls, N, L_, H_, W_, mask_prob, device):
        patch_length = L_ * H_ * W_
        patch_mask_length = cls.float_random_sampling(mask_prob * patch_length)
        if patch_mask_length == 0:
            patch_mask = torch.zeros(N, L_, H_, W_, device=device).bool()  # [N, LLL, HHH, WWW]
        else:
            patch_mask = cls.random_bool_vector(N, patch_length, patch_mask_length, device=device).reshape(N, L_, H_, W_)
        return patch_mask
    
    def get_patch_mask_eight_components(self, N, patch_mask, LL_main, HH_main, WW_main, LL_rest, HH_rest, WW_rest, LLL_main, HHH_main, WWW_main, LLL_all, HHH_all, WWW_all, device):
        if LL_main > 0 and HH_main > 0 and WW_main > 0:
            patch_mask[:, :LL_main, :HH_main, :WW_main] = multi_dim_repeat_interleave(
                self.get_patch_mask(N, LLL_main, HHH_main, WWW_main, self.mask_prob, device),
                (1, self.L_mask_chain, self.H_mask_chain, self.W_mask_chain),
                )
        if LL_rest > 0 and HH_main > 0 and WW_main > 0:
            patch_mask[:, LL_main:, :HH_main, :WW_main] = multi_dim_repeat_interleave(
                self.get_patch_mask(N, LLL_all - LLL_main, HHH_main, WWW_main, self.mask_prob, device),
                (1, LL_rest, self.H_mask_chain, self.W_mask_chain),
                )
        if LL_main > 0 and HH_rest > 0 and WW_main > 0:
            patch_mask[:, :LL_main, HH_main:, :WW_main] = multi_dim_repeat_interleave(
                self.get_patch_mask(N, LLL_main, HHH_all - HHH_main, WWW_main, self.mask_prob, device),
                (1, self.L_mask_chain, HH_rest, self.W_mask_chain)
                )
        if LL_main > 0 and HH_main > 0 and WW_rest > 0:
            patch_mask[:, :LL_main, :HH_main, WW_main:] = multi_dim_repeat_interleave(
                self.get_patch_mask(N, LLL_main, HHH_main, WWW_all - WWW_main, self.mask_prob, device),
                (1, self.L_mask_chain, self.H_mask_chain, WW_rest)
                )
        if LL_rest > 0 and HH_rest > 0 and WW_main > 0:
            patch_mask[:, LL_main:, HH_main:, :WW_main] = multi_dim_repeat_interleave(
                self.get_patch_mask(N, LLL_all - LLL_main, HHH_all - HHH_main, WWW_main, self.mask_prob, device),
                (1, LL_rest, HH_rest, self.W_mask_chain)
                )
        if LL_rest > 0 and HH_main > 0 and WW_rest > 0:
            patch_mask[:, LL_main:, :HH_main, WW_main:] = multi_dim_repeat_interleave(
                self.get_patch_mask(N, LLL_all - LLL_main, HHH_main, WWW_all - WWW_main, self.mask_prob, device),
                (1, LL_rest, self.H_mask_chain, WW_rest)
                )
        if LL_main > 0 and HH_rest > 0 and WW_rest > 0:
            patch_mask[:, :LL_main, HH_main:, WW_main:] = multi_dim_repeat_interleave(
                self.get_patch_mask(N, LLL_main, HHH_all - HHH_main, WWW_all - WWW_main, self.mask_prob, device),
                (1, self.L_mask_chain, HH_rest, WW_rest)
                )
        if LL_rest > 0 and HH_rest > 0 and WW_rest > 0:
            patch_mask[:, LL_main:, HH_main:, WW_main:] = multi_dim_repeat_interleave(
                self.get_patch_mask(N, LLL_all - LLL_main, HHH_all - HHH_main, WWW_all - WWW_main, self.mask_prob, device),
                (1, LL_rest, HH_rest, WW_rest)
                )
        return patch_mask
    
    def forward(self, x: torch.Tensor, patch_mask=None) -> torch.Tensor:  # [N, LL, HH, WW, D]
        ## `LL, HH, WW` are the shape of the input patches (tensor x)
        ## `LLL, HHH, WWW` are the shape of the chained blocks
        N, LL, HH, WW, D = x.shape
        
        if patch_mask is None:  # encoder
            assert self.mask_prob is not None
            if self.do_chain_mask:
                LLL_main, HHH_main, WWW_main = LL // self.L_mask_chain, HH // self.H_mask_chain, WW // self.W_mask_chain
                LL_rest, HH_rest, WW_rest = LL % self.L_mask_chain, HH % self.H_mask_chain, WW % self.W_mask_chain
                
                if LL_rest == 0 and HH_rest == 0 and WW_rest == 0:
                    patch_mask = self.get_patch_mask(N, LLL_main, HHH_main, WWW_main, self.mask_prob, x.device)  # [N, LL, HH, WW]
                    patch_mask = multi_dim_repeat_interleave(patch_mask, (1, self.L_mask_chain, self.H_mask_chain, self.W_mask_chain))
                else:
                    patch_mask = torch.empty(N, LL, HH, WW, device=x.device).bool()
                    LL_main, HH_main, WW_main = LL - LL_rest, HH - HH_rest, WW - WW_rest
                    LLL_all, HHH_all, WWW_all = LLL_main + (LL_rest > 0), HHH_main + (HH_rest > 0), WWW_main + (WW_rest > 0)
                    patch_mask = self.get_patch_mask_eight_components(
                        N, patch_mask,
                        LL_main, HH_main, WW_main, LL_rest, HH_rest, WW_rest,
                        LLL_main, HHH_main, WWW_main, LLL_all, HHH_all, WWW_all, x.device
                        )
            else:
                patch_mask = self.get_patch_mask(N, LL, HH, WW, self.mask_prob, x.device)  # [N, LL, HH, WW]
        
            x[patch_mask] = self.mask_token.to(x.dtype)  # [N, LL, HH, WW, D]
        
            if self.decoder_all_mask:
                patch_mask_for_decoder = torch.ones(N, LL, HH, WW, device=x.device).bool()
            else:
                patch_mask_for_decoder = patch_mask
            ## if none of the patches are masked, set patch_mask to None for simplicity
            if not torch.any(patch_mask):
                patch_mask = None
                
        else:  # decoder
            x[patch_mask] = self.mask_token.to(x.dtype)  # [N, LL, HH, WW, D]
            patch_mask_for_decoder = None
        
        return x, patch_mask, patch_mask_for_decoder