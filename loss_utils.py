# CFSA component Ablation
import torch
import torch.nn as nn
import torch.nn.functional as F
import math    

def area_reg(p_area: torch.Tensor, n_area: torch.Tensor, p_thr: float = 0.4, n_thr: float = 0.0,
             **kwargs) -> torch.Tensor:
    """
    Compute the area regularization loss.

    Args:
        p_area (torch.Tensor): Positive area tensor.
        n_area (torch.Tensor): Negative area tensor.
        p_thr (float, optional): Expected positive area. Default is 0.4.
        n_thr (float, optional): Expected negative area. Default is 0.0.

    Returns:
        torch.Tensor: Area regularization loss.
    """
    loss = torch.abs(p_area - p_thr) + torch.abs(n_area - n_thr)
    return loss


def infonce(pred: torch.Tensor, target: torch.Tensor, l_params, beta: float = 1/0.07, **kwargs) -> torch.Tensor:
    """
    Compute the InfoNCE (Noise Contrastive Estimation) loss.

    Args:
        pred (torch.Tensor): The predicted tensor.
        target (torch.Tensor): The target tensor.
        beta (float, optional): Temperature parameter. Default is 1/0.07.

    Returns:
        torch.Tensor: InfoNCE loss.
    """
    w = l_params
    B = pred.shape[0]
    z_s = F.normalize(pred)
    z_t = F.normalize(target)

    logits = torch.einsum('nc,mc->nm', z_s, z_t) * w # matmul * beta
    labels = torch.arange(B).long().to(pred.device) 
    loss = F.cross_entropy(logits, labels) + 0.5*F.mse_loss(w*z_s, w*z_t)
    return loss


def acl_i(v_i: torch.Tensor, pred_emb: torch.Tensor, l_params:list, beta: float = 1 / 0.07, **kwargs) -> torch.Tensor:
    """
    Compute the image-level audio-grounded contrastive learning (ACL_I) loss.

    Args:
        v_i (torch.Tensor): Image-level audio-grounded visual embedding tensor.
        pred_emb (torch.Tensor): Audio-driven embedding tensor.
        beta (float, optional): Temperature parameter. Default is 1/0.07.

    Returns:
        torch.Tensor: Image-level ACL loss
    """
    loss = 0.5 * (infonce(pred_emb, v_i, l_params, beta=beta) + infonce(v_i, pred_emb, l_params, beta=beta))
    return loss


def acl_f(v_f: torch.Tensor, pred_emb: torch.Tensor, f_params, beta: float = 1 / 0.07, **kwargs) -> torch.Tensor:
    """
    Compute the feature-level audio-grounded contrastive learning (ACL_F) loss.

    Args:
        v_f (torch.Tensor): Feature-level audio-grounded visual embedding tensor.
        pred_emb (torch.Tensor): Audio-driven embedding tensor.
        beta (float, optional): Temperature parameter. Default is 1/0.07.

    Returns:
        torch.Tensor: Feature-level ACL loss
    """
    w = f_params
    B, _, C = v_f.size()
    z_s = F.normalize(v_f, dim=2)
    z_t = F.normalize(pred_emb)
    logits = torch.einsum('bnc,bc ->bn', z_s, z_t) # matmul 한 것.

    labels = torch.arange(B).long().to(pred_emb.device)
    ind = torch.arange(B).to(z_s.device)
    z_s_eye = z_s[ind, ind] # [B, C]

    loss1 = F.cross_entropy(logits * w, labels) + 0.5*F.mse_loss(w*z_s_eye, w*z_t)
    loss2 = F.cross_entropy(logits.T * w, labels) + 0.5*F.mse_loss(w*z_t, w*z_s_eye)
    loss = 0.5 * (loss1 + loss2)
    return loss



def token_sim(img_token:torch.Tensor, aud_token:torch.Tensor, t_params, beta: float = 1 / 0.07, **kwargs) -> torch.Tensor:
    """
    img_embs : [B, 768]
    audio_embs : [B, 768]
    """
    loss = 0.5 * (infonce(img_token, aud_token, t_params, beta=beta) + infonce(aud_token, img_token, t_params, beta=beta))
    return loss