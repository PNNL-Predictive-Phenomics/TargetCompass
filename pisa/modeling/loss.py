import torch
import torch.nn.functional as F
import torch.nn as nn

def focal_loss(input, target, gamma = 2., reduction = 'none', alpha = None):
    """ Compute cross entropy loss with optional class balancing and focal adjustment.

    Args:
        input (torch.Tensor): Output logits, (N x C)
        target (torch.Tensor): Ground soft probabilities (N x C)
        gamma (float, optional): The focal loss gamma parameter. Defaults to 2.
        alpha (torch.Tensor, optional): A tensor with number of elements equal to the number of classes, specifying class weights. Defaults to None.

    Returns:
        torch.Tensor: loss
    """
          
    log_probs = F.log_softmax(input, dim=-1)
    probs = torch.exp(log_probs)

    z = (1 - probs) ** gamma * log_probs # N x C

    # instead of nll loss with labels, use soft labels + sum
    z = target * z # N x C

    # apply alpha if specified
    if alpha is not None:
        if alpha.dim() == 1:
            alpha = alpha.unsqueeze(0) # 1 x C
        z = z * alpha # N x C

    # do the sum that NLLLoss does internally
    loss = -z.sum(dim=-1) # N

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss
