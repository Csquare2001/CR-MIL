import torch.nn.functional as F
import torch
import torch.nn as nn
from torch.nn.functional import normalize

class TripletLoss(nn.Module):
    def __init__(self,margin=0.8):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative,alpha,beta):
        distance_positive = F.pairwise_distance(anchor, positive, p=2)
        distance_negative = F.pairwise_distance(anchor, negative, p=2)
        loss = torch.clamp(self.margin + alpha*distance_positive - beta*distance_negative, min=0.0)
        return torch.mean(loss)


class PatchCrossEntropyLoss(nn.Module):
    def __init__(self):
        super(PatchCrossEntropyLoss, self).__init__()

    def forward(self, inputs, targets):
        """
        inputs: B*196
        targets: B*196
        """
        batch_size, num_patches = inputs.size()

        loss_matrix = torch.zeros(batch_size, num_patches, device=inputs.device)

        for i in range(num_patches):
            loss_fn = nn.CrossEntropyLoss()
            loss_matrix[:, i] = loss_fn(inputs[:, i].unsqueeze(1), targets[:, i].long())

        return loss_matrix

class Arc(nn.Module):
    def __init__(self, feat_num, cls_num) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn((feat_num, cls_num))) 

    def forward(self, x, m=1, s=10):
        x_norm = normalize(x, p=2, dim=1) # [N, 2]
        w_norm = normalize(self.w, p=2, dim=0) # [2, 10]
        cosa = torch.matmul(x_norm, w_norm) / s 
        a = torch.arccos(cosa) 
        top = torch.exp(s*torch.cos(a+m)) # [N, 10]
        down = top + torch.sum(torch.exp(s*cosa), dim=1, keepdim=True) - torch.exp(s*cosa)
        arc_softmax = top/(down+1e-10)
        return arc_softmax

class Instance_CE(nn.Module):
    def __init__(self):
        super(Instance_CE, self).__init__()

    def forward(self,patch_prediction , pseudo_instance_label):#pred:B*196*2,target B*196
        patch_prediction = patch_prediction.float()
        pseudo_instance_label = pseudo_instance_label.float()

        patch_prediction = torch.softmax(patch_prediction, dim=-1)

        loss_student = -1. * torch.mean(
            (1 - pseudo_instance_label) * torch.log(patch_prediction[:, :, 0] + 1e-8) +
            pseudo_instance_label * torch.log(patch_prediction[:, :, 1] + 1e-8)
        )

        return loss_student



class compute_L_CRC(nn.Module):
    def __init__(self):
        super(compute_L_CRC, self).__init__()

    def forward(self, F_nc, bag_labels, classifier_B):
        """
        Compute the CRC loss based on KL divergence.

        Args:
            F_nc: Confounding bag features, [B, 1, d]
            bag_labels: Bag-level labels, [B] (unused)
            classifier_B: Bag-level classifier head
        """
        preds = classifier_B(F_nc)

        # Compute log probabilities
        log_probs = F.log_softmax(preds, dim=-1)

        # Construct a discrete uniform distribution
        C = preds.shape[-1]
        uniform_probs = torch.full_like(preds, 1.0 / C)

        # Compute KL divergence
        loss = F.kl_div(
            log_probs,
            uniform_probs,
            reduction='batchmean'
        )

        return loss




class compute_L_PIC(nn.Module):
    def __init__(self):
        super(compute_L_PIC, self).__init__()

    def forward(self, F_c, F_nc, classifier_B_re, classifier_B):
        """
        Compute the perturbation invariance constraint (PIC) loss.

        Args:
            F_c: Task-relevant features [B, d]
            F_nc: Confounding features [B, d]
            classifier_B_re: Task-relevant bag-level classifier head
            classifier_B: Integrated bag-level classifier head

        Returns:
            L_PIC: Scalar tensor
        """
        B, D = F_c.shape

        if B < 2:
            return F_c.sum() * 0.0

        # Predictions of task-relevant features
        z_re = classifier_B_re(F_c)  # [B, C]
        p_re = F.softmax(z_re, dim=-1)

        # Generate all valid pairs (i, r), where i != r
        mask = ~torch.eye(B, dtype=torch.bool, device=F_c.device)
        i, r = torch.where(mask)

        # Construct perturbed bag features
        F_perturbed = torch.cat(
            [F_c[i], F_nc[r]], dim=-1
        )  # [B*(B-1), 2d]

        # Predictions of perturbed bag features
        z_perturbed = classifier_B(F_perturbed)
        log_p_perturbed = F.log_softmax(z_perturbed, dim=-1)

        # Match the corresponding task-relevant predictions
        p_target = p_re[i]  # [B*(B-1), C]

        # Compute KL(P_re || P_perturbed)
        L_PIC = F.kl_div(
            log_p_perturbed,
            p_target,
            reduction='batchmean'
        )

        return L_PIC



def linear_combination(x, y, epsilon):
    return epsilon*x + (1-epsilon)*y

def reduce_loss(loss, reduction='mean'):
    return loss.mean() if reduction == 'mean' else loss.sum() if reduction == 'sum' else loss


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, epsilon: float = 0.1, reduction='mean'):
        super().__init__()
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(self, preds, target):
        n = preds.size()[-1]
        log_preds = F.log_softmax(preds, dim=-1)
        loss = reduce_loss(-log_preds.sum(dim=-1), self.reduction)
        # print('mean:', log_preds.shape)   8*2
        # print(target.shape)  8
        nll = F.nll_loss(log_preds, target, reduction=self.reduction)
        return linear_combination(loss / n, nll, self.epsilon)