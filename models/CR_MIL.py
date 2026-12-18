
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.MSA_relative_instance_input import msa_197_768


# ============================================================
# 1. Patch-level Feature Extraction
# ============================================================

class conv(nn.Module):
    def __init__(self, inchannel, outchannel, n):
        super().__init__()

        padding = 1 if n == 3 else 0

        self.conv = nn.Sequential(
            nn.Conv2d(
                inchannel, outchannel,
                kernel_size=n, padding=padding
            ),
            nn.BatchNorm2d(outchannel),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class residual_block(nn.Module):
    def __init__(self, channel=32, n=3):
        super().__init__()

        self.conv1 = conv(channel, channel, n)
        self.conv2 = conv(channel, channel, n)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.conv2(self.conv1(x)))


class one_patch_cnn(nn.Module):
    def __init__(self, num_res=2):
        super().__init__()

        self.patch_cnn = nn.Sequential(
            conv(1, 32, 3),

            *[residual_block(32) for _ in range(num_res)],

            conv(32, 64, 3),

            *[residual_block(64) for _ in range(num_res)],

            conv(64, 64, 3),
            conv(64, 32, 3),

            *[residual_block(32) for _ in range(num_res)],

            conv(32, 3, 3)
        )

    def forward(self, x):
        return self.patch_cnn(x)


class patch_cnn(nn.Module):
    def __init__(self):
        super().__init__()

        self.one_patch = one_patch_cnn()

    def forward(self, x):
        # x: [B, N, H, W]
        B, N, H, W = x.shape

        x = x.reshape(B * N, 1, H, W)
        x = self.one_patch(x)
        x = x.reshape(B, N, -1)

        return x


# ============================================================
# 2. Instance Pseudo-labeling Rectification (IPR)
# ============================================================

class EvidenceClassifier(nn.Module):
    def __init__(self, input_dim=768, num_classes=2):
        super().__init__()

        self.instance_classification = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        evidence = F.softplus(
            self.instance_classification(x)
        )

        return evidence


# ============================================================
# 3. Confounding-aware Bag Enhancement (CBE)
# ============================================================

class MIL_embedding(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=128):
        super().__init__()

        self.MIL_Prep1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Dropout(0.1)
        )

        self.MIL_Prep2 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Sigmoid(),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        return self.MIL_Prep1(x) * self.MIL_Prep2(x)


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

        self.linear = nn.Linear(
            in_features,
            out_features,
            bias=False
        )

    def forward(self, X, A_norm):
        return A_norm @ self.linear(X)


class ContributionScoreModule(nn.Module):
    def __init__(self, input_dim=768, k=75):
        super().__init__()

        self.k = k
        self.gcn_layer = GraphConvolution(input_dim, 1)

    def build_adjacency_matrix(self, X):
        """
        X: [B, N, D]
        A_norm: [B, N, N]
        """

        # Feature centering
        X_centered = X - X.mean(dim=1, keepdim=True)

        # Normalization
        X_norm = X_centered / (
            X_centered.norm(dim=-1, keepdim=True) + 1e-6
        )

        # Absolute correlation matrix
        A = torch.abs(
            X_norm @ X_norm.transpose(-1, -2)
        )

        # Symmetric adjacency normalization
        degree = A.sum(dim=-1).clamp_min(1e-6)
        degree_inv_sqrt = degree.rsqrt()

        A_norm = (
            degree_inv_sqrt.unsqueeze(-1)
            * A
            * degree_inv_sqrt.unsqueeze(-2)
        )

        return A_norm

    def forward(self, X_i):
        """
        Args:
            X_i: Instance features [B, N, D]

        Returns:
            S_i: Contribution scores [B, N]
            topk_indices: Selected indices [B, k]
            F_re: Task-relevant features [B, 1, D]
            F_co: Confounding features [B, 1, D]
        """

        B, N, D = X_i.shape

        if not 0 < self.k < N:
            raise ValueError("k must satisfy 0 < k < N.")

        # Construct adjacency matrices
        A_norm = self.build_adjacency_matrix(X_i)

        # Estimate instance contribution scores
        S_i = self.gcn_layer(
            X_i, A_norm
        ).squeeze(-1)

        # Task-relevant sub-bag
        topk_indices = torch.topk(
            S_i, self.k, dim=1
        ).indices

        X_re = torch.gather(
            X_i,
            dim=1,
            index=topk_indices.unsqueeze(-1).expand(
                -1, -1, D
            )
        )

        # Confounding sub-bag
        mask = torch.ones(
            B, N,
            dtype=torch.bool,
            device=X_i.device
        )

        mask.scatter_(1, topk_indices, False)

        all_indices = torch.arange(
            N, device=X_i.device
        ).unsqueeze(0).expand(B, -1)

        non_topk_indices = all_indices[mask].reshape(
            B, N - self.k
        )

        X_co = torch.gather(
            X_i,
            dim=1,
            index=non_topk_indices.unsqueeze(-1).expand(
                -1, -1, D
            )
        )

        # Sub-bag aggregation
        F_re = X_re.mean(dim=1, keepdim=True)
        F_co = X_co.mean(dim=1, keepdim=True)

        return S_i, topk_indices, F_re, F_co


# ============================================================
# 4. Bag-level Classification Head
# ============================================================

class BagClassifier(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)


# ============================================================
# 5. Overall CR-MIL Framework
# ============================================================

class CR_MIL(nn.Module):
    def __init__(self, k=75, num_classes=2):
        super().__init__()

        self.num_classes = num_classes

        # Shared feature extractor
        self.conv_pre = patch_cnn()
        self.msa = msa_197_768()

        # IPR
        self.evidence_classifier = EvidenceClassifier(
            input_dim=768,
            num_classes=num_classes
        )

        # CBE
        self.contribution_score_module = (
            ContributionScoreModule(
                input_dim=768,
                k=k
            )
        )

        self.emb_layer = MIL_embedding(
            input_dim=768,
            hidden_dim=128
        )

        # Task-relevant classification head
        self.bag_classification_re = BagClassifier(
            input_dim=128,
            num_classes=num_classes
        )

        # Confounding classification head
        self.bag_classification_co = BagClassifier(
            input_dim=128,
            num_classes=num_classes
        )

        # Integrated bag-level classification head
        self.bag_classification = BagClassifier(
            input_dim=256,
            num_classes=num_classes
        )

    def forward(self, x):

        # ----------------------------------------------------
        # Shared instance feature extraction
        # ----------------------------------------------------

        x_cnn = self.conv_pre(x)      # [B, 196, 768]
        x_msa = self.msa(x_cnn)       # [B, 197, 768]

        x_mil_fea = x_msa[:, 1:, :]   # [B, 196, 768]

        # ----------------------------------------------------
        # IPR
        # ----------------------------------------------------

        evidence = self.evidence_classifier(x_mil_fea)

        dirichlet_params = self.calculate_dirichlet_params(
            evidence
        )

        instance_pred, uncertainty = (
            self.calculate_belief_and_uncertainty(
                dirichlet_params
            )
        )

        # ----------------------------------------------------
        # CBE
        # ----------------------------------------------------

        ConScore, topk_indices, F_re, F_co = (
            self.contribution_score_module(x_mil_fea)
        )

        # Sub-bag feature embedding
        F_re = self.emb_layer(F_re).squeeze(1)
        F_co = self.emb_layer(F_co).squeeze(1)

        # [B, 128] + [B, 128] -> [B, 256]
        F_bag = torch.cat([F_re, F_co], dim=-1)

        # Bag-level prediction
        bag_pred = self.bag_classification(F_bag)

        return (
            instance_pred,
            uncertainty,
            ConScore,
            topk_indices,
            F_re,
            F_co,
            bag_pred
        )

    @staticmethod
    def calculate_dirichlet_params(evidence):
        return evidence + 1.0

    def calculate_belief_and_uncertainty(
        self, dirichlet_params
    ):
        strength = dirichlet_params.sum(
            dim=-1, keepdim=True
        )

        pred = dirichlet_params / strength

        uncertainty = self.num_classes / strength

        return pred, uncertainty


# ============================================================
# 6. Model Test
# ============================================================

if __name__ == "__main__":

    x = torch.randn(4, 196, 16, 16)

    model = CR_MIL(k=75)
    model.train()

    (
        instance_pred,
        uncertainty,
        ConScore,
        topk_indices,
        F_re,
        F_co,
        bag_pred
    ) = model(x)

    total_num = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_num)
    print("Instance prediction:", instance_pred.shape)
    print("Uncertainty:", uncertainty.shape)
    print("Contribution score:", ConScore.shape)
    print("Top-k indices:", topk_indices.shape)
    print("Relevant features:", F_re.shape)
    print("Confounding features:", F_co.shape)
    print("Bag prediction:", bag_pred.shape)
