import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.Attention_softmoe import *


class MoMKE(nn.Module):

    def __init__(self, args, adim, tdim, vdim, D_e, n_classes, depth=4, num_heads=4, mlp_ratio=1, drop_rate=0, attn_drop_rate=0, no_cuda=False):
        super(MoMKE, self).__init__()
        self.n_classes = n_classes
        self.D_e = D_e
        self.num_heads = num_heads
        D = 3 * D_e
        self.device = args.device
        self.no_cuda = no_cuda
        self.adim, self.tdim, self.vdim = adim, tdim, vdim
        self.out_dropout = args.drop_rate

        self.a_in_proj = nn.Sequential(nn.Linear(self.adim, D_e))
        self.t_in_proj = nn.Sequential(nn.Linear(self.tdim, D_e))
        self.v_in_proj = nn.Sequential(nn.Linear(self.vdim, D_e))
        self.dropout_a = nn.Dropout(args.drop_rate)
        self.dropout_t = nn.Dropout(args.drop_rate)
        self.dropout_v = nn.Dropout(args.drop_rate)

        self.block = Block(
                    dim=D_e,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    depth=depth,
                )
        self.mask_encoder = Mlp(
            in_features=3,
            hidden_features=max(4, int(D_e * mlp_ratio)),
            out_features=D_e,
            drop=drop_rate,
        )
        self.router = Mlp(
            in_features=2 * D_e,
            hidden_features=max(4, int(2 * D_e * mlp_ratio)),
            out_features=4,
            drop=drop_rate,
        )
        self.shared_expert = Mlp(
            in_features=4 * D_e,
            hidden_features=max(4, int(4 * D_e * mlp_ratio)),
            out_features=D_e,
            drop=drop_rate,
        )
        self.specific_expert_a = Mlp(
            in_features=D_e,
            hidden_features=max(4, int(D_e * mlp_ratio)),
            out_features=D_e,
            drop=drop_rate,
        )
        self.specific_expert_t = Mlp(
            in_features=D_e,
            hidden_features=max(4, int(D_e * mlp_ratio)),
            out_features=D_e,
            drop=drop_rate,
        )
        self.specific_expert_v = Mlp(
            in_features=D_e,
            hidden_features=max(4, int(D_e * mlp_ratio)),
            out_features=D_e,
            drop=drop_rate,
        )
        self.fusion_proj = nn.Linear(2 * D_e, D)
        self.proj1 = nn.Linear(D, D)
        self.nlp_head = nn.Linear(D, n_classes)

    def forward(self, inputfeats, input_features_mask=None, umask=None, first_stage=False):
        """
        inputfeats -> ?*[seqlen, batch, dim]
        qmask -> [batch, seqlen]
        umask -> [batch, seqlen]
        seq_lengths -> each conversation lens
        input_features_mask -> ?*[seqlen, batch, 3]
        """
        weight_save = []
        audio, text, video = inputfeats[:, :, :self.adim], inputfeats[:, :, self.adim:self.adim + self.tdim], inputfeats[:, :, self.adim + self.tdim:]
        seq_len, B, _ = audio.shape

        audio, text, video = audio.permute(1, 0, 2), text.permute(1, 0, 2), video.permute(1, 0, 2)
        proj_a = self.dropout_a(self.a_in_proj(audio))
        proj_t = self.dropout_t(self.t_in_proj(text))
        proj_v = self.dropout_v(self.v_in_proj(video))

        input_mask = torch.clone(input_features_mask.permute(1, 0, 2)).float()
        input_mask[umask == 0] = 0
        attn_mask = input_mask.transpose(1, 2).reshape(B, -1)
        mask_emb = self.mask_encoder(input_mask)

        x_a = self.block(proj_a, True, attn_mask, 'a')
        x_t = self.block(proj_t, True, attn_mask, 't')
        x_v = self.block(proj_v, True, attn_mask, 'v')

        o_specific_a = self.specific_expert_a(x_a)
        o_specific_t = self.specific_expert_t(x_t)
        o_specific_v = self.specific_expert_v(x_v)

        mask_a = input_mask[:, :, 0:1]
        mask_t = input_mask[:, :, 1:2]
        mask_v = input_mask[:, :, 2:3]
        x_a_m = x_a * mask_a
        x_t_m = x_t * mask_t
        x_v_m = x_v * mask_v

        shared_in = torch.cat([x_a_m, x_t_m, x_v_m, mask_emb], dim=-1)
        o_shared = self.shared_expert(shared_in)

        avail_cnt = (mask_a + mask_t + mask_v).clamp(min=1.0)
        pooled = (x_a_m + x_t_m + x_v_m) / avail_cnt
        router_in = torch.cat([pooled, mask_emb], dim=-1)
        gate_logits = self.router(router_in)

        expert_avail = torch.cat([torch.ones((B, seq_len, 1), device=gate_logits.device, dtype=gate_logits.dtype), input_mask], dim=-1)
        gate_logits = gate_logits.masked_fill(expert_avail == 0, torch.finfo(gate_logits.dtype).min)
        gate = torch.softmax(gate_logits, dim=-1)
        weight_save.append(gate.detach().cpu().numpy())

        o_specific_sum = gate[:, :, 1:2] * o_specific_a + gate[:, :, 2:3] * o_specific_t + gate[:, :, 3:4] * o_specific_v
        fusion_in = torch.cat([o_shared, o_specific_sum], dim=-1)

        x_joint = self.fusion_proj(fusion_in)
        res = x_joint
        u = F.relu(self.proj1(x_joint))
        u = F.dropout(u, p=self.out_dropout, training=self.training)
        hidden = u + res
        out = self.nlp_head(hidden)

        aux = {
            'gate': gate,
            'mask': input_mask,
            'o_shared': o_shared,
            'o_specific': [o_specific_a, o_specific_t, o_specific_v],
        }
        weight_save.append(aux)
        return hidden, out, None, None, None, np.array(weight_save, dtype=object)


if __name__ == '__main__':
    input = [torch.randn(61, 32, 300)]
    model = MoMKE(100, 100, 100, 128, 1)
    anchor = torch.randn(32, 61, 128)
    hidden, out, _ = model(input)
