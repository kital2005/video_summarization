"""PGL-SUM bọc vào khung thực nghiệm (giao diện chung của nhóm).

Nguồn mã mô hình: https://github.com/e-apostolidis/PGL-SUM  (commit 81d0d6d)
Bài báo: "Combining Global and Local Attention with Positional Encoding for Video
Summarization", IEEE ISM 2021 (E. Apostolidis, G. Balaouras, V. Mezaris, I. Patras).
Giấy phép: chỉ dùng cho học thuật, phi thương mại; phải giữ thông báo bản quyền.
Bản quyền (nguyên văn LICENSE.md của repo gốc):

Copyright (c) 2021, Evlampios Apostolidis, Georgios Balaouras, Vasileios Mezaris, Ioannis Patras / CERTH-ITI. All rights reserved. This code is provided for academic, non-commercial use only. Redistribution and use in source and binary forms, with or without modification, are permitted for academic non-commercial use provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation provided with the distribution.

This software is provided by the authors "as is" and any express or implied warranties, including, but not limited to, the implied warranties of merchantability and fitness for a particular purpose are disclaimed. In no event shall the authors be liable for any direct, indirect, incidental, special, exemplary, or consequential damages (including, but not limited to, procurement of substitute goods or services; loss of use, data, or profits; or business interruption) however caused and on any theory of liability, whether in contract, strict liability, or tort (including negligence or otherwise) arising in any way out of the use of this software, even if advised of the possibility of such damage.

Phần mô hình (SelfAttention, MultiAttention, PGL_SUM) lấy từ model/layers/attention.py và
model/layers/summarizer.py của repo gốc. Thay đổi so với bản gốc (chỉ để chạy trong khung):
  1. Đổi cách import (bỏ `from layers.attention import ...`, gộp vào một file).
  2. MultiAttention.forward: bỏ qua đoạn rỗng khi video quá ngắn (thêm 2 dòng `if ... break`).
  3. Thêm lớp bọc PGLSum: đăng ký @register_model("pgl_sum"), nhận (B, T, D), trả về (B, T);
     input_dim lấy từ dữ liệu (không cố định 1024); khởi tạo trọng số (xavier) đặt trong
     __init__, lấy từ Solver.init_weights của repo gốc.
Các phần còn lại giữ nguyên, kể cả dropout 0.5 và các hằng số của tác giả.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_factory import register_model


class SelfAttention(nn.Module):
    def __init__(self, input_size=1024, output_size=1024, freq=10000, heads=1, pos_enc=None):
        """Cell attention nhiều đầu (Q, K, V) có mã hóa vị trí hình sin (absolute | relative)."""
        super(SelfAttention, self).__init__()

        self.permitted_encodings = ["absolute", "relative"]
        if pos_enc is not None:
            pos_enc = pos_enc.lower()
            assert pos_enc in self.permitted_encodings, f"Supported encodings: {*self.permitted_encodings,}"

        self.input_size = input_size
        self.output_size = output_size
        self.heads = heads
        self.pos_enc = pos_enc
        self.freq = freq
        self.Wk, self.Wq, self.Wv = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(self.heads):
            self.Wk.append(nn.Linear(in_features=input_size, out_features=output_size // heads, bias=False))
            self.Wq.append(nn.Linear(in_features=input_size, out_features=output_size // heads, bias=False))
            self.Wv.append(nn.Linear(in_features=input_size, out_features=output_size // heads, bias=False))
        self.out = nn.Linear(in_features=output_size, out_features=input_size, bias=False)

        self.softmax = nn.Softmax(dim=-1)
        self.drop = nn.Dropout(p=0.5)

    def getAbsolutePosition(self, T):
        """Mã hóa vị trí tuyệt đối (Attention is all you need). Trả về tensor [T, T]."""
        freq = self.freq
        d = self.input_size

        pos = torch.tensor([k for k in range(T)], device=self.out.weight.device)
        i = torch.tensor([k for k in range(T // 2)], device=self.out.weight.device)

        # Reshape tensors each pos_k for each i indices
        pos = pos.reshape(pos.shape[0], 1)
        pos = pos.repeat_interleave(i.shape[0], dim=1)
        i = i.repeat(pos.shape[0], 1)

        AP = torch.zeros(T, T, device=self.out.weight.device)
        AP[pos, 2 * i] = torch.sin(pos / freq ** ((2 * i) / d))
        AP[pos, 2 * i + 1] = torch.cos(pos / freq ** ((2 * i) / d))
        return AP

    def getRelativePosition(self, T):
        """Mã hóa vị trí tương đối. Trả về tensor [T, T]."""
        freq = self.freq
        d = 2 * T
        min_rpos = -(T - 1)

        i = torch.tensor([k for k in range(T)], device=self.out.weight.device)
        j = torch.tensor([k for k in range(T)], device=self.out.weight.device)

        # Reshape tensors each i for each j indices
        i = i.reshape(i.shape[0], 1)
        i = i.repeat_interleave(i.shape[0], dim=1)
        j = j.repeat(i.shape[0], 1)

        # Calculate the relative positions
        r_pos = j - i - min_rpos

        RP = torch.zeros(T, T, device=self.out.weight.device)
        idx = torch.tensor([k for k in range(T // 2)], device=self.out.weight.device)
        RP[:, 2 * idx] = torch.sin(r_pos[:, 2 * idx] / freq ** ((i[:, 2 * idx] + j[:, 2 * idx]) / d))
        RP[:, 2 * idx + 1] = torch.cos(r_pos[:, 2 * idx + 1] / freq ** ((i[:, 2 * idx + 1] + j[:, 2 * idx + 1]) / d))
        return RP

    def forward(self, x):
        """x: [T, input_size] -> (y [T, input_size], att_weights [T, T])."""
        outputs = []
        for head in range(self.heads):
            K = self.Wk[head](x)
            Q = self.Wq[head](x)
            V = self.Wv[head](x)

            energies = torch.matmul(Q, K.transpose(1, 0))
            if self.pos_enc is not None:
                if self.pos_enc == "absolute":
                    AP = self.getAbsolutePosition(T=energies.shape[0])
                    energies = energies + AP
                elif self.pos_enc == "relative":
                    RP = self.getRelativePosition(T=energies.shape[0])
                    energies = energies + RP

            att_weights = self.softmax(energies)
            _att_weights = self.drop(att_weights)
            y = torch.matmul(_att_weights, V)

            # Save the current head output
            outputs.append(y)
        y = self.out(torch.cat(outputs, dim=1))
        return y, att_weights.clone()


class MultiAttention(nn.Module):
    def __init__(self, input_size=1024, output_size=1024, freq=10000, pos_enc=None,
                 num_segments=None, heads=1, fusion=None):
        """Attention toàn cục + attention cục bộ theo từng đoạn video, rồi hợp nhất (fusion)."""
        super(MultiAttention, self).__init__()

        # Global Attention, considering differences among all frames
        self.attention = SelfAttention(input_size=input_size, output_size=output_size,
                                       freq=freq, pos_enc=pos_enc, heads=heads)

        self.num_segments = num_segments
        if self.num_segments is not None:
            assert self.num_segments >= 2, "num_segments must be None or 2+"
            self.local_attention = nn.ModuleList()
            for _ in range(self.num_segments):
                # Local Attention, considering differences among the same segment with reduce hidden size
                self.local_attention.append(SelfAttention(input_size=input_size, output_size=output_size // num_segments,
                                                          freq=freq, pos_enc=pos_enc, heads=4))
        self.permitted_fusions = ["add", "mult", "avg", "max"]
        self.fusion = fusion
        if self.fusion is not None:
            self.fusion = self.fusion.lower()
            assert self.fusion in self.permitted_fusions, f"Fusion method must be: {*self.permitted_fusions,}"

    def forward(self, x):
        """x: [T, input_size] -> (weighted_value [T, input_size], attn_weights [T, T])."""
        weighted_value, attn_weights = self.attention(x)  # global attention

        if self.num_segments is not None and self.fusion is not None:
            segment_size = math.ceil(x.shape[0] / self.num_segments)
            for segment in range(self.num_segments):
                left_pos = segment * segment_size
                right_pos = (segment + 1) * segment_size
                if left_pos >= x.shape[0]:
                    break  # [sửa so với bản gốc] bỏ qua đoạn rỗng khi video quá ngắn
                local_x = x[left_pos:right_pos]
                weighted_local_value, attn_local_weights = self.local_attention[segment](local_x)  # local attentions

                # Normalize the features vectors
                weighted_value[left_pos:right_pos] = F.normalize(weighted_value[left_pos:right_pos].clone(), p=2, dim=1)
                weighted_local_value = F.normalize(weighted_local_value, p=2, dim=1)
                if self.fusion == "add":
                    weighted_value[left_pos:right_pos] += weighted_local_value
                elif self.fusion == "mult":
                    weighted_value[left_pos:right_pos] *= weighted_local_value
                elif self.fusion == "avg":
                    weighted_value[left_pos:right_pos] += weighted_local_value
                    weighted_value[left_pos:right_pos] /= 2
                elif self.fusion == "max":
                    weighted_value[left_pos:right_pos] = torch.max(weighted_value[left_pos:right_pos].clone(),
                                                                   weighted_local_value)

        return weighted_value, attn_weights


class PGL_SUM(nn.Module):
    def __init__(self, input_size=1024, output_size=1024, freq=10000, pos_enc=None,
                 num_segments=None, heads=1, fusion=None):
        """Mô hình PGL-SUM gốc: nhận [T, input_size], trả về (điểm [1, T] trong [0, 1], trọng số attention)."""
        super(PGL_SUM, self).__init__()

        self.attention = MultiAttention(input_size=input_size, output_size=output_size, freq=freq,
                                        pos_enc=pos_enc, num_segments=num_segments, heads=heads, fusion=fusion)
        self.linear_1 = nn.Linear(in_features=input_size, out_features=input_size)
        self.linear_2 = nn.Linear(in_features=self.linear_1.out_features, out_features=1)

        self.drop = nn.Dropout(p=0.5)
        self.norm_y = nn.LayerNorm(normalized_shape=input_size, eps=1e-6)
        self.norm_linear = nn.LayerNorm(normalized_shape=self.linear_1.out_features, eps=1e-6)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, frame_features):
        residual = frame_features
        weighted_value, attn_weights = self.attention(frame_features)
        y = weighted_value + residual
        y = self.drop(y)
        y = self.norm_y(y)

        # 2-layer NN (Regressor Network)
        y = self.linear_1(y)
        y = self.relu(y)
        y = self.drop(y)
        y = self.norm_linear(y)

        y = self.linear_2(y)
        y = self.sigmoid(y)
        y = y.view(1, -1)

        return y, attn_weights


@register_model("pgl_sum")
class PGLSum(nn.Module):
    """Lớp bọc theo giao diện chung của khung: (B, T, D) -> (B, T) trong [0, 1]."""

    def __init__(self, input_dim: int, num_segments: int = 4, heads: int = 8, fusion: str = "add",
                 pos_enc: str = "absolute", freq: int = 10000, init_type: str = "xavier"):
        super().__init__()
        if input_dim % heads != 0:
            raise ValueError(f"pgl_sum: input_dim={input_dim} phải chia hết cho heads={heads}")
        if num_segments is not None and (input_dim // num_segments) % 4 != 0:
            raise ValueError(f"pgl_sum: input_dim // num_segments = {input_dim // num_segments} "
                             f"phải chia hết cho 4 (attention cục bộ dùng 4 đầu)")
        self.core = PGL_SUM(input_size=input_dim, output_size=input_dim, freq=freq, pos_enc=pos_enc,
                            num_segments=num_segments, heads=heads, fusion=fusion)
        if init_type is not None:
            self._init_weights(self.core, init_type)

    @staticmethod
    def _init_weights(net, init_type="xavier", init_gain=1.4142):
        """Khởi tạo trọng số như Solver.init_weights của repo gốc (xavier, bias = 0.1)."""
        for name, param in net.named_parameters():
            if "weight" in name and "norm" not in name:
                if init_type == "normal":
                    nn.init.normal_(param, mean=0.0, std=init_gain)
                elif init_type == "xavier":
                    nn.init.xavier_uniform_(param, gain=math.sqrt(2.0))  # ReLU activation function
                elif init_type == "kaiming":
                    nn.init.kaiming_uniform_(param, mode="fan_in", nonlinearity="relu")
                elif init_type == "orthogonal":
                    nn.init.orthogonal_(param, gain=math.sqrt(2.0))
                else:
                    raise NotImplementedError(f"initialization method {init_type} is not implemented.")
            elif "bias" in name:
                nn.init.constant_(param, 0.1)

    def forward(self, visual_features, text_features=None):
        # visual_features: (B, T, D). Mô hình gốc xử lý từng video [T, D] nên lặp theo B.
        scores = [self.core(video)[0].view(-1) for video in visual_features]
        return torch.stack(scores)  # (B, T)
