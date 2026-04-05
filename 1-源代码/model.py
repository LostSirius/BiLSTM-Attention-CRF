"""
model.py — BiLSTM-Attention-CRF 中文分词模型
包含：
  - SelfAttention: 多头自注意力机制（手写实现）
  - CRF: 条件随机场层（纯手写：发射分数、转移矩阵、前向算法、Viterbi 解码）
  - BiLSTMAttentionCRF: 完整的分词模型
"""

import torch
import torch.nn as nn
import math
from typing import List, Tuple

from dataset import TAG2ID, NUM_TAGS

START_TAG_ID = NUM_TAGS      # 虚拟起始标签 id
STOP_TAG_ID = NUM_TAGS + 1   # 虚拟终止标签 id
TAGSET_SIZE = NUM_TAGS + 2   # 包含 <START> 和 <STOP>


# ======================== Self-Attention ========================

class SelfAttention(nn.Module):
    """
    缩放点积自注意力（Scaled Dot-Product Self-Attention）。
    用于在 BiLSTM 输出之上捕捉长距离上下文依赖，增强对歧义和未登录词的处理能力。
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor = None,
        return_weights: bool = False,
    ):
        """
        Args:
            x: (batch, seq_len, hidden_dim)
            mask: (batch, seq_len), 1 表示有效位置，0 表示 padding
            return_weights: 是否返回注意力权重
        Returns:
            out: (batch, seq_len, hidden_dim)
            attn_weights (optional): (batch, num_heads, seq_len, seq_len)
        """
        B, L, D = x.size()
        residual = x

        Q = self.W_q(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask_expanded == 0, -1e9)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_raw = attn_weights
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(B, L, D)

        out = self.W_o(context)
        out = self.dropout(out)
        out = self.layer_norm(out + residual)
        if return_weights:
            return out, attn_raw
        return out


# ======================== 手写 CRF 层 ========================

class CRF(nn.Module):
    """
    条件随机场层（纯手写实现）。
    核心功能：
      1. 转移概率矩阵（可学习参数）
      2. 前向算法（Forward Algorithm）计算配分函数 log Z(x)
      3. 给定标签序列的得分 score(x, y)
      4. 负对数似然损失 = log Z(x) - score(x, y)
      5. Viterbi 解码，输出最大概率标签序列
    使用 Log-Sum-Exp 技巧保证数值稳定性。
    """

    def __init__(self, num_tags: int = NUM_TAGS):
        super().__init__()
        self.num_tags = num_tags
        self.tagset_size = num_tags + 2  # +<START>, +<STOP>
        self.start_tag = num_tags
        self.stop_tag = num_tags + 1

        # transitions[i][j] = 从标签 j 转移到标签 i 的分数
        self.transitions = nn.Parameter(
            torch.randn(self.tagset_size, self.tagset_size)
        )

        # 约束：不允许转移到 <START> 或从 <STOP> 转出
        self.transitions.data[self.start_tag, :] = -10000.0
        self.transitions.data[:, self.stop_tag] = -10000.0

    @staticmethod
    def _log_sum_exp(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """
        数值稳定的 log-sum-exp 计算。
        对输入张量沿指定维度进行 log(sum(exp(x))) 运算。
        技巧：log(sum(exp(x_i))) = x_max + log(sum(exp(x_i - x_max)))
        """
        max_val, _ = tensor.max(dim=dim, keepdim=True)
        return max_val.squeeze(dim) + torch.log(
            torch.exp(tensor - max_val).sum(dim=dim)
        )

    def _forward_algorithm(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        前向算法计算 log 配分函数 log Z(x)（批量并行版本）。
        Args:
            emissions: (batch, seq_len, num_tags) 发射分数
            mask: (batch, seq_len) bool/float，1 表示有效位
        Returns:
            log_Z: (batch,) 每个样本的 log 配分函数值
        """
        B, L, T = emissions.size()
        # alpha: (B, tagset_size) 前向变量
        alpha = torch.full(
            (B, self.tagset_size), -10000.0,
            dtype=emissions.dtype, device=emissions.device,
        )
        alpha[:, self.start_tag] = 0.0

        for t in range(L):
            emit_t = torch.full(
                (B, self.tagset_size), -10000.0,
                dtype=emissions.dtype, device=emissions.device,
            )
            emit_t[:, :T] = emissions[:, t, :]  # (B, tagset_size)

            # transitions[next][prev]: 从 prev 转移到 next 的分数
            # score[b][next][prev] = alpha[b][prev] + trans[next][prev] + emit[b][next]
            # 然后对 prev 维度做 log-sum-exp 得到 new_alpha[b][next]
            alpha_expand = alpha.unsqueeze(1)                          # (B, 1, tagset_size) → prev
            trans_expand = self.transitions.unsqueeze(0)               # (1, tagset_size, tagset_size) → [next, prev]
            emit_expand = emit_t.unsqueeze(2)                          # (B, tagset_size, 1) → next
            score = alpha_expand + trans_expand + emit_expand          # (B, next, prev)

            new_alpha = self._log_sum_exp(score, dim=2)                # (B, tagset_size)

            # 用 mask 控制：对 padding 位置保持 alpha 不变
            m = mask[:, t].unsqueeze(1)  # (B, 1)
            alpha = new_alpha * m + alpha * (1 - m)

        # 加上到 <STOP> 的转移分数
        alpha = alpha + self.transitions[self.stop_tag].unsqueeze(0)   # (B, tagset_size)
        log_Z = self._log_sum_exp(alpha, dim=1)                        # (B,)
        return log_Z

    def _score_sentence(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        计算给定标签序列 y 的得分 score(x, y)（批量并行版本）。
        score(x,y) = sum_{t=1}^{L} [trans(y_{t-1}, y_t) + emit(y_t)]
        Args:
            emissions: (batch, seq_len, num_tags)
            tags: (batch, seq_len)
            mask: (batch, seq_len)
        Returns:
            score: (batch,)
        """
        B, L, T = emissions.size()

        # 起始转移：<START> -> y_0
        score = self.transitions[tags[:, 0], self.start_tag]  # (B,)
        # 第一个时间步的发射分数
        score = score + emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for t in range(1, L):
            # 转移分数 trans(y_{t-1}, y_t)
            trans_score = self.transitions[tags[:, t], tags[:, t - 1]]  # (B,)
            # 发射分数 emit(y_t)
            emit_score = emissions[:, t].gather(1, tags[:, t].unsqueeze(1)).squeeze(1)
            # 仅对有效位置累加
            m = mask[:, t]
            score = score + (trans_score + emit_score) * m

        # 终止转移：y_L -> <STOP>，取每个序列最后一个有效位置的标签
        lengths = mask.sum(dim=1).long()  # (B,)
        last_tags = tags.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)  # (B,)
        score = score + self.transitions[self.stop_tag, last_tags]

        return score

    def neg_log_likelihood(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        CRF 负对数似然损失。
        loss = log Z(x) - score(x, y)
        Args:
            emissions: (batch, seq_len, num_tags) 发射分数
            tags: (batch, seq_len) 金标签
            mask: (batch, seq_len) 有效位掩码
        Returns:
            loss: 标量，batch 内平均损失
        """
        log_Z = self._forward_algorithm(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask)
        loss = (log_Z - gold_score).mean()
        return loss

    def viterbi_decode(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> List[List[int]]:
        """
        Viterbi 解码（批量版本）。
        寻找使得 score(x, y) 最大的标签序列 y*。
        Args:
            emissions: (batch, seq_len, num_tags)
            mask: (batch, seq_len)
        Returns:
            best_paths: List[List[int]]，每个样本的最优标签序列
        """
        B, L, T = emissions.size()

        # 初始化：<START> 的得分为 0，其余为 -10000
        score = torch.full(
            (B, self.tagset_size), -10000.0,
            dtype=emissions.dtype, device=emissions.device,
        )
        score[:, self.start_tag] = 0.0

        # 记录回溯指针
        backpointers_list = []

        for t in range(L):
            emit_t = torch.full(
                (B, self.tagset_size), -10000.0,
                dtype=emissions.dtype, device=emissions.device,
            )
            emit_t[:, :T] = emissions[:, t, :]

            # score[b][next][prev] = prev_score[b][prev] + trans[next][prev]
            # 对 prev 维度取 max 得到到达每个 next_tag 的最优前驱
            score_expand = score.unsqueeze(1)                          # (B, 1, tagset_size) → prev
            next_score = score_expand + self.transitions.unsqueeze(0)  # (B, next, prev)

            best_score, best_prev = next_score.max(dim=2)  # (B, tagset_size)
            best_score = best_score + emit_t

            backpointers_list.append(best_prev)

            m = mask[:, t].unsqueeze(1)
            score = best_score * m + score * (1 - m)

        # 加上终止转移
        score = score + self.transitions[self.stop_tag].unsqueeze(0)
        best_score, best_last = score.max(dim=1)  # (B,)

        # 回溯
        lengths = mask.sum(dim=1).long()
        best_paths = []
        for b in range(B):
            seq_len = lengths[b].item()
            path = [0] * seq_len
            path[-1] = best_last[b].item()
            for t in range(seq_len - 2, -1, -1):
                path[t] = backpointers_list[t + 1][b, path[t + 1]].item()
            # 过滤掉虚拟标签（理论上不应出现）
            path = [p if p < self.num_tags else 0 for p in path]
            best_paths.append(path)

        return best_paths


# ======================== BiLSTM-Attention-CRF 模型 ========================

class BiLSTMAttentionCRF(nn.Module):
    """
    BiLSTM-Attention-CRF 分词模型。
    架构: Char Embedding -> BiLSTM -> Self-Attention -> Linear -> CRF
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout_embed = nn.Dropout(dropout)

        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.attention = SelfAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.hidden2tag = nn.Linear(hidden_dim, NUM_TAGS)
        self.dropout_fc = nn.Dropout(dropout)

        self.crf = CRF(NUM_TAGS)

    def _get_emissions(
        self, char_ids: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        计算发射分数矩阵。
        Args:
            char_ids: (batch, seq_len) 字符 id 序列
            mask: (batch, seq_len) 有效位掩码
        Returns:
            emissions: (batch, seq_len, num_tags)
        """
        embeds = self.dropout_embed(self.embedding(char_ids))  # (B, L, E)

        packed = nn.utils.rnn.pack_padded_sequence(
            embeds, mask.sum(dim=1).cpu().long(), batch_first=True, enforce_sorted=False
        )
        lstm_out, _ = self.bilstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            lstm_out, batch_first=True, total_length=char_ids.size(1)
        )  # (B, L, hidden_dim)

        attn_out = self.attention(lstm_out, mask)  # (B, L, hidden_dim)

        emissions = self.hidden2tag(self.dropout_fc(attn_out))  # (B, L, num_tags)
        return emissions

    def loss(
        self,
        char_ids: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算训练损失（CRF 负对数似然）。"""
        emissions = self._get_emissions(char_ids, mask)
        return self.crf.neg_log_likelihood(emissions, tags, mask)

    def predict(
        self,
        char_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> List[List[int]]:
        """Viterbi 解码预测。"""
        with torch.no_grad():
            emissions = self._get_emissions(char_ids, mask)
            return self.crf.viterbi_decode(emissions, mask)

    def predict_with_details(
        self,
        char_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict:
        """
        带有详细诊断信息的预测，用于 GUI 可视化。
        返回: {
            "tags": List[int],           Viterbi 最优标签序列
            "score": float,              Viterbi 最优路径分数
            "attn_weights": Tensor,      (num_heads, L, L) 注意力权重
            "emissions": Tensor,         (L, num_tags) 发射分数
        }
        """
        with torch.no_grad():
            embeds = self.embedding(char_ids)

            packed = nn.utils.rnn.pack_padded_sequence(
                embeds, mask.sum(dim=1).cpu().long(),
                batch_first=True, enforce_sorted=False,
            )
            lstm_out, _ = self.bilstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_out, batch_first=True, total_length=char_ids.size(1),
            )

            attn_out, attn_weights = self.attention(
                lstm_out, mask, return_weights=True,
            )

            emissions = self.hidden2tag(attn_out)

            # Viterbi with score
            B, L, T = emissions.size()
            score = torch.full(
                (B, self.crf.tagset_size), -10000.0,
                dtype=emissions.dtype, device=emissions.device,
            )
            score[:, self.crf.start_tag] = 0.0
            backpointers_list = []
            for t in range(L):
                emit_t = torch.full(
                    (B, self.crf.tagset_size), -10000.0,
                    dtype=emissions.dtype, device=emissions.device,
                )
                emit_t[:, :T] = emissions[:, t, :]
                score_expand = score.unsqueeze(1)
                next_score = score_expand + self.crf.transitions.unsqueeze(0)
                best_score_val, best_prev = next_score.max(dim=2)
                best_score_val = best_score_val + emit_t
                backpointers_list.append(best_prev)
                m = mask[:, t].unsqueeze(1)
                score = best_score_val * m + score * (1 - m)
            score = score + self.crf.transitions[self.crf.stop_tag].unsqueeze(0)
            best_score_final, best_last = score.max(dim=1)

            lengths = mask.sum(dim=1).long()
            b = 0
            seq_len = lengths[b].item()
            path = [0] * seq_len
            path[-1] = best_last[b].item()
            for t in range(seq_len - 2, -1, -1):
                path[t] = backpointers_list[t + 1][b, path[t + 1]].item()
            path = [p if p < self.crf.num_tags else 0 for p in path]

            return {
                "tags": path,
                "score": best_score_final[b].item(),
                "attn_weights": attn_weights[b].cpu(),
                "emissions": emissions[b, :seq_len, :].cpu(),
            }
