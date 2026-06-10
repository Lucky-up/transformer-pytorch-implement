
"""
词嵌入层和位置编码
"""
import torch
import torch.nn as nn
import numpy as np
import math
import matplotlib.pyplot as plt


# 模拟词嵌入层，实现输入部分，词嵌入层的功能
class Embedding(nn.Module):
    # 初始化
    def __init__(self, vocab_size, d_model):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        # 将输入的单词索引映射为词向量 * sqrt(d.model)进行缩放，为了平衡梯度，避免梯度消失，避免梯度爆炸
        return self.embed(x) * math.sqrt(self.d_model)


# 测试词嵌入层
def t_embedding():
    # 记录词表大小，词嵌入维度
    vocab_szie = 1000
    d_model = 512

    # 创建词嵌入层对象
    my_embed = Embedding(vocab_szie, d_model)

    # 创建张量
    x = torch.tensor([
        [100, 2, 421, 300],
        [500, 888, 306, 506]
    ])

    # 前向传播
    result = my_embed(x)

    # 输出
    print(result.shape)
    print(result)


# 输入部分的位置编码
class PositionalEncoding(nn.Module):
    # 初始化
    # 参数：词嵌入维度512，dropout随机失活概率，最大长度
    def __init__(self, d_model, dropout, max_len=60):
        super().__init__()
        # 防止过拟合
        self.dropout = nn.Dropout(p=dropout)
        # 位置编码
        pe = torch.zeros(max_len, d_model)
        # 位置列向量0~maxlen-1
        position = torch.arange(0, max_len).unsqueeze(1)
        print(f'position: {position}, position.shape: {position.shape}')

        # 定义一个变化矩阵，本质是公式里的1/10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        print(f'div_term: {div_term}, div_term.shape: {div_term.shape}')

        # 计算三角函数里的值
        position_value = position * div_term

        # pe赋值-偶数位置为sin，奇数位置为cos
        pe[:, 0::2] = torch.sin(position_value)
        pe[:, 1::2] = torch.cos(position_value)

        # 升维
        pe = pe.unsqueeze(0)

        # 把pe注册到模型缓冲区
        self.register_buffer('pe', pe)

    def forward(self, x):
        # 参数x是词向量, x.shape: [batch_size, seq_len, d_model]
        # 把词向量和位置编码相加（融合）
        x = x + self.pe[:, :x.size(1)]
        # 随机失活
        return self.dropout(x)


# 测试位置编码
def t_position():
    # 词汇表大小，词嵌入维度
    vocab_size = 1000
    d_model = 512

    # 实例化embedding层
    my_embed = Embedding(vocab_size, d_model)
    # 创建输入张量
    x = torch.tensor([
        [100, 2, 421, 300],
        [500, 888, 306, 506]
    ])

    # 计算词向量结果
    embed_x = my_embed(x)

    # 实例化位置编码层
    my_position = PositionalEncoding(d_model=d_model, dropout=0.1)
    # 计算位置编码结果
    position_x = my_position(embed_x)
    print(position_x.shape)
    print(position_x)
    return position_x


if __name__ == '__main__':
    # 词嵌入测试
    # t_embedding()
    t_position()