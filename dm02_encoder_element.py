"""
演示编码器各个组件介绍
    多头注意力 + 残差链接 + 规范化 + 前馈全连接

nn.triu(m,k):m表示1个矩阵，k表示对角线的起始位置（默认值是0），返回的是：上三角矩阵
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import copy
import matplotlib.pyplot as plt
from dm01_input import *


# todo 测试上三角矩阵
def t_triu():
    # 生成一个二维矩阵
    arr = [
        [1,1,1,1,1],
        [2,2,2,2,2],
        [3,3,3,3,3],
        [4,4,4,4,4],
        [5,5,5,5,5]
    ]
    # 测试k=0,k=1
    print(np.triu(arr, k=0))
    print('-'*30)
    print(np.triu(arr, k=1))    # 对角线上移
    print('-'*30)
    print(np.triu(arr, k=-1))  # 对角线下移
    pass


# todo 下三角矩阵
def t_triu_xia(size):
    # 生成上三角矩阵
    temp = np.triu(m=np.ones((1,size,size)),k=1).astype('uint8')
    print(f'temp:{temp}')
    # 转换为下三角矩阵
    return torch.from_numpy(1-temp)


# todo 掩码张量可视化
def t_mask():
    # 纵向选当前位置，横向选所有位置，0黄色遮挡，1不遮挡
    plt.figure(figsize=(5,5))
    plt.imshow(t_triu_xia(20)[0])
    plt.show()
    pass


# todo 注意力的计算
def attention(query, key, value, mask=None, dropout=None):
    # 参数：query查询张量, key键张量, value值张量, mask掩码张量, dropout随机失活

    # 定义查询张量q的特征维度
    d_k = query.size(-1)

    # 计算原始注意力分数
    # key.transpose(-2, -1)从原来的维度倒数第二个和倒数第一个维度进行转置
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # 掩码处理
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)  # 掩码填充

    # 计算注意力权重
    # dim=-1在最后一个维度进行归一化，让每个query位置的权重总和为1
    p_attn = F.softmax(scores, dim=-1)

    # 随机失活
    if dropout is not None:
        p_attn = dropout(p_attn)

    # 计算最终的注意力输出-权重加权求和
    # 返回注意力融合信息，权重
    return torch.matmul(p_attn, value), p_attn


# todo 测试注意力计算
def t_attention():
    # 获取位置编码处理后的结果--直接用了dm01里的函数
    position_x = t_position()

    # 自注意力机制，q,k,v相同
    query = key = value = position_x

    # 没有掩码调用attention
    result1, p_attn = attention(query, key, value)
    print(f'result1.shape:{result1.shape}')
    print(f'p_attn.shape:{p_attn.shape}')
    print(f'p_attn:{p_attn}')

    # 构造全0的掩码张量
    mask = torch.zeros(2,4,4)
    result2, p_attn = attention(query, key, value, mask)
    print(f'result2.shape:{result2.shape}')
    print(f'p_attn.shape:{p_attn.shape}')
    print(f'p_attn:{p_attn}')
    pass


# todo 实现克隆指定的模块---参数：要被克隆的模块，克隆的次数
def clone(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


# todo 实现多头注意力机制--把词向量维度分成N个头，并行计算“小维度”的注意力，增强模型表达能力
class MultiHeadedAttention(nn.Module):
    # 参数初始化----参数：词向量维度，多头数量，随机失活概率
    def __init__(self, embed_dim, head, dropout=0.1):
        super().__init__()

        # 分头动作，确保能整除
        assert embed_dim % head == 0  # 只有条件成立代码才会继续执行

        # 计算每个头的词嵌入维度
        self.d_k = embed_dim // head
        self.head = head

        # 定义4个线性层，前3个负责输入向量的变换，最后一个负责输出向量的变换
        self.linears = clone(nn.Linear(embed_dim, embed_dim), 4)

        # 随机失活层
        self.dropout = nn.Dropout(dropout)
        # 保存注意力权重
        self.attn = None

    # 多头注意力计算流程
    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)

        # 获取batch_size的批量大小，
        self.batch = query.size(0)

        # 线性变换
        # model(x)通过线性层将输入映射到embed维度
        # view()把输入张量[batch_size,seq_len,head,d_k] -----> [batch_size,head,seq_len,d_k]
        # transpose(1,2):把输入张量[batch_size,seq_len,head,d_k]
        query, key, value = [
            model(x).view(self.batch, -1, self.head,self.d_k).transpose(1,2)
            for model, x in zip(self.linears, (query, key, value))
        ]

        # 多头注意力计算
        # x的形状为[batch_size,seq_len,d_k]
        # self.attn注意力权重：[batch_size,seq_len,seq_len]
        x, self.attn = attention(query, key, value, mask, self.dropout)

        # 将多头注意力结果合并
        attn_x = x.transpose(1,2).contiguous().view(self.batch, -1, self.head * self.d_k)

        # 通过线性层处理，返回结果
        return self.linears[-1](attn_x)


# todo 测试多头注意力机制
def t_multi_head_attention():
    # 获取位置编码处理后的结果--直接用了dm01里的函数
    position_x = t_position()

    # 自注意力机制，q,k,v相同
    query = key = value = position_x

    # 创建多头注意力机制
    my_attention = MultiHeadedAttention(embed_dim=512, head=8)

    # 掩码张量
    mask = torch.zeros(2,4,4)

    # 调用attention
    result1 = my_attention(query, key, value,mask)
    print(f'm_a_result1.shape:{result1.shape}')
    return result1


# todo 前馈全连接层
class FeedForward(nn.Module):
    # 参数：输入数据的词向量维度，前馈全连接层维度，随机失活概率
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.linear2(x)
        return self.dropout(x)


# todo 测试前馈全连接层
def t_feed_forward():
    # 获取多头注意力结果
    attn_x = t_multi_head_attention()
    # 创建前馈全连接层
    my_feed_forward = FeedForward(512, 2048)
    # 多头注意力结果送给前馈全连接层
    result1 = my_feed_forward(attn_x)
    print(f'ff_result1.shape:{result1.shape}')
    return result1


# todo 规范化层，用于对张量进行标准化处理，让模型训练更稳定
class LayerNorm(nn.Module):
    # 参数初始化
    # 参数：词嵌入（特征）维度，eps值-常数，防止分母变为0
    def __init__(self, features, eps=1e-6):
        super().__init__()
        # 定义可学习的缩放系数，初始化1,
        self.a = nn.Parameter(torch.ones(features))
        # 定义可学习的偏置系数(平移)，初始化为0
        self.b = nn.Parameter(torch.zeros(features))
        # eps
        self.eps = eps

    def forward(self, x):
        # x的形状为[batch_size,seq_len,d_model]
        # 计算最后一个维度的均值
        # 参数：-1表示最后1维，keepdim=True表示保持维度
        x_mean = x.mean(-1, keepdim=True)
        # 就散最后一位的标准差
        x_std = x.std(-1, keepdim=True)
        # 标准化处理
        return self.a * (x - x_mean) / (x_std + self.eps) + self.b


# todo 测试规范化层
def t_layer_norm():
    # 获取前馈全连接处理
    feed_x = t_feed_forward()
    # 创建规范化层对象
    my_layer_norm = LayerNorm(512)
    # 传入规范化层
    result1 = my_layer_norm(feed_x)
    print(f'layer_norm_result1.shape:{result1.shape}')
    return result1


if __name__ == '__main__':
    # t_triu()
    # tmp = t_triu_xia(5)
    # print(tmp)  # 三维矩阵
    # print(tmp[0]) # 二维矩阵
    # t_mask()

    # t_attention()

    # t_multi_head_attention()

    # t_feed_forward()
    t_layer_norm()