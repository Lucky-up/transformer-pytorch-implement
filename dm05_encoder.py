"""
演示编码器的代码实现
    一个编码器由6个编码器层实现
"""
import torch

from dm04_encoder_layer import *


# 定义编码器类
class Encoder(nn.Module):
    # 参数：单个编码器层，编码器层数量
    def __init__(self, layer, N):
        super().__init__()

        # 克隆
        self.layers = clone(layer,N)

        # 规范化层
        self.norm = LayerNorm(layer.d_model)

    # 参数：输入张量，掩码
    def forward(self, x, mask):
        # x依次经过n个编码器层处理
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


# todo 测试编码器对象
def t_encoder():
    # 获取数据
    x = t_position()

    # 构建单个编码器层
    # 多头注意力层对象
    multi_attn = MultiHeadedAttention(512,8)
    # 前馈全连接层
    feed_forward = FeedForward(512,2048)
    # 组合
    encoder_layer = EncoderLayer(512,multi_attn,feed_forward)
    # 堆叠编码器层
    encoder = Encoder(encoder_layer,6)
    # 掩码
    mask = torch.zeros(2,4,4)

    encoder_output = encoder(x,mask)
    print(f'编码器的形状：{encoder_output.shape}')

    return encoder_output


if __name__ == '__main__':
    t_encoder()