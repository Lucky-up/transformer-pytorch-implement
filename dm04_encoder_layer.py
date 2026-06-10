"""
演示编码器层

流程：
    词向量 + 位置编码 ----> 多头注意力 ---> 残差连接  + 规范化层---> 前馈全连接  ---> 残差连接  + 规范化层
"""
import torch

from dm01_input import *
from dm02_encoder_element import *
from dm03_encoder_sublayer import *


# todo 初始化编码器层
class EncoderLayer(nn.Module):
    # 参数：词嵌入维度，多头注意力，前馈全连接对象，随机失活概率
    def __init__(self, d_model, self_attn, feed_forward, dropout=0.1):
        super(EncoderLayer, self).__init__()

        self.d_model = d_model
        self.self_attn = self_attn
        self.feed_forward = feed_forward

        # 克隆两个子层连接结构
        self.sublayer = clone(SubLayerConnection(d_model, dropout), 2)

    def forward(self, x, mask):
        # 第1层：多头注意力
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        # 第2层：前馈全连接
        x = self.sublayer[1](x, lambda x: self.feed_forward(x))
        return x


# todo 测试编码器层
def t_encoder_layer():
    # 位置编码层处理后的数据
    x = t_position()

    # 实例化子层对象
    multi_head = MultiHeadedAttention(512,8)
    feed_forward = FeedForward(512, 2048)

    # 创建编码器层对象
    encoder_layer = EncoderLayer(512, multi_head, feed_forward)
    # 掩码张量
    mask = torch.zeros(2,4,4)
    # 编码器层前向传播
    output = encoder_layer(x, mask)
    print(f'编码器层输出：{output.shape}')
    print(f'编码器层输出内容：{output}')

    print(f'编码器层对象：{encoder_layer}')


if __name__ == '__main__':
    t_encoder_layer()