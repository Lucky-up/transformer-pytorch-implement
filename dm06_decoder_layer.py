"""
演示解码器层的代码实现
    掩码多头注意力子层
    多头注意力层
    前馈全连接层
"""
import torch

from dm05_encoder import *
import copy
import math


# todo 解码器层
class DecoderLayer(nn.Module):
    # 参数：词向量维度，掩码多头注意力子层，多头注意力层，前馈全连接层，dropout概率
    def __init__(self, d_model, self_attn, src_attn, feed_forward, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward

        # 3个子层连接结构
        self.layers = clone(SubLayerConnection(d_model, dropout),3)

    # 参数：解码器的输入序列（目标词嵌入+位置编码），编码器的输出序列（源词嵌入+位置编码），源序列的掩码，目标序列的掩码
    def forward(self, x, encoder_output, source_mask, target_mask):
        # 经过第一个子层--掩码多头注意力子层
        x = self.layers[0](x, lambda x: self.self_attn(x, x, x, target_mask))
        # 经过第二个子层--多头注意力层
        x = self.layers[1](x, lambda x: self.src_attn(x, encoder_output, encoder_output, source_mask))
        # 经过第三个子层--前馈全连接层
        x = self.layers[2](x, self.feed_forward)
        return x

# todo 测试解码器层
def t_decoder_layer():
    # 记录解码器的输入q
    y = torch.LongTensor([
        [1,2,3,4],
        [5,6,7,8]
    ])
    # 词嵌入层
    my_embed = Embedding(1000, 512)
    embed_y = my_embed(y)
    print(f'词嵌入层：{embed_y.shape}')   # 2,4,512

    # 位置编码
    my_position = PositionalEncoding(512, 0.1)
    position_y = my_position(embed_y)
    print(f'位置编码：{position_y.shape}')   # 2,4,512

    # 多头注意力子层
    multi_attn = MultiHeadedAttention(512, 8)
    self_attn = copy.deepcopy(multi_attn)
    src_attn = copy.deepcopy(multi_attn)

    # 前馈全连接层
    feed_forward = FeedForward(512, 2048, 0.1)

    # 编码器的输出
    encoder_output = t_encoder()
    print(f'编码器的输出：{encoder_output.shape}')

    # 掩码
    source_mask = torch.zeros(2,4,4)
    target_mask = torch.zeros(2,4,4)

    # 计算
    decoder_layer = DecoderLayer(512, self_attn, src_attn, feed_forward, 0.1)
    decoder_output = decoder_layer(position_y, encoder_output, source_mask, target_mask)
    print(f'解码器的输出：{decoder_output.shape}')
    return decoder_output


if __name__ == '__main__':
    t_decoder_layer()