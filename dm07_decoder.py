"""
演示解码器
    一个解码器由6个解码器层组成
"""
from dm06_decoder_layer import *


# todo 解码器
class Decoder(nn.Module):
    def __init__(self, layer, N):
        super().__init__()

        self.layers = clone(layer, N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, encoder_output, source_mask, target_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, source_mask, target_mask)
        return self.norm(x)


# todo 测试解码器
def t_decoder():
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

    decoder_layer = DecoderLayer(512, self_attn, src_attn, feed_forward, 0.1)

    # 堆叠解码器
    decoder = Decoder(decoder_layer, 6)

    # 计算
    result = decoder(position_y, encoder_output, source_mask, target_mask)
    print(f'解码器形状：{result.shape}')
    # print(f'解码器对象:{decoder}')
    return result


if __name__ == '__main__':
    t_decoder()