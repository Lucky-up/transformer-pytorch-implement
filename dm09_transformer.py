"""
演示transformer整体架构
"""
import torch

from dm08_output import *


# todo transformer整体架构
class MyTransformer(nn.Module):
    # 参数：源语言嵌入、编码器、目标语言嵌入、解码器、生成器
    def __init__(self, source_embed, encoder, target_embed, decoder, generator):
        super().__init__()

        self.source_embed = source_embed
        self.encoder = encoder
        self.target_embed = target_embed
        self.decoder = decoder
        self.generator = generator

    # 参数：编码器输入、解码器输入、源语言掩码（padding mask机制--防止填充的值影响注意力计算）、目标语言掩码（sentence mask机制---防止未来的信息泄露）
    def forward(self, source_x, target_y, source_mask, target_mask):
        # 编码器的输出结果
        encoder_result = self.encode(source_x, source_mask)

        # 解码器的输出结果
        decoder_result = self.decode(target_y, encoder_result, source_mask, target_mask)

        # 将输出结果传递给输出层
        output = self.generator(decoder_result)
        return output

    # 得到编码器的输出结果
    def encode(self, source_x, source_mask):
        # 对编码器的输入进行词嵌入处理
        embed_x = self.source_embed(source_x)
        return self.encoder(embed_x, source_mask)

    # 得到解码器的输出结果
    # 参数：解码器的输入、编码器的输出结果、源语言掩码、目标语言掩码
    def decode(self, target_y, encoder_result, source_mask, target_mask):
        # 对解码器的输入进行词嵌入处理
        embed_y = self.target_embed(target_y)
        return self.decoder(embed_y, encoder_result, source_mask, target_mask)


# todo 测试transformer
def t_make_model():
    # 定义深拷贝
    c = copy.deepcopy

    # ----------编码器层-------------
    # 词嵌入层
    source_embed = Embedding(vocab_size=1000, d_model=512)
    # 位置编码层
    source_pos = PositionalEncoding(d_model=512, dropout=0.1)
    # 多头注意力
    source_attn = MultiHeadedAttention(embed_dim=512, head=8)
    # 前馈全连接
    source_ffn = FeedForward(d_model=512, d_ff=2048)
    # 随机失活
    dropout = 0.2
    # 单个编码器层
    my_encoder_layer = EncoderLayer(d_model=512, self_attn=source_attn, feed_forward=source_ffn, dropout=dropout)
    # 编码器初始化
    my_encoder = Encoder(my_encoder_layer, N=6)

    # ----------解码器层-------------
    # 词嵌入层
    # target_embed = Embedding(vocab_size=1000, d_model=512)
    target_embed = c(source_embed)  # 深拷贝
    target_pos = c(source_pos)
    self_attn1 = c(source_attn)   # 掩码多头注意力
    source_attn1 = c(source_attn)   # 多头注意力
    ffn = c(source_ffn)
    # 单个解码器层
    my_decoder_layer = DecoderLayer(d_model=512, self_attn=self_attn1, src_attn=source_attn1, feed_forward=ffn, dropout=dropout)
    my_decoder = Decoder(my_decoder_layer, N=6)

    # -----------生成器-------------
    generator = Generator(d_model=512, vocab_size=1000)

    # 组合
    my_transformer_model = MyTransformer(
        nn.Sequential(source_embed, source_pos),
        my_encoder,
        nn.Sequential(target_embed, target_pos),
        my_decoder,
        generator
    )

    # 输出结构
    print(f'my_transformer_model: \n{my_transformer_model}')

    # -------------测试-----------------
    # 输入数据
    source_x = torch.LongTensor([[1,2,3,4],[5,6,7,8]])
    # 目标输入数据
    target_y = torch.LongTensor([[3,8,6,4],[9,6,2,6]])

    # 掩码
    source_mask = torch.zeros(2,4,4)
    target_mask = c(source_mask)

    print('-'*30)

    result = my_transformer_model(source_x, target_y, source_mask, target_mask)
    print(f'result是transformer的输出结果：{ result}')
    print(f'result的形状是：{ result.shape}')

    pass




if __name__ == '__main__':
    t_make_model()


