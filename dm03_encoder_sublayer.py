"""
演示transformer框架中的编码器两个子层的代码实现
    子层1：
        多头注意力子层 + 残差连接 + 层规范化
    子层2：
        前馈全连接 + 残差连接 + 层规范化
"""
from dm02_encoder_element import *
from dm01_input import *


# todo 初始化子层结构，残差连接 + 规范化层
class SubLayerConnection(nn.Module):
    # 参数：输入维度（词向量维度），dropout概率
    def __init__(self, d_model, dropout):
        super().__init__()
        # 规范化层
        self.norm = LayerNorm(d_model)
        # 随机失活
        self.dropout = nn.Dropout(dropout)

    # 参数：输入张量，子层对象
    def forward(self, x, sublayer):
        # 子层处理 ---> 残差连接 + 层规范化 ---> 随机失活
        my_result = self.dropout(self.norm(sublayer(x))) + x
        return my_result


# todo 测试子层连接结构
def t_sub_layer_connection():
    # 准备输入数据--词嵌入 + 位置编码
    x = t_position()
    # 实例化子层连接结构
    sublayer_conn = SubLayerConnection(d_model=512, dropout=0.1)

    # 思路1：子层函数--用多头注意力举例
    # def sublayer(x):
    #     multi_attn = MultiHeadedAttention(d_model=512, n_head=8)
    #     # 返回注意力，q=k=v
    #     return multi_attn(x, x, x)

    # 通过子层连接处理输入，验证残差连接和规范化的效果
    # result = sublayer_conn(x, sublayer)

    # 思路2：匿名函数
    # result = sublayer_conn(x, lambda x: MultiHeadedAttention(d_model=512, n_head=8)(x, x, x))

    # 前馈全连接
    result = sublayer_conn(x, lambda x: FeedForward(d_model=512, d_ff=2048, dropout=0.1)(x))

    # 输出
    print(f'子层处理结果：{result.shape}')
    pass


if __name__ == '__main__':
    t_sub_layer_connection()