"""
演示输出部分
linear + softmax
"""
from dm07_decoder import *


# todo 输出层
class Generator(nn.Module):
    # 参数：词向量维度，词表大小
    def __init__(self, d_model, vocab_size):
        super().__init__()
        # 全连接层
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # 线性层处理
        x = self.linear(x)
        return F.log_softmax(x, dim=-1)


# todo 测试输出层
def t_output():
    # 获取解码器的特征
    result = t_decoder()
    # 初始化输出生成器
    generator = Generator(512, 10000)
    output = generator(result)
    print(f'输出层形状：{output.shape}')
    print(f'输出层结果：{output}')

    # 提取第一个样本第一个词的对数概率
    # print(f'第一个样本第一个词的概率：{output[0][0]}')
    # 把对数概率转换为概率
    # print(f'第一个样本第一个词的概率：{torch.exp(output[0][0])}')
    # 计算概率和
    print(f'概率和：{torch.sum(torch.exp(output[0][0]))}')
    return output


if __name__ == '__main__':
    t_output()