# Transformer 核心架构实现
本仓库基于PyTorch实现了Transformer的完整核心架构，涵盖从输入层（词嵌入+位置编码）到编码器/解码器层、多头注意力、前馈全连接、输出层的全流程，适合学习Transformer底层原理。

## 代码结构
| 文件名称               | 功能说明                                                                 |
|------------------------|--------------------------------------------------------------------------|
| `dm01_input.py`        | 实现词嵌入层（Embedding）和位置编码（PositionalEncoding）                 |
| `dm02_encoder_element.py` | 实现多头注意力、前馈全连接、LayerNorm、掩码生成等核心组件               |
| `dm03_encoder_sublayer.py` | 实现编码器子层（残差连接+LayerNorm）                                     |
| `dm04_encoder_layer.py` | 实现单个编码器层（多头注意力 + 前馈全连接的完整流程）                    |
| `dm05_encoder.py`      | 堆叠6个编码器层，实现完整的Encoder模块                                   |
| `dm06_decoder_layer.py` | 实现单个解码器层（掩码多头注意力 + 源端注意力 + 前馈全连接）            |
| `dm07_decoder.py`      | 堆叠6个解码器层，实现完整的Decoder模块                                   |
| `dm08_output.py`       | 实现输出层（Linear + LogSoftmax），完成最终词汇概率生成                  |
| `dm09_transformer.py`  | 组合Encoder、Decoder、输入/输出层，实现完整的Transformer架构             |

## 核心实现流程
### 1. 输入层
- 词嵌入：将词汇索引映射为高维向量，并通过`sqrt(d_model)`缩放；
- 位置编码：通过三角函数（Sin/Cos）为词向量添加位置信息，弥补Transformer无顺序感知的问题。

### 2. 编码器（Encoder）
单个编码器层流程： 
词向量 + 位置编码 → 多头自注意力 → 残差连接 + LayerNorm → 前馈全连接 → 残差连接 + LayerNorm

编码器由6个上述层堆叠而成，最后追加一层LayerNorm。

### 3. 解码器（Decoder）
单个解码器层流程：
目标词向量 + 位置编码 → 掩码多头自注意力 → 残差连接 + LayerNorm → 源端注意力（Encoder 输出） → 残差连接 + LayerNorm → 前馈全连接 → 残差连接 + LayerNorm

解码器同样由6个上述层堆叠而成。

### 4. 输出层
通过线性层将解码器输出映射到词汇表维度，再通过`LogSoftmax`生成词汇的对数概率。

## 运行测试
python dm09_transformer.py

## 参考资料

    论文《Attention Is All You Need》
    PyTorch 官方文档：https://pytorch.org/docs/stable/index.html
