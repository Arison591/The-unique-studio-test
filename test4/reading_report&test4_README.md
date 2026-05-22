## Deep Residual Learning for Image Recognition

---

## 对resnet的理解

先看图片：
![alt text](image.png)

简单点来说，我们是在训练的时候别让网络硬学“完整答案”，而是让它学“差多少”。
论文里的 $H(x)=F(x)+x$，意思是原本要学的映射 $H(x)$，改成学残差 $F(x)$，再加回输入 $x$。
这个设计特别关键，因为它让“加深网络”不再只是简单堆层数，而是给每一段网络一个更容易优化的目标。这个思路，解决了深层网络里很典型的 degradation problem。
---

## identity shortcut与projection shortcut的区别与各⾃作⽤

这两个 shortcut 的区别，简单说就是：一个是直接原样传过去，一个是先变换一下再传过去。identity shortcut
直接把输入 $x$ 跳过去，加到输出上。
不带额外参数，也几乎不增加计算量。
作用是让信息和梯度都能更顺地往后传。
论文里发现，光靠这个就已经能明显缓解深层网络的训练困难。
projection shortcut
不是直接传 $x$，而是先乘一个投影矩阵 $W_s$，变成 $W_s x$，再和残差相加。
主要用在输入和输出维度不一样的时候，比如通道数变了，没法直接相加。
它的好处是更灵活，但也会多一点参数和计算。
它们各自的作用
identity shortcut：更轻、更简单，适合维度能对齐的时候，重点是“保留原信息”。
projection shortcut：负责“对齐维度”，在需要变通道、变尺寸时用上。
其实这两个本身的思想是一样的，不过projection shortcut为了适应维度的变化必须引入矩阵，带来了参数量的变化。

---

## Degradation problem与Gradient vanishing的区别，以及解决方法

Defradation problem:

这个问题说的是：不是训练不起来，而是网络越深，训练误差反而变高了。
注意，这不是过拟合，因为连训练集都学得更差了。论文里强调，深层 plain network 的训练误差比浅层还高。


Gradient vanishing:

这问题针对的是：反向传播的时候，梯度越传越小，前面层几乎学不到东西。一般发生在很深的网络里，早期层更新特别慢，训练不动。

### 解决方法：

Gradient vanishing：主要靠更好的初始化、BN、ReLU 之类的方法先把训练“拉起来”。
Degradation problem：ResNet 用的是残差连接。
关键不是单纯让梯度更大，而是让深层网络更容易学到“接近恒等映射”的东西，优化路径更顺。

## 最后我想说：

关于resNet为什么能够提升性能这个问题的原因，其实业界一直是众说纷纭的，这个涉及到reasoning方面的研究，显然不在我的技术栈之内，一个比较认可的说法是：resNet所创造的映射， $H(x)=F(x)+x$，在每次求导过后x变为1，这样可以很好地解决梯度消失的问题。

---

## ResNet152 实现说明


这份实现参考了 ResNet 原论文中的 bottleneck 结构，以及何凯明当年的官方仓库：

- 论文：https://arxiv.org/abs/1512.03385
- 原始仓库：https://github.com/KaimingHe/deep-residual-networks

其中 ResNet-152 的四个 stage 的残差块数量分别为：

- `layer1`: 3 个 bottleneck
- `layer2`: 8 个 bottleneck
- `layer3`: 36 个 bottleneck
- `layer4`: 3 个 bottleneck

也就是标准的 `3, 8, 36, 3` 结构。

运行 `python test4/resnet152.py` 后，三问对应的输出形状分别为：

- a. `torch.Size([2, 256, 56, 56])`
- b. `torch.Size([2, 512, 28, 28])`
- c. `torch.Size([2, 1000])`
