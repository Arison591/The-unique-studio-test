## An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

---

## 对 ViT 的理解

先看图片：
![alt text](image.png)

我的直观理解是：ViT 先把一张图像切成很多固定大小的 patch，再把每个 patch 映射成一个 token embedding，随后像 NLP 里的 Transformer 一样，把这一串 token 送进编码器做全局建模。

这个想法很巧，因为它把图像问题转换成了序列建模问题。CNN 依赖卷积核逐层提取局部特征，而 ViT 从一开始就让不同 patch 之间通过 self-attention 直接交互，所以全局关系可以更早地被建模。

---

## Position Embedding：如果去掉位置编码，模型还能区分图像空间结构吗？

不能，至少不能可靠地区分。

ViT 把图像切成 patch 后，输入给 Transformer 的其实只是一串 patch token。Transformer 本身并不知道“左上角 patch”和“右下角 patch”有什么空间差别，如果没有位置编码，那么这串 token 更像一个无序集合，模型很难恢复原始图像中的空间结构。

论文原文明确写到，位置编码会加到 patch embedding 上，用来保留位置信息。没有这一步，模型虽然还能做注意力计算，但它并不知道每个 patch 在原图中的相对位置，因此对图像任务会非常不利。

再看这个图：
![alt text](image-1.png)

如果去掉位置编码，attention 只能看“内容像不像”，却不知道“它原来在哪里”，这样最终很难稳定拼出正确的空间布局。

---

## Hybrid Architecture：混合模式和纯 ViT 模式在初期特征提取上的差异

这个区别很明显：

- Hybrid 模式：先用 CNN 提取一层特征图，再把特征图切成 token 送进 Transformer。
- Pure ViT 模式：直接从原始图像 patch 开始学习。

Hybrid 的优点是前期就带有 CNN 的局部性、平移等变性等视觉先验，所以在数据规模不大的时候通常更稳一些。Pure ViT 的特点是先验更少，更依赖大规模数据和训练规模来学出这些结构。

论文里一个很重要的结论就是：当数据和算力足够大时，纯 ViT 并不需要 CNN 先验，也能做到很强，甚至超过很多卷积模型。这也是 ViT 这篇论文最有意义的地方之一。

---

## 代码补全说明

这部分我参考了 ViT 论文对应的官方仓库：

- 官方仓库：https://github.com/google-research/vision_transformer

我把本题需要的代码整理进了这个 notebook：

- `test5/vit_vqvae_task5.ipynb`

notebook 里按模块拆成了：

1. `PatchEmbedding`
2. `MultiHeadAttention`
3. `VisionTransformer` 的整体组装
4. `VectorQuantizer`（VQ-VAE 加分项）



## VQ-VAE：为什么 argmin 不可导，但还能训练？

VQ-VAE 的核心问题是：encoder 输出连续特征后，要通过最近邻搜索找到最接近的 codebook 向量，这一步通常写成 `argmin`。但是 `argmin` 本身不可导，因此不能直接做标准反向传播。

论文里采用的是 **Straight-Through Estimator (STE)**。

它的核心思想是：

- 前向传播时，仍然使用真正的离散化结果，也就是最近的 codebook 向量；
- 反向传播时，不去对 `argmin` 求导，而是假装这一步是恒等映射，把 decoder 传回来的梯度直接传给 encoder 输出。

在 PyTorch 里，最常见的实现方式是：

```python
z_q_st = z_e + (z_q - z_e).detach()
```

这句代码的含义是：

- 前向值等于 `z_q`，因为 `(z_q - z_e).detach()` 不参与梯度，但数值会保留；
- 反向时梯度只会流过 `z_e`，所以梯度可以从 decoder 直接传回 encoder。

这样就实现了论文中说的“前向离散化、反向直通”。

同时，VQ-VAE 还会加入两项损失来稳定训练：

- `codebook loss`：让 codebook 向 encoder 输出靠近
- `commitment loss`：让 encoder 输出不要到处漂移，而是稳定贴近选中的 codebook 向量

所以整个训练过程中：

- decoder 主要靠重建损失训练
- encoder 通过重建损失的直通梯度和 commitment loss 一起更新
- codebook 通过 codebook loss 更新

---

## 最后我想说

ViT 是 Transformer 在视觉领域的一次非常重要的迁移，它说明了很多过去被认为必须依赖卷积先验的视觉任务，在足够的数据和训练规模下，也可以用更统一的序列建模方式来完成。

而 VQ-VAE 这部分则展示了另一个很有意思的方向：即便离散化操作本身不可导，我们仍然可以通过合适的估计技巧把梯度传回去。这类思想后来在生成模型、多模态模型和离散 token 建模里都非常重要。
