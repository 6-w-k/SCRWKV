# 来源与署名

- SCRWKV原始方法和大部分网络代码：Hanxu Zhang等，https://github.com/zhxhzy/SCRWKV 。上游README声明Apache-2.0，本文档保留上游作者标记，不将原论文创新归于本项目。
- `mmcls/` 包含OpenMMLab代码，原版权与文件头继续保留；相关项目：https://github.com/open-mmlab/mmclassification 。
- 本项目新增动态WKV实现与实验入口的差异说明见 `docs/IMPLEMENTATION_NOTES.md`。
- DeepCrack数据来源：https://github.com/yhlleo/DeepCrack/tree/master/dataset 。
- CrackMap数据来源：https://github.com/ikatsamenis/CrackMap 。
- TUT、CRACK500样例选自本项目此前使用的原数据包；数据集介绍和引用见SCRWKV原论文及上游README。
- `sample_data/`只收录每个数据集4对原图和标签；原数据版权及使用条件仍属于各自提供方。本项目不对第三方数据重新授权。

论文：SCRWKV: Ultra-Compact Structure-Calibrated Vision-RWKV for Topological Crack Segmentation，https://arxiv.org/abs/2605.14926 。
