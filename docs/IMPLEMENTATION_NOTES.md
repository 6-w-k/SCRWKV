# SCRWKV动态衰减修复实验版

这是基于公开源码的独立修复版本，不是作者确认过的官方实现。旧代码、50轮训练日志、最佳checkpoint均保留在原路径。

## 修复内容与假设

旧版Python传入[B,T,C]衰减，但CUDA只读取w[c]，反向也只累积gw[c]。新版每个batch、每个query位置、每个通道均独立使用和回传其衰减参数。

采用如下明确解释：论文公式13中未标下标的动态衰减属于输出/query位置t。因此i != t时，score[b,t,i,c] = k[b,i,c] - (|t-i|-1)*w[b,t,c]；i == t时score = k[b,t,c]+u[c]。w是基础衰减乘exp(-sigmoid(投影特征))再除以T，对应论文公式12。公式中衰减究竟属于query还是source，仍需作者确认。

自定义CUDA使用稳定softmax，支持float32/float64，逐项计算前向、w/u/k/v梯度，使用PyTorch当前CUDA stream。没有只取首位置、跨batch共享衰减或静态衰减回退。

## 重要限制

这是注意力公式的直接精确求和，计算复杂度O(B*T*T*C)，不是论文宣称的线性实现。CUDA不保存完整注意力矩阵，算子中间存储为O(B*T*C)，但增加计算量。不能用本版本的耗时/FLOPs支持原论文的效率结论。也不能把它声称为唯一正确的论文重建版本。

仅修复已确认的动态衰减接口和公式差异；没有宣称消除了所有论文与公开源码差异。改变算子语义后，旧checkpoint不能被当作修复版训练结果；需要从头进行新的对照实验。

## 验证

在A10上，verify_dynamic_wkv.py对float32/float64、B=1/2、T=1/2/17/33/64、多种通道数进行前向和w/u/k/v梯度比较，并做数值gradcheck、非首位置扰动、batch隔离和极大key稳定性测试。

真实512x512训练图片的前向、反向、AdamW更新通过；动态投影获得梯度。随机深度会使部分分支在某次训练步被跳过，这不表示该分支永久没有梯度。

单次真实图测试约1.92秒/步（含前向反向优化更新）、峰值显存2350MiB。此为单步冒烟测试，不是完整训练速度基准，该单步测试当时尚未测量精度；后续四组50轮最终成绩见 results/ 和 README.md。

## 新训练入口

原main.py/test.py/eval目录保留用于源码溯源，其中仍包含旧版评估方式。正式新实验使用train_fixed.py，不使用旧main.py。

train_fixed.py从原train_img/train_lab按文件编号后缀分组，固定seed=42，划出约20%作为验证；同一组不会同时出现在训练和验证。原test_img/test_lab保持为最终测试。该分组是透明的新实验设置，不代表论文作者未公开的划分，也不能排除仅凭文件名无法发现的场景相关性。

最佳模型仅根据验证集固定Sigmoid阈值0.5的逐图平均两类mIoU选取；237张测试图只在训练结束后评价一次。输出F1、裂缝IoU、整体两类mIoU和逐图平均两类mIoU，不沿用旧版阈值0项标作F1的方式。不输出原版的阈值扫描ODS/OIS。

```bash
cd /path/to/SCRWKV
export CUDA_VISIBLE_DEVICES=1
export PATH=/path/to/venv/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
export TORCH_EXTENSIONS_DIR=/path/to/cuda-extension-cache
../scrwkv-smoke/venv/bin/python -u verify_dynamic_wkv.py --benchmark
../scrwkv-smoke/venv/bin/python -u train_fixed.py --dataset_path /path/to/data/DeepCrack --epochs 50 --num_threads 4 --run_dir /path/to/SCRWKV/runs/deepcrack_new_experiment
```

run_dir必须为新目录。生成split.json、metrics.jsonl、checkpoint_best.pth、checkpoint_last.pth、final.json。最终结果记录算子实现版本，防止与旧模型混淆。
