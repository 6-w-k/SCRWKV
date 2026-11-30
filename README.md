# SCRWKV 裂缝分割复现实验

本仓库整理SCRWKV课程项目的基础代码、少量图像与标签、完整实验的最终指标，以及可运行的训练、评估和单图推理入口。

这是基于[作者源码](https://github.com/zhxhzy/SCRWKV)的**独立修改实验版**，不是官方仓库，也没有完全复现论文全部结论。论文创新归属于原作者。动态WKV采用query位置衰减的解释，尚未获作者确认；当前直接求和实现的计算复杂度为`O(B*T*T*C)`，不能用它证明论文的线性效率。详见[实现差异](docs/IMPLEMENTATION_NOTES.md)。

## 1 项目内容

```text
models/                 AMCM、SCIU、CSHF、解码器与CUDA算子
mmcls/                  网络依赖的OpenMMLab与SFE代码
datasets/               图片和二值标签加载、512×512预处理
demo.py                 新增的统一小样本训练、评估和单图推理入口
train_fixed.py          DeepCrack完整实验入口
train_crackmap.py       CrackMap完整实验入口
train_presplit.py       TUT与CRACK500完整实验入口
verify_dynamic_wkv.py   动态算子前向、梯度与batch隔离检查
sample_data/            四个数据集各4对原图和标签
results/                已完成50轮实验的最终测试JSON
docs/                   原始README、实现说明与训练曲线
tools/check_sample_data.py  不需要GPU的数据完整性检查
```

不包含完整数据集、训练权重、服务器连接信息、Word或PPT文件。`main.py`、`test.py`和`eval/`保留用于上游代码溯源；其旧评估流程与当前实验协议不同，运行演示请使用下面的`demo.py`命令。

## 2 环境

推荐Linux或WSL2、Python 3.11和NVIDIA GPU。实际完整训练使用A10、PyTorch 2.4.0+cu121、torchvision 0.19.0+cu121、MMCV 1.7.2、MMEngine 0.10.7、timm 0.9.16。

CUDA扩展会在首次前向时编译，需要与PyTorch构建兼容的CUDA toolkit、`nvcc`、C++编译器和ninja；仅有显卡驱动或安装PyTorch不等于具备编译环境。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
export PATH="$VIRTUAL_ENV/bin:$PATH"
export MAX_JOBS=4
# A10计算能力为8.6；其他显卡请使用对应值，或不指定并由PyTorch检测。
export TORCH_CUDA_ARCH_LIST=8.6
nvcc --version
```

`mmcv==1.7.2`对应当前使用的1.x接口，不应直接换成MMCV 2.x。本项目没有在全新安装的Windows原生环境上验证CUDA编译。

## 3 示例数据与运行检查

每个数据集只放**训练2对、验证1对、测试1对**，总计16张原图和16张人工标签。原图和标签保持原始内容，样本来源、组名与SHA256记录在各自的`sample_manifest.json`。它们只用于检查流程，无法得到完整数据集上的有效实验结论。

```text
sample_data/DeepCrack/
├── train_img/    # 训练原图
├── train_lab/    # 对应PNG标签
├── val_img/
├── val_lab/
├── test_img/
├── test_lab/
└── sample_manifest.json
```

CrackMap、TUT、CRACK500目录形式相同。标签中0是背景、255是裂缝，按文件主名配对。当前加载器沿用实验的三次插值缩放再阈值化；这里没有悄悄改变标签预处理。

先检查文件，再运行一次小样本训练：

```bash
python tools/check_sample_data.py
CUDA_VISIBLE_DEVICES=0 python demo.py train \
  --data sample_data/DeepCrack --epochs 1 --output runs/demo-deepcrack
```

将数据路径换成`sample_data/CrackMap`、`sample_data/TUT`、`sample_data/CRACK500`即可分别演示。每次使用新的输出目录，避免覆盖已有模型。

训练保存`checkpoint_best.pth`、`checkpoint_last.pth`、`metrics.jsonl`、`config.json`和`final.json`。训练损失为`0.25 BCE + 0.75 Dice`，AdamW学习率`5e-4`、权重衰减`0.01`、种子42、batch size为1、PolyLR。依据验证集逐图平均两类mIoU选最佳模型，最后再测测试集。

小样本流程与完整实验结果分开记录，不能把演示中生成的模型当作四套已训练50轮的最佳模型。

## 4 评估与单图识别

```bash
python demo.py evaluate \
  --data sample_data/DeepCrack \
  --checkpoint runs/demo-deepcrack/checkpoint_best.pth \
  --output outputs/demo-evaluation.json

# 将/path/to/crack.jpg替换为实际图片路径。
python demo.py predict \
  --image /path/to/crack.jpg \
  --checkpoint runs/demo-deepcrack/checkpoint_best.pth \
  --output outputs/demo-prediction
```

预测目录中生成`mask.png`、`overlay.png`和`prediction.json`。掩码白色为预测裂缝；叠加图以红色显示预测区域。没有人工标签的外部图片只展示预测，不计算F1或IoU。仓库没有上传大型`.pth`，需要先训练生成检查点，或将已有实验检查点放在被忽略的`checkpoints/`中使用。

CPU仅可使用`--device cpu --size 64`做很小的参考计算检查，不能用来替代512×512 CUDA实验。

## 5 完整实验的已有结果

下面是此前完成的四组50轮独立训练结果，原始数值保存在`results/`。它们**不是仓库这16对样例重新训练得到的成绩**。

| 数据集 | 训练/验证/测试 | 最佳轮次 从1开始 | 本次测试F1 | 论文F1 | F1差值 百分点 |
|---|---:|---:|---:|---:|---:|
| DeepCrack | 238/62/237 | 27 | 83.10% | 93.63% | -10.53 |
| CrackMap | 84/18/18 | 6 | 75.17% | 77.40% | -2.23 |
| TUT | 987/139/282 | 20 | 83.94% | 84.28% | -0.34 |
| CRACK500 | 1896/348/1124 | 9 | 72.27% | 75.52% | -3.25 |

`final.json`中的`best_epoch`从0开始；`mIoU_micro`是汇总全测试集混淆矩阵后的两类平均，`mIoU_image_mean`是逐图计算后取平均，二者不可混用。TUT的F1接近论文，DeepCrack仍有明显差距；未通过控制实验确认全部差距的根因。

![训练损失](docs/figures/training_loss.png)

![验证指标](docs/figures/validation_scores.png)

## 6 使用完整数据继续实验

自行取得完整原始数据后，将其放入`data/数据集名/`，原图与PNG标签按`train_img/train_lab`、`val_img/val_lab`、`test_img/test_lab`配对。`data/`及权重由`.gitignore`排除。

原实验入口保留如下。DeepCrack入口从原始训练集按组建立验证集；另外三个入口要求数据提供对应的`dataset_manifest.json`，核对固定清单，不能将`sample_manifest.json`重命名冒充完整实验清单。

```bash
python train_fixed.py --dataset_path data/DeepCrack --epochs 50 --num_threads 4 --run_dir runs/deepcrack-full
python train_crackmap.py --dataset_path data/CrackMap --epochs 50 --num_threads 4 --run_dir runs/crackmap-full
python train_presplit.py --dataset_path data/TUT --epochs 50 --num_threads 4 --run_dir runs/tut-full
python train_presplit.py --dataset_path data/CRACK500 --epochs 50 --num_threads 4 --run_dir runs/crack500-full
```

数据清单须与原完整实验保持一致，否则不能称为同一实验协议。若只需要对自行准备的显式三划分数据检查流程，可用`demo.py train --data data/数据集名 --epochs 50 --output runs/custom`，结果应独立命名，不替换`results/`中的已有成绩。

## 7 实现限制与署名

- 原作者提出AMCM、GBST、DSCD和CSHF等方法，本项目不是这些模块的原创工作。
- 当前核心运算涉及独立修改，详见[实现记录](docs/IMPLEMENTATION_NOTES.md)。残差、门控及完整评估协议仍有待进一步对齐。
- 完整训练数据、预训练权重及多种子重复未包含在此；少量样例只支撑实验框架。
- [第三方来源与署名](THIRD_PARTY_NOTICES.md)、[上游README](docs/upstream_README.md)、[原论文](https://arxiv.org/abs/2605.14926)。

仓库持续集成只检查语法、样例配对与命令帮助，不把没有GPU的CI说成完成CUDA训练验证。
