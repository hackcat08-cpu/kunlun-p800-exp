# P800 商品编辑 LoRA 试点

这轮使用昆仑芯 P800 物理卡 4，保留厂商 Torch/XMLIR。依赖只安装到
`/lab/lora/.venv`。原业务占用的卡不参与试验。远程项目沿用
`/srv/p800/product-p800-20261104/lora`。

## 数据范围

120 个已有视觉检查记录的供应商原图商品：100 个训练、20 个留出，共 600 对。
按商品及相同解码像素分组后划分，训练目标全部从原图作确定性像素变换得到，
没有把先前未合格 AI 输出当作正确答案。

每商品 2 对红框局部放大、2 对原图整体移动排版、1 对原图保持。
本轮主要验证按显式区域裁近和原图保留。**不代表仅凭语义找零件、复杂场景、
隐藏视角、文字排版或部件计数问题已经解决。** 排版目标包含原照片背景；
512px 的局部裁切可能经过放大，并非原生高清。

## 训练与评价

- 基础模型：`FLUX.2-klein-base-4B`；commit 和各文件哈希见 `vendor/base-model-lock.json`。
- 官方训练脚本：Diffusers v0.39.0，与已跑通 P800 推理的版本一致。
  上游文件不修改；commit、SHA256 见 `vendor/source-lock.json`。
- BF16、512px、batch 1、rank/alpha 16、AdamW、1e-4、梯度检查点、缓存 latent。
- `train.py` 校验配对文件和划分，给官方 loader 接入本地数据；冻结文本编码器的
  重复指令嵌入复用。检查非有限 loss，保存逐步指标和实际权重哈希。
- 先运行真实 4B 模型 2 步小样，成功后用全部 500 个训练配对运行试点。
- 用四步蒸馏版相同输入、提示词、种子，对比加/不加 LoRA，留出集不进入训练。
  像素 MAE 只是对确定性目标的接近程度，不充当商品验收率。

容器内命令（`CUDA_VISIBLE_DEVICES=0` 对应容器唯一暴露的物理 4 号卡）：

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
/lab/lora/.venv/bin/python /lab/lora/train.py \
  --data /lab/lora/data/pixel-pilot --model /lab/models/flux-base \
  --output /lab/lora/runs/pixel-pilot-001 --steps 500
/lab/lora/.venv/bin/python /lab/lora/evaluate.py \
  --data /lab/lora/data/pixel-pilot --model /lab/models/flux \
  --adapter /lab/lora/runs/pixel-pilot-001 \
  --output /lab/lora/runs/evaluation-001
```

`backward_probe.py` 是随机小型 Flux2 兼容性探针，其结果不能替代真实 4B 训练或画质评估。
`fetch_base.py` 校验固定版本的文件；与现有蒸馏模型相同的文件经字节哈希核验后
硬链接复用，不改写现有推理权重。

## 下一阶段的数据

若需要学会“只展示盖板和出纸口”等语义指令，应加入逐对审核的部件语义、局部区域
及合格目标图。复杂场景和多种信息图也需要实际合格目标。现有商品级视觉简介不等于
该商品全部 AI 输出都获准入训。
