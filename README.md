# 昆仑芯 P800 部署与算子实验

基于 8 × 96 GiB P800 PCIe 的历史部署，保存可迁移的算子、适配补丁、部署模板和实测结论。驱动、镜像和模型需要在目标环境准备。

| 目录 | 内容 |
| --- | --- |
| [qwen4](qwen4/) | Qwen4-35B-A3B 推理、TP/MTP、前缀缓存和 256K 实验。[原生算子源码和编译入口](qwen4/long-context/kernel-dev/)包含 QSA reduce、GDN pack、MoE merge。 |
| [deepseek](deepseek/) | DeepSeek V4/V4.1 W8A8 转换、动态预填充、并行分词、gather 保护、decode fused 和基准脚本。 |
| [qwen38](qwen38/) | vLLM Kunlun 启动、长上下文探针和混合 KV cache 适配记录。 |
| [k8s](k8s/) | Qwen 双卡、DeepSeek 四卡设备插件、vXPU 示例和迁移 chart。 |
| [experiments](experiments/) | Gemma4 与 Qwen3 微调探针，Transformer 实验环境、图像推理与 LoRA 实验。 |

[部署与实测笔记](DEPLOYMENT.md)记录各版本的适用条件、构建入口和已知故障。示例路径与镜像名按目标环境配置。原始业务日志、主机快照、凭据、模型权重及二进制库均未归入这个仓库。
