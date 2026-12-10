# P800 部署与实测笔记

## 环境与验证顺序

历史宿主机为麒麟 V10，8 张昆仑芯 P800 PCIe，单卡 96 GiB。归档时实测 XRE 驱动报告 5.0.21.24。DeepSeek V4.1 运行环境包含 Torch 2.9、SGLang 0.5.21、xspeedgate_ops 1.7.0 和 cocopod 1.7.0。Qwen3.8 试点保留过 vLLM Kunlun 0.15.1 和后续 0.25.1 适配记录。固定 Python、Torch、驱动、插件和基础镜像组合后，先用 `xpu-smi` 检查设备，再测容器能见卡、模型健康、短生成、流式输出、工具调用和长上下文。

## Qwen4 四卡与原生算子

原生算子在 [kernel-dev](qwen4/long-context/kernel-dev/)。把该目录挂载到容器的 `/work`，按编译脚本准备 XTDK LLVM 15 和相应的 XMLIR Runtime、`libxpurt.so.2`。编译指定 `xpu3`，输出 `libqwen4_qsa.so`、`libqwen4_gdn.so`、`libqwen4_moe.so`。原生库依赖目标容器 ABI。通过 [compiled_probe.py](qwen4/long-context/compiled_probe.py)、[gdn_probe.py](qwen4/long-context/gdn_probe.py) 和 [moe_merge_probe.py](qwen4/long-context/moe_merge_probe.py) 核对参考实现。

四卡启动模板用 [launch_tp.sh](qwen4/long-context/launch_tp.sh)。用 `MODEL_DIR` 选择本地只读权重目录，用 `P800_IMAGE` 指定已准备好的镜像，按设备映射调整物理卡和 BKCL 网卡。历史环境在镜像或额外挂载目录中提供 Qwen4 模型实现及 Python 依赖。先运行短提示词和候选算子一致性测试，再测试真实长提示词与前缀复用。

历史四卡测试在真实 262,144-token 提示词预填充后复用前缀，两轮各生成 256 个 token，平均解码 45.19 tok/s。最慢 32-token 窗口为 38.68 tok/s。1M 是历史服务配置上限，真实提示词验证到 256K。OpenAI 兼容回归覆盖文本分段数组、中文流式输出、工具历史和 `max_tokens=65536`。冷填充、排队和解码应分别计时。

## DeepSeek V4.1 八卡

历史运行配置为 TP=8、64 个运行槽、基础 chunk 8,192、FP16 KV、解码图上限 8、`shortest-prefill-first`。归档中的 [scheduler.patch](deepseek/dynamic-prefill/scheduler.patch) 和 [serving-chat.patch](deepseek/parallel-prompt/serving-chat.patch) 取自相同 SGLang 基线与运行覆盖文件之间的差异。应用前用 `git apply --check` 确认目标文件匹配，并把配套的 `p800_*.py` 放入调度器或 serving 进程的模块搜索路径。

- 1 条约 64K 冷工具流程与 8 条热短请求混跑，3 轮配对实验里动态切块在 3,072–8,192 token 间变化。长任务中位完成时间从 114.3 秒降到 96.9 秒，热短请求 P95 首字从 54.9 秒降到 6.0 秒。冷长请求首字从 55.6 秒增到 63.7 秒。更早的 12 路热请求混跑中，整批耗时增加约 14.6%。
- 解码图上限从 2 提到 8 后，8 路热短请求每路曾从约 2.17 提至 21.42 tok/s。16 路超过图覆盖范围。FP8 KV 曾因昆仑写缓存算子类型支持而失败，FP4 仅验证到参数解析。
- [gather 保护](deepseek/gather-guard/)把特定二维整数索引的预填充取值放到 CPU。在历史回归中通过 16K 和 425,984 token 的单请求，后来仍有约 200K 和 369K 阶段的候选索引越界。候选索引生成或换算仍须排查，不能用一次长输入成功推定并发稳定上限。
- [W8A8 转换脚本](deepseek/)覆盖 V4 与 V4.1 1017。解码融合覆盖见 [decode-fused](deepseek/decode-fused/)。

## Qwen3.8、天牛与 K3s

Qwen3.8 混合缓存问题是模型级 planner 与层实际分配的 Mamba SSM dtype 不一致。修复入口和历史块大小见 [KV 修复笔记](qwen38/kv-fix-notes.md)。vLLM 0.25.1 使用 `torch.ops._C.weak_ref_tensor`，昆仑兼容层可回落到 xspeedgate 命名空间。旧版本差异作为补丁参考，应用前检查目标镜像中的 Python 文件版本。

K3s 需启用 XPU runtime 并确认设备插件注册后资源可分配。部署时把 `p800-node.example` 替换为实际节点标签对应的主机名，把示例镜像更换为目标环境可拉取的镜像。先构建设备插件，再配置模型的只读 hostPath 和设备资源，接着部署模型与网关。chart 保留历史的初始副本数，启用前按实际空闲卡数配好资源和副本。通过健康接口、模型列表和短生成验证网关转发。天牛独立控制台可以在本机导入 K3s 的 kubeconfig，控制台和模型凭据按目标环境单独配置。

这些数字来自此前 P800 上的历史测试。这次只校验脱敏源码、补丁和归档内容。
