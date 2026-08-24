# RealTimeDepthRelight 项目协作约定

## 项目背景

这个项目的目标是做一个实时、好玩的“深度驱动虚拟打光”应用，而不是做完整物理级逆渲染系统。

预期体验：

1. 用户在本机浏览器打开远程服务器上的 Gradio 页面。
2. 浏览器把本机摄像头画面实时传到远程服务器。
3. 服务器对每帧图像估计约 `448x336` 深度图，并检测手部关键点/手势。
4. 用户用手在画面中抓取、拖动一个虚拟光源。
5. 系统基于 RGB、深度和虚拟光源位置生成实时 relighting 预览。

第一阶段只追求“能实时玩起来”：低延迟、稳定交互、效果直观。不要把项目扩展成通用 3D 重建、复杂前端、完整渲染引擎或模型训练项目。

## 关键约束

- 代码、轻量手势模型和配置放在本仓库。
- DINOv2 repo/checkpoints 默认下载到仓库相对目录：`models/depths/dinov2/`
- `models/`、`.pth`、`.safetensors` 等大模型权重不要提交进 git。
- MediaPipe hand landmarker 作为轻量开源资产随仓库分发：
  `rtdr/assets/mediapipe/hand_landmarker.task`
- 默认模型根目录写成可配置项，环境变量名为 `RTDR_MODEL_ROOT`，默认值为：
  `models`
- 摄像头默认来自用户本机浏览器，不假设远程服务器能直接访问本机 `/dev/video*`。
- 优先实现单用户、单摄像头、单虚拟光源。

## 反过度设计原则

做能支撑最终体验的最小闭环。不要提前实现以下内容，除非已经有实测瓶颈或明确需求：

- 不要先做 Electron、React Native、Vision Camera 或独立移动端客户端。
- 不要先做 WebRTC 自定义信令服务。Gradio 摄像头流不满足延迟后再评估。
- 不要做多模型自动 fallback 框架。先确定一个主模型跑通。
- 不要做复杂插件系统、任务队列、数据库、账号系统或多用户状态隔离。
- 不要训练手势模型。第一版用现成手部关键点模型加规则判断抓取/释放。
- 不要做真实光源检测。第一版虚拟光源可手动初始化，再由手势拖动。
- 不要追求物理准确的全局光照。第一版用深度近似法线 + 点光源 diffuse shading。
- 不要把性能优化前置到 TensorRT/ONNX/自定义 CUDA。先用 PyTorch 跑通并测 FPS。

如果需要增加复杂度，先用一次基准测试说明它解决的具体问题，例如 FPS、延迟、抖动或显存。

## 推荐工作方式

按下面顺序推进，每一步都应该能独立演示：

1. 静态图闭环：输入一张 RGB 图，输出深度图、法线图和 relighting 结果。
2. 摄像头闭环：Gradio 从本机浏览器拿帧，服务器返回原图 + 深度/relight 预览。
3. 手势闭环：检测手部关键点，用食指/拇指 pinch 或握拳作为“抓取”，更新光源 2D 坐标。
4. 交互闭环：手势拖动光源，实时改变 relighting。
5. 性能闭环：记录端到端 FPS、模型推理耗时、网络/Gradio 往返耗时，再决定是否换模型或优化。

模块边界保持简单：

- `camera`：只负责接收浏览器上传的帧。
- `depth`：只负责 RGB → depth，输出统一尺寸和 dtype。
- `hand`：只负责手部关键点、手势状态和置信度。
- `light`：只维护虚拟光源状态，如 `x, y, z, intensity, color, grabbed`。
- `render`：只负责根据 RGB、depth、light 生成预览图。
- `app`：只负责 Gradio UI 和模块串联。

## 模型策略

### 深度估计

开源默认模型目录：

- DINOv2 repo/backbone：
  `models/depths/dinov2`
- DINOv2 checkpoints：
  `models/depths/dinov2/checkpoints/`

注意：裸 DINOv2 checkpoint 是视觉特征骨干，不是可直接输出深度图的完整模型。若要走官方 DINOv2 depth 路线，需要匹配的 depth head 和依赖；不要把不匹配的 register backbone 与普通 depth head 混用，除非实测验证。

第一版建议：

- 如果目标是尽快做出实时 demo：优先封装现有 `Depth Anything V2` 模型，必要时再下载 small/base 版本来换取 FPS。
- 如果必须严格使用 DINOv2 官方 depth head：下载与 backbone 匹配的一组 backbone + depth head，并先做静态图验证，不要直接进入实时应用。
- 不建议第一版使用 `DA3-GIANT` 做实时单目摄像头 relighting；它太重，且能力重点不是这个 MVP 的瓶颈。

建议下载或保留的深度模型位置：

- 实时优先：
  `models/depths/depth-anything/Depth-Anything-V2-Small`
- 室内相对稳定优先：
  `models/depths/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small`
- 已有 large 模型可以作为质量参照，但不要默认用于实时主链路。

### 手势/手部关键点

第一版优先用 MediaPipe 手部关键点/手势模型：

- 推荐主模型：
  `rtdr/assets/mediapipe/hand_landmarker.task`
- 如果后续需要内置手势类别，可额外下载：
  `models/gestures/mediapipe-gesture-recognizer/gesture_recognizer.task`

交互逻辑不要依赖复杂分类：

- 用食指指尖作为光源拖动坐标。
- 用拇指指尖与食指指尖距离判断 pinch/grab。
- 用关键点置信度和简单 EMA 平滑减少抖动。
- 坐标全部归一化到图像空间 `[0, 1]`，渲染时再映射到实际分辨率。

## 相机输入策略

当前远程服务器无法直接读取用户本机摄像头。第一版采用：

- Gradio 页面在浏览器端请求摄像头权限。
- 浏览器把帧上传给服务器函数。
- 服务器完成 depth、hand、render。
- 浏览器展示返回图。

只有在实测 Gradio 往返延迟不可接受时，再评估 WebRTC 或独立前端。Vision Camera 暂不作为当前主线，因为它会引入移动端/React Native 前端复杂度，且不直接解决“远程服务器访问本机摄像头”的核心问题。

## Relighting MVP

第一版渲染采用近似、稳定、可交互的方案：

1. 将深度 resize 到 `448x336` 或当前处理分辨率。
2. 用深度梯度估计屏幕空间法线。
3. 虚拟光源位置为 `(x, y, z)`，其中 `x, y` 来自手势，`z` 初始为固定值或来自指尖附近深度加偏移。
4. 使用 `ambient + diffuse` 生成明暗变化。
5. 输出叠加光源 marker 和必要调试信息，例如 FPS、grab 状态、depth latency。

不要在第一版实现：

- 多反弹全局光照
- 材质估计
- 阴影投射
- 人像/物体实例级分割
- 真实灯泡检测和跟踪

这些都可以作为后续增强，但不是当前目标的前置条件。

## 性能目标

先用实测数据驱动优化：

- 处理分辨率先固定在 `448x336`。
- 交互预览目标至少 `10 FPS`；理想目标 `15-30 FPS`。
- 深度模型可以低频运行，例如每 2-3 帧更新一次；手势和渲染应尽量每帧更新。
- GPU 推理使用 `torch.no_grad()` / `torch.inference_mode()`，优先尝试 fp16/bfloat16。
- 只有当 PyTorch 版本稳定后，才考虑 ONNX/TensorRT。

## 开发守则

- 新增代码时保持依赖少、入口清晰、可以从命令行跑静态图测试。
- 所有路径都通过配置集中管理，不在多个文件里散落硬编码路径。
- 对实时链路的改动要能说明对 FPS、延迟或交互稳定性的影响。
- 遇到 DINOv2 模型缺失时，报清楚应该运行 `python scripts/download_models.py`
  或下载到 `models/depths/dinov2/`。
- 优先保留简单可运行版本，再做效果增强。
