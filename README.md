# DeepSeek-R1 WebGPU

基于 **React、Transformers.js 和 WebGPU** 实现的浏览器端 DeepSeek-R1 对话应用。模型直接在用户浏览器中下载、缓存和运行，无需搭建后端推理服务，对话内容也无需发送到业务服务器。

![DeepSeek-R1 WebGPU](./public/banner.png)

## 项目特点

- **浏览器端推理**：使用 WebGPU 调用用户本机 GPU 运行 ONNX 量化模型。
- **主线程无阻塞**：通过 Web Worker 完成模型加载和文本生成，避免推理阻塞页面交互。
- **模型加载反馈**：实时展示 Tokenizer、配置文件和模型权重的下载进度。
- **流式文本生成**：模型生成内容会持续返回页面，并实时显示 Token 数量和生成速度。
- **推理过程展示**：区分模型思考过程与最终答案，支持展开查看推理内容。
- **富文本渲染**：支持 Markdown、代码块和 MathJax 数学公式，并通过 DOMPurify 清理生成的 HTML。
- **对话控制**：支持停止生成、重置会话以及模型加载失败后的重新尝试。

## 技术栈

| 技术 | 作用 |
| --- | --- |
| React + TypeScript | 页面构建、组件拆分和状态管理 |
| Vite | 本地开发与生产构建 |
| Tailwind CSS | 页面布局与样式 |
| Transformers.js | 加载 Tokenizer、ONNX 模型并执行文本生成 |
| ONNX Runtime Web | 在浏览器中执行 ONNX 模型 |
| WebGPU | 使用访问者本机 GPU 加速模型推理 |
| Web Worker | 将模型加载和推理移出 UI 主线程 |
| Marked + DOMPurify | Markdown 转换与 HTML 安全过滤 |
| better-react-mathjax | 数学公式渲染 |

## 使用的模型

项目使用 Hugging Face 上的量化模型：

[onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX](https://huggingface.co/onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX)

```js
AutoModelForCausalLM.from_pretrained(model_id, {
  dtype: "q4f16",
  device: "webgpu",
});
```

模型权重不会存放在本仓库中。第一次点击 **Load model** 时，浏览器会从 Hugging Face 下载约 **1.28GB** 的模型文件；下载成功后，Transformers.js 会优先使用浏览器缓存，后续加载通常会更快。

## 工作流程

```mermaid
flowchart LR
    A[React 页面] -->|load / generate| B[Web Worker]
    B --> C[Transformers.js]
    C --> D[Hugging Face 模型]
    D --> E[浏览器缓存]
    C --> F[ONNX Runtime Web]
    F --> G[WebGPU]
    G -->|流式生成| B
    B -->|progress / update / complete| A
```

1. React 创建 Worker，并检查浏览器是否支持 WebGPU。
2. 用户点击 **Load model**，Worker 通过 Transformers.js 下载 Tokenizer、配置文件和模型权重。
3. 模型下载完成后执行一次预热，提前完成必要的着色器编译。
4. 用户消息通过 `postMessage` 发送给 Worker，并转换为模型所需的 Chat Template。
5. `TextStreamer` 将生成内容持续传回 React，页面同步更新回答、思考过程和生成速度。

## 环境要求

- Node.js **20.19+** 或 **22.12+**
- 支持 WebGPU 的新版 Chrome 或 Edge
- 能够访问 Hugging Face 的稳定网络
- 足够的内存、显存和浏览器存储空间

> WebGPU 在公共网站中需要 HTTPS。`localhost` 可用于本地开发，但部署后不要通过普通的 `http://服务器IP:端口` 对外提供服务。

## 本地运行

克隆项目：

```bash
git clone https://github.com/oliviablake777/deepseek-r1-webgpu.git
cd deepseek-r1-webgpu
```

安装依赖：

```bash
npm ci
```

启动开发服务器：

```bash
npm run dev
```

在浏览器中打开终端显示的地址，通常为：

```text
http://localhost:5173
```

进入页面后点击 **Load model**。第一次使用需要等待模型下载和预热完成，页面显示 `Ready!` 后即可开始对话。

## 可用命令

```bash
# 启动本地开发服务器
npm run dev

# TypeScript 检查并构建生产文件
npm run build

# 检查代码规范
npm run lint

# 本地预览生产构建
npm run preview
```

生产构建结果位于 `dist/`，可以使用 Nginx 或其他静态网站服务进行部署。

## 项目结构

```text
deepseek-r1-webgpu/
├── public/                   # Logo、Banner 等静态资源
├── src/
│   ├── components/
│   │   ├── icons/            # 页面图标组件
│   │   ├── Chat.tsx          # 对话、思考过程及富文本渲染
│   │   ├── Chat.css          # Markdown 内容样式
│   │   └── Progress.tsx      # 模型文件下载进度
│   ├── App.tsx               # 页面状态、Worker 通信和聊天交互
│   ├── worker.js             # 模型加载、WebGPU 推理和流式输出
│   ├── index.css             # Tailwind CSS 入口
│   └── main.tsx              # React 应用入口
├── package.json
├── tsconfig.app.json
└── vite.config.ts
```

## 常见问题

### 页面提示 WebGPU is not supported

请使用支持 WebGPU 的新版 Chrome 或 Edge，并确认设备显卡和驱动支持 WebGPU。线上部署时还需要通过 HTTPS 访问。

### 加载模型时出现 network error

模型权重约 1.28GB，网络中断或无法稳定访问 Hugging Face 都可能导致下载失败。保持页面和网络连接稳定，然后重新点击 **Load model**。项目会清除失败的加载 Promise，允许再次尝试。

### 为什么没有把模型提交到 GitHub

模型权重体积较大，并且已经托管在 Hugging Face。本仓库只保存应用源码；每位用户首次使用时由自己的浏览器下载和缓存模型。

### 是否需要安装 Python、PyTorch 或 CUDA

不需要。模型通过 Transformers.js、ONNX Runtime Web 和 WebGPU 在浏览器中执行。本地开发只需要安装 Node.js 和 npm 依赖。

## 参考资料

- [Transformers.js](https://huggingface.co/docs/transformers.js)
- [Transformers.js WebGPU 指南](https://huggingface.co/docs/transformers.js/main/guides/webgpu)
- [DeepSeek-R1-Distill-Qwen-1.5B-ONNX](https://huggingface.co/onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX)
- [Hugging Face Transformers.js Examples](https://github.com/huggingface/transformers.js-examples/tree/main/deepseek-r1-webgpu)

## 致谢

感谢 Hugging Face Transformers.js、ONNX Runtime Web、DeepSeek 和 Qwen 社区提供的模型与开源工具。
