# GLM-OCR 本地环境

## 硬件 & 系统

| 项目 | 值 |
|---|---|
| GPU | RTX 5060 Ti 16GB (Blackwell, sm_120) |
| 驱动 | NVIDIA 581.57 |
| 系统 CUDA Toolkit | 13.2 (`/usr/local/cuda-13.2`，apt 安装) |
| OS | Linux WSL2 |
| 包管理 | miniforge3 (conda 25.7.0 / mamba 2.1.1)，channel: conda-forge |

## Conda 环境: `glm_ocr`

```
conda activate glm_ocr
```

| 包 | 版本 | 安装来源 |
|---|---|---|
| python | 3.12.13 | conda-forge |
| torch | 2.11.0+cu130 | `pip install --index-url https://download.pytorch.org/whl/cu130` |
| torchvision | 0.26.0+cu130 | 同上 |
| transformers | 5.5.3 | pip (glmocr 依赖拉入) |
| accelerate | 1.13.0 | pip (glmocr 依赖拉入) |
| glmocr | 0.1.5 | `pip install "glmocr[selfhosted]"` |
| opencv-python-headless | 4.13.0.92 | pip (glmocr 依赖) |
| sentencepiece | 0.2.1 | pip (glmocr 依赖) |
| pypdfium2 | 5.7.0 | pip (glmocr 依赖) |
| safetensors | 0.7.0 | pip (glmocr 依赖) |

PyTorch cu130 自带 CUDA 13.0 runtime，不依赖 conda 的 CUDA 12.8 或系统的 CUDA 13.2，三个互不干扰。

## 模型文件

| 模型 | 路径 | 大小 |
|---|---|---|
| GLM-OCR GGUF Q8_0 (VLM) | `~/models/gguf/GLM-OCR/GLM-OCR-Q8_0.gguf` | 950 MB |
| GLM-OCR mmproj Q8_0 (视觉投影器) | `~/models/gguf/GLM-OCR/mmproj-GLM-OCR-Q8_0.gguf` | 484 MB |
| PP-DocLayoutV3 (版面检测) | HuggingFace 自动下载到 `~/.cache/huggingface/hub/` | ~几百 MB |

可选升级：HuggingFace 上还有 `GLM-OCR-f16.gguf` (1.79 GB)，无损半精度，替换 Q8_0 即可。

## llama.cpp

| 项目 | 路径 |
|---|---|
| 原版 | `~/github/llama.cpp/build/bin/llama-server` |
| ik fork | `~/github/ik_llama.cpp/build/bin/llama-server` |

编译时用的是系统 CUDA 13.2。

## 配置

glmocr 不需要本地配置文件，通过构造函数参数或环境变量配置。

Python 方式：

```python
from glmocr import GlmOcr

client = GlmOcr(
    mode='selfhosted',
    ocr_api_host='127.0.0.1',
    ocr_api_port=8080,
    layout_device='cpu',
)
```

环境变量等效：

```
GLMOCR_MODE=selfhosted
GLMOCR_OCR_API_HOST=127.0.0.1
GLMOCR_OCR_API_PORT=8080
GLMOCR_LAYOUT_DEVICE=cpu
```

## 启动流程

终端 1 — 启动 VLM 服务：

```bash
~/github/llama.cpp/build/bin/llama-server \
  -m ~/models/gguf/GLM-OCR/GLM-OCR-Q8_0.gguf \
  --mmproj ~/models/gguf/GLM-OCR/mmproj-GLM-OCR-Q8_0.gguf \
  --port 8080 --host 127.0.0.1 \
  -c 12000 -ngl 99 --flash-attn off -np 4
```

终端 2 — 调用 pipeline：

```bash
conda activate glm_ocr
python3 -c "
from glmocr import GlmOcr
client = GlmOcr(mode='selfhosted', ocr_api_host='127.0.0.1', ocr_api_port=8080, layout_device='cpu')
result = client.parse('your_file.pdf')
print(result.markdown_result)
print(result.json_result)
"
```

## Pipeline 架构

```
输入 (PDF/图片)
  ↓
PageLoader (pypdfium2 渲染 PDF 为图片)
  ↓
PP-DocLayoutV3 (transformers/PyTorch, CPU) → 识别 25 种版面区域，裁剪
  ↓
GLM-OCR VLM (llama-server GGUF, GPU) → 逐区域文字/表格/公式识别
  ↓
ResultFormatter → 组装阅读顺序，输出 Markdown + JSON
```

## 与现有环境的隔离

| 环境 | torch 版本 | CUDA | 用途 |
|---|---|---|---|
| `base` | 无 | — | 日常 |
| `dataproc` | 2.7.0+cu128 | 12.8 (conda) | 数据处理 |
| `dots_ocr` | 2.7.0+cu128 | 12.8 (conda) | dots.ocr 项目 |
| `mineru` | 2.8.0 | 12.8 (conda) | MinerU |
| `glm_ocr` | 2.11.0+cu130 | 13.0 (pip 自带) | GLM-OCR |

四个环境完全独立，互不影响。

## 备注

- llama.cpp 只支持 GGUF 格式，不能直接加载 safetensors
- 如需原版 BF16 精度，可改用 vLLM：`pip install vllm && vllm serve zai-org/GLM-OCR --trust-remote-code --dtype bfloat16 --port 8080`
- glmocr 也有云端 API（MaaS 模式），注册 bigmodel.cn 拿 key 即可，¥0.2/百万 token
