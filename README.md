# ComfyUI-Morpheus v2.0

**Advanced Google Gemini Image Generation Custom Nodes for ComfyUI**

![Version](https://img.shields.io/badge/version-2.0.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![ComfyUI](https://img.shields.io/badge/ComfyUI-Compatible-orange)

## 🎯 What's New in v2.0

- ✨ **Native Aspect Ratio Support** - No more black canvas hacks! Uses Google's official `ImageGenerationConfig` API
- 🎨 **10 Aspect Ratios** - 1:1, 16:9, 9:16, 3:2, 2:3, 4:3, 3:4, 4:5, 5:4, 21:9
- 🖼️ **Resolution Control** - 1K/2K/4K support for Gemini 3 Pro Image Preview
- 🤖 **4 Gemini Models** - gemini-2.5-flash-image, gemini-3-pro-image-preview, gemini-2.5-pro, gemini-2.5-flash
- 📊 **Detailed Logging** - Execution logs with timestamps, parameters, and performance metrics
- 🔒 **Configurable Safety Filters** - BLOCK_NONE, BLOCK_ONLY_HIGH, BLOCK_MEDIUM_AND_ABOVE, BLOCK_LOW_AND_ABOVE
- 🎲 **Seed Support** - Reproducible image generation with seed parameter
- ♻️ **Robust Retry Logic** - Exponential backoff for rate limits and transient errors

## 📦 Installation

### Method 1: ComfyUI Manager (Recommended)

1. Install [ComfyUI Manager](https://github.com/ltdrdata/ComfyUI-Manager)
2. Search for "Morpheus" in the Manager
3. Click Install

### Method 2: Manual Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/yourusername/ComfyUI-Morpheus.git
cd ComfyUI-Morpheus
pip install -r pyproject.toml
```

### Dependencies

- `google-genai>=0.2.0`
- `torch>=2.0.0`
- `pillow>=10.0.0`
- `numpy>=1.24.0`

## 🔑 API Key Setup

### Option 1: Environment Variable (Recommended)

```bash
export GEMINI_API_KEY="your-api-key-here"
```

### Option 2: Node Input

Enter your API key directly in the `api_key` field of the Morpheus · Gemini node.

### Get Your API Key

Visit [Google AI Studio](https://aistudio.google.com/app/apikey) to create a free Gemini API key.

## 🎮 Nodes

### 1. Morpheus · Batch Images

**Purpose:** Collect and batch multiple images to feed into the Gemini node.

**Inputs:**
- `image` (IMAGE) - Primary image input
- `image1` through `image12` (IMAGE, optional) - Additional image inputs

**Outputs:**
- `IMAGE` - Batched preview of all images
- `ORIGINALS_LIST` (PYOBJECT) - List of original image tensors

**Usage:**
Connect multiple image outputs (from LoadImage, other generators, etc.) to this node, then connect the `ORIGINALS_LIST` output to the Morpheus · Gemini node.

### 2. Morpheus · Gemini (Updated)

**Purpose:** Generate images using Google Gemini API with native aspect ratio and resolution control.

**Required Inputs:**
- `prompt` (STRING) - Text description of the image to generate
- `model` (ENUM) - Choose from:
  - `gemini-2.5-flash-image` - Fast image generation
  - `gemini-3-pro-image-preview` - High-quality with resolution control
  - `gemini-2.5-pro` - Text generation (returns log only)
  - `gemini-2.5-flash` - Fast text generation (returns log only)
- `batch_size` (INT, 1-8) - Number of images to generate
  - **Note:** Gemini models generate **one image per API call** (API limitation)
  - Batch=4 makes **4 sequential requests** with seed offset (seed, seed+1, seed+2, seed+3)
  - This ensures unique images while maintaining reproducibility
  - For true native batch generation, consider using Imagen models (future support)
- `seed` (INT) - Random seed for reproducibility
- `aspect_ratio` (ENUM) - **Native aspect ratio** (1:1, 16:9, 9:16, 3:2, 2:3, 4:3, 3:4, 4:5, 5:4, 21:9)
- `resolution` (ENUM) - Resolution for Gemini 3 Pro (1K, 2K, 4K)

**Optional Inputs:**
- `images` (IMAGE) - Input images for image-to-image generation
- `images_list` (PYOBJECT) - List of images from Batch Images node
- `system_prompt` (STRING) - System-level instructions
- `api_key` (STRING) - Gemini API key (if not set as env variable)
- `safety_filter` (ENUM) - Content safety level
- `top_p` (FLOAT, 0.0-1.0) - Sampling parameter for text models
- `max_tokens` (INT) - Maximum output tokens for text models

**Outputs:**
- `images` (IMAGE) - Generated image(s) as batched tensor
- `images_list` (PYOBJECT) - List of individual image tensors for downstream chaining
- `execution_log` (STRING) - Detailed execution log with:
  - Timestamp for each operation
  - Model and parameters used
  - Seed values
  - Input image details
  - Generation time
  - Success/error messages

## 📖 Usage Examples

### Example 1: Simple Image Generation

```
[LoadImage] → prompt: "A futuristic city at sunset"
              ↓
[Morpheus · Gemini]
  - model: gemini-2.5-flash-image
  - aspect_ratio: 16:9
  - batch_size: 1
  - seed: 42
              ↓
[PreviewImage]
```

### Example 2: Image-to-Image with Batch

```
[LoadImage] → [Morpheus · Batch Images]
[LoadImage] →           ↓
[LoadImage] → images_list → [Morpheus · Gemini]
                              - prompt: "Transform these into watercolor paintings"
                              - model: gemini-2.5-flash-image
                              - aspect_ratio: 3:2
                              - batch_size: 4
                              - control_after_generate: increment
                                    ↓
                            [PreviewImage]
```

### Example 3: High-Quality 4K Generation

```
[Morpheus · Gemini]
  - prompt: "Hyperrealistic portrait of a cyberpunk character"
  - model: gemini-3-pro-image-preview
  - aspect_ratio: 2:3
  - resolution: 4K
  - batch_size: 2
  - safety_filter: BLOCK_MEDIUM_AND_ABOVE
      ↓
[SaveImage]
```

## 🔧 Advanced Features

### Native Aspect Ratio

Unlike v1.x which used a "black canvas hack", v2.0 uses Google's official API:

```python
types.ImageGenerationConfig(
    aspect_ratio="16:9",
    output_image_size="2048x2048",
    number_of_images=1
)
```

This ensures **pixel-perfect** aspect ratios without artifacts or padding.

### Resolution Modes

| Resolution | Dimensions | Model Support |
|-----------|-----------|---------------|
| 1K | 1024×1024 | Gemini 3 Pro only |
| 2K | 2048×2048 | Gemini 3 Pro only |
| 4K | 4096×4096 | Gemini 3 Pro only |

*Note: Resolution is ignored for gemini-2.5-flash-image model*

### Seed Control

The `seed` parameter allows reproducible image generation. ComfyUI automatically handles seed control through the queue system, so you can use the built-in "Queue Prompt" features to generate multiple variations.

### Execution Logging

The `execution_log` output provides detailed logs:

```
============================================================
Batch 1/4 | Seed: 42
============================================================
[2024-01-15 14:23:45.123] [INFO] Starting image generation with model: gemini-2.5-flash-image
[2024-01-15 14:23:45.125] [INFO] Parameters: aspect_ratio=16:9, resolution=2K, seed=42, num_images=1
[2024-01-15 14:23:45.126] [INFO] Using NATIVE aspect ratio: 16:9
[2024-01-15 14:23:45.128] [DEBUG] Sending request to Gemini API...
[2024-01-15 14:23:47.234] [INFO] Generated image 1: torch.Size([1, 1152, 2048, 4])
[2024-01-15 14:23:47.235] [INFO] Generation completed in 2107.00ms - Generated 1 images
```

## 🛡️ Safety Filters

Control content safety with 4 levels:

- **BLOCK_NONE** - No filtering (use with caution)
- **BLOCK_ONLY_HIGH** - Block only high-probability harmful content
- **BLOCK_MEDIUM_AND_ABOVE** - Block medium and high (recommended)
- **BLOCK_LOW_AND_ABOVE** - Strictest filtering

Applied to all harm categories:
- Hate Speech
- Dangerous Content  
- Sexually Explicit
- Harassment

## 🐛 Troubleshooting

### "API key not valid"

Make sure your API key is correctly set as an environment variable or entered in the node.

### "Rate limit exceeded"

The node automatically retries with exponential backoff. If you see this frequently, consider:
- Reducing `batch_size`
- Adding delays between workflows
- Upgrading your API quota

### "No images generated"

Check the `images_list` output for detailed error messages. Common causes:
- Safety filter blocked the content
- Invalid prompt
- Model quota exceeded

### Images have wrong aspect ratio

Ensure you're using:
- `gemini-2.5-flash-image` or `gemini-3-pro-image-preview` (image models)
- Not the text-only models (`gemini-2.5-pro`, `gemini-2.5-flash`)

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Google Gemini team for the amazing API
- ComfyUI community for the excellent platform
- Original ChatGPT implementation that inspired this update

## 📞 Support

- **Issues:** [GitHub Issues](https://github.com/yourusername/ComfyUI-Morpheus/issues)
- **Discussions:** [GitHub Discussions](https://github.com/yourusername/ComfyUI-Morpheus/discussions)

---

**Made with ❤️ for the ComfyUI community**
