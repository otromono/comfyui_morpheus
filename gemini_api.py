import os
import time
import asyncio
from typing import Optional, List, Union, Dict, Any, Callable, Tuple
from datetime import datetime
from google import genai
from google.genai import types
import torch
import numpy as np
from PIL import Image
from io import BytesIO

# Constants
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 1.0
RETRYABLE_ERRORS = ['rate limit', 'timeout', '429', '503', '500', 'connection']
CRITICAL_ERRORS = ["API_KEY_INVALID", "API key not valid", "UNAUTHENTICATED"]
QUOTA_ERRORS = ["RESOURCE_EXHAUSTED", "quota"]

# Supported models and their capabilities
MODELS_CONFIG = {
    "gemini-2.5-flash-image": {"supports_resolution": False, "supports_aspect_ratio": True},
    "gemini-3-pro-image-preview": {"supports_resolution": True, "supports_aspect_ratio": True},
    "gemini-2.5-pro": {"supports_resolution": False, "supports_aspect_ratio": False},
    "gemini-2.5-flash": {"supports_resolution": False, "supports_aspect_ratio": False},
}

# Safety filter mapping from UI strings to SDK enums
SAFETY_FILTER_MAP = {
    "BLOCK_NONE": types.HarmBlockThreshold.BLOCK_NONE,
    "BLOCK_ONLY_HIGH": types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
    "BLOCK_MEDIUM_AND_ABOVE": types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    "BLOCK_LOW_AND_ABOVE": types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
}


class GeminiAPIClient:
    """Client for interacting with Google Gemini API with native aspect ratio and resolution support."""
    
    def __init__(
        self, 
        api_key: Optional[str] = None, 
        max_retries: int = DEFAULT_MAX_RETRIES, 
        retry_delay: float = DEFAULT_RETRY_DELAY,
        enable_logging: bool = True,
        log_level: str = "detailed"
    ):
        """Initialize Gemini client with API key and logging configuration."""
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not provided and GEMINI_API_KEY env variable not set")
        
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.enable_logging = enable_logging
        self.log_level = log_level  # basic, detailed, debug
        self.execution_log = []
        
        try:
            self.client = genai.Client(api_key=self.api_key)
            self._log("INFO", "Gemini client initialized successfully")
        except Exception as e:
            raise ValueError(f"Failed to initialize Gemini client: {str(e)}")
    
    def _log(self, level: str, message: str):
        """Internal logging with timestamp."""
        if not self.enable_logging:
            return
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_entry = f"[{timestamp}] [{level}] {message}"
        
        if self.log_level == "debug":
            print(log_entry)
        
        self.execution_log.append(log_entry)
    
    def get_execution_log(self) -> str:
        """Get formatted execution log."""
        return "\n".join(self.execution_log)
    
    def clear_log(self):
        """Clear execution log."""
        self.execution_log = []
    
    def _retry_on_failure(self, func, *args, **kwargs):
        """Retry a function call on failure with exponential backoff."""
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_error = e
                error_str = str(e).lower()
                
                # Check if it's a retryable error
                if any(x in error_str for x in RETRYABLE_ERRORS):
                    if attempt < self.max_retries - 1:
                        wait_time = self.retry_delay * (2 ** attempt)
                        self._log("WARN", f"API request failed (attempt {attempt + 1}/{self.max_retries}). Retrying in {wait_time}s... Error: {str(e)[:100]}")
                        time.sleep(wait_time)
                        continue
                
                # For non-retryable errors or final attempt
                self._log("ERROR", f"API request failed: {str(e)}")
                raise e
        
        if last_error:
            raise last_error
    
    def tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        """Convert a torch tensor to PIL Image."""
        if tensor.dim() == 4:
            tensor = tensor.squeeze(0)
        
        if tensor.dim() == 3:
            if tensor.shape[0] in [1, 3, 4]:
                tensor = tensor.permute(1, 2, 0)
        
        np_image = (tensor.cpu().numpy() * 255).astype(np.uint8)
        
        if np_image.shape[-1] == 1:
            np_image = np_image.squeeze(-1)
            return Image.fromarray(np_image, mode='L')
        elif np_image.shape[-1] == 3:
            return Image.fromarray(np_image, mode='RGB')
        elif np_image.shape[-1] == 4:
            return Image.fromarray(np_image[:, :, :3], mode='RGB')
        else:
            raise ValueError(f"Unsupported image shape: {np_image.shape}")
    
    def bytes_to_tensor(self, image_bytes: bytes) -> torch.Tensor:
        """Convert image bytes to torch tensor in BHWC format (ComfyUI standard)."""
        image = Image.open(BytesIO(image_bytes))
        
        # Convert to RGBA for ComfyUI compatibility (4 channels)
        if image.mode != 'RGBA':
            if image.mode == 'RGB':
                # Add alpha channel
                image = image.convert('RGBA')
            else:
                image = image.convert('RGBA')
        
        np_array = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np_array)
        
        # Ensure BHWC format (Batch, Height, Width, Channels=4)
        if tensor.dim() == 3:  # HWC -> BHWC
            tensor = tensor.unsqueeze(0)
        
        return tensor
    
    def generate_image(
        self,
        prompt: str,
        model: str = "gemini-2.5-flash-image",
        images: Optional[List[torch.Tensor]] = None,
        seed: Optional[int] = None,
        system_prompt: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        resolution: Optional[str] = None,
        safety_filter: str = "BLOCK_NONE",
        number_of_images: int = 1
    ) -> Tuple[List[torch.Tensor], str]:
        """
        Generate images using Gemini API with native aspect ratio and resolution support.
        
        Args:
            prompt: Text prompt for image generation
            model: Model to use (gemini-2.5-flash-image or gemini-3-pro-image-preview)
            images: Optional list of input images for image-to-image generation
            seed: Random seed for reproducibility
            system_prompt: Optional system prompt to guide generation
            aspect_ratio: Native aspect ratio (e.g., "1:1", "16:9", "9:16", "3:2", "2:3", "4:5", "5:4", "21:9")
            resolution: Resolution for Gemini 3 Pro (1K, 2K, 4K)
            safety_filter: Safety filter setting (BLOCK_NONE, BLOCK_LOW_AND_ABOVE, etc.)
            number_of_images: Number of images to generate (1-8)
        
        Returns:
            Tuple of (list of generated image tensors, execution log text)
        """
        start_time = time.time()
        self.clear_log()
        
        self._log("INFO", f"Starting image generation with model: {model}")
        self._log("INFO", f"Parameters: aspect_ratio={aspect_ratio}, resolution={resolution}, seed={seed}")
        
        # Validate model capabilities
        model_config = MODELS_CONFIG.get(model, {})
        
        # Prepare message contents
        contents = []
        
        # Combine system prompt and main prompt
        full_prompt = ""
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
            self._log("DEBUG", f"Using system prompt: {system_prompt[:100]}...")
        else:
            full_prompt = prompt
        
        contents.append(full_prompt)
        self._log("DEBUG", f"Prompt: {prompt[:100]}...")
        
        # Add input images if provided
        if images:
            self._log("INFO", f"Adding {len(images)} input images to request")
            for idx, img_tensor in enumerate(images):
                pil_image = self.tensor_to_pil(img_tensor)
                contents.append(pil_image)
                self._log("DEBUG", f"Input image {idx+1}: {pil_image.size}")
        
        # Build ImageConfig for aspect ratio and resolution
        image_config_params = {}
        
        if aspect_ratio and model_config.get("supports_aspect_ratio"):
            image_config_params["aspect_ratio"] = aspect_ratio
            self._log("INFO", f"Using NATIVE aspect ratio: {aspect_ratio}")
        
        if resolution and model_config.get("supports_resolution"):
            # Map resolution to image_size parameter
            image_config_params["image_size"] = resolution
            self._log("INFO", f"Using resolution: {resolution}")
        
        # Build GenerateContentConfig
        config_params = {
            "response_modalities": ["IMAGE"],  # Request image output
        }
        
        # Add ImageConfig if we have image parameters
        if image_config_params:
            config_params["image_config"] = types.ImageConfig(**image_config_params)
        
        # Add seed if provided
        if seed is not None:
            config_params["seed"] = seed
            self._log("DEBUG", f"Using seed: {seed}")
        
        # Add safety settings with proper enum mapping
        if safety_filter:
            threshold_enum = SAFETY_FILTER_MAP.get(safety_filter, types.HarmBlockThreshold.BLOCK_NONE)
            
            config_params["safety_settings"] = [
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    threshold=threshold_enum
                ),
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                    threshold=threshold_enum
                ),
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                    threshold=threshold_enum
                ),
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                    threshold=threshold_enum
                ),
            ]
            self._log("DEBUG", f"Safety filter: {safety_filter}")
        
        # Create GenerateContentConfig
        generation_config = types.GenerateContentConfig(**config_params)
        
        output_images = []
        
        # Gemini models generate ONE image per call
        # To generate multiple images, we need to loop with seed offsets
        num_to_generate = max(1, min(number_of_images, 8))
        self._log("INFO", f"Generating {num_to_generate} images (one per API call with seed offset)")
        
        for i in range(num_to_generate):
            try:
                # Use deterministic seed offset for each image
                # This ensures different images while maintaining reproducibility
                if seed is not None:
                    current_seed = (seed + i) & 0x7fffffff
                    config_params["seed"] = current_seed
                    generation_config = types.GenerateContentConfig(**config_params)
                    self._log("DEBUG", f"Using seed offset: {current_seed} (base={seed}, offset={i})")
                
                # Generate content with retry logic
                self._log("DEBUG", f"Sending request {i+1}/{num_to_generate} to Gemini API...")
                response = self._retry_on_failure(
                    self.client.models.generate_content,
                    model=model,
                    contents=contents,
                    config=generation_config
                )
                
                # Process response.parts (new API structure)
                if hasattr(response, 'parts') and response.parts:
                    for part in response.parts:
                        # Handle image parts
                        if hasattr(part, 'inline_data') and part.inline_data:
                            try:
                                # Extract base64 image data
                                if hasattr(part.inline_data, 'data'):
                                    image_data = part.inline_data.data
                                else:
                                    image_data = part.inline_data.get('data', '')
                                
                                if image_data:
                                    # Decode base64 to bytes
                                    if isinstance(image_data, str):
                                        import base64
                                        image_bytes = base64.b64decode(image_data)
                                        self._log("DEBUG", f"Decoded base64 image data for image {i+1}")
                                    else:
                                        image_bytes = image_data
                                    
                                    tensor = self.bytes_to_tensor(image_bytes)
                                    output_images.append(tensor)
                                    self._log("INFO", f"Generated image {len(output_images)}: {tensor.shape}")
                            except Exception as e:
                                self._log("ERROR", f"Error processing image {i+1} from response: {e}")
                                import traceback
                                traceback.print_exc()
            except Exception as e:
                self._log("ERROR", f"Error generating image {i+1}: {e}")
                import traceback
                traceback.print_exc()
        
        execution_time = (time.time() - start_time) * 1000
        
        # Return dummy tensor if no images generated
        if not output_images:
            self._log("WARN", "No images generated, returning dummy tensor")
            dummy_tensor = torch.zeros((1, 64, 64, 4))
            output_images = [dummy_tensor]
        
        self._log("INFO", f"Generation completed in {execution_time:.2f}ms - Generated {len(output_images)} images")
        
        return output_images, self.get_execution_log()
    
    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: str = "gemini-2.5-pro",
        images: Optional[List[torch.Tensor]] = None,
        seed: Optional[int] = None,
        top_p: float = 0.95,
        max_output_tokens: int = 8192
    ) -> str:
        """Generate text using Gemini API (for non-image models)."""
        start_time = time.time()
        self.clear_log()
        
        self._log("INFO", f"Starting text generation with model: {model}")
        
        contents = []
        
        # Combine system prompt and main prompt
        full_prompt = ""
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        else:
            full_prompt = prompt
        
        contents.append(full_prompt)
        
        # Add images if provided
        if images:
            self._log("INFO", f"Adding {len(images)} images to text generation request")
            for img_tensor in images:
                pil_image = self.tensor_to_pil(img_tensor)
                contents.append(pil_image)
        
        # Configure generation
        config = types.GenerateContentConfig(
            top_p=top_p,
            max_output_tokens=max_output_tokens,
        )
        
        if seed is not None:
            config.seed = seed
        
        # Generate content with retry logic
        response = self._retry_on_failure(
            self.client.models.generate_content,
            model=model,
            contents=contents,
            config=config
        )
        
        execution_time = (time.time() - start_time) * 1000
        self._log("INFO", f"Text generation completed in {execution_time:.2f}ms")
        
        return response.text if response.text else ""
