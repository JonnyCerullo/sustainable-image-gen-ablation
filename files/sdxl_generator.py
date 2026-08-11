"""
SDXL Image Generation Module
Handles both Text-to-Image (T2I) and Image-to-Image (I2I) generation
"""

import torch
from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
from diffusers import DPMSolverMultistepScheduler
from PIL import Image
from typing import Optional
import time

class SDXLGenerator:
    """
    Wrapper for SDXL generation with both T2I and I2I modes
    Optimized for Google Colab T4 GPU (15GB VRAM)
    """
    
    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        device: str = "cuda",
        dtype: str = "fp16",
        enable_optimizations: bool = True
    ):
        """
        Initialize SDXL pipelines
        
        Args:
            model_id: HuggingFace model ID
            device: Device to use ('cuda' or 'cpu')
            dtype: Data type ('fp16' or 'fp32')
            enable_optimizations: Enable memory optimizations (xformers, VAE slicing)
        """
        self.device = device
        self.dtype = torch.float16 if dtype == "fp16" else torch.float32
        
        print("Loading SDXL pipelines")
        
        start_time = time.time()
        
        # Load T2I pipeline
        print("Loading Text-to-Image pipeline")
        self.t2i_pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            use_safetensors=True,
            variant=dtype
        )
        self.t2i_pipe = self.t2i_pipe.to(device)
        
        # Apply optimizations
        if enable_optimizations:
            print("Applying memory optimizations")
            self.t2i_pipe.enable_xformers_memory_efficient_attention()
            self.t2i_pipe.enable_vae_slicing()
        
        # Use faster scheduler
        self.t2i_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.t2i_pipe.scheduler.config
        )
        
        # Load I2I pipeline (shares weights with T2I)
        print("Loading Image-to-Image pipeline")
        self.i2i_pipe = StableDiffusionXLImg2ImgPipeline(
            vae=self.t2i_pipe.vae,
            text_encoder=self.t2i_pipe.text_encoder,
            text_encoder_2=self.t2i_pipe.text_encoder_2,
            tokenizer=self.t2i_pipe.tokenizer,
            tokenizer_2=self.t2i_pipe.tokenizer_2,
            unet=self.t2i_pipe.unet,
            scheduler=self.t2i_pipe.scheduler,
        )
        self.i2i_pipe = self.i2i_pipe.to(device)
        
        load_time = time.time() - start_time
        vram_used = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
        
        print(f"Pipelines loaded in {load_time:.1f}s")
        print(f"VRAM used: {vram_used:.2f} GB\n")
    
    def generate_t2i(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        height: int = 1024,
        width: int = 1024,
        seed: Optional[int] = None
    ) -> Image.Image:
        """
        Generate image from text prompt (Text-to-Image)
        
        Args:
            prompt: Text description of desired image
            negative_prompt: What to avoid in the image
            num_inference_steps: Number of denoising steps (higher = better quality)
            guidance_scale: How closely to follow prompt (7-8 is good)
            height: Image height (must be multiple of 8)
            width: Image width (must be multiple of 8)
            seed: Random seed for reproducibility (None = random)
            
        Returns:
            Generated PIL Image (PIL = Python Image Library)
        """
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        with torch.inference_mode():
            result = self.t2i_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                generator=generator
            )
        
        return result.images[0]
    

    def generate_i2i(
        self,
        prompt: str,
        init_image: Image.Image,
        negative_prompt: str = "",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        strength: float = 0.75,
        seed: Optional[int] = None
    ) -> Image.Image:
        """
        Generate image from text + reference image (Image-to-Image)
        
        Args:
            prompt: Text description of desired modifications
            init_image: Reference image (PIL Image)
            negative_prompt: What to avoid
            num_inference_steps: Denoising steps
            guidance_scale: Prompt adherence
            strength: How much to change from init_image (0.0=no change, 1.0=full change)
                     0.75 is good for maintaining consistency while allowing changes
            seed: Random seed
            
        Returns:
            Generated PIL Image (PIL = Python Image Library)
        """
        # Ensure init_image is RGB
        if init_image.mode != "RGB":
            init_image = init_image.convert("RGB")
        
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        with torch.inference_mode():
            result = self.i2i_pipe(
                prompt=prompt,
                image=init_image,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=strength,
                generator=generator
            )
        
        return result.images[0]
    
    
    def generate(
        self,
        prompt: str,
        mode: str = "t2i",
        init_image: Optional[Image.Image] = None,
        **kwargs
    ) -> Image.Image:
        """
        Unified generation interface (automatically routes to T2I or I2I)
        
        Args:
            prompt: Text prompt
            mode: "t2i" or "i2i"
            init_image: Reference image (required if mode="i2i")
            **kwargs: Additional arguments passed to generation function
            
        Returns:
            Generated PIL Image
        """
        if mode == "t2i":
            return self.generate_t2i(prompt=prompt, **kwargs)
        elif mode == "i2i":
            if init_image is None:
                raise ValueError("init_image required for i2i mode")
            return self.generate_i2i(prompt=prompt, init_image=init_image, **kwargs)
        else:
            raise ValueError(f"Invalid mode: {mode}. Must be 't2i' or 'i2i'")
    

    def clear_memory(self):
        """Clear GPU memory cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("GPU memory cache cleared")
    

    def get_vram_usage(self) -> dict:
        """Get current VRAM usage statistics"""
        if not torch.cuda.is_available():
            return {"allocated": 0, "reserved": 0, "max_allocated": 0}
        
        return {
            "allocated": torch.cuda.memory_allocated() / 1e9,  # GB
            "reserved": torch.cuda.memory_reserved() / 1e9,
            "max_allocated": torch.cuda.max_memory_allocated() / 1e9
        }


# ============================================
# TESTING
# ============================================

if __name__ == "__main__":
    print("Testing SDXL Generator")
    
    # Check GPU
    if not torch.cuda.is_available():
        print("No GPU detected. This module requires CUDA.")
        exit(1)
    
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Initialize generator
    generator = SDXLGenerator()
    
    # Test T2I
    print("\nTest 1: Text-to-Image")
    test_prompt = "A wise wizard in a mystical forest, cinematic lighting, detailed"
    img_t2i = generator.generate_t2i(
        prompt=test_prompt,
        num_inference_steps=20,  # Faster for testing
        height=512,  # Smaller for testing
        width=512
    )
    img_t2i.save("test_t2i.png")
    print("T2I test image saved: test_t2i.png")
    
    # Test I2I
    print("\nTest 2: Image-to-Image")
    test_i2i_prompt = "Same wizard but now holding a glowing staff, magical atmosphere"
    img_i2i = generator.generate_i2i(
        prompt=test_i2i_prompt,
        init_image=img_t2i,
        strength=0.7,
        num_inference_steps=20
    )
    img_i2i.save("test_i2i.png")
    print("I2I test image saved: test_i2i.png")
    
    # VRAM stats
    vram = generator.get_vram_usage()
    print(f"\nVRAM Usage:")
    print(f" Allocated: {vram['allocated']:.2f} GB")
    print(f" Peak: {vram['max_allocated']:.2f} GB")
