"""
Llama 3 8B Local LLM Helper
Provides prompt enhancement and story rewriting using local Llama model
Supports complete local inference and emissions tracking
"""

from typing import List, Optional
import re
import os


class LlamaHelper:
    """
    Llama 3 8B helper for prompt enhancement and story rewriting
    Runs locally on CPU, fully tracked by CodeCarbon
    """
    
    def __init__(
        self,
        model_path: str,
        temperature: float = 0.7,
        max_tokens: int = 150,
        verbose: bool = False
    ):
        """
        Initialize Llama helper
        
        Args:
            model_path: Path to GGUF model file
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum output tokens
            verbose: Print debug info
        """
        from llama_cpp import Llama
        
        self.model_path = model_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.verbose = verbose
        
        if self.verbose:
            print(f"Loading Llama model from: {model_path}")
        
        # Initialize Llama model (runs on CPU)
        self.llm = Llama(
            model_path=model_path,
            n_ctx=1024,  # Context window
            n_threads=8,  # CPU threads (adjust based on available cores)
            n_gpu_layers=15,
            verbose=False
        )
        
        if self.verbose:
            print("Llama model loaded successfully")
    
    def _generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Low-level generation call
        
        Args:
            prompt: User prompt
            system: System instruction
            max_tokens: Override default max_tokens
            
        Returns:
            Generated text
        """
        # Remove any existing special tokens from prompt
        prompt = prompt.replace("<|begin_of_text|>", "").strip()
        
        # Construct full prompt with system instruction (Llama 3 format)
        if system:
            full_prompt = f"""<|start_header_id|>system<|end_header_id|>

{system}<|eot_id|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        else:
            full_prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        
        # Generate
        response = self.llm(
            full_prompt,
            max_tokens=max_tokens or self.max_tokens,
            temperature=self.temperature,
            stop=["<|eot_id|>", "\n\n\n"],  # Stop tokens
            echo=False
        )
        
        # Extract text
        generated_text = response['choices'][0]['text'].strip()
        
        return generated_text
    
    def enhance_prompt(
        self,
        narrative_sentence: str,
        previous_context: str = "",
        style_tokens: Optional[List[str]] = None
    ) -> str:
        """
        Enhance a narrative sentence into a detailed SDXL prompt
        
        Args:
            narrative_sentence: Original scene description
            previous_context: Context from previous scenes
            style_tokens: Optional style tokens to incorporate
            
        Returns:
            Enhanced prompt for SDXL
        """
        
        # System instruction
        system = (
            "You are a visual prompt engineer for Stable Diffusion XL. "
            "Transform narrative into concise image prompts. "
            "STRICT LIMIT: Maximum 50 words total. "
            "Focus on: subject, action, setting, lighting. "
            "NO lists of style keywords. Output ONLY the prompt."
        )
        
        # Build user prompt
        user_prompt = f"Transform this into a visual prompt:\n\n{narrative_sentence}"
        
        if previous_context:
            user_prompt += f"\n\nPrevious context: {previous_context}"
        
        if style_tokens:
            style_str = ", ".join(style_tokens)
            user_prompt += f"\n\nIncorporate these style elements: {style_str}"
        
        try:
            enhanced = self._generate(user_prompt, system, max_tokens=60)
            
            # Clean up response
            enhanced = enhanced.strip()
            
            # Remove common artifacts and preambles
            enhanced = re.sub(r'^(Image prompt:|Visual prompt:|Prompt:|Here is.*?:)\s*', '', enhanced, flags=re.IGNORECASE)
            enhanced = enhanced.strip('"\'')  # Remove quotes
            enhanced = re.sub(r'\n+', ' ', enhanced)  # Remove newlines
            
            # Hard word limit (50 words)
            words = enhanced.split()
            if len(words) > 50:
                enhanced = ' '.join(words[:50])
            
            return enhanced
        
        except Exception as e:
            print(f"Llama prompt enhancement failed: {e}")
            print(" Falling back to original sentence")
            return narrative_sentence
    
    def rewrite_story(
        self,
        full_story_text: str,
        target_scenes: int = 5
    ) -> List[str]:
        """
        Rewrite story into structured scene descriptions
        
        Args:
            full_story_text: Original story text
            target_scenes: Number of scenes to generate
            
        Returns:
            List of scene descriptions
        """
        
        system = (
            f"You are a story adaptation specialist. Rewrite the following story "
            f"into exactly {target_scenes} distinct visual scenes. Each scene should be "
            f"1-2 sentences describing a key moment. Focus on visual elements, actions, "
            f"and settings. Output ONLY the {target_scenes} scenes, numbered, with no extra text."
        )
        
        user_prompt = f"Rewrite this story into {target_scenes} visual scenes:\n\n{full_story_text}"
        
        try:
            response = self._generate(user_prompt, system, max_tokens=600)
            
            # Parse numbered scenes
            scenes = []
            lines = response.strip().split('\n')
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Remove numbering (1., 2., etc.)
                cleaned = re.sub(r'^\d+[\.\)]\s*', '', line)
                cleaned = re.sub(r'^Scene \d+:\s*', '', cleaned, flags=re.IGNORECASE)
                
                if cleaned:
                    scenes.append(cleaned)
            
            # Ensure we have exactly target_scenes
            if len(scenes) < target_scenes:
                print(f"Warning: Only got {len(scenes)} scenes, expected {target_scenes}")
                # Pad with original if needed
                while len(scenes) < target_scenes:
                    scenes.append(scenes[-1] if scenes else "A scene unfolds.")
            elif len(scenes) > target_scenes:
                scenes = scenes[:target_scenes]
            
            return scenes
        
        except Exception as e:
            print(f"Llama story rewriting failed: {e}")
            print(" Falling back to splitting original text")
            
            # Fallback: split by paragraphs
            paragraphs = [p.strip() for p in full_story_text.split('\n\n') if p.strip()]
            
            if len(paragraphs) >= target_scenes:
                return paragraphs[:target_scenes]
            else:
                # Repeat last paragraph to reach target
                while len(paragraphs) < target_scenes:
                    paragraphs.append(paragraphs[-1])
                return paragraphs
    
    def batch_enhance_prompts(
        self,
        prompts: List[str],
        delay_between_calls: float = 0.0
    ) -> List[str]:
        """
        Enhance multiple prompts in batch
        
        Args:
            prompts: List of narrative sentences
            delay_between_calls: Delay between calls (not needed for local)
            
        Returns:
            List of enhanced prompts
        """
        import time
        
        enhanced = []
        for i, prompt in enumerate(prompts):
            result = self.enhance_prompt(prompt)
            enhanced.append(result)
            
            if self.verbose:
                print(f"Enhanced {i+1}/{len(prompts)}")
            
            if delay_between_calls > 0:
                time.sleep(delay_between_calls)
        
        return enhanced
    
    @staticmethod
    def apply_style_tokens_manual(prompt: str, style_tokens: List[str]) -> str:
        """
        Manually append style tokens to prompt
        (Static method for backward compatibility)
        
        Args:
            prompt: Base prompt
            style_tokens: List of style keywords
            
        Returns:
            Prompt with style tokens appended
        """
        if not style_tokens:
            return prompt
        
        style_str = ", ".join(style_tokens)
        return f"{prompt}, {style_str}"


# ============================================
# STANDALONE FUNCTION FOR BACKWARD COMPATIBILITY
# ============================================

def apply_style_tokens_manual(prompt: str, style_tokens: List[str]) -> str:
    """Standalone wrapper for pipeline compatibility"""
    return LlamaHelper.apply_style_tokens_manual(prompt, style_tokens)


if __name__ == "__main__":
    print("This is a module file. Import LlamaHelper to use.")