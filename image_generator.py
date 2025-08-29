import torch
from diffusers import StableDiffusionImg2ImgPipeline
import PIL.Image
import numpy as np
from threading import Thread
import os

# Check for GPU and set the device accordingly
device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    print(f"Using device: {device}")
    # Using a faster, smaller model that is optimized for speed
    model_id = "runwayml/stable-diffusion-v1-5"
    
    if device == "cuda":
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16
        )
    else:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id)
        
    pipe = pipe.to(device)
except Exception as e:
    print(f"❌ Failed to load the Stable Diffusion pipeline: {e}")
    pipe = None

def generate_3d_emotion_image(emotion: str, image_np: np.ndarray) -> str:
    """
    Generate an animated 3D-style face image.
    
    Args:
        emotion: The detected emotion as a string.
        image_np: The input image as a NumPy array.
    
    Returns:
        str: The filename of the generated image or None on failure.
    """
    if not pipe:
        return None

    try:
        # Convert NumPy array to PIL Image and resize to a smaller size for a very fast execution
        # A smaller image size (256x256) is a great way to balance speed and decent quality on a CPU
        init_image = PIL.Image.fromarray(image_np).convert("RGB")
        init_image = init_image.resize((256, 256)) 
        
        # Adjusting the prompt and negative prompt for a cleaner, stylized result
        prompt = f"cartoon vector art, professional style, {emotion} expression, clean lines, simple"
        negative_prompt = "blurry, ugly, deformed, realistic, photo, text, watermark, nudity, bad anatomy, bad quality"

        # Drastically reduce the number of inference steps for a much faster execution
        generated_images = []
        image = pipe(
            prompt=prompt,
            image=init_image,
            strength=0.75,
            guidance_scale=8.0,
            negative_prompt=negative_prompt,
            num_inference_steps=20
        ).images[0]
        generated_images.append(image)

        # Check if the generated image is completely black (a sign of the NSFW filter)
        if np.array(image.convert("L")).mean() < 5:
            print("❗ Warning: Generated image is black. This is likely due to the NSFW filter.")
            return None

        # Save images to a temporary directory
        output_dir = "generated_frames"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Clear previous frames to avoid mixing animations
        for f in os.listdir(output_dir):
            os.remove(os.path.join(output_dir, f))
            
        for i, img in enumerate(generated_images):
            img.save(os.path.join(output_dir, f"frame_{i:02d}.png"))
        
        filename = f"3d_animation_{emotion}"
        return filename

    except Exception as e:
        print(f"❌ Image generation error: {e}")
        return None
