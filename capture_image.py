from diffusers import StableDiffusionPipeline
import torch

# Load once (not every time)
model_id = "stabilityai/sd-turbo"  # Faster model
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

def generate_3d_emotion_image(emotion, image_path=None, output_path="3d_emotion.png"):
    prompt = f"3D cartoon style portrait of a person looking {emotion}"
    image = pipe(prompt).images[0]
    image.save(output_path)
    return output_path
