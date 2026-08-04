import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load API Token
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    print("❌ HF_TOKEN not found!")
    exit()

client = InferenceClient(
    api_key=HF_TOKEN
)

prompt = input("📝 Enter image prompt: ")

print("\n⏳ Generating image... Please wait.\n")

image = client.text_to_image(
    prompt,
    model="black-forest-labs/FLUX.1-dev"
)

os.makedirs("outputs", exist_ok=True)

output_path = "outputs/generated_image.png"

image.save(output_path)

print("✅ Image Generated Successfully!")
print(f"📁 Saved: {output_path}")