import os
from huggingface_hub import hf_hub_download, snapshot_download

def main():
    models_dir = os.path.join(os.getcwd(), "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Distilled model checkpoint
    print("Downloading LTX-2.3 22B Distilled model...")
    hf_hub_download(
        repo_id="Lightricks/LTX-2.3",
        filename="ltx-2.3-22b-distilled-1.1.safetensors",
        local_dir=models_dir,
    )
    print("-> Downloaded LTX-2.3 Distilled model")
    
    # 2. Spatial upscaler
    print("\nDownloading Spatial Upscaler...")
    hf_hub_download(
        repo_id="Lightricks/LTX-2.3",
        filename="ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
        local_dir=models_dir,
    )
    print("-> Downloaded Spatial Upscaler")
    
    # 3. Distilled LoRA
    print("\nDownloading Distilled LoRA...")
    hf_hub_download(
        repo_id="Lightricks/LTX-2.3",
        filename="ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
        local_dir=models_dir,
    )
    print("-> Downloaded Distilled LoRA")
    
    # 4. Gemma text encoder
    print("\nDownloading Gemma Text Encoder (this will take a while)...")
    gemma_dir = os.path.join(models_dir, "gemma-3")
    snapshot_download(
        repo_id="google/gemma-3-12b-it-qat-q4_0-unquantized",
        local_dir=gemma_dir,
    )
    print("-> Downloaded Gemma 3")
    
    print("\nAll models have been downloaded successfully to the 'models' directory!")

if __name__ == "__main__":
    main()
