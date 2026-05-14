import os
import argparse
import sys
import subprocess

def main():
    parser = argparse.ArgumentParser(description="Run the LTX-2 Text-to-Video Pipeline")
    parser.add_argument("--prompt", type=str, default="A cinematic shot of a futuristic city with flying cars at sunset, 4k resolution, high detail.", help="The text prompt to generate video for")
    parser.add_argument("--output", type=str, default="output_video.mp4", help="Output video filename")
    args = parser.parse_args()

    models_dir = os.path.join(os.getcwd(), "models")
    gemma_dir = os.path.join(models_dir, "gemma-3")
    
    # Required model files
    ltx_model = os.path.join(models_dir, "ltx-2.3-22b-distilled-1.1.safetensors")
    upsampler = os.path.join(models_dir, "ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
    lora = os.path.join(models_dir, "ltx-2.3-22b-distilled-lora-384-1.1.safetensors")

    # Ensure all files exist
    for path in [ltx_model, upsampler, lora, gemma_dir]:
        if not os.path.exists(path):
            print(f"Error: Missing model file or directory: {path}")
            print("Please wait for the download_models.py script to finish downloading all models.")
            return

    # Construct the pipeline command using a list
    cmd_args = [
        sys.executable,
        "-u",
        "-m", "ltx_pipelines.ti2vid_two_stages",
        "--checkpoint-path", ltx_model,
        "--distilled-lora", lora, "0.8",
        "--spatial-upsampler-path", upsampler,
        "--gemma-root", gemma_dir,
        "--prompt", args.prompt,
        "--output-path", args.output
    ]

    print("Running pipeline with the following command:")
    print(" ".join(cmd_args))
    print("\nInitializing pipeline (this may take a few minutes)...")
    
    # Execute the command
    subprocess.run(cmd_args)

if __name__ == "__main__":
    main()
