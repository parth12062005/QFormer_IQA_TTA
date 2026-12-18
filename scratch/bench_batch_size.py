"""
Batch size benchmark for Qwen3-VL-8B on V100 32GB.
Tests batch sizes 32→80 in steps of 8, measures:
  - VRAM used (MiB)
  - Time per batch (s)
  - Time per image (s)
  - Throughput (img/s)
"""
import os, time, torch, gc
import pandas as pd
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

MODEL_ID  = "Qwen/Qwen3-VL-8B-Instruct"
CSV_PATH  = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
IMG_ROOT  = "/home/ovais/EvalMi-50K/AIGI2025"
PROMPT    = ("Technical Quality: assess sharpness and noise.\n"
             "Aesthetics: assess composition and color.\n"
             "Naturalness: assess realism.\n"
             "Generated Defects: list visible AI artifacts.")

# --- load model once ---
print("Loading model (FP16)...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="cuda:0")
model.eval()
processor = AutoProcessor.from_pretrained(
    MODEL_ID, min_pixels=256*28*28, max_pixels=512*28*28, padding_side="left")

# grab 80 real images from the CSV so all batch sizes can reuse them
df = pd.read_csv(CSV_PATH)
sample_imgs = []
for _, row in df.iterrows():
    p = os.path.join(IMG_ROOT, str(row["image_name"]))
    if os.path.exists(p):
        sample_imgs.append(p)
    if len(sample_imgs) == 80:
        break

print(f"Loaded {len(sample_imgs)} sample images for benchmark\n")

results = []
for bs in [32, 40, 48, 56, 64, 72, 80]:
    torch.cuda.empty_cache(); gc.collect()
    imgs = sample_imgs[:bs]
    msgs = [[{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text",  "text": PROMPT}]}]
            for img in imgs]

    try:
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(msgs)
        inputs = processor(text=text, images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to("cuda")

        # warm-up
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        torch.cuda.synchronize()

        # timed run
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        torch.cuda.synchronize()
        elapsed = time.time() - t0

        vram_mib = torch.cuda.max_memory_allocated() / 1024**2
        spi       = elapsed / bs          # seconds per image
        throughput= bs / elapsed          # images per second

        print(f"BS={bs:3d} | {elapsed:6.1f}s total | {spi:.2f}s/img | "
              f"{throughput:.2f} img/s | VRAM peak {vram_mib:.0f} MiB")
        results.append(dict(batch_size=bs, total_s=round(elapsed,1),
                            s_per_img=round(spi,2), img_per_s=round(throughput,2),
                            vram_mib=round(vram_mib)))
        del out, inputs, image_inputs, video_inputs, text
        torch.cuda.empty_cache()

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"BS={bs:3d} | OOM — stopping search")
            torch.cuda.empty_cache()
            break
        else:
            raise

print("\n=== SUMMARY ===")
df_res = pd.DataFrame(results)
print(df_res.to_string(index=False))
best = df_res.sort_values("img_per_s", ascending=False).iloc[0]
print(f"\n★  Best batch size: {int(best.batch_size)}  "
      f"({best.img_per_s} img/s, {best.s_per_img}s/img, {best.vram_mib} MiB)")
