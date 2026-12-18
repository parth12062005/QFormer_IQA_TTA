import os, json, re, torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
import argparse

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Setup datasets
CSV_PATH = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"
OUT_BASE = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc"

os.makedirs(OUT_BASE, exist_ok=True)

UNIFIED_PROMPT = (
    'This AI-generated image was created with the prompt: "{gen_prompt}"\n\n'
    "You are an expert image quality assessor. You MUST follow this exact output format:\n\n"
    "STEP 1 - DETAILED INSPECTION:\n"
    "Describe exactly what you see in the image. Look at every region carefully. Note specific details about:\n"
    "- Sharpness, blur, noise, rendering artifacts in specific areas\n"
    "- Color palette, composition, lighting quality\n"
    "- Any signs of AI generation: plastic skin, unnatural lighting, floating objects, warped geometry\n"
    "- Specific defects: count fingers, check face symmetry, read any text, check object geometry\n\n"
    "STEP 2 - RECHECK:\n"
    "Go back and look at the image again. Did you miss anything? Are there subtle issues you overlooked?\n"
    "Be critical and honest. Do NOT say everything is perfect unless it truly is.\n\n"
    "STEP 3 - FINAL ANSWERS:\n"
    "Based on your analysis above, write exactly four lines:\n"
    "Technical Quality: <one specific sentence>\n"
    "Aesthetics: <one specific sentence>\n"
    "Naturalness: <one specific sentence>\n"
    "Generated Defects: <one specific sentence>\n\n"
    "Each sentence MUST reference specific visual evidence you observed. Do NOT be generic."
)

def parse_categories(raw_text):
    step1_match = re.search(r"STEP 1.*?(?=STEP 2|Technical Quality:)", raw_text, re.DOTALL | re.IGNORECASE)
    step2_match = re.search(r"STEP 2.*?(?=STEP 3|Technical Quality:)", raw_text, re.DOTALL | re.IGNORECASE)
    thinking = ""
    if step1_match: thinking += step1_match.group(0).strip()
    if step2_match: thinking += "\n\n" + step2_match.group(0).strip()
    
    categories = {}
    for cat in ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]:
        pattern = rf"{cat}:\s*(.+?)(?:\n|$)"
        match = re.search(pattern, raw_text)
        categories[cat] = match.group(1).strip() if match else ""
    return thinking, categories

def generate_qwen3(model_id, pending_df, out_csv):
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    
    print(f"Loading {model_id}...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=256*28*28, max_pixels=512*28*28, padding_side="left")
    
    batch_size = 32
    for i in tqdm(range(0, len(pending_df), batch_size), desc=f"{model_id}"):
        batch_df = pending_df.iloc[i:i+batch_size]
        batch_msgs, valid_rows = [], []
        
        for _, row in batch_df.iterrows():
            img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
            if not os.path.exists(img_path): continue
            prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
            p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
            batch_msgs.append([{"role": "user", "content": [
                {"type": "image", "image": img_path},
                {"type": "text", "text": p}
            ]}])
            valid_rows.append(row)
            
        if not batch_msgs: continue
        text = processor.apply_chat_template(batch_msgs, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(batch_msgs)
        inputs = processor(text=text, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            
        all_results = []
        for b_idx, row in enumerate(valid_rows):
            input_len = inputs.input_ids[b_idx].shape[0]
            raw = processor.decode(out[b_idx][input_len:], skip_special_tokens=True).strip()
            thinking, cats = parse_categories(raw)
            all_results.append({
                "image_name": row["image_name"],
                "thinking": thinking,
                "Technical Quality": cats.get("Technical Quality", ""),
                "Aesthetics": cats.get("Aesthetics", ""),
                "Naturalness": cats.get("Naturalness", ""),
                "Generated Defects": cats.get("Generated Defects", ""),
                "raw": raw,
            })
            
        pd.DataFrame(all_results).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
        del inputs, out, image_inputs, video_inputs, text
        torch.cuda.empty_cache()

def generate_llama3_2(model_id, pending_df, out_csv):
    from transformers import MllamaForConditionalGeneration, AutoProcessor
    
    print(f"Loading {model_id}...")
    model = MllamaForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
    processor = AutoProcessor.from_pretrained(model_id)
    
    batch_size = 32
    for i in tqdm(range(0, len(pending_df), batch_size), desc=f"{model_id}"):
        batch_df = pending_df.iloc[i:i+batch_size]
        for _, row in batch_df.iterrows():
            img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
            if not os.path.exists(img_path): continue
            
            image = Image.open(img_path).convert("RGB")
            prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
            p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
            
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(images=image, text=text, return_tensors="pt").to("cuda")
            
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
                
            raw = processor.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            thinking, cats = parse_categories(raw)
            
            res_df = pd.DataFrame([{
                "image_name": row["image_name"],
                "thinking": thinking,
                "Technical Quality": cats.get("Technical Quality", ""),
                "Aesthetics": cats.get("Aesthetics", ""),
                "Naturalness": cats.get("Naturalness", ""),
                "Generated Defects": cats.get("Generated Defects", ""),
                "raw": raw,
            }])
            res_df.to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
            
def generate_pixtral(model_id, pending_df, out_csv):
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    print(f"Loading {model_id}...")
    model = LlavaForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
    processor = AutoProcessor.from_pretrained(model_id)
    
    batch_size = 32
    for i in tqdm(range(0, len(pending_df), batch_size), desc=f"{model_id}"):
        batch_df = pending_df.iloc[i:i+batch_size]
        for _, row in batch_df.iterrows():
            img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
            if not os.path.exists(img_path): continue
            
            image = Image.open(img_path).convert("RGB")
            prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
            p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
            
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(images=image, text=text, return_tensors="pt").to("cuda")
            
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
                
            raw = processor.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            thinking, cats = parse_categories(raw)
            
            res_df = pd.DataFrame([{
                "image_name": row["image_name"],
                "thinking": thinking,
                "Technical Quality": cats.get("Technical Quality", ""),
                "Aesthetics": cats.get("Aesthetics", ""),
                "Naturalness": cats.get("Naturalness", ""),
                "Generated Defects": cats.get("Generated Defects", ""),
                "raw": raw,
            }])
            res_df.to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
            
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    args = parser.parse_args()
    
    df = pd.read_csv(CSV_PATH)
    if "prompt" not in df.columns: df["prompt"] = ""
    
    short_name = args.model.split("/")[-1]
    out_csv = os.path.join(OUT_BASE, f"evalmi_train_4desc_{short_name}.csv")
    
    if os.path.exists(out_csv):
        done_df = pd.read_csv(out_csv)
        done_images = set(done_df["image_name"].tolist())
    else:
        done_images = set()
        
    pending_df = df[~df["image_name"].isin(done_images)].reset_index(drop=True)
    if len(pending_df) == 0:
        print(f"All done for {short_name}!")
        return
        
    print(f"Model: {args.model} | Pending: {len(pending_df)}")
    
    if "Qwen3" in args.model:
        generate_qwen3(args.model, pending_df, out_csv)
    elif "Llama-3.2" in args.model:
        generate_llama3_2(args.model, pending_df, out_csv)
    elif "Pixtral" in args.model:
        generate_pixtral(args.model, pending_df, out_csv)
    elif "InternVL3" in args.model:
        generate_internvl3(args.model, pending_df, out_csv)
    elif "GLM" in args.model:
        generate_glm(args.model, pending_df, out_csv)
    else:
        print("Model wrapper not explicitly implemented for this script yet.")

def generate_internvl3(model_id, pending_df, out_csv):
    from transformers import AutoModel, AutoTokenizer
    import torchvision.transforms as T
    
    print(f"Loading {model_id}...")
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16, trust_remote_code=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    
    def build_transform(input_size):
        MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((input_size, input_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD)
        ])
        return transform
        
    transform = build_transform(input_size=448)
    
    for i in tqdm(range(0, len(pending_df)), desc=f"{model_id}"):
        row = pending_df.iloc[i]
        img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
        if not os.path.exists(img_path): continue
        
        image = Image.open(img_path).convert('RGB')
        pixel_values = transform(image).unsqueeze(0).to(torch.float16).cuda()
        
        prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
        p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
        
        with torch.no_grad():
            response, history = model.chat(tokenizer, pixel_values, p, {"max_new_tokens": 1024})
            
        thinking, cats = parse_categories(response)
        res_df = pd.DataFrame([{
            "image_name": row["image_name"],
            "thinking": thinking,
            "Technical Quality": cats.get("Technical Quality", ""),
            "Aesthetics": cats.get("Aesthetics", ""),
            "Naturalness": cats.get("Naturalness", ""),
            "Generated Defects": cats.get("Generated Defects", ""),
            "raw": response,
        }])
        res_df.to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)

def generate_glm(model_id, pending_df, out_csv):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, trust_remote_code=True).eval().cuda()
    
    for i in tqdm(range(0, len(pending_df)), desc=f"{model_id}"):
        row = pending_df.iloc[i]
        img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
        if not os.path.exists(img_path): continue
        
        image = Image.open(img_path).convert("RGB")
        prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
        p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
        
        inputs = tokenizer.apply_chat_template([{"role": "user", "image": image, "content": p}],
                                               add_generation_prompt=True, tokenize=True,
                                               return_tensors="pt", return_dict=True).to("cuda")
                                               
        with torch.no_grad():
            gen_kwargs = {"max_new_tokens": 1024, "do_sample": False}
            out = model.generate(**inputs, **gen_kwargs)
            out = out[:, inputs['input_ids'].shape[1]:]
            response = tokenizer.decode(out[0], skip_special_tokens=True)
            
        thinking, cats = parse_categories(response)
        res_df = pd.DataFrame([{
            "image_name": row["image_name"],
            "thinking": thinking,
            "Technical Quality": cats.get("Technical Quality", ""),
            "Aesthetics": cats.get("Aesthetics", ""),
            "Naturalness": cats.get("Naturalness", ""),
            "Generated Defects": cats.get("Generated Defects", ""),
            "raw": response,
        }])
        res_df.to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)

if __name__ == "__main__":
    main()
