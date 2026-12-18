import os
import json
import torch
import pandas as pd
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import gc

def parse_defects(raw_text: str):
    if "no defects detected" in raw_text.lower():
        return []
    defects = []
    for line in raw_text.strip().split("\n"):
        line = line.strip()
        if not line or "|" not in line:
            continue
        parts = line.rsplit("|", 1)
        if len(parts) != 2:
            continue
        text_part = parts[0].strip().lstrip("- ").strip()
        
        for prefix in ("1.", "2.", "3.", "4.", "5.", "1 ", "2 ", "3 ", "4 ", "5 ", "*", "-"):
            if text_part.startswith(prefix):
                text_part = text_part[len(prefix):].strip()
        
        try:
            severity = float(parts[1].strip())
        except ValueError:
            severity = 0.5
        if text_part:
            defects.append({"sentence": text_part, "severity": severity})
            
    defects = defects[-5:]
    defects.sort(key=lambda x: x["severity"], reverse=True)
    return defects

def main():
    pending_df = pd.read_csv("pending_cross.csv")
    all_records = pending_df.to_dict('records')
    print(f"Total pending records in CSV: {len(all_records)}")
    if not all_records: return

    # Skip already-processed images from previous run
    OUT_JSONL = "cross_dataset_test_defects_new.jsonl"
    done_names = set()
    if os.path.exists(OUT_JSONL):
        with open(OUT_JSONL, "r") as f:
            for line in f:
                try:
                    done_names.add(json.loads(line)["image_name"])
                except:
                    pass
    print(f"Already processed: {len(done_names)}")

    # Filter to only records whose image file actually exists on disk
    records = []
    missing = 0
    for r in all_records:
        if r["image_name"] in done_names:
            continue
        img_path = os.path.join("remote_mirror", r['path'].lstrip('/'))
        if not os.path.exists(img_path):
            missing += 1
            continue
        records.append(r)
    print(f"Skipped {len(done_names)} done, {missing} missing files. Processing {len(records)} remaining.")
    if not records: 
        print("Nothing to process!")
        return

    MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct-FP8"
    print(f"Loading {MODEL_ID}...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.padding_side = 'left'

    BATCH_SIZE = 1
    VLM_SYSTEM_PROMPT = (
        'You are a strict AI image quality auditor.\n\n'
        'THINKING RULES (CRITICAL):\n'
        '- Use the <think> block to analyze the image using a short bulleted list (3-5 bullets max).\n'
        '- You decide what flaws to focus on based on the image content. Do not force categories if they do not apply.\n'
        '- Keep each bullet to one short sentence.\n'
        '- Do NOT write paragraphs. Do NOT write "let me rethink".\n\n'
        'OUTPUT RULES:\n'
        '- After </think>, output exactly 5 lines, one for each of the worst 5 problems.\n'
        '- Format each line as: "[Region/Category]: [2-3 word note] | [severity 0.0-1.0]"\n'
        '- If the image is absolutely perfect, still list the 5 weakest points of the generation.\n'
        '- The images might be provided as patches or collages. Do NOT assign anything related to patching, tiling, or collage seams as a distortion or defect!'
    )

    def process_batch(batch_records, model, processor):
        if not batch_records:
            return []
        
        try:
            messages_list = []
            for r in batch_records:
                user_prompt = f'This is an AI-generated image created using the following prompt:\n"{r["prompt"]}"\n\nFind exactly the 5 worst visual defects or rendering problems in this image.\n\nBe strict: if something looks even slightly unnatural or malformed, report it.\n\nRemember: The image may be patched together. Ignore patch seams/tiling completely!\n\nFor each of the 5 defects: provide one concise sentence describing what is wrong + severity 0-1. Order highest severity first.\n\nFormat exactly 5 lines after </think>:\n<sentence> | <severity 0-1>'
                img_path = os.path.join("remote_mirror", r['path'].lstrip('/'))
                messages_list.append([
                    {"role": "system", "content": VLM_SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image", "image": img_path}, {"type": "text", "text": user_prompt}]}
                ])
            
            texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_list]
            image_inputs, video_inputs = process_vision_info(messages_list)
            
            inputs = processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
            inputs = inputs.to("cuda")
            
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=512)
            
            trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, outputs)]
            results = processor.batch_decode(trimmed, skip_special_tokens=True)
            
            del inputs, outputs
            torch.cuda.empty_cache()
            
            return list(zip(batch_records, results))
            
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            if len(batch_records) > 1:
                mid = len(batch_records) // 2
                res1 = process_batch(batch_records[:mid], model, processor)
                res2 = process_batch(batch_records[mid:], model, processor)
                return res1 + res2
            else:
                return []
        except Exception as e:
            print(f"  [ERROR] {str(e)}. Skipping batch.")
            return []

    with open(OUT_JSONL, "a") as f:
        for i in tqdm(range(0, len(records), BATCH_SIZE)):
            batch = records[i:i+BATCH_SIZE]
            
            results = process_batch(batch, model, processor)
            
            for r, res in results:
                think_text, final_out = "", res
                if "<think>" in res and "</think>" in res:
                    think_text = res.split("<think>")[1].split("</think>")[0].strip()
                    final_out = res.split("</think>")[1].strip()
                
                defects = parse_defects(final_out)
                f.write(json.dumps({
                    "image_name": r["image_name"],
                    "prompt": r["prompt"],
                    "dataset": r["dataset"],
                    "defects": defects,
                    "thinking": think_text,
                    "raw_output": res
                }) + "\n")
                f.flush()

if __name__ == "__main__":
    main()
