import torch
from unsloth import FastLanguageModel

BASE = "unsloth/Llama-3.1-8B-Instruct"
ADAPTER_DIR = "outputs/lora-llama31-anime-motivation"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=False,
)
model.load_adapter(ADAPTER_DIR)

FastLanguageModel.for_inference(model)
messages = [
    {"role": "system", "content": "You are an anime-inspired motivation coach. Be original. Be direct."},
    {"role": "user", "content": "Sometimes I feel even after putting the work still I feel myself struck in same conditions"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=200, temperature=0.8, top_p=0.9)

input_length = inputs['input_ids'].shape[1]
response = tokenizer.decode(out[0][input_length:], skip_special_tokens=True)
print(response)
