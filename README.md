# Anime-Inspired Motivation Coach - LoRA Fine-Tuning

This project fine-tunes Llama-3.1-8B-Instruct using LoRA (Low-Rank Adaptation) to create an anime-inspired motivation coach chatbot. The model is trained on a custom dataset of motivational conversations with an energetic, direct, and anime-themed coaching style.

## ⚠️ GPU Requirements

**This project requires a GPU node to run.** It has been tested on **e2e cloud** using **L40S GPUs**. The model training and inference require significant GPU memory and compute resources.

- **Minimum**: GPU with at least 16GB VRAM
- **Recommended**: L40S or similar high-memory GPU
- **Tested on**: e2e cloud instance with L40S

## What is LoRA?

**LoRA (Low-Rank Adaptation)** is a parameter-efficient fine-tuning technique that allows you to adapt large language models to specific tasks without modifying the entire model.

### Key Concepts:

1. **Frozen Base Model**: The original pre-trained model (Llama-3.1-8B-Instruct) remains unchanged and frozen.

2. **Low-Rank Matrices**: Instead of updating all 8 billion parameters, LoRA adds small trainable matrices (low-rank decomposition) to specific layers. These matrices are much smaller but can effectively adapt the model's behavior.

3. **Efficiency Benefits**:
   - **Memory Efficient**: Only trains a small fraction of parameters (typically <1% of the original model)
   - **Fast Training**: Significantly faster than full fine-tuning
   - **Modular**: Multiple LoRA adapters can be swapped without retraining the base model
   - **Storage**: Adapters are only a few MBs instead of GBs

4. **How It Works**: 
   - LoRA decomposes weight updates as: `W_new = W_original + BA`
   - Where `B` and `A` are low-rank matrices (rank `r=16` in this project)
   - Only `B` and `A` are trained, while `W_original` stays frozen

### In This Project:

- **Base Model**: `unsloth/Llama-3.1-8B-Instruct` (8B parameters, frozen)
- **LoRA Rank (r)**: 16
- **LoRA Alpha**: 32
- **Target Modules**: Query, Key, Value, Output projections and feed-forward layers
- **Adapter Size**: ~50-100MB (vs 16GB for full model)

## Project Structure

```
SFT/
├── train.py              # Training script
├── inference.py          # Inference script
├── requirements.txt      # Python dependencies
├── data/
│   └── train.jsonl      # Training dataset (JSONL format)
└── outputs/
    └── lora-llama31-anime-motivation/  # Saved LoRA adapter after running train.py
        ├── adapter_model.safetensors
        ├── adapter_config.json
        └── ...
```

## Installation

1. **Clone or navigate to the project directory**

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Linux/Mac
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Verify GPU access**:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"}')"
```

## Dataset Format

The training data is in JSONL format where each line is a JSON object with a `messages` array:

```json
{
  "messages": [
    {"role": "system", "content": "You are an anime-inspired motivation coach. Be energetic, kind, and direct. Use original lines only."},
    {"role": "user", "content": "I missed my routine again and I feel pathetic."},
    {"role": "assistant", "content": "That feeling is just the villain of the week—loud, not final. Your comeback arc starts with one small rep..."}
  ]
}
```

## Training

To fine-tune the model with LoRA:

```bash
python train.py
```

### Training Configuration:

- **Base Model**: `unsloth/Llama-3.1-8B-Instruct`
- **Max Sequence Length**: 2048 tokens
- **LoRA Rank (r)**: 16
- **LoRA Alpha**: 32
- **LoRA Dropout**: 0.0
- **Batch Size**: 2 per device
- **Gradient Accumulation**: 4 steps
- **Learning Rate**: 2e-4
- **Epochs**: 3
- **Mixed Precision**: bf16

The trained LoRA adapter will be saved to `outputs/lora-llama31-anime-motivation/`.

## Inference

To run inference with the fine-tuned model:

```bash
python inference.py
```

The inference script:
1. Loads the base Llama-3.1-8B-Instruct model
2. Loads the trained LoRA adapter
3. Generates responses in the anime motivation coach style

### Custom Inference Example:

You can modify `inference.py` to use your own prompts:

```python
messages = [
    {"role": "system", "content": "You are an anime-inspired motivation coach. Be original. Be direct."},
    {"role": "user", "content": "Your custom message here"},
]
```

## Model Output

The fine-tuned model provides motivational coaching with:
- **Anime-inspired metaphors** (training arcs, power-ups, boss fights)
- **Direct, actionable advice**
- **Energetic and supportive tone**
- **Original, non-generic responses**

## Technical Details

- **Framework**: Unsloth (optimized for fast training)
- **Training Library**: TRL (Transformer Reinforcement Learning)
- **Base Model**: Meta Llama-3.1-8B-Instruct
- **Fine-tuning Method**: LoRA with PEFT (Parameter-Efficient Fine-Tuning)
- **Hardware**: Tested on e2e cloud L40S GPUs

## Notes

- The model requires CUDA for both training and inference
- Ensure sufficient GPU memory (16GB+ recommended)
- Training time depends on GPU and dataset size
- The adapter files are much smaller than the full model, making deployment easier

## License

Please refer to the Llama-3.1 model license for usage terms.

## Author

Anubhav Mandarwal ([Anubhav Mandarwal](https://www.linkedin.com/in/anubhav-mandarwal/))

