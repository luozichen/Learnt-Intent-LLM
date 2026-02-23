import os
import pandas as pd
import numpy as np
from transformers import GPT2Tokenizer
from tqdm import tqdm

def process_shard_safely():
    # Use absolute paths to avoid confusion
    input_file = "/data/Learnt-Intent-LLM/data/fineweb-edu/sample/10BT/000_00000.parquet"
    output_file = "/data/Learnt-Intent-LLM/data/fineweb-edu/shard_0.npy"
    temp_file = "/data/Learnt-Intent-LLM/data/fineweb-edu/temp_tokens.bin"
    
    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    
    print(f"Reading {input_file}...")
    df = pd.read_parquet(input_file)
    
    # We write directly to disk as we tokenize to keep RAM usage near zero
    print("Starting tokenization (Incremental Write Mode)...")
    with open(temp_file, "wb") as f:
        for text in tqdm(df['text']):
            tokens = tokenizer.encode(text, add_special_tokens=False)
            tokens.append(tokenizer.eos_token_id)
            # Convert to uint16 (2 bytes per token) and write immediately
            f.write(np.array(tokens, dtype=np.uint16).tobytes())
    
    print("Converting temporary binary to final .npy format...")
    # np.fromfile reads the binary back efficiently
    tokens = np.fromfile(temp_file, dtype=np.uint16)
    np.save(output_file, tokens)
    
    # Clean up the temporary file
    if os.path.exists(temp_file):
        os.remove(temp_file)
        
    print(f"Success! Saved {len(tokens)} tokens to {output_file}")

if __name__ == "__main__":
    process_shard_safely()
