
from pathlib import Path
import json
import re
from typing import List, Tuple, Dict, Any

# ==================== Mock Tokenizer ====================
class MockTokenizer:
    def __init__(self):
        self.pad_token = "[PAD]"
        self.eos_token = "[EOS]"
        self.vocab = {
            "[PAD]": 0,
            "[EOS]": 1,
        }
        self.ids_to_tokens = {0: "[PAD]", 1: "[EOS]"}
        self.next_id = 2
    
    def encode(self, text: str, add_special_tokens=False) -> List[int]:
        # Simple splitting by non-alphanumeric to simulate tokenization
        # keeping delimiters to make it somewhat realistic for the example
        raw_tokens = re.findall(r"[\w']+|[.,!?;:|\[\]]", text)
        
        ids = []
        for token in raw_tokens:
            if token not in self.vocab:
                self.vocab[token] = self.next_id
                self.ids_to_tokens[self.next_id] = token
                self.next_id += 1
            ids.append(self.vocab[token])
        
        return ids

    def decode_single(self, token_id: int) -> str:
        return self.ids_to_tokens.get(token_id, "[UNK]")

    @property
    def pad_token_id(self):
        return self.vocab[self.pad_token]
    
    @property
    def eos_token_id(self):
        return self.vocab[self.eos_token]


tokenizer = MockTokenizer()
EOS_ID = tokenizer.eos_token_id
MAX_LEN = 512

# ==================== Data Loading ====================
data_path = Path(__file__).resolve().parent / "data" / "pos_qa_merge_train.jsonl"
raw_data = []
with open(data_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            raw_data.append(json.loads(line))
        if len(raw_data) >= 50: # Read enough for packing
            break

# ==================== Encoding Logic ====================

def encode_single_qa_logic(question: str, answer: str) -> Tuple[List[int], List[int]]:
    q_ids = tokenizer.encode(question)
    a_ids = tokenizer.encode(answer) + [EOS_ID]
    input_ids = q_ids + a_ids
    labels = [-100] * len(q_ids) + a_ids
    # Padding handled later
    return input_ids, labels

def pad_sequence(input_ids, labels, max_len=MAX_LEN):
    if len(input_ids) > max_len:
        input_ids = input_ids[:max_len]
        labels = labels[:max_len]
    pad_len = max_len - len(input_ids)
    if pad_len > 0:
        input_ids = input_ids + [tokenizer.pad_token_id] * pad_len
        labels = labels + [-100] * pad_len
    return input_ids, labels

# 1. SingleQA Generation
def get_single_qa_example():
    ex = raw_data[0]
    ids, labels = encode_single_qa_logic(ex["question"], ex["answer"])
    ids, labels = pad_sequence(ids, labels)
    return ids, labels

# 2. PackedQA Generation
def get_packed_qa_example():
    cur_ids = []
    cur_labels = []
    
    for ex in raw_data:
        ids, labels = encode_single_qa_logic(ex["question"], ex["answer"])
        if len(ids) > MAX_LEN: # Skip overly long single samples for this demo
             ids = ids[:MAX_LEN]
             labels = labels[:MAX_LEN]
        
        if len(cur_ids) + len(ids) <= MAX_LEN:
            cur_ids.extend(ids)
            cur_labels.extend(labels)
        else:
            # Filled up
            break
            
    cur_ids, cur_labels = pad_sequence(cur_ids, cur_labels)
    return cur_ids, cur_labels

# 3. Packed_MaskQA Generation
def get_packed_mask_qa_example():
    cur_ids = []
    cur_labels = []
    cur_pos = []
    cur_sample = []
    
    current_sample_idx = 0
    
    for ex in raw_data:
        ids, labels = encode_single_qa_logic(ex["question"], ex["answer"])
        if len(ids) > MAX_LEN:
             ids = ids[:MAX_LEN]
             labels = labels[:MAX_LEN]
             
        seg_len = len(ids)
        seg_pos = list(range(seg_len))
        seg_sample = [current_sample_idx] * seg_len
        
        if len(cur_ids) + seg_len <= MAX_LEN:
            cur_ids.extend(ids)
            cur_labels.extend(labels)
            cur_pos.extend(seg_pos)
            cur_sample.extend(seg_sample)
            current_sample_idx += 1
        else:
            break
    
    # Padding
    pad_len = MAX_LEN - len(cur_ids)
    if pad_len > 0:
        cur_ids.extend([tokenizer.pad_token_id] * pad_len)
        cur_labels.extend([-100] * pad_len)
        # Position continues
        start_pos = cur_pos[-1] + 1 if cur_pos else 0
        cur_pos.extend(range(start_pos, start_pos + pad_len))
        # Sample is -1
        cur_sample.extend([-1] * pad_len)
        
    return cur_ids, cur_labels, cur_pos, cur_sample

# ==================== Markdown Output Generation ====================

def generate_row(idx, token_id, label, pos=None, sample=None):
    token_str = tokenizer.decode_single(token_id)
    label_str = str(label) if label != -100 else "-100"
    
    row = f"| {token_str} | {token_id} | {label_str} |"
    if pos is not None:
        row += f" {pos} |"
    if sample is not None:
        row += f" {sample} |"
    
    # Annotation
    annot = ""
    if label != -100 and token_str != "[EOS]":
        annot = "Answer Token"
    elif token_str == "[EOS]":
        annot = "**End of Answer**"
    elif token_str == "Extract" and label == -100: # Heuristic for start
        annot = "**Start Question**"
    elif token_str == "[PAD]":
        annot = "Padding"
        
    row += f" {annot} |"
    return row

def write_table(f, ids, labels, pos_ids=None, sample_ids=None):
    header = "| Token | ID | Label |"
    div = "| :--- | :--- | :--- |"
    if pos_ids:
        header += " Pos |"
        div += " :--- |"
    if sample_ids:
        header += " Sample |"
        div += " :--- |"
    header += " Note |"
    div += " :--- |"
    
    f.write(header + "\n")
    f.write(div + "\n")
    
    # We show:
    # 1. Start of sequence (first ~40 tokens)
    # 2. Transition points (search for EOS and show around it)
    # 3. End of sequence / Padding start
    
    indices_to_show = set(range(0, 40)) # Start
    
    # Find transitions
    eos_indices = [i for i, x in enumerate(ids) if x == EOS_ID]
    for eos in eos_indices:
        for i in range(eos - 5, eos + 10):
             if 0 <= i < len(ids):
                 indices_to_show.add(i)
                 
    # Find padding start
    try:
        first_pad = ids.index(tokenizer.pad_token_id)
        for i in range(first_pad, first_pad + 5):
             if 0 <= i < len(ids):
                indices_to_show.add(i)
    except ValueError:
        pass # No padding
        
    sorted_indices = sorted(list(indices_to_show))
    
    last_idx = -1
    for i in sorted_indices:
        if i > last_idx + 1:
            f.write("| ... | ... | ... |" + (" ... |"* (2 if pos_ids else 0)) + " ... |\n")
        
        pos = pos_ids[i] if pos_ids else None
        sample = sample_ids[i] if sample_ids else None
        f.write(generate_row(i, ids[i], labels[i], pos, sample) + "\n")
        last_idx = i

def write_full_text_block(f, ids):
    f.write("### Full Input Sequence Reconstructed\n\n")
    f.write("```text\n")
    
    # Reconstruct text from tokens
    tokens = [tokenizer.decode_single(i) for i in ids]
    
    # Simple join, but handle [PAD] compaction for readability
    # We want to show [PAD]... but maybe not 400 times
    
    text_parts = []
    pad_count = 0
    
    for tok in tokens:
        if tok == tokenizer.pad_token:
            pad_count += 1
        else:
            if pad_count > 0:
                text_parts.append(f" {tokenizer.pad_token}x{pad_count} ")
                pad_count = 0
            text_parts.append(tok)
            
    if pad_count > 0:
         text_parts.append(f" {tokenizer.pad_token}x{pad_count}")
         
    # Join with spaces (approximate)
    full_text = " ".join(text_parts)
    
    # Wrap text for readability
    import textwrap
    wrapped_text = textwrap.fill(full_text, width=100)
    
    f.write(wrapped_text)
    f.write("\n```\n")

def main():
    outfile = Path(__file__).resolve().parent / "reports" / "data_statistics" / "training_examples_visualization.md"
    
    s_ids, s_labels = get_single_qa_example()
    p_ids, p_labels = get_packed_qa_example()
    m_ids, m_labels, m_pos, m_sample = get_packed_mask_qa_example()
    
    with open(outfile, "w", encoding="utf-8") as f:
        f.write("# Training Data Sequences Visualization\n\n")
        f.write("Generated from actual dataset: `pos_qa_merge_train.jsonl`\n\n")
        
        f.write("## 1. singleQA Example (First Sequence)\n")
        f.write("One QA pair padded to 512.\n\n")
        write_table(f, s_ids, s_labels)
        f.write("\n")
        write_full_text_block(f, s_ids)
        f.write("\n\n")
        
        f.write("## 2. packedQA Example (First Sequence)\n")
        f.write("Concatenated QA pairs. Note continuous flow.\n\n")
        write_table(f, p_ids, p_labels)
        f.write("\n")
        write_full_text_block(f, p_ids)
        f.write("\n\n")
        
        f.write("## 3. packed_maskQA Example (First Sequence)\n")
        f.write("Concatenated with Masking Support (Sample IDs & Reset Positions).\n\n")
        write_table(f, m_ids, m_labels, m_pos, m_sample)
        f.write("\n")
        write_full_text_block(f, m_ids)
        f.write("\n")

if __name__ == "__main__":
    main()
