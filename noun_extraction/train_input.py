"""处理数据集，使用prompting方式构造新的QA数据集"""

import os
import json
from pos_pipeline.prompting import build_training_text

def process_jsonl_file(input_file_path, output_file_path):
    """
    处理单个JSONL文件，使用prompting方式构造新的数据集
    
    Args:
        input_file_path (str): 输入文件路径
        output_file_path (str): 输出文件路径
    """
    print(f"Processing {input_file_path} -> {output_file_path}")
    
    with open(input_file_path, 'r', encoding='utf-8') as infile, \
         open(output_file_path, 'w', encoding='utf-8') as outfile:
        
        for line_num, line in enumerate(infile, 1):
            try:
                # 解析JSON行
                data = json.loads(line.strip())
                input_text = data['input']
                output_labels = data['output']
                
                # 使用prompting方式构造新的训练文本
                new_input = build_training_text(input_text, output_labels)
                
                # 构造新的JSON对象
                new_data = {
                    "input": new_input,
                    "output": output_labels
                }
                
                # 写入新的JSON行
                outfile.write(json.dumps(new_data, ensure_ascii=False) + '\n')
                
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping invalid JSON on line {line_num} in {input_file_path}: {e}")
                continue
            except KeyError as e:
                print(f"Warning: Missing key {e} on line {line_num} in {input_file_path}")
                continue
    
    print(f"Finished processing {input_file_path}")

def main():
    """主函数，处理所有数据集文件"""
    # 创建QA目录
    qa_dir = "/NLP_Research/dataset/QA"
    if not os.path.exists(qa_dir):
        os.makedirs(qa_dir)
        print(f"Created directory: {qa_dir}")
    
    # 定义输入和输出文件路径
    datasets_dir = "/NLP_Research/dataset/processed_jsonl"
    files_to_process = ["train.jsonl", "dev.jsonl", "test.jsonl"]
    
    for filename in files_to_process:
        input_path = os.path.join(datasets_dir, filename)
        # 生成输出文件名，格式为原文件名_QA.jsonl
        output_filename = filename.replace(".jsonl", "_QA.jsonl")
        output_path = os.path.join(qa_dir, output_filename)
        
        # 检查输入文件是否存在
        if os.path.exists(input_path):
            process_jsonl_file(input_path, output_path)
        else:
            print(f"Warning: Input file {input_path} does not exist, skipping.")
    
    print("All files processed successfully!")

if __name__ == "__main__":
    main()