# 表征描述 映射为label
import os
import sys
from difflib import SequenceMatcher
import pickle
import glob
import pandas as pd
import numpy as np
import re
import csv
import json
from openai import OpenAI
import time

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="sk-or-v1-xxx",    # 申请一个
)


# 假设这个模型可用google/gemini-2.5-flash / google/gemini-2.5-pro 3毛推理一次 / openai/gpt-oss-120b / openai/gpt-5
def LLM(prmopt):
    completion = client.chat.completions.create(
        model="google/gemini-3.1-flash-lite-preview",  # 因为是简单映射任务，效果和google/gemini-2.5-pro 一样，更便宜更快。
        messages=[
            {"role": "system", "content": "You are an expert in psychology and emotion analysis."},
            {"role": "user", "content": prmopt}
        ]
    )
    feature = completion.choices[0].message.content
    return feature


def LLM_attempt(prmopt):
    # ========== 模型重新推理 ==========
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            feature = LLM(prmopt)  # 这里是可能报错的地方
            time.sleep(1)

            print('-----------------观察和分析：-----------------------------')
            print(feature)

            # 如果成功就 break
            break

        except Exception as e:
            print(f"❌ 出错：{e}")

            if attempt == max_retries:
                print("❌ 达到最大重试次数，任务失败。")
            else:
                print("🔁 正在重试……")
                time.sleep(1)  # 防止触发请求频率或额度限制
    return feature


folder_path = 'D:/dataset/DAIC-woz-PHQ8/DAIC-woz/paragraph_all.pickle'
paragraph_all = np.load(folder_path, allow_pickle=True)

des_file = "./alldataset_result/gemini_3.1_pro_des_summ_label_alldataset_direct.txt"
output_file = "./alldataset_result/gemini_3.1_pro_alldataset_sublabel.txt"  # --------------------------



"查看已经处理数据"
if os.path.exists(output_file):
    des_ID_list = []
    with open(output_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                des_ID_list.append(data)
            except json.JSONDecodeError:
                print(f"⚠️ 跳过格式错误行: {line[:80]}...")

    sublabel_ID_dict = {
    item["ID"]: item["Sublabel"]
    for item in des_ID_list
    if "Sublabel" in item and item["Sublabel"]  # 只保留有值的
    }
    print(f"✅ 已处理 {len(sublabel_ID_dict)} 条数据读入")


with open(des_file, 'r', encoding='utf-8') as f1, open(output_file, 'a', encoding='utf-8') as f2:
        for line1 in f1:
            entry1 = json.loads(line1.strip())
            ID1 = entry1.get('ID', '')
            feature_des = entry1.get('feature_des_summ_label', '')
            if os.path.exists(output_file) and 'sublabel_ID_dict' in locals() or 'sublabel_ID_dict' in globals():
                if ID1  in sublabel_ID_dict:
                    print(f"--------------------文件 ：{ID1} 已经处理，跳过-------------------------")
                    continue
            print(f"正在处理样本：{ID1}")
            
            # --- 提取 Task1 到 Task2 之间的内容 ---
            task1_content = re.search(r'\(Task 1\)(.*?)\(Task 2\)', feature_des, re.S)
            task1_text = task1_content.group(1).strip() if task1_content else None
            # --- 提取 Task2 到 Task3 之间的内容 ---
            task2_content = re.search(r'\(Task 2\)(.*?)\(Task 3\)', feature_des, re.S)
            task2_text = task2_content.group(1).strip() if task2_content else None
            # --- 提取 Task3 之后的内容 ---
            task3_content = re.search(r'\(Task 3\)(.*)$', feature_des, re.S)
            task3_text = task3_content.group(1).strip() if task3_content else None
            # 所有项目均统一为 0（积极/正常）→1（中等）→2（消极/异常）


            user_template = """
            Task Overview: Based on the provided individual description text: <<DES>>, calculate the sub-item scores within each representation according to the mapping rules below.  
            Note: The number of sub-items varies across representations. For example, under the “Facial Expression” representation, there are 3 sub-items, and you need to return 3 sub-item scores such as [0,1,2]; while under the “Emotional Vocabulary” representation, there is only 1 sub-item, so return one score like [0]. If you believe the description does not involve the content of a sub-item, return [-1].

            ## Mapping Rules for Each Representation
            - (1) Facial Expression (3 sub-items) — order of sub-items:
                1) Expression State: smile → 0, neutral → 1, depressed → 2  
                2) Emotional Activity: rich → 0, moderate → 1, monotonous/dull → 2  
                3) Facial Vitality: energetic → 0, normal → 1, tired/exhausted → 2  

            - (2) Eye Features (3 sub-items):
                1) Gaze Pattern: direct → 0, wandering → 1, avoiding → 2  
                2) Blink Frequency: normal → 0, slightly low → 1, irregular or too low → 2  
                3) Eye Expressiveness: natural changes ->0, mildly dull ->1, clearly dull ->2

            - (3) Head and Sensory Features (3 sub-items):
                1) Head Posture: upright → 0, slightly lowered → 1, continuously lowered → 2  
                2) Eyebrow State: natural → 0, mildly furrowed → 1, clearly furrowed → 2
                3) Mouth Corners: natural → 0, slightly downturned → 1, markedly downturned → 2

            - (4) Facial Muscles (3 sub-items):
                1) Muscle Tension: balanced → 0, slightly relaxed → 1, clearly relaxed → 2  
                2) Muscle Symmetry: symmetric → 0, slightly asymmetric → 1, clearly asymmetric → 2  
                3) AU Pattern: normal → 0, partially abnormal → 1, significantly abnormal → 2  

            - (5) Emotional Lexicon (1 sub-item): mostly positive → 0, balanced → 1, mostly negative → 2  

            - (6) Pronoun Usage (1 sub-item): - Frequency of first-person pronouns? rarely → 0, moderately → 1, frequently → 2  

            - (7) Content Orientation (5 sub-items) — order of sub-items:
                1) Emotional Tendency: positive → 0, neutral → 1, negative → 2  
                2) Confidence Level: confident → 0, average → 1, unconfident → 2  
                3) Self-Doubt: not present → 0, mildly present → 1, clearly present → 2 
                4) Immersion in the Past: mild → 0, moderate → 1, marked → 2  
                5) Mention of Future Expectation: present → 0, occasionally mentioned → 1, not mentioned → 2

            - (8) Sentence Structure (3 sub-items):
                1) Sentence Complexity: complex → 0, normal → 1, simple → 2  
                2) Language Repetition: none → 0, mild repetition → 1, obvious repetition → 2  
                3) Expression Type: concrete → 0, moderately abstract → 1, abstract → 2  

            - (9) Cognitive Style (2 sub-items):
                1) Absolutist Words: not present → 0, occasionally present → 1, frequently present → 2
                2) Rumination: not present → 0, mildly present → 1, clearly present → 2 

            - (10) [Prosodic Variation] (2 sub-items)
                1) Speech intonation:  varied → 0, moderate → 1, monotone> → 2 
                2) Emotional prosody:  expressive → 0, limited → 1, flat → 2 

            - (11) [Vocal Energy]  (2 sub-items)
                1) Vocal energy level:  high → 0, moderate → 1, low → 2 
                2) Perceived vocal vitality:  energetic → 0, normal → 1, fatigued → 2 

            - (12) [Speech Fluency] (3 sub-items)
                1) Speaking rhythm:  fluent → 0, moderate → 1, hesitant → 2 
                2) Inter-sentence pauses:  short → 0, moderate → 1, long → 2 
                3) Hesitation patterns:  absent → 0, mild → 1, clear → 2 

            - (13) [Voice Quality]  (1 sub-item)
                1) Voice clarity:  clear and stable → 0, slightly strained → 1, hoarse or trembling → 2 
                
            ## Please output in the JSON structure (no repetition, no omission).  
            All fields within brackets must be kept intact. Only fill in “XXX” with the sub-item scores after the colons.  
            Do NOT include explanations, reasoning, or any additional text.

            # Please output the result strictly in JSON format as follows:
            {
            "Facial Expression": [XXX],
            "Eye Features": [XXX],
            "Head and Sensory Features": [XXX],
            "Facial Muscles": [XXX],
            "Emotional Lexicon": [XXX],
            "Pronoun Usage": [XXX],
            "Content Orientation": [XXX],
            "Sentence Structure": [XXX],
            "Cognitive Style": [XXX]
            "Prosodic Variation": [XXX],
            "Vocal Energy": [XXX],
            "Speech Fluency": [XXX],
            "Voice Quality": [XXX]
            }
            """


            # 把占位符替换为实际描述文本（保证 des_audio_text 已经是字符串）
            prmopt = user_template.replace("<<DES>>", task1_text)

            des_VT_label = LLM_attempt(prmopt)
            # print("-----------------✅ 整合输出-----------------")
            # print(des_VT_label)
            
            # 结构化存储为一个字典
            entry = {
                "ID": ID1,
                "Sublabel": des_VT_label
            }

            # 写入一行 JSON
            f2.write(json.dumps(entry, ensure_ascii=False) + '\n')