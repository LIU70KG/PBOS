import json
import os
import re
## # ------------------加载数据ID和预测标签------------------------------------
# 映射的sublabel路径
sublabel_file = "./alldataset_result/gemini_3.1_pro_alldataset_sublabel.txt"
# 表征描述路径
des_file = "./alldataset_result/gemini_3.1_pro_des_summ_label_alldataset_optimize.txt"
# 合并后输出路径
out_file = "./alldataset_result/gemini_3.1_pro_VAT.json"
"查看已经处理数据"
if os.path.exists(sublabel_file):
    des_ID_list = []
    with open(sublabel_file, 'r', encoding='utf-8') as f:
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

sublabel_dict = {}  # 样本字典
# 492: {'Facial Expression': [0, 0, 0], 'Eye Features': [0, 0, 0], 'Head and Sensory Features': [0, 1, 0],
#       'Facial Muscles': [0, 0, 0], 'Emotional Vocabulary': [0], 'Pronoun Usage': [2],
#       'Content Orientation': [0, 0, 1, 1, 0], 'Sentence Structure': [0, 1, 0], 'Cognitive Style': [1, 1]}

for ID, sublabel_str in sublabel_ID_dict.items():
    ID = int(ID.split('_')[0])  # 提取数字并转为整数
    try:
        # 将字符串解析为字典
        sublabel_data = json.loads(sublabel_str)

        # # 计算该样本的总分（只对列表求和）
        # total_score = sum(
        #     sum(v) for v in sublabel_data.values() if isinstance(v, list)
        # )

        # 保存结果
        sublabel_dict[ID] = sublabel_data

    except Exception as e:
        print(f"⚠️ 跳过 {ID}：数据解析错误 ({e})")

print(f"✅ 共统计 {len(sublabel_dict)} 个样本")
# print(sublabel_dict)


sub_des_dict = {}  # 样本字典
with open(des_file, 'r', encoding='utf-8') as f1:
    for line1 in f1:
        entry1 = json.loads(line1.strip())
        ID1 = entry1.get('ID', '')
        ID = int(ID1.split('_')[0])  # 提取数字并转为整数
        feature_des = entry1.get('feature_des_summ_label', '')

        # --- 提取 Task1 到 Task2 之间的内容 ---
        task1_content = re.search(r'\(Task 1\)(.*?)\(Task 2\)', feature_des, re.S)
        task1_text = task1_content.group(1).strip() if task1_content else None
        # --- 提取 Task2 到 Task3 之间的内容 ---
        task2_content = re.search(r'\(Task 2\)(.*?)\(Task 3\)', feature_des, re.S)
        task2_text = task2_content.group(1).strip() if task2_content else None
        # --- 提取 Task3 之后的内容 ---
        task3_content = re.search(r'\(Task 3\)(.*)$', feature_des, re.S)
        task3_text = task3_content.group(1).strip() if task3_content else None

        task1_text_dic = {}

        for line in task1_text.split("\n"):
            line = line.strip()
            # 识别：[- ][KEY]: VALUE
            if line.startswith("- [") and "]:" in line:
                key = line.split("]:")[0].replace("- [", "")
                value = line.split("]:", 1)[1].strip()
                task1_text_dic[key] = value

            # 识别：[KEY]: VALUE  （没有 `- ` 的情况）
            elif line.startswith("[") and "]:" in line:
                key = line.split("]:")[0].replace("[", "")
                value = line.split("]:", 1)[1].strip()
                task1_text_dic[key] = value

        num_keys = len(task1_text_dic)
        if num_keys != 13:
            raise ValueError(f"⚠️ 数据解析错误，当前获得 {num_keys} 个 key：\n{task1_text}")
        sub_des_dict[ID] = task1_text_dic

llm_data_dict = {}

all_keys = [
    'Facial Expression', 'Eye Features', 'Head and Sensory Features',
    'Facial Muscles', 'Emotional Lexicon', 'Pronoun Usage',
    'Content Orientation', 'Sentence Structure', 'Cognitive Style',
    'Prosodic Variation',
    'Vocal Energy', 'Speech Fluency', 'Voice Quality'
]

for sample_id in sub_des_dict:
    llm_data_dict[sample_id] = {}

    # 按顺序取 description
    des_values = list(sub_des_dict[sample_id].values())
    # 按顺序取 sublabel
    sublabel_values = list(sublabel_dict[sample_id].values())

    for i, key in enumerate(all_keys):
        llm_data_dict[sample_id][key] = {
            "description": des_values[i],
            "sublabel": sublabel_values[i]
        }

# 检验llm_data_dict里面的sublabel值是否都是0或者1或者2，如果不是，输出sample_id和key
valid_set = {0, 1, 2}

for sample_id, item in llm_data_dict.items():
    for key, subdict in item.items():
        sublabel = subdict.get("sublabel")

        # ---- 情况 1：sublabel 是 list，例如 [0,1,1] ----
        if isinstance(sublabel, list):
            new_list = []
            for v in sublabel:
                if v not in valid_set:
                    valid = [x for x in sublabel if x in (0, 1, 2)]
                    result = int(sum(valid) / len(valid) + 0.5) if valid else 0
                    print(f"not single: Invalid value found: sample_id={sample_id}, key={key}, value={sublabel} → replaced with {result}")
                    new_list.append(result)
                else:
                    new_list.append(v)
            subdict["sublabel"] = new_list
            continue

        # ---- 情况 2：sublabel 是单个数字 ----
        if sublabel not in valid_set:
            print(f"single: Invalid value found: sample_id={sample_id}, key={key}, value={sublabel} → replaced with 0")
            subdict["sublabel"] = 0

# print(llm_data_dict[300]['Facial Expression']['description'])
# print(llm_data_dict[300]['Facial Expression']['sublabel'])


with open(out_file, "w", encoding="utf-8") as f:
    json.dump(llm_data_dict, f, ensure_ascii=False, indent=4)

# import json

# with open(out_file, "r", encoding="utf-8") as f:
#     merged_loaded = json.load(f)

