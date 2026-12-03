import os
import numpy as np
import csv
import json
from openai import OpenAI
import time
import re
import wave
import io
import base64
import random


##### 输出数据路径
# output_file = "./alldataset_result/gemini_3.1_pro_des_summ_label_alldataset_direct.txt"
# output_file1 = "./alldataset_result/gemini_3.1_pro_des_summ_label_alldataset_optimize.txt"

# output_file = "./alldataset_result/gpt_audio_des_summ_label_alldataset_direct.txt"
# output_file1 = "./alldataset_result/gpt_audio_des_summ_label_alldataset_optimize.txt"

# output_file = "./alldataset_result/qwen_des_summ_label_alldataset_direct.txt"  # 438_p涉及到敏感性问题，服务器拒绝回答，使用GEMINI暂时跳过
# output_file1 = "./alldataset_result/qwen_des_summ_label_alldataset_optimize.txt"

# output_file = "./alldataset_result/voxtral_des_summ_label_alldataset_direct.txt"
# output_file1 = "./alldataset_result/voxtral_des_summ_label_alldataset_optimize.txt"

output_file = "./alldataset_result/mimo_des_summ_label_alldataset_direct.txt"  # 用于性能验证
output_file1 = "./alldataset_result/mimo_des_summ_label_alldataset_optimize.txt"  # 用于训练小模型

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="sk-or-v1-xxx",  # 申请一个
)
# google/gemini-3.1-pro-preview  # v
# Google: Gemini 3.1 Flash Lite Preview：google/gemini-3.1-flash-lite-preview  v
# Google: Gemini 3.1 Flash Lite：google/gemini-3.1-flash-lite
# Qwen3.8 Omni Flash: qwen/qwen3.8-omni-flash  v
# openai/gpt-audio  # 贵，不好用
# Voxtral Small 24B: mistralai/voxtral-small-24b-2507  v
# MiMo-V2.6-Pro: xiaomi/mimo-v2.6-pro  # 太慢了
# MiMo-V2.6-Pro-UltraSpeed: xiaomi/mimo-v2.6-pro-ultraspeed  #
def gemini_flash(prompt, audio_b64):
    completion = client.chat.completions.create(
        model="xiaomi/mimo-v2.6-pro",
        temperature=0.2,
        extra_headers={
            "HTTP-Referer": "http://localhost:3000",
            "X-OpenRouter-Title": "MDR-ACMMM"
        },
        messages=[
            {
                "role": "system",
                "content": "You are an expert in psychology and emotion analysis."
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_b64,
                            "format": "wav"
                        }
                    }
                ]
            }
        ]
    )
    return completion.choices[0].message.content



def LLM_attempt(prmopt, audio_b64):
    #========== 模型重新推理 ==========
    max_retries = 5
    for attempt in range(1, max_retries + 1):
        try:
            feature = gemini_flash(prmopt, audio_b64)  # 这里是可能报错的地方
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
                time.sleep(10)   # 防止触发请求频率或额度限制
    return feature


def LLM_feature_inference_formatval(content, audio_b64):
    feature = LLM_attempt(content, audio_b64)
    max_attempts = 5
    attempts = 0

    while attempts < max_attempts:

        #------ Step 1: 基础格式验证 ------
        if feature is None or feature.strip() == "" or 'XXX' in feature:
            print("检测到占位符或返回为空，重新生成...")
            feature = LLM_attempt(content, audio_b64)
            attempts += 1
            continue

        #------ Step 2: 提取 Task1 / Task2 / Task3 ------
        task3_match = re.search(r'\(Task 3\)(.*)$', feature, re.S)
        if not task3_match:
            print("未找到 Task 3 内容，重新生成...")
            feature = LLM_attempt(content, audio_b64)
            attempts += 1
            continue

        task3_text = task3_match.group(1).strip()

        #------ Step 3: 提取预测 label ------
        match = re.search(r'\d+', task3_text)
        if not match:
            print("预测结果缺失，重新生成...")
            feature = LLM_attempt(content, audio_b64)
            attempts += 1
            continue

        p_label = int(match.group())

        #------ Step 4: 判断 label 是否有效 (0 或 1) ------
        if p_label not in (0, 1):
            print("预测 label 非 0/1，重新生成...")
            feature = LLM_attempt(content, audio_b64)
            attempts += 1
            continue

        #------ 全部验证通过，结束循环 ------
        break


    #========== 最大尝试次数保护 ==========
    if attempts >= max_attempts:
        print(f"❌ 尝试次数已达上限，仍无法生成合规内容，请手动处理 {folder_list[i]}")

    return feature, p_label


def get_sampled_audio_b64(wav_path, n_clips=3, clip_duration_sec=10):
    """
    从长 wav 文件随机截取 n_clips 段，每段 clip_duration_sec 秒
    拼接后生成 base64 字符串
    """
    with wave.open(wav_path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        audio_data = wf.readframes(n_frames)

    # 每段帧数
    clip_frames = clip_duration_sec * framerate
    total_frames = n_frames

    clips_bytes = []

    for _ in range(n_clips):
        if total_frames <= clip_frames:
            start_frame = 0
        else:
            start_frame = random.randint(0, total_frames - clip_frames)
        start_byte = start_frame * n_channels * sampwidth
        end_byte = start_byte + clip_frames * n_channels * sampwidth
        clips_bytes.append(audio_data[start_byte:end_byte])

    # 拼接
    combined_bytes = b"".join(clips_bytes)

    # 写入 BytesIO 生成 WAV
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf_out:
        wf_out.setnchannels(n_channels)
        wf_out.setsampwidth(sampwidth)
        wf_out.setframerate(framerate)
        wf_out.writeframes(combined_bytes)

    audio_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return audio_b64


folder_path = 'D:/dataset/DAIC-woz-PHQ8/DAIC-woz/paragraph_all.pickle'
paragraph_all = np.load(folder_path, allow_pickle=True)


folder_path = 'D:/dataset/DAIC-woz-PHQ8/DAIC-woz/on_off_times.pickle'
on_off_times = np.load(folder_path, allow_pickle=True)
# # 如果文件已存在，先删除
# if os.path.exists(output_file):
#     os.remove(output_file)
#     print(f"已删除已有文件：{output_file}")

"查看已经处理数据"
if os.path.exists(output_file1):
    with open(output_file1, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # 用正则把每个 JSON 对象拆分出来（匹配 {...} 块）
    json_objects = re.findall(r'\{.*?\}', content, re.DOTALL)
    # 解析成 Python 字典列表
    des_ID_list = [json.loads(obj) for obj in json_objects]
    # 转成 ID: feature_des_summ_label 的字典形式，方便查找
    des_ID_dict = {item["ID"]: item["feature_des_summ_label"] for item in des_ID_list}


"提取 few-shot 的样本信息"
example_file = './few_shot_example_test_error.txt'
with open(example_file, "r", encoding="utf-8") as f:
    text = f.read()
# 将换行和回车替换为空格，保证 JSON 字符串合法
text = text.replace("\n", " ").replace("\r", " ")

# 然后再解析
data_list = json.loads(text)
# 转换成以 ID 为 key 的字典
data_dict = {item["ID"]: item["feature_des_summ_label"] for item in data_list}

example_key = list(data_dict.keys())


def convert(obj):
    if isinstance(obj, dict):
        return {k: convert(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert(i) for i in obj]
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj

def get_cv(on_off_times,CV_PATH):
    suffixes = ['AUs.txt', 'gaze.txt', 'pose.txt']
    CV_lack_pose = {'367_CLNF_pose.txt', '396_CLNF_pose.txt', '432_CLNF_pose.txt'}
    CV_frame_lack ={402, 420}  # –在对话结束之前，视频记录被剪切约2分钟。 所以缺少后续视频帧
    cv_file_names = [file for file in os.listdir(CV_PATH) if any(file.endswith(suffix) for suffix in suffixes)]
    sorted_cv_file_names = sorted(cv_file_names)  # 视觉文件夹中以特定后缀结尾的文件
    # ---------读取单个样本的视觉特征-------
    CV_fea_all = []
    for cv_file_name in sorted_cv_file_names:
        CV_fea_path = os.path.join(CV_PATH, cv_file_name)
        # ---------1.1读取单个视觉文件的特征-------
        CV_fea_one = []
        with open(CV_fea_path, "r") as file:
            CV_fea = file.readlines()
        for CV_fea_lines in CV_fea:
            temp = CV_fea_lines.split()
            if cv_file_name in CV_lack_pose:
                temp = ['0' if x == '-1.#IND,' or x == '-1.#IND' else x for x in temp]  # 将list里特定元素‘-1.#IND’替换成0
            CV_fea_one.append(temp)
        CV_fea_all.append(CV_fea_one)
    # ---------合并与处理-------------
    assert len(CV_fea_all[0]) == len(CV_fea_all[1]) == len(CV_fea_all[2])
    CV_fea_all_0 = [row[:18] for row in CV_fea_all[0]]
    CV_fea_all_1 = [row[4:] for row in CV_fea_all[1]]  # 去除相同的'frame,', 'timestamp,', 'confidence,', 'success,'
    CV_fea_all_2 = [row[4:] for row in CV_fea_all[2]]  # 去除相同的'frame,', 'timestamp,', 'confidence,', 'success,'
    CV_fea_str = [a + b + c for a, b, c in zip(CV_fea_all_0, CV_fea_all_1, CV_fea_all_2)]  # 特征拼接到一起
    CV_fea_str = CV_fea_str[1:]
    CV_fea = [[float(cv_str.strip(',')) for cv_str in cv_list] for cv_list in CV_fea_str]
    timestamp = [row[1] for row in CV_fea]
    # 假设 timestamp 是一个浮点数列表
    # timestamp = [0.0, 0.0333333, 0.0666667, ..., 很多值]
    # 从 CV_fea 中选出满足 timestamp 在任一区间内的行
    filtered_CV_fea = [row for row in CV_fea if any(start <= row[1] <= end for start, end in intervals)]
    cv_feature = [row[4:] for row in filtered_CV_fea]
    # 对每行求和
    row_sums = np.sum(cv_feature, axis=1)
    # 找到和最大的行索引
    max_row_index = np.argmax(row_sums)

    # 定义 AU 名称列表
    au_names = [
        "INNER BROW RAISER",
        "OUTER BROW RAISER",
        "BROW LOWERER",
        "UPPER LID RAISER",
        "CHEEK RAISER",
        # "LID TIGHTENER",
        "NOSE WRINKLER",
        "UPPER LIP RAISER",
        "LIP CORNER PULLER",
        "DIMPLER",
        "LIP CORNER DEPRESSOR",
        "CHIN RAISER",
        "LIP STRETCHED",
        # "LIP TIGHTENER",
        "LIPS PART",
        "JAW DROP",
        # "BLINK"
    ]

    gaze_names = [
        "gaze_0_x",
        "gaze_0_y",
        "gaze_0_z",
        "gaze_1_x",
        "gaze_1_y",
        "gaze_1_z",
        "gaze_h0_x",
        "gaze_h0_y",
        "gaze_h0_z",
        "gaze_h1_x",
        "gaze_h1_y",
        "gaze_h1_z",
    ]

    Pose_names = [
        "pose_Tx",
        "pose_Ty",
        "pose_Tz",
        "pose_Rx",
        "pose_Ry",
        "pose_Rz",
    ]
    # AU
    CV_fea_all_0=  [row[4:18] for row in CV_fea_all[0]]
    CV_fea_all_0 = CV_fea_all_0[1:]
    CV_fea_all_0 = [[float(cv_str.strip(',')) for cv_str in cv_list] for cv_list in CV_fea_all_0]
    CV_fea_all_0 = np.array(CV_fea_all_0, dtype=float)

    # gaze
    CV_fea_all_1 = CV_fea_all_1[1:]
    CV_fea_all_1 = [[float(cv_str.strip(',')) for cv_str in cv_list] for cv_list in CV_fea_all_1]
    
    # pose
    CV_fea_all_2 = CV_fea_all_2[1:]
    CV_fea_all_2 = [[float(cv_str.strip(',')) for cv_str in cv_list] for cv_list in CV_fea_all_2]
    
    # 稳定
    # 以AU为标准，计算关键帧：起始 / 过渡 / 峰值 / 稳定 / 终止   
    start_idx = 0
    transition_idx = int(np.argmax(np.abs(np.diff(np.sum(CV_fea_all_0, axis=1)))))  # 最大变化率
    peak_idx = int(np.argmax(np.sum(CV_fea_all_0, axis=1)))
    stable_idx = int(np.argmin(np.abs(np.diff(np.sum(CV_fea_all_0, axis=1)))[10:])) + 10
    end_idx = len(CV_fea_all_0) - 1

    key_indices = [start_idx, transition_idx, stable_idx, peak_idx, end_idx]
    # key_indices = [start_idx, transition_idx, peak_idx, end_idx]
    # key_indices = [start_idx, peak_idx, end_idx]
    key_indices = [int(k) for k in key_indices]

    # 组合成 KEY:VALUE 字典
    au_dict = {
        name: [float(CV_fea_all_0[idx][i]) for idx in key_indices]
        for i, name in enumerate(au_names)
    }

    gaze_dict = {
        name: [float(CV_fea_all_1[idx][i]) for idx in key_indices]
        for i, name in enumerate(gaze_names)
    }

    Pose_dict = {
        name: [float(CV_fea_all_2[idx][i]) for idx in key_indices]
        for i, name in enumerate(Pose_names)
    }


    # 全部转成标准Python类型
    au_sequence = convert(au_dict)
    gaze_sequence = convert(gaze_dict)
    pose_sequence = convert(Pose_dict)
    return au_sequence, gaze_sequence, pose_sequence

def csv_read(file, start=None, end=None):
    data = []
    with open(file) as csvfile:
        csv_reader = csv.reader(csvfile, delimiter=',')
        line_count = 0
        for row in csv_reader:
            if line_count == 0:
                line_count += 1
            else:
                if start is not None and end is not None:
                    data.append(row[start:end])
                else:
                    data.append(row)
    return data


# 获得标签（id class score gen）
def data_to_array(file):
    data = csv_read(file)
    data = [lst for lst in data if lst]  # 原data是list，里面有空的list元素
    data_array = np.array([[d[0] for d in data], [d[1] for d in data],
                           [d[2] for d in data], [d[3] for d in
                                                  data]]).astype(int)
    return data_array, data

# ----------------------数据列表--------------------------------------------

DATASET = 'D:/dataset/DAIC-woz-PHQ8/DAIC-woz'
TRAIN_SPLIT_PATH = os.path.join(DATASET, 'train_split_Depression_AVEC2017.csv')
DEV_SPLIT_PATH = os.path.join(DATASET, 'dev_split_Depression_AVEC2017.csv')
TEST_SPLIT_PATH = os.path.join(DATASET, 'full_test_split.csv')
complete_Depression_PATH = os.path.join(DATASET, 'complete_Depression_AVEC2017.csv')
audio_data = 'D:/dataset/DAIC-woz-PHQ8/audio_data_subject'

# 获取训练集、验证集、测试集的样本号，以及所有样本的信息（id class score gen）
train_labels,  _ = data_to_array(TRAIN_SPLIT_PATH)
train_list = train_labels[0]
valid_labels,  _ = data_to_array(DEV_SPLIT_PATH)
valid_list = valid_labels[0]
test_labels,  _ = data_to_array(TEST_SPLIT_PATH)
test_list = test_labels[0]
complete_labels, _ = data_to_array(complete_Depression_PATH)

# 加载数据ID和真实label形成字典 label_dict
label_dict = dict(zip(complete_labels[0], complete_labels[1]))
label_dict = {int(k): int(v) for k, v in label_dict.items()}
print(f"✅ 加载数据ID和真实label")
print(label_dict)
print(f"\n")

with open(output_file, 'a', encoding='utf-8') as out, \
     open(output_file1, 'a', encoding='utf-8') as out1:
    # 1. 列出所有文件夹
    all_items = os.listdir(DATASET)
    folder_list = [item for item in all_items if os.path.isdir(os.path.join(DATASET, item)) and item.endswith('_P')]

    # 2. 按数字排序，比如300_P、301_P、302_P……
    folder_list.sort(key=lambda x: int(x.split('_')[0]))

    # ### --------------------找到explmple的数据------------------------------------------------------
    # example_data_list = []
    # for i, per_text in enumerate(folder_list):
    #
    #     if folder_list[i] not in example_key:
    #         continue
    #     CV_PATH = os.path.join(DATASET, folder_list[i])  # 文件路径
    #     assert os.path.exists(CV_PATH)
    #     sample_on_off_times = on_off_times[i]
    #     # 转换为 float 类型
    #     intervals = [(float(start), float(end)) for start, end in sample_on_off_times]
    #     au_sequence, gaze_sequence, pose_sequence = get_cv(intervals, CV_PATH)
    #
    #     # ========== 构造输入Prompt ==========
    #     structured_input_data = {
    #         "AU": au_sequence,
    #         "gaze": gaze_sequence,
    #         "pose": pose_sequence,
    #         "text": paragraph_all[i],
    #         "task_results": data_dict[folder_list[i]],
    #
    #     }
    #     example__data = json.dumps(structured_input_data, ensure_ascii=False, indent=2)
    #     # 追加到列表
    #     example_data_list.append(example__data)
    # print(f"--------------------案例已加载-------------------------")

    ### -----------------找到要处理的数据-----------------------------------------------------------------    
    # 一个一个样本的处理
    for i, per_text in enumerate(folder_list):
        # if int(folder_list[i].split('_')[0]) in test_list:  # 除测试集
        #     continue
        # if int(folder_list[i].split('_')[0]) not in test_list:  # 只做测试集
        #     continue
        # if folder_list[i]=='485_P':
        #     continue
        # if int(folder_list[i].split('_')[0])<470:
        #     continue
        if os.path.exists(output_file) and 'des_ID_dict' in locals() or 'des_ID_dict' in globals():
            if folder_list[i]  in des_ID_dict:
                print(f"--------------------文件 ：{folder_list[i]} 已经处理，跳过-------------------------")
                continue

        print(f"--------------------处理文件 ：{folder_list[i]}！-------------------------")
        CV_PATH = os.path.join(DATASET, folder_list[i])  # 文件路径
        assert os.path.exists(CV_PATH)
        sample_on_off_times = on_off_times[i]
        # 转换为 float 类型
        intervals = [(float(start), float(end)) for start, end in sample_on_off_times]
        au_sequence, gaze_sequence, pose_sequence = get_cv(intervals, CV_PATH)

        wav_path = os.path.join(audio_data, f"{folder_list[i]}_audio_data.wav") # 直接获取第一个

        # with open(wav_path, "rb") as f:
        #     audio_bytes = f.read()
        #
        # audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        audio_b64 = get_sampled_audio_b64(wav_path)

        # print(len(audio_b64) / 1024 / 1024, "MB")
        # ========== 构造输入Prompt ==========
        # structured_input_data = {
        #     "AU": au_sequence,
        #     "gaze": gaze_sequence,
        #     "pose": pose_sequence,
        #     "text": paragraph_all[i],
        # }
        # data = json.dumps(structured_input_data, ensure_ascii=False, indent=2)

        structured_input = f"""
            "AU": {au_sequence},
            "gaze": {gaze_sequence},
            "pose": {pose_sequence},
            "text": {paragraph_all[i]}.

            ### "Data Description":
                "AU", "gaze", and "pose" belong to the visual modality and are sequential data containing the start, transition, peak, stability, and end frames.
                "text" belongs to the semantic modality.
                "audio": The raw speech signal of the participant.
                Details:
                - "AU": Refers to 17 facial Action Units (AUs) extracted from facial videos. Each AU intensity ranges from 0 to 5, with 5 being the maximum.
                - "gaze": Contains 4 vectors. The first two vectors represent both eyes' gaze direction in the world coordinate system; the latter two represent gaze direction in the head coordinate system (i.e., even if the head rotates or tilts, the vectors still indicate upward gaze if the eyes look upward).
                - "pose": Contains six values: X, Y, Z for spatial position, and Rx, Ry, Rz for head rotation angles. Positions are measured in millimeters in the world coordinate system, while rotations are represented as Euler angles in radians (the correct rotation matrix can be derived as R = Rx * Ry * Rz).
                - "text": The transcribed content of the participant`s spoken response.

            ### "Task Analysis Focus":
            (Task 1) (Representation Analysis): Based on the provided data, conduct the following analysis.

            #### Visual Modality (Visual)
            (1) [Facial Expression] Subtopics (in order):
                - Facial state? <smiling, neutral, dejected>
                - Emotional activity level? <rich, moderate, dull/flat>
                - Facial vitality? <energetic, normal, fatigued/exhausted>

            (2) [Eye Features] Subtopics (in order):
                - Gaze pattern? <direct, wandering, avoidant>
                - Blink frequency? <normal, slightly low, irregular or very low>
                - Eye expressiveness? <natural variation, mildly dull, clearly dull>

            (3) [Head and Sensory Features] Subtopics (in order):
                - Head posture? <upright, slightly lowered, persistently lowered>
                - Eyebrow state? <natural, mildly furrowed, clearly furrowed>
                - Mouth corner state? <neutral, slightly downturned, markedly downturned>

            (4) [Facial Muscles] Subtopics (in order):
                - Muscle tension? <balanced, slightly relaxed, noticeably relaxed>
                - Facial muscle symmetry? <symmetric, slightly asymmetric, clearly asymmetric>
                - Emotion-related AU patterns? <normal, partially abnormal, significantly abnormal>
            #### Semantic Modality (Lexical & Text)
            (5) [Emotional Lexicon] (single item):
                - Tendency of positive vs. negative word usage: <more positive, balanced, more negative>

            (6) [Pronoun Usage] (single item):
                - Frequency of first-person pronouns? <rare, moderate, frequent>

            (7) [Content Orientation] Subtopics (in order):
                - Emotional tendency? <positive, neutral, negative>
                - Confidence level? <confident, average, unconfident>
                - Presence of self-doubt? <not present, mildly present, clearly present>
                - Immersion in past experiences? <mild, moderate, marked>
                - Mention of future expectations? <present, occasionally mentioned, not mentioned>

            (8) [Sentence Structure] Subtopics (in order):
                - Sentence complexity? <complex, normal, simple>
                - Repetition in speech? <none, mild, noticeable>
                - Expression style? <concrete, moderately abstract, abstract>

            (9) [Cognitive Style Subtopics (in order):
                - Use of extreme or absolutist words? <not present, occasionally present, frequently present>
                - Presence of ruminative thinking? <not present, mildly present, clearly present>

            #### Acoustic Modality (Speech Audio)
            (10) [Prosodic Variation] (in order)
                - Speech intonation? <varied, moderate, monotone>
                - Emotional prosody? <expressive, limited, flat>

            (11) [Vocal Energy]  (in order)
                - Vocal energy level? <high, moderate, low>
                - Perceived vocal vitality? <energetic, normal, fatigued>

            (12) [Speech Fluency] (in order)
                - Speaking rhythm? <fluent, moderate, hesitant>
                - Inter-sentence pauses? <short, moderate, long>
                - Hesitation patterns? <absent, mild, clear>

            (13) [Voice Quality]  (single item)
                - Voice clarity? <clear and stable, slightly strained, hoarse or trembling>

            (Task 2) (Summary):
                Based on the descriptive representations in Task 1, summarize this individual`s overall state in one sentence.

            (Task 3) (Judgment):
                Based on the descriptive representations from Task 1, infer whether the individual shows signs of depression.  
                - If the individual is most likely **healthy**, output "0".  
                - If the individual is most likely **depressive**, output "1".  

                **Note:** Be factual and evidence-based.  
                Do **not** assume healthiness out of empathy or social desirability; your decision should rely solely on the observed behavioral and linguistic evidence.
            """
        # Some of the provided samples may represent individuals with depression.

        content = f"""
        You are an expert in **psychological and behavioral analysis**. Provide you with visual facial behavior parameters and speech content from the interviewees, please analyze and summarize according to the task requirements.

        **Data, descriptions, and analytical focus:**  {structured_input}
        
        ### Notes:
        - Respond **strictly in English**.  
        - Each specific representation (e.g., **Facial Expression**) must contain **not exceed 30 English words**.  
        - You MUST incorporate evidence from the audio modality when performing acoustic analysis. Do NOT rely solely on text.
        - Pay attention to inconsistencies between modalities (text, visual, audio).
        - **Do not quote or copy** any raw feature values.  
        - **Only produce natural language summaries** — no JSON, parameters, or code snippets.  
        - The result should be **well-formatted, clear, and concise**.
        - If health is confirmed, output '0'; If there is a tendency towards depression, output "1". Note: Be factual.\n

        ### Output Structure
        Please strictly follow the structure below (no repetitions or omissions).  
        All field names in square brackets must remain **exactly as shown**; only replace the “XXX” after each colon with your analysis and judgment.
        - (Task 1) Specific representations of this sample:
        - [Facial Expression]: XXX;
        - [Eye Features]: XXX;
        - [Head and Sensory Features]: XXX;
        - [Facial Muscles]: XXX;
        - [Emotional Lexicon]: XXX;
        - [Pronoun Usage]: XXX;
        - [Content Orientation]: XXX;
        - [Sentence Structure]: XXX;
        - [Cognitive Style]: XXX;
        - [Prosodic Variation]: XXX;
        - [Vocal Energy]: XXX;
        - [Speech Fluency]: XXX;
        - [Voice Quality]: XXX;
        - (Task 2) [One-sentence Summary]: XXX\n
        - (Task 3) [Depression Assessment]: XXX\n

        """

        #========== 模型推理 ==========
        feature, p_label = LLM_feature_inference_formatval(content, audio_b64)

        entry = {
            "ID": folder_list[i],
            "feature_des_summ_label": feature  # 如果你希望是列表形式保存
        }
        # 写入一行 JSON
        out.write(json.dumps(entry, ensure_ascii=False) + '\n')
        print(f"------------文件 ：{folder_list[i]}初始表征写入txt")

        #========== 结果自我验证 or 重新优化 ==========
        # max_attempts = 5  # 最大尝试次数
        # attempt = 0        # 当前尝试次数
        # while attempt < max_attempts:
        #     attempt += 1

        #     content_dev = f"""
        #     You are a **mental health analysis expert** with professional knowledge in **clinical psychology** and **multimodal affective computing**.

        #     ### Input Data:
        #     - "Facial behavior parameters and semantic data": {data}
        #     - "Generated description": {feature}

        #     ### Task:
        #     Evaluate whether the provided "description" meets the following three criteria based on the data above:
        #     1. It includes all three required analytical components: **representation description**, **summary**, and **depression assessment**.  
        #     2. It accurately reflects the observable behaviors and emotional cues present in the input data.  
        #     3. Its tone and structure align with professional psychological assessment language.

        #     ### Evaluation Rule:
        #     If the description broadly corresponds to the actual data characteristics — even with minor linguistic or stylistic variations — classify it as **“Consistent Output.”**
        #     Otherwise, classify it as **“Inconsistent Output.”**

        #     ### Output Format:
        #     Provide your judgment using the following exact format, and do **not** include any additional explanation:
        #     - Validation Result: XXX
        #     (Replace “XXX” with either “Consistent Output” or “Inconsistent Output.”)
        #     """

        #     content_opt = f"""
        #     You are a **psychological health analysis assistant** specializing in **clinical psychology** and **multimodal emotion computation**.

        #     ### Task:
        #     Based on previous tasks and outputs, **refine and optimize** the given output description so that it better fulfills the analytical objectives of the task.

        #     ### Reference:
        #     - The current description to be optimized: {feature}
        #     - The original task instruction: {content}

        #     ### Optimization Goals:
        #     - Ensure the description fully covers three aspects: **representation description**, **summary**, and **depression judgment**.  
        #     - Improve logical coherence and professional tone.  
        #     - Maintain factual accuracy and consistency with the data.  

        #     ### Output Requirement:
        #     Please strictly follow the structure below (no repetitions or omissions).  
        #     All field names in square brackets must remain **exactly as shown**; only replace the “XXX” after each colon with your analysis and judgment.
        #     - （Task 1）Specific representations of this sample：
        #     - [Facial Expression]：XXX;
        #     - [Eye Features]：XXX;
        #     - [Head and Sensory Features]：XXX;
        #     - [Facial Muscles]：XXX;
        #     - [Emotional Lexicon]：XXX;
        #     - [Pronoun Usage]：XXX;
        #     - [Content Orientation]：XXX;
        #     - [Sentence Structure]：XXX;
        #     - [Cognitive Style]：XXX;
        #     - （Task 2）[One-sentence Summary]：XXX\n
        #     - （Task 3）[Depression Assessment]：XXX\n
        #     """

        #     print("准备验证面部行为参数与之前观察是否一致...") 
        #     dev_result = LLM_attempt(content_dev)

        #     match = re.search(r'Validation Result:\s*(Inconsistent Output|Consistent Output)', dev_result)                
        #     if match:
        #         result = match.group(1)
        #         if result=="Consistent Output" and 'XXX' not in feature:
        #             print('-----------------')
        #             print("✅ 经验证，模型推理涵盖三个任务并大体与实际一致")
        #             break
        #         else:
        #             print('-----------------')
        #             print("❌ ，输出不一致，模型继续优化输出：") 
        #             feature_opt = LLM_attempt(content_opt) 
        #             print(feature_opt)
        #             similarity = SequenceMatcher(None, feature, feature_opt).ratio()

        #             if similarity > 0.9:
        #                 print('-----------------')
        #                 print("❌❌ 与上一次输出高度相似，优化停止")
        #                 break

        #             else:
        #                 print('-----------------')
        #                 print("✅✅ ，与上一次输出不一致，模型优化成立：")   
        #                 feature = feature_opt
        #     else:
        #             print('-----------------')
        #             print("❌未找到模型判断的结果，直接优化")
        #             feature_opt = LLM_attempt(content_opt) 
        #             print(feature_opt)

        #             similarity = SequenceMatcher(None, feature, feature_opt).ratio()

        #             if similarity > 0.9:
        #                 print('-----------------')
        #                 print("❌❌ 与上一次输出高度相似，优化停止")
        #                 break

        #             else:
        #                 print('-----------------')
        #                 print("✅✅ ，与上一次输出描述不一致，模型优化成立：")   
        #                 feature = feature_opt
        # else:
        #     print('-----------------\n')
        #     print("⏹️ 达到最大尝试次数，优化停止")


        content_opt = f"""
        You are an expert in **psychological and behavioral analysis**. 
        Your previous prediction did not accurately reflect the individual's actual situation.  
        The previous prediction was: {feature}

        **Data, descriptions, and analytical focus:**  
        {structured_input}

        ### Instructions for Regeneration:

        ### Notes:
        - Respond **strictly in English**.  
        - Each specific representation (e.g., **Facial Expression**) must contain **not exceed 30 English words**.  
        - **Do not quote or copy** any raw feature values.  
        - **Only produce natural language summaries** — no JSON, parameters, or code snippets.  
        - The result should be **well-formatted, clear, and concise**.
        - If health is confirmed, output '0'; If there is a tendency towards depression, output "1". Note: Be factual.\n"

        ### Output Structure
        Please strictly follow the structure below (no repetitions or omissions).  
        All field names in square brackets must remain **exactly as shown**; only replace the “XXX” after each colon with your analysis and judgment.
        - (Task 1) Specific representations of this sample:
        - [Facial Expression]: XXX;
        - [Eye Features]: XXX;
        - [Head and Sensory Features]: XXX;
        - [Facial Muscles]: XXX;
        - [Emotional Lexicon]: XXX;
        - [Pronoun Usage]: XXX;
        - [Content Orientation]: XXX;
        - [Sentence Structure]: XXX;
        - [Cognitive Style]: XXX;
        - [Prosodic Variation]: XXX;
        - [Vocal Energy]: XXX;
        - [Speech Fluency]: XXX;
        - [Voice Quality]: XXX;
        - (Task 2) [One-sentence Summary]: XXX\n
        - (Task 3) [Depression Assessment]: XXX\n
        """

        # 获取真实label
        t_label = label_dict[int(folder_list[i].split('_')[0])]        
        content_dev = f"""
        You are an expert in **psychological and behavioral analysis**. 

        The previous predictions failed to correctly determine the depression label. 
        Here is the ground truth label for this sample: {t_label}  

        **Data, descriptions, and analytical focus:**  
        {structured_input}

        ### Instructions for Regeneration:

        1. Task 1 (Specific representations) must be derived **only from the provided AU, gaze, pose, audio,and text content**.  
        - Base your analysis on observable features.  
        - You may refer to the true depression label for consistency checking, but do NOT generate Task 1 content purely based on the label.
        2. Task 2 (One-sentence Summary) must summarize the **observed behavior and semantic cues only**.  
        - Avoid making it match the label mechanically.
        3. Task 3 (Depression Assessment):
        - You MUST output the true label exactly: {t_label}.
        4.Output Structure
        Please strictly follow the structure below (no repetitions or omissions).  
        All field names in square brackets must remain **exactly as shown**; only replace the “XXX” after each colon with your analysis and judgment.
        - (Task 1) Specific representations of this sample:
            - [Facial Expression]: XXX;
            - [Eye Features]: XXX;
            - [Head and Sensory Features]: XXX;
            - [Facial Muscles]: XXX;
            - [Emotional Lexicon]: XXX;
            - [Pronoun Usage]: XXX;
            - [Content Orientation]: XXX;
            - [Sentence Structure]: XXX;
            - [Cognitive Style]: XXX;
            - [Prosodic Variation]: XXX;
            - [Vocal Energy]: XXX;
            - [Speech Fluency]: XXX;
            - [Voice Quality]: XXX;
        - (Task 2) [One-sentence Summary]: XXX
        - (Task 3) [Depression Assessment]: XXX

        **Important Notes:**
        - Do NOT quote or copy raw feature values.  
        - Only produce natural language summaries for Task 1 and Task 2.  
        - Task 3 must match the provided label exactly.  
        - Respond strictly in English.  
        - Keep the output **concise, clear, and well-formatted**.  
        - Only replace “XXX” with analysis or judgment; do not modify the structure.
        """


        # #========== 预测结果验证 和 重新优化 ==========
        max_retry = 1  # 最多再优化 1 次

        for attempt in range(max_retry + 1):  # 包含初次预测
            if p_label == t_label:
                print(f"✅ 预测正确（第 {attempt + 1} 次尝试）")
                break

            if attempt < max_retry:
                print(f"❌ 第 {attempt + 1} 次不正确，重新优化 LLM")
                feature, p_label = LLM_feature_inference_formatval(content_opt, audio_b64)
            else:
                # 超过最大重试次数，或者最后一次仍不一致
                print(f"❌ 第 {attempt + 1} 次不正确，超过最大尝试次数或仍不正确，使用真实标签优化")
                feature, p_label = LLM_feature_inference_formatval(content_dev, audio_b64)



        entry = {
            "ID": folder_list[i],
            "feature_des_summ_label": feature  # 如果你希望是列表形式保存
        }
        # 写入一行 JSON
        out1.write(json.dumps(entry, ensure_ascii=False) + '\n')
        print(f"------------文件 ：{folder_list[i]}优化验证表征写入txt")


