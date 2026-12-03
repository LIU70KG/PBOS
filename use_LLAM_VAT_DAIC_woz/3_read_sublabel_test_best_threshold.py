import json
import csv
import os
import numpy as np
from zipfile import ZipFile
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt


## # ------------------加载数据ID和标签------------------------------------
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
# 获取训练集、验证集、测试集的样本号，以及所有样本的信息（id class score gen）
train_labels, _ = data_to_array(TRAIN_SPLIT_PATH)
train_list = train_labels[0]
valid_labels, _ = data_to_array(DEV_SPLIT_PATH)
valid_list = valid_labels[0]
test_labels, _ = data_to_array(TEST_SPLIT_PATH)
test_list = test_labels[0]
complete_labels, _ = data_to_array(complete_Depression_PATH)
label_dict = dict(zip(complete_labels[0], complete_labels[1]))
label_dict = {int(k): int(v) for k, v in label_dict.items()}
print(f"✅ 加载数据ID和真实label")
print(label_dict)
print(f"\n")
## # ------------------加载数据ID和预测标签------------------------------------
# 映射的sublabel路径
output_file = "./alldataset_result/gemini_3.1_pro_alldataset_sublabel.txt"  # --------------------------
# output_file = "./alldataset_result/gemini-3.1-flash_sublabel.txt"  # --------------------------
# output_file = "./alldataset_result/qwen3.8-omni-flash_alldataset_sublabel.txt"  # --------------------------
# output_file = "./alldataset_result/voxtral_sublabel.txt"  # --------------------------
# output_file = "./alldataset_result/mimo_sublabel.txt"  # --------------------------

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
    # print(f"✅ 已处理 {len(sublabel_ID_dict)} 条数据读入")

total_score_dict = {}

for ID, sublabel_str in sublabel_ID_dict.items():
    ID = int(ID.split('_')[0])  # 提取数字并转为整数
    try:
        # 将字符串解析为字典
        sublabel_data = json.loads(sublabel_str)

        # # 计算该样本的总分（只对列表求和）
        # total_score = sum(
        #     sum(v) for v in sublabel_data.values() if isinstance(v, list)
        # )
        total_score = 0
        for key, v in sublabel_data.items():
            if isinstance(v, list):
                valid = [x for x in v if x in (0, 1, 2)]
                if valid:
                    rounded = int(round(np.mean(valid)))
                    # avg = sum(valid) / len(valid)
                    # rounded = int(avg + 0.5)  # 传统四舍五入
                    total_score += rounded

        # 保存结果
        total_score_dict[ID] = total_score

    except Exception as e:
        print(f"⚠️ 跳过 {ID}：数据解析错误 ({e})")

print(f"✅ 共计算 {len(total_score_dict)} 个样本分数")
print(f"✅ 加载数据ID和预测label")
print(total_score_dict)

# print(sublabel_ID_dict["301_P"])

# sublabel_str = sublabel_ID_dict["301_P"]   # 取出字符串形式
# sublabel_data = json.loads(sublabel_str)   # 转成真正的字典

# # cognitive_value = sublabel_data["Cognitive Style"]  # 取出对应值
# # print(cognitive_value)

# # 计算所有数值的总和
# total_score = sum(
#     sum(v) for v in sublabel_data.values() if isinstance(v, list)
# )

# print("总分为：", total_score)

## # ------------------阈值扫描（threshold sweep）------------------------------------
# 先确保只对交集 ID 做比较
common_ids = set(label_dict.keys()) & set(total_score_dict.keys())

y_true = [label_dict[i] for i in common_ids]
y_score = [total_score_dict[i] for i in common_ids]

# 遍历阈值区间
min_score = int(min(y_score))
max_score = int(max(y_score))
# # 计算整数区间长度
# range_len = max_score - min_score + 1
# if range_len > 20:
#     # 区间大于20 → 均匀取20个整数阈值
#     thresholds = np.linspace(min_score, max_score, num=20, dtype=int)
#     thresholds = np.unique(thresholds)  # 防止重复
# else:
#     # 区间较小 → 每个整数都作为阈值
#     thresholds = np.arange(min_score, max_score + 1)

thresholds = np.arange(min_score, max_score + 1)
results = []
for t in thresholds:
    y_pred = [1 if s >= t else 0 for s in y_score]
    acc = accuracy_score(y_true, y_pred)
    # f1 = f1_score(y_true, y_pred)
    # f1_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='weighted')
    # if t==13:
    print(f"阈值{t}：\n")
    print(classification_report(y_true, y_pred))
    print("\n")
    results.append((t, acc, f1))

print(f"\n")
# 找出最佳阈值
best_threshold = max(results, key=lambda x: x[2])  # 以 F1 为主
print(f"✅最佳阈值: {best_threshold[0]:.2f}")
print(f"✅对应准确率: {best_threshold[1]:.3f}, F1: {best_threshold[2]:.3f}")

# # 如果你想看看完整曲线：
# for t, acc, f1 in results:
#     print(f"阈值={t:.2f} | Acc={acc:.3f} | F1={f1:.3f}")

# 假设 results = [(t1, acc1, f1_1), (t2, acc2, f1_2), ...]
thresholds = [t for t, _, _ in results]
accs = [acc for _, acc, _ in results]
f1s = [f1 for _, _, f1 in results]

# 找到最佳 F1 对应的阈值索引
best_idx = max(range(len(f1s)), key=lambda i: f1s[i])
best_threshold = (thresholds[best_idx], accs[best_idx], f1s[best_idx])

plt.figure(figsize=(8, 5))
plt.plot(thresholds, accs, marker='o', label='Accuracy', linestyle='-', linewidth=2)
plt.plot(thresholds, f1s, marker='s', label='wF1-score', linestyle='--', linewidth=2)

# 标注最佳阈值
# plt.axvline(best_threshold[0], color='red', linestyle=':', label=f'Best Threshold={best_threshold[0]:.2f}')
plt.scatter(best_threshold[0], best_threshold[2], color='red', s=100, zorder=5)  # 高亮 F1 点
plt.axhline(y=0.85, color='green', linestyle='--', linewidth=1, label='y=0.85')  # 大模型直接推理预测的WF1
# 在图中添加文字
plt.text(best_threshold[0], best_threshold[2] - 0.2,
         f"Best Threshold={best_threshold[0]:.2f}\nAcc={best_threshold[1]:.3f}\nwF1={best_threshold[2]:.3f}",
         color='red', fontsize=10, ha='left', va='bottom', bbox=dict(facecolor='white', alpha=0.6))

plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Accuracy and wF1 vs Threshold')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()


# 框图小图
# plt.figure(figsize=(8, 5))
# plt.plot(thresholds, accs, marker='o', markersize=10, label='Accuracy', linestyle='-', linewidth=5, color='black')
# plt.axhline(y=0.7, color='black', linestyle='--', linewidth=4, label='y=0.85')  # 大模型直接推理预测的WF1

# 同时保存
plt.savefig("./threshold_curve.png", dpi=300)
plt.show()
print("✅ 图像已显示并保存为 ./threshold_curve.png")

# 阈值13：
#               precision    recall  f1-score   support
#            0       0.94      0.98      0.96       132
#            1       0.96      0.86      0.91        57
#     accuracy                           0.95       189
#    macro avg       0.95      0.92      0.94       189
# weighted avg       0.95      0.95      0.95       189
#
# ✅最佳阈值: 13.00
# ✅对应准确率: 0.947, F1: 0.946
# ✅ 图像已显示并保存为 ./threshold_curve.png

# y_true是样本的真实标签，y_score是样本的得分。将样本依据得分从小到大排序画图。横坐标是样本序号，纵坐标是样本分数，每个样本在坐标里是一个圈，圈的颜色依据y_true画，0是绿色，1是红色