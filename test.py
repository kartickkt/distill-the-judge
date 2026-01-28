import json
from collections import Counter

c = Counter()
for line in open("datasets/v12-schema2/train.jsonl"):
    rec = json.loads(line)
    label = json.loads(rec["completion"].replace("<|eos|>", ""))["primary"]
    c[label] += 1

print(c)