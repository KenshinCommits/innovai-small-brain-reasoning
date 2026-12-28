import json, sys

KIT = sys.argv[1]
HELD_OUT = {"seating", "coding"}

def load(name):
    with open(f"{KIT}/data/{name}", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def save(name, rows):
    with open(name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

train = [r for r in load("train.jsonl") if r["family"] not in HELD_OUT and r["difficulty"] < 3]
dev = load("dev.jsonl")
for r in dev:
    r["split"] = "unseen" if r["family"] in HELD_OUT else "harder" if r["difficulty"] == 3 else "seen"

save("proxy_train.jsonl", train)
save("proxy_labels.jsonl", dev)
save("proxy_inputs.jsonl", [{"id": r["id"], "question": r["question"]} for r in dev])
print("train", len(train), {s: sum(r["split"] == s for r in dev) for s in ("seen", "harder", "unseen")})
