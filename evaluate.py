import json
from pathlib import Path

def main():
    INPUT_PATH = Path(__file__).with_name("inputs.jsonl")
    OUTPUT_PATH = Path(__file__).with_name("outputs.jsonl")
    inputs = INPUT_PATH.read_text(encoding="utf-8")
    outputs = OUTPUT_PATH.read_text(encoding="utf-8")

    total = 0
    correct = 0

    for line1, line2 in zip(inputs.splitlines(), outputs.splitlines()):
        data1 = json.loads(line1)
        data2 = json.loads(line2)
        if "pred_is_a" not in data2:
            continue
        if data2["pred_is_a"] is None:
            continue
        total += 1
        if data1["text_a_is_closer"] == data2["pred_is_a"]:
            correct += 1

    acc = (correct / total) if total else 0.0
    print(f"Correct: {correct}/{total} ({acc:.2%})")

if __name__ == "__main__":
    main()
