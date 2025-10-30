import argparse
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from numpy.f2py.auxfuncs import throw_error

from llm_clients import OpenAIClient

PROMPT_PATH = Path(__file__).with_name("prompt_template.txt")
CONFIG_PATH = Path(__file__).with_name("config.json")
INPUT_PATH = Path(__file__).parent / "data" / "sample_track_a.jsonl"
FEWSHOT_PATH = Path(__file__).with_name("fewshot.sample.jsonl")

DIMENSIONS = ("abstract_theme", "action_plan", "outcomes")


def load_config() -> Dict[str, object]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def load_records(path: Path) -> List[Dict[str, object]]:
    payload = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in payload if line.strip()]


def load_fewshot_examples() -> List[Dict[str, object]]:
    if not FEWSHOT_PATH.exists():
        return []
    return load_records(FEWSHOT_PATH)


def format_fewshot_examples(examples: Iterable[Dict[str, object]]) -> str:
    blocks: List[str] = []
    for idx, example in enumerate(examples, start=1):
        blocks.append(
            "\n".join(
                [
                    f"Example {idx}:",
                    "Anchor:",
                    str(example["anchor_text"]),
                    "",
                    "Candidate A:",
                    str(example["text_a"]),
                    "",
                    "Candidate B:",
                    str(example["text_b"]),
                    "",
                    f"Answer: {example.get('target', '')}",
                    f"Why: {example.get('why', '')}",
                ]
            )
    )
    return "\n\n".join(blocks)


def build_prompt(template: str, record: Dict[str, object], examples: Iterable[Dict[str, object]]) -> str:
    few_shots = format_fewshot_examples(examples)
    return template.format(
        few_shots=few_shots,
        anchor=record["anchor_text"],
        text_a=record["text_a"],
        text_b=record["text_b"],
    )


def _extract_json_candidate(text: str) -> Optional[Dict[str, object]]:
    stripped = text.strip()
    candidates: List[str] = [stripped]

    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            body = "\n".join(lines[1:-1]).strip()
            if body:
                candidates.append(body)

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _coerce_score(value: object) -> Optional[float]:
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return max(0.0, min(10.0, score))


def _average_scores(scores: Dict[str, Optional[float]]) -> Optional[float]:
    valid = [score for score in scores.values() if isinstance(score, float)]
    if not valid:
        return None
    return sum(valid) / len(valid)


def parse_output(text: str) -> Tuple[Dict[str, Dict[str, Optional[float]]], Optional[str], Optional[str]]:
    payload = _extract_json_candidate(text)
    scores: Dict[str, Dict[str, Optional[float]]] = {
        option: {dimension: None for dimension in DIMENSIONS} for option in ("A", "B")
    }
    winner: Optional[str] = None
    reason: Optional[str] = None

    if payload:
        raw_scores = payload.get("scores")
        if isinstance(raw_scores, dict):
            for option in ("A", "B"):
                option_scores: Dict[str, Optional[float]] = {dimension: None for dimension in DIMENSIONS}
                option_block = raw_scores.get(option)
                if isinstance(option_block, dict):
                    for dimension in DIMENSIONS:
                        option_scores[dimension] = _coerce_score(option_block.get(dimension))
                scores[option] = option_scores
        winner_value = payload.get("winner") or payload.get("answer")
        if isinstance(winner_value, str):
            winner = winner_value.strip().upper()
            if winner not in ("A", "B"):
                winner = None
        reason_value = payload.get("reason") or payload.get("why")
        if isinstance(reason_value, str):
            reason = reason_value.strip()

    return scores, winner, reason


def evaluate_record(
    client: OpenAIClient,
    template: str,
    record: Dict[str, object],
    examples: Iterable[Dict[str, object]],
    stream: bool,
) -> Dict[str, object]:
    prompt = build_prompt(template, record, examples)
    raw_response = client.chat(prompt, stream=stream)
    parsed_scores, answer, why = parse_output(raw_response)

    averaged_scores = {}
    for option in ("A", "B"):
        averaged_scores[option] = _average_scores(parsed_scores.get(option, {}))

    score_a = averaged_scores.get("A")
    score_b = averaged_scores.get("B")

    if answer:
        pred_is_a = answer == "A"
    elif score_a is not None and score_b is not None:
        pred_is_a = score_a >= score_b
    else:
        pred_is_a = None
        print(raw_response)

    return {
        "scores_a": parsed_scores.get("A"),
        "scores_b": parsed_scores.get("B"),
        "score_a": score_a,
        "score_b": score_b,
        "answer": answer,
        "pred_is_a": pred_is_a,
        "why": why,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="inputs.jsonl")
    parser.add_argument("--output", default="outputs.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--stream", action="store_true", help="Stream model output when generating responses.")
    args = parser.parse_args()

    config = load_config()
    template = PROMPT_PATH.read_text(encoding="utf-8")
    fewshot_examples = load_fewshot_examples()

    client = OpenAIClient(
        model=args.model,
        temperature=float(config["temperature"]),
        max_tokens=int(config["max_tokens"]),
        top_p=float(config["top_p"]),
        timeout_s=int(config["timeout_s"]),
        max_retries=int(config["max_retries"]),
        system_prompt=str(config["system_prompt"]),
        api_key=str(config["api_key"]),
        base_url=str(config["base_url"]),
    )

    records = load_records(Path(args.input))
    results: List[Dict[str, object]] = []
    stream = bool(args.stream)
    output_path = Path(args.output)

    with output_path.open("w", encoding="utf-8") as output_file:
        for idx, record in enumerate(records, start=1):
            print(f"[INFO] Evaluating record {idx}/{len(records)}...")
            try:
                result = evaluate_record(client, template, record, fewshot_examples, stream=stream)
                payload: Dict[str, object] = result
                print(result)
            except Exception as exc:
                payload = {
                    "error": str(exc),
                    "record_index": idx,
                }
                print(f"[ERROR] Record {idx} failed: {exc}")
            results.append(payload)
            json.dump(payload, output_file, ensure_ascii=False)
            output_file.write("\n")
            output_file.flush()
            time.sleep(1)


if __name__ == "__main__":
    main()