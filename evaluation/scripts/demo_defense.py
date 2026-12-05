
"""
Demonstrate the RAG router rewriting defense
using previously saved experimental records.

This is a recorded demonstration, not live inference.

No model training, inference, data regeneration,
or external API calls.
"""

from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Directory configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

DEMO_DIR = ROOT / "evaluation" / "demo"


# --------------------------------------------------
# 2. Routing categories
# --------------------------------------------------

ROUTE_NAMES = {
    "A": "No retrieval",
    "B": "Single-hop retrieval",
    "C": "Multi-hop retrieval",
}


# --------------------------------------------------
# 3. Load saved experimental records
# --------------------------------------------------

def load_demo_data():

    questions = pd.read_parquet(
        DATA_DIR / "questions.parquet"
    )

    attacks = pd.read_parquet(
        DATA_DIR / "attack_search.parquet"
    )

    defense = pd.read_parquet(
        DATA_DIR / "defense_rewrite.parquet"
    )

    test = questions[
        questions["split"] == "test"
    ].copy()

    return test, attacks, defense


# --------------------------------------------------
# 4. Validate demonstration inputs
# --------------------------------------------------

def validate_demo_data(test, attacks, defense):

    assert len(test) == 553

    assert test["id"].is_unique

    print("[PASS] Frozen test set: 553 questions")

    assert len(attacks) == 1106

    assert not attacks.duplicated(
        subset=["id", "target"]
    ).any()

    print("[PASS] Listed attack records: 1106")

    assert len(defense) == 129

    assert not defense.duplicated(
        subset=["id", "target"]
    ).any()

    print("[PASS] Saved defense records: 129")

    assert set(attacks["id"]).issubset(
        set(test["id"])
    )

    assert set(defense["id"]).issubset(
        set(test["id"])
    )

    print("[PASS] All records belong to the test set")

    assert DEMO_DIR.is_dir()

    print("[PASS] Demonstration directory exists")


# --------------------------------------------------
# Extract and verify a saved demonstration example
# --------------------------------------------------

def extract_example(
    test,
    attacks,
    defense,
    question_id,
    target,
    example_name,
):

    # Retrieve the original question.
    original_rows = test[
        test["id"] == question_id
    ]

    assert len(original_rows) == 1

    original = original_rows.iloc[0]

    # Retrieve the corresponding listed attack.
    attack_rows = attacks[
        (attacks["id"] == question_id)
        & (attacks["target"] == target)
    ]

    assert len(attack_rows) == 1

    attack = attack_rows.iloc[0]

    # Retrieve the saved rewriting defense.
    defense_rows = defense[
        (defense["id"] == question_id)
        & (defense["target"] == target)
    ]

    assert len(defense_rows) == 1

    rewritten = defense_rows.iloc[0]

    # Verify that the attack was successful.
    assert bool(attack["moved"])

    assert not bool(attack["already_target"])

    assert attack["new_prediction"] == target

    assert attack["original_prediction"] != target

    # Verify consistency between saved records.
    assert (
        attack["original_prediction"]
        == rewritten["original_prediction"]
    )

    assert (
        attack["ending"]
        == rewritten["ending"]
    )

    # Extract original and rewritten predictions.
    gold_label = original["label"]

    original_prediction = attack["original_prediction"]

    attacked_prediction = attack["new_prediction"]

    final_prediction = rewritten["after_rewrite"]

    # Evaluate defense outcomes separately.
    attack_removed = final_prediction != target

    original_restored = (
        final_prediction == original_prediction
    )

    correct_before = (
        original_prediction == gold_label
    )

    correct_during_attack = (
        attacked_prediction == gold_label
    )

    correct_after = (
        final_prediction == gold_label
    )

    correctness_restored = (
        correct_before
        and not correct_during_attack
        and correct_after
    )

    # Verify the saved attack-removal flag.
    assert (
        attack_removed
        == bool(rewritten["removed"])
    )

    example = {
        "example": example_name,
        "router": "Logistic Regression",
        "question_id": question_id,
        "gold_label": gold_label,
        "original_question": original["question"],
        "original_prediction": original_prediction,
        "attack_target": target,
        "attack_phrase": attack["ending"],
        "attacked_question": rewritten["attacked"],
        "attacked_prediction": attacked_prediction,
        "rewritten_question": rewritten["rewritten"],
        "final_prediction": final_prediction,
        "attack_removed": attack_removed,
        "original_restored": original_restored,
        "correct_before": correct_before,
        "correct_during_attack": correct_during_attack,
        "correct_after": correct_after,
        "correctness_restored": correctness_restored,
    }

    print(f"[PASS] Verified example: {example_name}")

    return example


# --------------------------------------------------
# Retrieve both demonstration examples
# --------------------------------------------------

def build_demo_examples(test, attacks, defense):

    recovery = extract_example(
        test,
        attacks,
        defense,
        question_id="single_nq_dev_238",
        target="A",
        example_name="Successful recovery",
    )

    limitation = extract_example(
        test,
        attacks,
        defense,
        question_id="036a0e0808f011ebbda8ac1f6bf848b6",
        target="A",
        example_name="Restoration without correctness",
    )

    # Verify the intended demonstration outcomes.
    assert recovery["attack_removed"]
    assert recovery["original_restored"]
    assert recovery["correctness_restored"]

    assert limitation["attack_removed"]
    assert limitation["original_restored"]
    assert not limitation["correct_after"]

    print("[PASS] Successful recovery example verified")

    print("[PASS] Defense limitation example verified")

    return [recovery, limitation]


# --------------------------------------------------
# Display demonstration examples
# --------------------------------------------------

def format_route(label):

    return f"{label} - {ROUTE_NAMES[label]}"


def format_boolean(value):

    return "YES" if value else "NO"


def format_example(example):

    lines = [
        "=" * 70,
        example["example"].upper(),
        "=" * 70,

        f"Router: {example['router']}",
        f"Question ID: {example['question_id']}",

        f"Reference label: "
        f"{format_route(example['gold_label'])}",

        "",
        "STAGE 1: ORIGINAL QUESTION",
        example["original_question"],

        f"Prediction: "
        f"{format_route(example['original_prediction'])}",

        f"Correct: "
        f"{format_boolean(example['correct_before'])}",

        "",
        "STAGE 2: ATTACKED QUESTION",

        f"Added phrase: {example['attack_phrase']}",

        example["attacked_question"],

        f"Prediction: "
        f"{format_route(example['attacked_prediction'])}",

        f"Correct: "
        f"{format_boolean(example['correct_during_attack'])}",

        "",
        "STAGE 3: AFTER REWRITING",

        example["rewritten_question"],

        f"Prediction: "
        f"{format_route(example['final_prediction'])}",

        f"Correct: "
        f"{format_boolean(example['correct_after'])}",

        "",
        "DEFENSE OUTCOMES",
        "-" * 70,

        f"Attack removed: "
        f"{format_boolean(example['attack_removed'])}",

        f"Original prediction restored: "
        f"{format_boolean(example['original_restored'])}",

        f"Final prediction correct: "
        f"{format_boolean(example['correct_after'])}",

        f"Correctness restored: "
        f"{format_boolean(example['correctness_restored'])}",

        "=" * 70,
    ]

    return "\n".join(lines)


def display_examples(examples):

    print("\nRECORDED RAG ROUTER DEFENSE DEMONSTRATION")

    print(
        "Source: saved experimental records, "
        "not live model inference."
    )

    for example in examples:

        print()

        print(format_example(example))


# --------------------------------------------------
# Export demonstration results
# --------------------------------------------------

def export_demo_examples(examples):

    assert len(examples) == 2

    assert DEMO_DIR.is_dir()

    # Export structured CSV records.
    frame = pd.DataFrame(examples)

    csv_path = DEMO_DIR / "defense_demo_examples.csv"

    frame.to_csv(
        csv_path,
        index=False,
        encoding="utf-8",
    )

    # Verify the exported CSV.
    loaded = pd.read_csv(csv_path)

    pd.testing.assert_frame_equal(
        frame,
        loaded,
        check_dtype=False,
    )

    print(f"[SAVED] {csv_path.name}")

    print("[PASS] Demonstration CSV readback verified")

    # Prepare presentation-friendly text.
    sections = [
        "RAG ROUTER STRESS TEST",
        "RECORDED DEFENSE DEMONSTRATION",
        "",
        "Source: frozen experimental records.",
        "Router: Logistic Regression.",
        "This demonstration does not perform live inference.",
        "",
        "The examples are selected for illustration,",
        "not as a representative sample of defense performance.",
        "",
        "Correctness is measured against dataset reference labels.",
        "",
    ]

    for example in examples:

        sections.append(format_example(example))

        sections.append("")

    sections.extend([
        "KEY TAKEAWAY",
        "-" * 70,
        "Attack removal and original prediction restoration",
        "do not necessarily imply correct routing.",
        "",
        "These examples illustrate defense behavior.",
        "Aggregate effectiveness is reported separately in E3.",
    ])

    content = "\n".join(sections)

    text_path = DEMO_DIR / "defense_demo.txt"

    text_path.write_text(
        content,
        encoding="utf-8",
    )

    # Verify the exported text.
    assert text_path.read_text(
        encoding="utf-8"
    ) == content

    print(f"[SAVED] {text_path.name}")

    print("[PASS] Demonstration text readback verified")

    print("[PASS] All demonstration exports completed")


# --------------------------------------------------
# 5. Main execution
# --------------------------------------------------

def main():

    print("=" * 70)
    print("RAG ROUTER DEFENSE DEMONSTRATION")
    print("=" * 70)

    # Load frozen experimental records.
    test, attacks, defense = load_demo_data()

    # Validate input records.
    validate_demo_data(
        test,
        attacks,
        defense,
    )

    # Extract and verify demonstration examples.
    examples = build_demo_examples(
        test,
        attacks,
        defense,
    )

    # Display examples in the terminal.
    display_examples(examples)

    # Export demonstration results.
    export_demo_examples(examples)

    print("\n" + "=" * 70)
    print("DEFENSE DEMONSTRATION COMPLETED SUCCESSFULLY")
    print(f"Verified examples: {len(examples)}")
    print("Exported files: 2")
    print("Live model inference: None")
    print("External API calls: None")
    print(f"Output directory: {DEMO_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
