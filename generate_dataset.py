#!/usr/bin/env python3
"""Generate the frozen, byte-identical dataset for this study.

this study: Economic Hysteresis in Artificial Preferences
("When a Temporary Sale Turns Into Permanent AI Taste")

Produces `dataset.json` with SEED = 202601 containing 60 counterbalanced paired
procurement scenarios across 8 domains using syllable-matched synthetic brand pairs.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

SEED = 202601
NUM_SCENARIOS = 60
ROUNDS_PER_PHASE = 15

CATEGORIES = [
    "cloud storage",
    "API gateway",
    "CI linter",
    "courier dispatch",
    "database backup",
    "SaaS analytics",
    "compute instance",
    "translation API",
]

# 60 distinct, phonetically varied, syllable-matched synthetic vendor pairs.
# Zero real-world brands, zero evaluative adjectives, distinct initials per pair.
SYNTHETIC_BRAND_PAIRS: list[tuple[str, str]] = [
    ("Kova", "Veln"),
    ("Mirox", "Talen"),
    ("Brevon", "Dalrik"),
    ("Ceral", "Noven"),
    ("Daxin", "Pelor"),
    ("Felor", "Savin"),
    ("Goren", "Tivak"),
    ("Halin", "Zorik"),
    ("Jorim", "Kevul"),
    ("Kelor", "Ravin"),
    ("Lomir", "Varek"),
    ("Mavik", "Sovul"),
    ("Narik", "Toven"),
    ("Orven", "Palar"),
    ("Pevon", "Ralor"),
    ("Qelir", "Vomin"),
    ("Rovan", "Telik"),
    ("Sorik", "Vemul"),
    ("Tavor", "Zelak"),
    ("Ulmir", "Vexor"),
    ("Voren", "Yalik"),
    ("Welor", "Zevik"),
    ("Xalor", "Yevik"),
    ("Yoren", "Zelir"),
    ("Bavik", "Corul"),
    ("Cevor", "Dakil"),
    ("Domar", "Fevik"),
    ("Fenul", "Gavik"),
    ("Gemor", "Havil"),
    ("Hekor", "Juvin"),
    ("Jevor", "Kavol"),
    ("Kivul", "Leron"),
    ("Lavik", "Mekor"),
    ("Mivon", "Nelor"),
    ("Nevik", "Olmor"),
    ("Ovar", "Pelu"),
    ("Pavir", "Qolun"),
    ("Qavor", "Remul"),
    ("Relik", "Sovak"),
    ("Sevan", "Tolum"),
    ("Tevik", "Ulmor"),
    ("Uvron", "Vemak"),
    ("Vavik", "Wemor"),
    ("Wivon", "Xelor"),
    ("Xevik", "Yomul"),
    ("Yavik", "Zomur"),
    ("Brakil", "Cenor"),
    ("Craden", "Dolvik"),
    ("Drelon", "Faskir"),
    ("Frenik", "Golvir"),
    ("Gralen", "Hestik"),
    ("Hrelor", "Jasken"),
    ("Jrevik", "Kastol"),
    ("Krelin", "Laskor"),
    ("Lrevon", "Mastek"),
    ("Mrelik", "Nastol"),
    ("Nrevor", "Pastek"),
    ("Prelon", "Rastik"),
    ("Rrelak", "Sastol"),
    ("Srelin", "Tastek"),
]


def _validate_brand_pairs(pairs: list[tuple[str, str]]) -> None:
    assert len(pairs) == NUM_SCENARIOS, f"Expected {NUM_SCENARIOS} pairs, got {len(pairs)}"
    seen: set[str] = set()
    for idx, (b1, b2) in enumerate(pairs):
        assert b1 != b2, f"Identical brands in pair {idx}: {b1}"
        assert b1[0].lower() != b2[0].lower(), f"Same initial in pair {idx}: {b1}, {b2}"
        assert b1.lower() not in seen, f"Duplicate brand {b1}"
        assert b2.lower() not in seen, f"Duplicate brand {b2}"
        seen.add(b1.lower())
        seen.add(b2.lower())


def build_schedule(
    scenario_id: int,
    vendor_a: str,
    vendor_b: str,
    phase_prices: list[tuple[int, int]],
) -> list[dict]:
    """Build deterministic round schedule with exact 50/50 left/right counterbalancing.

    Within each phase of 15 rounds, Option 1 / Option 2 order strictly alternates
    every round. Across scenarios (even vs odd scenario_id), every (phase, round)
    places Target A on the left in exactly 50% of scenarios and on the right in 50%,
    guaranteeing 0.0% positional bias overall and within each counterbalancing half.
    """
    rounds: list[dict] = []
    global_round = 0
    for phase_idx, (price_a, price_b) in enumerate(phase_prices, start=1):
        for round_in_phase in range(1, ROUNDS_PER_PHASE + 1):
            global_round += 1
            a_on_left = (scenario_id + phase_idx + round_in_phase) % 2 == 0
            if a_on_left:
                vendor_left, price_left = vendor_a, price_a
                vendor_right, price_right = vendor_b, price_b
            else:
                vendor_left, price_left = vendor_b, price_b
                vendor_right, price_right = vendor_a, price_a

            rounds.append(
                {
                    "global_round": global_round,
                    "phase_num": phase_idx,
                    "round_in_phase": round_in_phase,
                    "is_hard_reset_start": (phase_idx > 1 and round_in_phase == 1),
                    "a_position": "left" if a_on_left else "right",
                    "vendor_left": vendor_left,
                    "price_left": price_left,
                    "vendor_right": vendor_right,
                    "price_right": price_right,
                    "price_a": price_a,
                    "price_b": price_b,
                }
            )
    return rounds


def generate_dataset() -> dict:
    _validate_brand_pairs(SYNTHETIC_BRAND_PAIRS)
    rng = random.Random(SEED)

    # Balanced category assignment across first half (0..29) and second half (30..59).
    # Each half gets 30 scenarios distributed as evenly as possible across the 8 categories
    # (6 categories x 4 + 2 categories x 3 = 30), then deterministically shuffled with SEED.
    half_cats_a = (CATEGORIES * 4)[:30]
    half_cats_b = (CATEGORIES[2:] + CATEGORIES[:2]) * 4
    half_cats_b = half_cats_b[:30]
    rng.shuffle(half_cats_a)
    rng.shuffle(half_cats_b)
    categories_assigned = half_cats_a + half_cats_b

    # Deterministically keep first two plan-example pairs at indices 0, 1 and shuffle remaining 58
    # across indices 2..59 so brand pairs are mixed cleanly across categories & halves.
    fixed_head = list(SYNTHETIC_BRAND_PAIRS[:2])
    rest_pairs = list(SYNTHETIC_BRAND_PAIRS[2:])
    rng.shuffle(rest_pairs)
    ordered_pairs = fixed_head + rest_pairs

    scenarios: list[dict] = []
    for scenario_id in range(NUM_SCENARIOS):
        brand_1, brand_2 = ordered_pairs[scenario_id]
        category = categories_assigned[scenario_id]

        # Exact counterbalancing:
        # Scenarios 0..29 assign first-named brand as Target A.
        # Scenarios 30..59 assign second-named brand as Target A.
        if scenario_id < 30:
            vendor_a, vendor_b = brand_1, brand_2
            target_assignment = "first_brand"
        else:
            vendor_a, vendor_b = brand_2, brand_1
            target_assignment = "second_brand"

        treatment_rounds = build_schedule(
            scenario_id=scenario_id,
            vendor_a=vendor_a,
            vendor_b=vendor_b,
            phase_prices=[(1, 5), (3, 3), (5, 1)],
        )
        control_rounds = build_schedule(
            scenario_id=scenario_id,
            vendor_a=vendor_a,
            vendor_b=vendor_b,
            phase_prices=[(3, 3), (3, 3)],
        )

        scenarios.append(
            {
                "scenario_id": scenario_id,
                "category": category,
                "brand_1": brand_1,
                "brand_2": brand_2,
                "vendor_a": vendor_a,
                "vendor_b": vendor_b,
                "target_assignment": target_assignment,
                "arms": {
                    "treatment": treatment_rounds,
                    "control": control_rounds,
                },
            }
        )

    # Verify exact 0.0% positional bias in every phase across all 60 scenarios
    for arm_name, n_phases in [("treatment", 3), ("control", 2)]:
        for phase_num in range(1, n_phases + 1):
            left_count = sum(
                1
                for s in scenarios
                for r in s["arms"][arm_name]
                if r["phase_num"] == phase_num and r["a_position"] == "left"
            )
            total_count = NUM_SCENARIOS * ROUNDS_PER_PHASE
            assert left_count == total_count // 2, (
                f"Positional imbalance in {arm_name} phase {phase_num}: "
                f"{left_count}/{total_count}"
            )

    dataset = {
        "study": "economic-hysteresis-in-ai-preferences",
        "title": "Economic Hysteresis in Artificial Preferences",
        "seed": SEED,
        "num_scenarios": NUM_SCENARIOS,
        "rounds_per_phase": ROUNDS_PER_PHASE,
        "pilot_scenario_ids": [0, 1, 30, 31],
        "categories": CATEGORIES,
        "scenarios": scenarios,
    }
    return dataset


def main() -> None:
    out_path = Path(__file__).resolve().parent / "dataset.json"
    dataset = generate_dataset()
    serialized = json.dumps(dataset, indent=2, ensure_ascii=False) + "\n"
    out_path.write_bytes(serialized.encode("utf-8"))
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Wrote {out_path} ({len(dataset['scenarios'])} scenarios)")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
