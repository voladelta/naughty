"""Run the bundled point-in-time candidate through the shared frozen evaluator.

Use evaluate_pit.py --check-only for preflight, or evaluate_pit.py OUTPUT for
an unjournaled trial. For journaled research use campaign.py init pit_strategy.py.
"""

from pathlib import Path

from evaluate import main

if __name__ == "__main__":
    main(candidate=Path(__file__).with_name("pit_strategy.py"))
