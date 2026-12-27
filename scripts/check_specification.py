from pathlib import Path


REQUIRED = (
    "README.md", "SPECIFICATIONS.md", "ARCHITECTURE.md", "DEV_PLAN.md",
    "TODO.md", "AGENTS.md", "CLAUDE.md", "docs/VALIDATION.md",
    "docs/USER_EXPERIENCE.md", "docs/DEPENDENCIES.md",
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    for relative in REQUIRED:
        text = (root / relative).read_text(encoding="utf-8")
        if not text.strip() or not text.startswith("# "):
            raise ValueError(f"Missing document heading: {relative}")
    print("Repository document checks passed")


if __name__ == "__main__":
    main()
