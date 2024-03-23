# Contributing to QuantSpectre

Thank you for your interest in contributing. This project is a statistics portfolio piece, but contributions that improve rigour, clarity, or correctness are welcome.

---

## Development Setup

```bash
git clone https://github.com/YOUR_USERNAME/quant-spectre.git
cd quant-spectre
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Pipeline

```bash
python run.py                # Simulated data (default)
python run.py --live         # Real Yahoo Finance data
python run.py --skip-kalman  # Faster execution
```

## Running Tests

```bash
python stats_validation.py   # Statistical test battery
python run.py                # Full integration test
```

---

## Pull Request Guidelines

1. **Statistical correctness is paramount.** Every new statistical method must include:
   - A clear statement of the null and alternative hypotheses
   - Plain-language interpretation of results
   - References to the relevant academic literature

2. **Code style** — Follow existing conventions:
   - Type hints on all function signatures
   - NumPy-style docstrings in every public function
   - Functions return dictionaries with `interpretation` or `conclusion` string fields
   - Warning suppression via `warnings.catch_warnings()` for expected library warnings

3. **No look-ahead bias** — Statistical models must be estimated on in-sample data only. The hedge ratio or any model parameter derived from the full dataset creates a forward-looking bias that invalidates the backtest.

4. **Documentation** — Update the relevant markdown file if you change behaviour:
   - `README.md` for user-facing changes
   - `MATHS.md` for new mathematical derivations
   - `ARCHITECTURE.md` for structural changes
   - `CHANGELOG.md` for version tracking

5. **One commit per logical change** — Keep the git history clean.

---

## Branch Naming

- `feat/short-description` — new features
- `fix/short-description` — bug fixes
- `docs/short-description` — documentation only
- `chore/short-description` — maintenance

---

## Code of Conduct

Be respectful. This is an academic project — discussions should be evidence-based and constructive.

---

## Questions?

Open an issue or reach out via the repository.
