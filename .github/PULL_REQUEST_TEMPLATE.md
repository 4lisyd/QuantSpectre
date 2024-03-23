## Description

<!-- Briefly describe the change -->

## Type of Change

- [ ] New statistical method or model
- [ ] Bug fix
- [ ] Documentation
- [ ] Code quality / refactoring
- [ ] Other

## Statistical Rigour Checklist

<!-- Complete if adding or modifying a statistical method -->

- [ ] Null and alternative hypotheses stated clearly
- [ ] Plain-language interpretation of results provided
- [ ] Academic reference included in code/docstring
- [ ] No look-ahead bias (parameters estimated in-sample only)
- [ ] Edge cases handled (e.g., zero variance, insufficient data)
- [ ] Type hints and docstrings present on all public functions

## Testing

- [ ] `python run.py` runs without errors
- [ ] `python run.py --live` runs without errors (or exits gracefully)
- [ ] `python stats_validation.py` runs without errors

## Documentation

- [ ] README updated (if user-facing change)
- [ ] MATHS.md updated (if new mathematical content)
- [ ] CHANGELOG.md updated
