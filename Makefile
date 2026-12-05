.PHONY: run test clean
run:
	python -m pip install -r requirements.lock
	python -m src.cli --rows 5000 --output artifacts
test:
	python -m pip install -r requirements-dev.lock
	pytest -q
clean:
	rm -rf artifacts .pytest_cache
