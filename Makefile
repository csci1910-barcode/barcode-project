#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = barcode-project
PYTHON_VERSION = 3.10
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format



## Run tests
.PHONY: test
test:
	python -m pytest tests


## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	@bash -c "if [ ! -z `which virtualenvwrapper.sh` ]; then source `which virtualenvwrapper.sh`; mkvirtualenv $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); else mkvirtualenv.bat $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); fi"
	@echo ">>> New virtualenv created. Activate with:\nworkon $(PROJECT_NAME)"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


# Data and trained weights are not in git; they are assets of the v2-files GitHub release.
RELEASE = https://github.com/csci1910-barcode/barcode-project/releases/download/v2-files

## Download the data (Roboflow export, split v2, lab shelf, 57 SKU-110K shelves) -> data/ (430 MB)
.PHONY: data
data:
	curl -L --fail -o data-v2.zip $(RELEASE)/data-v2.zip
	unzip -oq data-v2.zip && rm data-v2.zip


## Rebuild the SKU-110K download from a fresh Ultralytics export (18 GB; only to redo the selection)
.PHONY: sku110k
sku110k: requirements
	$(PYTHON_INTERPRETER) -m barcode.dataset


## Checkpoint pipeline: raw data -> fixed split v2 -> validation baselines, 3 seeds (~15 min, CPU)
.PHONY: checkpoint
checkpoint:
	$(PYTHON_INTERPRETER) -m barcode.split
	$(PYTHON_INTERPRETER) -m barcode.modeling.baselines --split val --seeds 0,1,2 \
		--out-name checkpoint_baselines_val


## RF-DETR training environment .venv-rfdetr (rfdetr[train] brings OpenCV 5, which baselines.py cannot use)
.PHONY: rfdetr-env
rfdetr-env:
	python3.10 -m venv .venv-rfdetr
	.venv-rfdetr/bin/pip install "rfdetr[train]==1.12.1" "torch==2.14.1" "torchvision==0.29.2" \
		-e . loguru typer python-dotenv


## Train the three new detectors on split v2, one GPU job at a time (needs `make rfdetr-env`)
.PHONY: train-models
train-models:
	$(PYTHON_INTERPRETER) -m barcode.modeling.detectors train yolo11m
	.venv-rfdetr/bin/python -m barcode.modeling.train_rfdetr small
	$(PYTHON_INTERPRETER) -m barcode.modeling.detectors train rtdetr-l


## Download every trained checkpoint behind the report (20 runs) -> runs/detect/ (760 MB)
.PHONY: weights
weights:
	curl -L --fail -o weights-v2.zip $(RELEASE)/weights-v2.zip
	unzip -oq weights-v2.zip && rm weights-v2.zip


## Score every trained detector on the validation split -> reports/deep_models_val*.csv
.PHONY: compare-models
compare-models:
	$(PYTHON_INTERPRETER) -m barcode.modeling.detectors compare


## Local web demo of the detectors, at http://127.0.0.1:8000
.PHONY: app
app:
	$(PYTHON_INTERPRETER) -m barcode.app.server


#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
