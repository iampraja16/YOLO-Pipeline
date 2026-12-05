SHELL := bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help

# Target server — override with: make <target> SERVER=jmto_lab
SERVER ?= jmto_lab

_profile := deploy/server-profiles/$(SERVER).env

_server_host = $(shell set -a && source $(_profile) && echo $$SERVER_HOST)

# ─────────────────────────────────────────────────────────────────────────────

.PHONY: help sync train pull shell logs status reformat-cvat merge-datasets infer-cvat to-cvat package-cvat

help:
	@echo "YOLO-Pipeline — training toolkit"
	@echo ""
	@echo "  SERVER=$(SERVER)  ($(if $(_server_host),$(_server_host),set in $(_profile)))"
	@echo ""
	@echo "  make sync                       Rsync code + configs to SERVER"
	@echo "  make train                      Interactive training wizard (dataset → model → train → pull)"
	@echo "  make to-cvat INPUT=path [OUTPUT=path] [NAMES=...]   Package labeled images to CVAT YOLO 1.1 format"
	@echo "  make reformat-cvat INPUT=path   Convert CVAT export to standard Ultralytics YOLO format"
	@echo "  make merge-datasets SRC1=path SRC2=path OUTPUT=path   Merge two datasets (incremental aggregation)"
	@echo "  make infer-cvat PROJECT=name INPUT=path [OUTPUT=path] [CONF=0.25]   Fast GPU inference on server & export to CVAT"
	@echo "  make logs PROJECT=name          Tail live training logs on SERVER"
	@echo "  make status                     List active training tmux sessions"
	@echo "  make pull PROJECT=name          Pull output/PROJECT from server to local output/"
	@echo "  make shell                      Open bash on SERVER in project dir"
	@echo ""
	@echo "  Override server: make sync SERVER=jmto_lab"

# ── Sync code to server ───────────────────────────────────────────────────────

sync:
	set -a && source $(_profile) && \
	ssh $$APP_USER@$$SERVER_HOST "mkdir -p $$PROJECT_DIR $$DATASET_DIR $$OUTPUT_DIR" && \
	rsync -avz --no-owner --no-group --delete \
	  --exclude='__pycache__' --exclude='*.pyc' \
	  --exclude='.git' --exclude='.venv' --exclude='venv' \
	  --exclude='Lib/' --exclude='Include/' --exclude='share/' \
	  --exclude='.dvc' --exclude='graphify-out' \
	  --exclude='runs/' --exclude='output/' \
	  --exclude='*.pt' --exclude='*.onnx' --exclude='*.engine' \
	  --exclude='dataset-test/' --exclude='output_images/' \
	  --exclude='checkpoints/' \
	  --exclude='*.exe' --exclude='*.bat' \
	  /mnt/d/PEMROGRAMAN/YOLO-Pipeline/ \
	  $$APP_USER@$$SERVER_HOST:$$PROJECT_DIR/

# ── Interactive wizard: dataset → model → config → train → pull ───────────────

train:
	powershell.exe -ExecutionPolicy Bypass -File "$$(wslpath -w $(CURDIR)/make.ps1)"

INPUT ?= __unset__
OUTPUT ?= __unset__
NAMES ?= __unset__

# ── Package Labeled Images to CVAT Format ─────────────────────────────────────
# Usage: make to-cvat INPUT="D:/path/to/images" [OUTPUT="D:/path/to/cvat_out"] [NAMES="car,bus,truck"]

to-cvat package-cvat:
	@[ -n "$(INPUT)" ] && [ "$(INPUT)" != "__unset__" ] || { echo "Usage: make to-cvat INPUT=\"<path>\" [OUTPUT=\"<path>\"] [NAMES=\"car,bus,truck\"]"; exit 1; }
	@_in=$$(case "$(INPUT)" in [A-Za-z]:*|\\\\*) wslpath -u "$(INPUT)" 2>/dev/null || echo "$(INPUT)" ;; *) echo "$(INPUT)" ;; esac) && \
	 _out=$$(case "$(OUTPUT)" in ""|__unset__) echo "$$_in/cvat_package" ;; [A-Za-z]:*|\\\\*) wslpath -u "$(OUTPUT)" 2>/dev/null || echo "$(OUTPUT)" ;; *) echo "$(OUTPUT)" ;; esac) && \
	 _names_flag=$$(case "$(NAMES)" in ""|__unset__) echo "" ;; *) echo "--names \"$(NAMES)\"" ;; esac) && \
	python3 scripts/package_cvat.py --input "$$_in" --output "$$_out" $$_names_flag

# ── Reformat CVAT Dataset ─────────────────────────────────────────────────────
# Usage: make reformat-cvat INPUT="C:/path/to/cvat_export" [OUTPUT="D:/data/out"]

reformat-cvat:
	@[ -n "$(INPUT)" ] && [ "$(INPUT)" != "__unset__" ] || { echo "Usage: make reformat-cvat INPUT=\"/mnt/c/... or C:/...\" [OUTPUT=\"...\"]"; exit 1; }
	@_in=$$(case "$(INPUT)" in [A-Za-z]:*|\\\\*) wslpath -u "$(INPUT)" 2>/dev/null || echo "$(INPUT)" ;; *) echo "$(INPUT)" ;; esac) && \
	 _out=$$(case "$(OUTPUT)" in ""|__unset__) echo "$(CURDIR)/dataset_reformatted" ;; [A-Za-z]:*|\\\\*) wslpath -u "$(OUTPUT)" 2>/dev/null || echo "$(OUTPUT)" ;; *) echo "$(OUTPUT)" ;; esac) && \
	python3 scripts/reformat_cvat.py --input "$$_in" --output "$$_out"

# ── Merge Datasets (incremental aggregation) ──────────────────────────────────
# Usage: make merge-datasets SRC1="path/old" SRC2="path/new" OUTPUT="path/merged"

SRC1 ?= __unset__
SRC2 ?= __unset__

merge-datasets:
	@[ -n "$(SRC1)" ] && [ "$(SRC1)" != "__unset__" ] || { echo "Usage: make merge-datasets SRC1=\"<old>\" SRC2=\"<new>\" OUTPUT=\"<merged>\""; exit 1; }
	@[ -n "$(SRC2)" ] && [ "$(SRC2)" != "__unset__" ] || { echo "Usage: make merge-datasets SRC1=\"<old>\" SRC2=\"<new>\" OUTPUT=\"<merged>\""; exit 1; }
	@[ -n "$(OUTPUT)" ] && [ "$(OUTPUT)" != "__unset__" ] || { echo "Usage: make merge-datasets SRC1=\"<old>\" SRC2=\"<new>\" OUTPUT=\"<merged>\""; exit 1; }
	@_s1=$$(case "$(SRC1)" in [A-Za-z]:*|\\\\*) wslpath -u "$(SRC1)" 2>/dev/null || echo "$(SRC1)" ;; *) echo "$(SRC1)" ;; esac) && \
	 _s2=$$(case "$(SRC2)" in [A-Za-z]:*|\\\\*) wslpath -u "$(SRC2)" 2>/dev/null || echo "$(SRC2)" ;; *) echo "$(SRC2)" ;; esac) && \
	 _out=$$(case "$(OUTPUT)" in [A-Za-z]:*|\\\\*) wslpath -u "$(OUTPUT)" 2>/dev/null || echo "$(OUTPUT)" ;; *) echo "$(OUTPUT)" ;; esac) && \
	python3 scripts/merge_datasets.py --src1 "$$_s1" --src2 "$$_s2" --output "$$_out"

# ── Headless Server Inference to CVAT Format ──────────────────────────────────
# Usage: make infer-cvat PROJECT=vehiclePlateDetection INPUT="D:/path/to/raw_images" [OUTPUT="D:/path/to/detections"] [CONF=0.25] [WEIGHTS=path/to/best.pt]

CONF ?= 0.25
WEIGHT ?=
WEIGHTS ?= $(if $(WEIGHT),$(WEIGHT),__latest__)

infer-cvat: sync
	@[ -n "$(PROJECT)" ] && [ "$(PROJECT)" != "__unset__" ] || { echo "Usage: make infer-cvat PROJECT=<name> INPUT=\"<path>\" [OUTPUT=\"<path>\"] [CONF=0.25]"; exit 1; }
	@[ -n "$(INPUT)" ] && [ "$(INPUT)" != "__unset__" ] || { echo "Usage: make infer-cvat PROJECT=<name> INPUT=\"<path>\" [OUTPUT=\"<path>\"] [CONF=0.25]"; exit 1; }
	set -a && source $(_profile) && \
	_wsl_input=$$(case "$(INPUT)" in [A-Za-z]:*|\\\\*) wslpath -u "$(INPUT)" 2>/dev/null || echo "$(INPUT)" ;; *) echo "$(INPUT)" ;; esac) && \
	_wsl_output=$$(case "$(OUTPUT)" in ""|__unset__) echo "$$_wsl_input/detections" ;; [A-Za-z]:*|\\\\*) wslpath -u "$(OUTPUT)" 2>/dev/null || echo "$(OUTPUT)" ;; *) echo "$(OUTPUT)" ;; esac) && \
	[ -n "$$_wsl_input" ] && [ -d "$$_wsl_input" ] || { echo "Error: INPUT directory not found or empty: '$$_wsl_input'"; exit 1; } && \
	_remote_raw="$$DATASET_DIR/raw_images/$(PROJECT)" && \
	_remote_out="/tmp/yolo_detections_$(PROJECT)" && \
	echo "-> Syncing raw images to server ($$_remote_raw)..." && \
	ssh $$APP_USER@$$SERVER_HOST "mkdir -p $$_remote_raw $$_remote_out" && \
	{ rsync -avz --no-owner --no-group --delete --exclude='*_plate_*' "$$_wsl_input/" "$$APP_USER@$$SERVER_HOST:$$_remote_raw/" || [ $$? -eq 23 ]; } && \
	echo "-> Running fast GPU inference on server..." && \
	ssh -t $$APP_USER@$$SERVER_HOST "source ~/miniconda3/bin/activate pothole-yolo && cd $$PROJECT_DIR && \
	  _w=\"$(WEIGHTS)\"; \
	  if [ \"\$$_w\" = \"__latest__\" ]; then \
	    _w=\$$(find $$OUTPUT_DIR/$(PROJECT)/finetune -name 'best.pt' 2>/dev/null | sort | tail -n 1); \
	    if [ -z \"\$$_w\" ]; then _w=\$$(find $$OUTPUT_DIR/$(PROJECT)/pretrain -name 'best.pt' 2>/dev/null | sort | tail -n 1); fi; \
	    if [ -z \"\$$_w\" ]; then _w=\$$(find $$OUTPUT_DIR/$(PROJECT) -name 'best.pt' 2>/dev/null | sort | tail -n 1); fi; \
	  fi; \
	  [ -n \"\$$_w\" ] || { echo 'Error: No best.pt found for project $(PROJECT)'; exit 1; }; \
	  echo 'Using latest model weights: ' \$$_w; \
	  python scripts/infer_cvat.py --weights \"\$$_w\" --source \"$$_remote_raw\" --output \"$$_remote_out\" --conf $(CONF) --batch 32" && \
	echo "-> Pulling CVAT pre-annotation package to lokal ($$_wsl_output)..." && \
	mkdir -p "$$_wsl_output" && \
	{ rsync -avz --no-owner --no-group --delete "$$APP_USER@$$SERVER_HOST:$$_remote_out/" "$$_wsl_output/" || [ $$? -eq 23 ]; } && \
	ssh $$APP_USER@$$SERVER_HOST "rm -rf $$_remote_out" && \
	echo "" && \
	echo "All done! CVAT pre-annotations ready at: $$_wsl_output"

# ── Monitor logs ──────────────────────────────────────────────────────────────
# Usage: make logs PROJECT=my_project

logs:
	@[ "$(PROJECT)" != "__unset__" ] || { echo "Usage: make logs PROJECT=<name>"; exit 1; }
	set -a && source $(_profile) && \
	ssh -t $$APP_USER@$$SERVER_HOST "tmux attach-session -t train-$(PROJECT) 2>/dev/null || tail -f $$OUTPUT_DIR/$(PROJECT)/train.log"

# ── Status ────────────────────────────────────────────────────────────────────

status:
	set -a && source $(_profile) && \
	ssh $$APP_USER@$$SERVER_HOST "tmux ls 2>/dev/null || echo 'No active tmux sessions.'"

PROJECT ?= __unset__

pull:
	@[ "$(PROJECT)" != "__unset__" ] || { echo "Usage: make pull PROJECT=<name>"; exit 1; }
	set -a && source $(_profile) && \
	mkdir -p output/$(PROJECT) && \
	rsync -avz --no-owner --no-group --delete \
	  --exclude='detections' \
	  $$APP_USER@$$SERVER_HOST:$$OUTPUT_DIR/$(PROJECT)/ \
	  /mnt/d/PEMROGRAMAN/YOLO-Pipeline/output/$(PROJECT)/

# ── Shell on server ───────────────────────────────────────────────────────────

shell:
	set -a && source $(_profile) && \
	ssh -t $$APP_USER@$$SERVER_HOST "cd $$PROJECT_DIR && bash"

.PHONY: tui
tui:
	python3 -m src.app tui
