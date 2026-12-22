ROOT := $(shell pwd)
PY := $(ROOT)/.venv/bin/python

.DEFAULT_GOAL := all

.PHONY: all bootstrap-ort ddm3 ddm4 ddm4a ddmcollapsesig dw vpw08 \
        replay-paper smoke-jags test preflight

bootstrap-ort:
	$(PY) scripts/bootstrap_onnxruntime.py

preflight:
	$(PY) -m pytest tests scripts/vpw08/tests

replay-paper:
	$(PY) scripts/replay_paper.py

smoke-jags: bootstrap-ort
	$(PY) scripts/smoke_jags.py

all: ddm3 ddm4 ddmcollapsesig dw

ddm3:
	$(MAKE) -C scripts/ddm3 all

ddm4:
	$(MAKE) -C scripts/ddm4 all

ddm4a:
	$(MAKE) -C scripts/ddm4a all

ddmcollapsesig:
	$(MAKE) -C scripts/ddmcollapsesig all

dw:
	$(MAKE) -C scripts/dw all

vpw08: ddm3 ddm4 ddmcollapsesig
	$(MAKE) -C scripts/vpw08 all

test:
	$(PY) -m pytest tests scripts/vpw08/tests
