.PHONY: up down logs test health seed infra agents clean

# ============================================================
# Infrastructure
# ============================================================
infra:
	docker compose up -d

infra-down:
	docker compose down

vision-server:
	docker compose up -d vision-server

# ============================================================
# Agents
# ============================================================
agents:
	docker compose -f docker-compose.yml -f docker-compose.agents.yml up -d

agents-down:
	docker compose -f docker-compose.yml -f docker-compose.agents.yml down

# ============================================================
# All services
# ============================================================
up: infra agents

down:
	docker compose -f docker-compose.yml -f docker-compose.agents.yml down

logs:
	docker compose -f docker-compose.yml -f docker-compose.agents.yml logs -f

logs-vision:
	docker compose -f docker-compose.yml -f docker-compose.agents.yml logs -f vision-agent vision-server

logs-fetcher:
	docker compose -f docker-compose.yml -f docker-compose.agents.yml logs -f fetcher-agent

logs-router:
	docker compose -f docker-compose.yml -f docker-compose.agents.yml logs -f router-agent

# ============================================================
# Setup & Testing
# ============================================================
health:
	python scripts/health_check.py

collections:
	python scripts/create_milvus_collections.py

seed:
	python scripts/seed_test_image.py

test:
	python -m pytest tests/ -v

test-fetcher:
	python -m pytest tests/test_fetcher.py -v

test-router:
	python -m pytest tests/test_router.py -v

test-vision:
	python -m pytest tests/test_vision.py -v

test-data-eng:
	python -m pytest tests/test_data_eng.py -v

test-auditor:
	python -m pytest tests/test_auditor.py -v

# ============================================================
# Cleanup
# ============================================================
clean:
	rm -rf output/images/* logs/*.log
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# ============================================================
# Quick workflow
# ============================================================
# Phase 0: Start vision server only
phase0: vision-server
	@echo "Phase 0: Vision server starting. Test with: curl http://localhost:8090/health"

# Phase 1: Vision agent pipeline
phase1: infra collections seed
	@echo "Phase 1: Infrastructure up. Run 'make logs-vision' to watch."

# Full pipeline
pipeline: up
	@echo "Full pipeline running. Run 'make logs' to watch all agents."
