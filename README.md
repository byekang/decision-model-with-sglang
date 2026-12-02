# Workshop: Decision Layer for a Financial Support Agent / 금융 상담 Agent의 Decision Layer 실습

**EN** — Build a Korean banking-support agent with LangGraph, then swap its decision layer across several backends and measure speed, cost and quality. Notebooks come in two languages with a filename prefix: **`[EN]_`** (English) and **`[KR]_`** (Korean). Each notebook also ships an executed reference copy `*_solution.ipynb`. An SGLang server (:8001, Qwen3-VL-8B) must be running; `[EN]_07`/`[KR]_07` additionally use strands-decider on :8002. In the hosted workshop SGLang runs on the notebook instance itself (ml.g5.2xlarge GPU) and strands-decider on a dedicated CPU EC2 (c7i.4xlarge) — see `setup/`. `[EN]_` notebooks use English customer utterances end-to-end; `[KR]_` notebooks use Korean. The Korean-capability demonstration lives in the [KR] track and the 160-conversation Korean bench (see Measured results).

**KR** — 한국어 금융 상담 agent를 LangGraph로 직접 조립하고, 판단(decision) 계층을 여러 backend로 바꿔가며 속도·비용·품질을 실측하는 실습입니다. 노트북은 파일명 prefix로 두 언어를 제공합니다: **`[KR]_`**(한국어), **`[EN]_`**(영어). 각 노트북에는 실행 완료본 `*_solution.ipynb`가 함께 있습니다. SGLang 서버(:8001, Qwen3-VL-8B)가 떠 있어야 하며, 07은 strands-decider(:8002)도 사용합니다. 호스팅 workshop에서는 SGLang이 노트북 인스턴스(ml.g5.2xlarge)의 GPU에서 직접 돌고, strands-decider는 전용 CPU EC2(c7i.4xlarge)에서 서빙됩니다 (`setup/` 참조). `[EN]_` 노트북은 고객 발화까지 영어, `[KR]_` 노트북은 한국어입니다 — 한국어 능력 검증은 [KR] 트랙과 한국어 160건 bench가 담당합니다.

## Contents / 대목차

| Folder | Notebooks (EN / KR) | Topic |
|---|---|---|
| `10_agent_foundation/` | `[EN]_01_build_agent.ipynb` / `[KR]_01_build_agent.ipynb` | Build the agent step by step with LangGraph; staged graph visualization; one standalone decision on Haiku vs SGLang / LangGraph로 agent를 한 조각씩 조립, 단계별 그래프 시각화 |
| `20_text_scenarios/` | `[EN]_02_scenario1_clarify` / `[KR]_02...` | Vague inquiry -> clarification loop / 모호한 문의 -> 되묻기 loop |
| | `[EN]_03_scenario2_retry` / `[KR]_03...` | Tool system error -> retry loop / tool 오류 -> 대체 tool 재시도 loop |
| | `[EN]_04_scenario3_risk_kyc` / `[KR]_04...` | Fraud flag -> KYC sub-flow + guardrail over-blocking on both backends / 이상거래 flag -> KYC + guardrail 과차단 체험 |
| `30_image_scenarios/` | `[EN]_05_scenario4_image` / `[KR]_05...` | The model reads approval-alert / phishing-SMS screenshots (EN uses `[EN]_*.png` fixtures, KR uses `[KR]_*.png`) / 스크린샷 판독 |
| `40_other_deciders/` | `[EN]_06_bedrock_intelligent_routing` / `[KR]_06...` | Bedrock Intelligent Prompt Routing (Nova live lab, custom router, $1/1,000 req) |
| | `[EN]_07_strands_decider` / `[KR]_07...` | Strands team's dedicated decision model v2 E4B (:8002, same `/v1/systemone` wire format) |
| | `[EN]_08_laya` / `[KR]_08...` | Laya — open-source multilingual System 1 engine (322M), native `Router` + 20-line adapter |
| `50_serving_and_cost/` | `[EN]_09_unified_serving` / `[KR]_09...` | One SGLang server, two reasoning modes: free-form generation (`/v1/chat/completions`) + decisions (`/v1/systemone`); hybrid vs fully self-hosted arm / 한 서버로 일반 생성 + 판단, hybrid vs fully self-hosted 비교 |
| | `[EN]_10_cost_routing` / `[KR]_10...` | Difficulty routing: decision layer routes simple questions to self-hosted Qwen, complex to Sonnet — measured token-cost savings / 난이도 라우팅으로 frontier 토큰 비용 절감 실측 |
| `60_rag_pipeline/` | `[EN]_11_rag_pipeline` / `[KR]_11...` | The three hidden judgments in RAG (retrieval gate / chunk filter / groundedness, cf. Adaptive-RAG / CRAG / Self-RAG) on Haiku vs the decision model — measured per-query judgment overhead drop / RAG의 판단 3곳(검색 필요성·문서 필터·근거 검증)을 교체해 query당 판단 오버헤드 단축 실측 |

Scenario notebooks follow the same shape: show the scenario's path on the full graph -> run with Haiku (STEP-by-STEP output) -> run with SGLang -> markdown comparison table. / 시나리오 노트북 공통 구성: 전체 그래프에서 경로 표시 -> Haiku 실행 -> SGLang 실행 -> 비교표.

> Perspective: the **decision layer** (SGLang in these labs) *removes* the decision LLM call; **Intelligent Prompt Routing** picks *which model* a generation call goes to — complements, not substitutes. / **decision layer**는 판단용 LLM 호출 자체를 제거하고, **IPR**은 생성 호출의 모델을 골라줍니다 — 대체재가 아니라 보완재. Notebook 10 shows the decision layer can also *route* generation traffic between self-hosted and frontier models. / notebook 10은 decision layer가 self-hosted와 frontier 모델 간 생성 트래픽 라우팅까지 담당할 수 있음을 보여줍니다.

## Measured results / 핵심 실측

**Korean decision quality** (160 conversations, D1/D2, the companion decider-quality bench (source project)):
strands-decider E4B v2 **0.969/0.650** > SGLang Qwen3-VL-8B 0.913/0.629 > Laya multilingual 0.419/0.357 — with decider v2 (token readout + prefix-bidirectional attention, 17.5M training examples) a decision-specialized 4B-class model overtakes a general 8B VLM on text decisions; the latency trade-off is serving hardware (E4B v2: ~81ms p50 on GPU, seconds-per-decision on CPU). Image decisions: Qwen3-VL only. / decider v2에서는 **판단 특화 학습이 원시 모델 용량을 추월** (E4B v2가 8B VLM을 D1/D2 모두 상회). latency는 서빙 하드웨어의 trade-off. 이미지 판단은 Qwen3-VL만 가능.

## Kernel dependencies / 커널 의존성

Install with `pip install -r requirements.txt`. **anthropic is version-pinned** — newer SDKs send an API version header that Bedrock rejects (400 "Invalid API version"). / `requirements.txt`의 고정 버전을 사용하세요. 최신 anthropic SDK는 Bedrock이 거부하는 API version 헤더를 보냅니다.

## Shared code / 공용 코드

- `ws_common.py` : graph building/drawing (`draw_graph`, `draw_build_stage`), streamed STEP output (`run_verbose`), comparison tables (`compare`), image-decision helpers. Language of helper output and graph captions follows **`DMWS_LANG`** (`ko` default, `en`) — the `[EN]_` notebooks set it in their first cell. / helper 출력·그래프 캡션 언어는 `DMWS_LANG` 환경변수(`ko` 기본, `en`)를 따르며 `[EN]_` 노트북 첫 셀에서 설정됩니다.

