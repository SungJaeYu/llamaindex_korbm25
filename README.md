# KorBM25 for LlamaIndex

[한국어](#한국어) · [English](#english) · [실행 예제 / Quick start](#quick-start)

## 한국어

2024년 공군 해커톤에서 한국어 RAG 시스템에 기본 BM25 검색을 추가한 뒤 검색 성능이 떨어졌습니다. 한국어에서는 ‘항공기’에 조사가 붙으면 ‘항공기의’처럼 표기가 달라집니다. 이런 차이를 다루기 위해 문서와 질문에 같은 형태소 분석기를 적용하는 LlamaIndex 검색기를 구현했습니다.

[KorBM25Retriever](korbm25.py)는 문서의 형태소로 BM25 색인을 만들고, 질문도 같은 방식으로 분석해 점수가 높은 순으로 `NodeWithScore`를 반환합니다. 본선에서는 Okt를 썼고 현재 코드는 Kkma와 Kiwi도 지원합니다.

팀은 AI프로그램 부문 장려상을 받았습니다. 이 저장소는 당시 시스템 중 검색기만 보존한 기록입니다. 대회 수상과 아래 예제만으로 검색 품질 개선 폭을 판단할 수는 없습니다.

## English

Retrieval quality dropped when our team added standard BM25 to a Korean RAG pipeline for the 2024 ROKAF Hackathon. A Korean noun can occur alone in a query and with a particle attached in a document. I implemented a LlamaIndex retriever that applies the same morphological analysis to both before scoring.

The retriever builds a BM25 index over tokenized nodes and returns ranked `NodeWithScore` objects. We used Okt in the competition. The code also supports Kkma and Kiwi.

Our team received an Encouragement Award in AI Programming. This repository preserves the retrieval component. The example below checks integration and makes no claim about the size of a retrieval improvement.

## Quick start

저장소 루트에서 실행하세요. 모듈을 불러올 때 분석기 세 개를 모두 초기화하므로 Kiwi를 선택해도 Java가 필요합니다.

Run from the repository root. Install a JDK first and make the JVM discoverable by KoNLPy. All three analyzers initialize at import time, even in Kiwi mode.

**실행 확인 환경 / Tested with** Python 3.12.16, OpenJDK 21, Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install llama-index-core==0.14.26 rank-bm25==0.2.2 konlpy==0.6.0 kiwipiepy==0.26.0 numpy==2.5.5
```

아래 코드를 `korbm25.py` 옆에 `example.py`로 저장하고 `python example.py`를 실행하세요.  
Save this as `example.py` beside `korbm25.py` and run `python example.py`.

```python
from llama_index.core.schema import TextNode
from korbm25 import KorBM25Retriever

nodes = [TextNode(text=text) for text in [
    "항공기의 고도를 측정합니다.",
    "해수면 온도를 기록합니다.",
    "배터리 전압을 확인합니다.",
]]
retriever = KorBM25Retriever.from_defaults(
    nodes=nodes, mode="okt", similarity_top_k=1
)
hit = retriever.retrieve("항공기")[0]
print(hit.node.get_content())
assert hit.node.get_content() == nodes[0].get_content()
```

**예상 출력 / Expected output**

```text
항공기의 고도를 측정합니다.
```

`from_defaults`에는 `nodes`, `index`, `docstore` 중 하나만 전달합니다. 분석기는 `mode`로 선택합니다.  
Pass exactly one of `nodes`, `index` or `docstore` to `from_defaults`. Choose `"okt"` (default), `"kkma"` or `"kiwi"` for `mode`.
