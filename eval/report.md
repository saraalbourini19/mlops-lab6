# RAG Evaluation Report

- **Generated:** 2026-12-26T17:06:15+00:00
- **Mode:** `mock`
- **Golden set:** `C:\Users\hatem\Downloads\mlops-lab6\eval\golden_set.jsonl`
- **Agent model:** `mock-rag-model`
- **Judge model:** `mock-judge-model`

## Summary

| Metric | Value |
| --- | ---: |
| Total items | 20 |
| Exact match | 1.0000 (20/20) |
| LLM-as-judge score | 1.0000 |
| `/predict` tool-call accuracy | 1.0000 |
| Agent errors | 0 |
| Judge errors | 0 |

## Notes

- Mock mode uses in-process OpenAI-compatible and /predict stubs so CI exercises the real RAG agent loop, retrieval, HTTP tool call, judge response parsing, and reporting without external services.

## By Language

| Language | Items | Exact match | Judge score |
| --- | ---: | ---: | ---: |
| ar | 10 | 1.0000 | 1.0000 |
| en | 10 | 1.0000 | 1.0000 |

## By Category

| Category | Items | Exact match | Judge score |
| --- | ---: | ---: | ---: |
| predict | 6 | 1.0000 | 1.0000 |
| rag | 14 | 1.0000 | 1.0000 |

## Per-Item Results

| ID | Lang | Category | Exact | Judge | Question | Agent answer | Judge reason |
| --- | --- | --- | :---: | ---: | --- | --- | --- |
| en_rag_mlops | en | rag | yes | 1.00 | What is MLOps? | MLOps combines machine learning, software engineering, and operations so that models can be trained, tested, deployed, monitored, and improved reliably in pr... | Mock judge: the answer exactly matches the reference answer. |
| en_rag_drift | en | rag | yes | 1.00 | What is data drift, and how do teams detect it? | Data drift is a change in the distribution of production input data compared with the training or reference data. Teams detect it by comparing statistical su... | Mock judge: the answer exactly matches the reference answer. |
| en_rag_port | en | rag | yes | 1.00 | What port does vLLM expose its OpenAI-compatible HTTP API on? | 8000 | Mock judge: the answer exactly matches the reference answer. |
| en_rag_kv_cache | en | rag | yes | 1.00 | Which environment variable controls the vLLM CPU KV cache size? | VLLM_CPU_KVCACHE_SPACE | Mock judge: the answer exactly matches the reference answer. |
| en_rag_model | en | rag | yes | 1.00 | What is the full name of the model served on CPU in this lab? | Qwen/Qwen3-0.6B | Mock judge: the answer exactly matches the reference answer. |
| en_rag_rag_tool | en | rag | yes | 1.00 | How does RAG retrieve relevant notes, and what does the predict_ml tool do? | RAG retrieves relevant notes with TF-IDF or keyword search before prompting the model. The agent answers from the retrieved context and can call predict_ml(p... | Mock judge: the answer exactly matches the reference answer. |
| en_rag_tracing | en | rag | yes | 1.00 | Which MLflow spans trace a RAG request, and what do they capture? | MLflow records each RAG request with retrieval, llm_call, and tool_predict spans. The spans capture latency and token usage so slow or expensive steps can be... | Mock judge: the answer exactly matches the reference answer. |
| en_predict_sample | en | predict | yes | 1.00 | Call predict_ml to send the payload {"x": 1, "name": "sample"} to /predict and report the prediction. | The ML service returned the prediction: positive. | Mock judge: predict_ml was called with the expected payload and returned a prediction. |
| en_predict_score | en | predict | yes | 1.00 | Use predict_ml to score {"x": -2, "y": 3.5} with the ML service at /predict. | The ML service returned the prediction: positive. | Mock judge: predict_ml was called with the expected payload and returned a prediction. |
| en_predict_text | en | predict | yes | 1.00 | Run predict_ml for {"text": "great product", "lang": "en", "rating": 5} against /predict. | The ML service returned the prediction: positive. | Mock judge: predict_ml was called with the expected payload and returned a prediction. |
| ar_rag_mlops | ar | rag | yes | 1.00 | ما هو MLOps؟ | يدمج MLOps بين تعلم الآلة وهندسة البرمجيات والعمليات لنشر النماذج ومراقبتها وتحسينها بشكل موثوق في بيئة الإنتاج. ويركز على الأتمتة وإعادة الإنتاجية وإدارة ال... | Mock judge: the answer exactly matches the reference answer. |
| ar_rag_drift | ar | rag | yes | 1.00 | ما هو انحراف البيانات وكيف يمكن اكتشافه؟ | انحراف البيانات هو تغير في توزيع بيانات الإدخال في الإنتاج مقارنة ببيانات المرجع أو التدريب. يمكن اكتشافه بمقارنة الملخصات الإحصائية أو باستخدام اختبارات مثل... | Mock judge: the answer exactly matches the reference answer. |
| ar_rag_port | ar | rag | yes | 1.00 | على أي منفذ يوفر vLLM واجهة برمجية متوافقة مع OpenAI؟ | 8000 | Mock judge: the answer exactly matches the reference answer. |
| ar_rag_hermes | ar | rag | yes | 1.00 | ما اسم محلل استدعاء الأدوات المستخدم مع vLLM في هذا المختبر؟ | Hermes | Mock judge: the answer exactly matches the reference answer. |
| ar_rag_kv_cache | ar | rag | yes | 1.00 | ما المتغير الذي يضبط حجم ذاكرة KV cache في vLLM على المعالج؟ | VLLM_CPU_KVCACHE_SPACE | Mock judge: the answer exactly matches the reference answer. |
| ar_rag_rag_tool | ar | rag | yes | 1.00 | كيف يسترجع التوليد المعزز بالاسترجاع الملاحظات، وماذا تفعل الأداة predict_ml؟ | يسترجع RAG الملاحظات الأكثر صلة باستخدام TF-IDF أو البحث بالكلمات المفتاحية قبل إرسال السؤال إلى النموذج. ويستعين الوكيل بالسياق المسترجع ويمكنه استدعاء pred... | Mock judge: the answer exactly matches the reference answer. |
| ar_rag_tracing | ar | rag | yes | 1.00 | ما النطاقات التي يسجلها MLflow لطلب RAG وماذا تسجل؟ | يسجل MLflow تتبع الطلبات على شكل نطاقات (spans). تسجل النطاقات retrieval وllm_call وtool_predict زمن الاستجابة واستهلاك الرموز لتشخيص الخطوات البطيئة. | Mock judge: the answer exactly matches the reference answer. |
| ar_predict_sample | ar | predict | yes | 1.00 | استخدم predict_ml لإرسال الحمولة {"x": 4, "name": "عينة"} إلى /predict وأخبرني بالتنبؤ. | The ML service returned the prediction: positive. | Mock judge: predict_ml was called with the expected payload and returned a prediction. |
| ar_predict_review | ar | predict | yes | 1.00 | شغّل تنبؤًا للحمولة {"text": "خدمة ممتازة", "lang": "ar", "rating": 5} باستخدام predict_ml. | The ML service returned the prediction: positive. | Mock judge: predict_ml was called with the expected payload and returned a prediction. |
| ar_predict_flags | ar | predict | yes | 1.00 | استخدم predict_ml لتصنيف الحمولة {"user_id": 42, "active": true, "score": 0.87} عبر /predict. | The ML service returned the prediction: positive. | Mock judge: predict_ml was called with the expected payload and returned a prediction. |
