# Thai Line OCR architecture

```mermaid
flowchart LR
  A[Image] --> B[Preprocessing] --> C[ONNX Runtime] --> D[Postprocessing]
  E[SHA256SUMS] --> F[Verified weights] --> C
```

```mermaid
flowchart TD
  T[Tests] --> I[infer.py]
  I --> J[config.json]
  I --> M[models]
```

PP-OCRv5 recognizer adapted for Thai text lines. Input is a single cropped line. Greedy CTC decoding returns text.

The CLI reads local files only. Check the manifest against a trusted revision before execution. The model stays in memory for the session. Training summaries and evaluation reports are outside the inference path.
