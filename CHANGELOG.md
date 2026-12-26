# Changelog

## Unreleased

- Fixed: local models saved under the same folder name (for example two runs both saved as `final`) shared cached embeddings, so one could be scored with the other's vectors. The cache now tells them apart by full path and by the size and modification time of the files in the folder. Cached embeddings from sentence-transformers models are computed again once.

## 0.1.2 (2026-12-07)

- Updated published leaderboard results and README documentation for `Latimal food-embed-v1` (2-decimal display formatting; refreshed scores across Search, Matching, and Classification).
- No task data, metric, or scoring changes; 0.1.0 and 0.1.1 results remain valid.

## 0.1.1 (2026-06-12)

- Result JSONs now carry the benchmark release in `metadata.foodeval_version`,
  so leaderboard rows stay attributable to the data version they were
  evaluated on. User-supplied metadata keys are preserved.
- No task data, metric, or scoring changes; 0.1.0 results remain valid.

## 0.1.0 (2026-06-11)

Initial public release.

- 12 tasks: 4 search (NDCG@10), 7 matching (Best F1), and 26-class cuisine classification (Macro F1); 5,868 evaluation examples built from production menu data across multiple writing systems
- 10-model leaderboard (nine dense models at d=384 plus a lexical baseline); FoodEval Score is the unweighted mean across all 12 tasks
- Adapters for sentence-transformers (local and HF Hub), OpenAI, Cohere, Voyage, Gemini, Vertex AI, AWS Bedrock, plus a lexical term-frequency baseline
- CLI: `foodeval run / list / info / leaderboard / preflight / matrix` (preflight checks training-data overlap; matrix plans or executes baseline runs)
- Licensed CC-BY-NC-4.0 with an evaluation-only addendum (no training on the data)
