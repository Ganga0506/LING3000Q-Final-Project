# Project: Interactive Transformer Attention Visualizer

## Goal
A web app where a user enters a sentence and sees how a pretrained
transformer (bert-base-uncased) distributes attention between tokens.
Users can pick layer/head, compare two sentences, and explore linguistic
phenomena (coreference, negation, polysemy, syntax).

## Stack
- Backend: Python, PyTorch, Hugging Face transformers, FastAPI
- Frontend: React (added in a later stage)
- Model: bert-base-uncased (12 layers x 12 heads), CPU is fine

## Core requirement
Implement scaled dot-product attention FROM SCRATCH in PyTorch:
Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V
using BERT's real W_Q, W_K, W_V weights, and verify it matches the
library's attention output with torch.allclose.

## Rules for the agent
- Work one stage at a time. Stop after each stage and summarize what you did.
- Do not start the next stage until I say so.
- Explain the code in plain language, especially anything involving Q/K/V.
- Write tests for each stage. Show me how to run them.
- Handle [CLS], [SEP], and subword (##) tokens explicitly.
- Commit to git after each working stage.
- Keep files small and organized; ask before adding new dependencies.

## Stages
1. Extract attention matrices and print shapes
2. From-scratch attention + verification test
3. FastAPI endpoint
4. React heatmap UI with layer/head selectors
5. Two-sentence comparison view
6. Contextual embedding comparison (e.g., "bank")
7. Linguistic preset examples
8. README + findings write-up